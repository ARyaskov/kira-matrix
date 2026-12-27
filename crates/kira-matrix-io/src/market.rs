//! Matrix Market coordinate exchange with exact 64-bit integer ingestion.

use std::io::{self, BufRead, Read, Write};
mod external;
pub use external::{ExternalOptions, canonicalize_external, canonicalize_external_checked};

use crate::{
    CooMatrix, DuplicatePolicy, Error, Index, Layout, Shape, SparseMatrix, SparseView, Value,
    ZeroPolicy, capacity,
};

/// A Matrix Market matrix with its integer, real or pattern type preserved.
#[derive(Debug)]
pub enum MarketMatrix {
    Integer(SparseMatrix<i64, u64>),
    Unsigned(SparseMatrix<u64, u64>),
    Real(SparseMatrix<f64, u64>),
    Pattern(SparseMatrix<bool, u64>),
}

#[derive(Debug)]
pub enum MarketError {
    Io(io::Error),
    Format { line: u64, message: &'static str },
    Matrix(Error),
}

impl std::fmt::Display for MarketError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "{error}"),
            Self::Format { line, message } => write!(f, "Matrix Market line {line}: {message}"),
            Self::Matrix(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for MarketError {}

impl From<io::Error> for MarketError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<Error> for MarketError {
    fn from(error: Error) -> Self {
        Self::Matrix(error)
    }
}

#[derive(Clone, Copy)]
pub struct MarketOptions {
    pub layout: Layout,
    pub duplicates: DuplicatePolicy,
    pub zeros: ZeroPolicy,
    pub max_entries: usize,
    pub max_major_dimension: usize,
}

impl Default for MarketOptions {
    fn default() -> Self {
        Self {
            layout: Layout::Csr,
            duplicates: DuplicatePolicy::Sum,
            zeros: ZeroPolicy::Keep,
            max_entries: 10_000_000,
            max_major_dimension: 10_000_000,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Symmetry {
    General,
    Symmetric,
    Skew,
}

use crate::MarketField as Field;

#[derive(Clone, Copy)]
struct Coordinates {
    shape: Shape,
    count: usize,
    symmetry: Symmetry,
    limit: usize,
}

struct Lines<R> {
    input: R,
    line: u64,
    text: String,
}

impl<R: BufRead> Lines<R> {
    fn next(&mut self) -> Result<bool, MarketError> {
        const MAX_LINE: u64 = 1 << 20;
        self.text.clear();
        let consumed = self
            .input
            .by_ref()
            .take(MAX_LINE + 1)
            .read_line(&mut self.text)? as u64;
        if consumed == 0 {
            return Ok(false);
        }
        self.line += 1;
        if consumed > MAX_LINE {
            return Err(self.error("line exceeds the 1 MiB limit"));
        }
        Ok(true)
    }

    fn next_record(&mut self) -> Result<bool, MarketError> {
        while self.next()? {
            let text = self.text.trim();
            if !text.is_empty() && !text.starts_with('%') {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn error(&self, message: &'static str) -> MarketError {
        MarketError::Format {
            line: self.line,
            message,
        }
    }
}

/// Reads a coordinate file. Symmetric lower triangles are expanded before
/// canonicalization, subject to the same entry budget as general input.
pub fn read_matrix_market(
    reader: impl BufRead,
    options: MarketOptions,
) -> Result<MarketMatrix, MarketError> {
    read_matrix_market_checked(reader, options, crate::MeasurementValidator::Finite)
}

pub fn read_matrix_market_checked(
    reader: impl BufRead,
    options: MarketOptions,
    domain: crate::MeasurementValidator,
) -> Result<MarketMatrix, MarketError> {
    let (mut lines, field, coordinates) = read_header(reader, options.max_entries)?;
    let shape = coordinates.shape;
    if options.layout.major_len(shape)? > options.max_major_dimension {
        return Err(Error::LimitExceeded("Matrix Market compressed segments").into());
    }
    match field {
        Field::Integer => {
            let entries = read_entries(
                &mut lines,
                coordinates,
                |lines, token| integer_measurement(lines, token, domain),
                |value| value.checked_neg(),
                |v| v == 0,
            )?;
            if entries.iter().any(|&(_, _, value)| value < 0) {
                build(shape, entries, |v| i64::try_from(v).ok(), options, domain)
                    .map(MarketMatrix::Integer)
            } else {
                build(shape, entries, |v| u64::try_from(v).ok(), options, domain)
                    .map(MarketMatrix::Unsigned)
            }
        }
        Field::Real => {
            let entries = read_entries(
                &mut lines,
                coordinates,
                |lines, token| real_measurement(lines, token, domain),
                |v| Some(-v),
                |v| v == 0.0,
            )?;
            crate::compress_checked(
                CooMatrix::new(shape, entries)?,
                options.layout,
                options.duplicates,
                options.zeros,
                domain,
            )
            .map(MarketMatrix::Real)
            .map_err(Into::into)
        }
        Field::Pattern => {
            let entries = read_entries(
                &mut lines,
                coordinates,
                |lines, token| {
                    if token.is_some() {
                        Err(lines.error("pattern record requires exactly two coordinates"))
                    } else {
                        Ok(true)
                    }
                },
                |_| None,
                |v| !v,
            )?;
            build(shape, entries, Some, options, domain).map(MarketMatrix::Pattern)
        }
    }
}

fn integer_measurement<R: BufRead>(
    lines: &Lines<R>,
    token: Option<&str>,
    domain: crate::MeasurementValidator,
) -> Result<i128, MarketError> {
    let value = parse::<i128, _>(lines, token, "invalid integer")?;
    domain.check(crate::Numeric::Integer(value))?;
    Ok(value)
}

fn real_measurement<R: BufRead>(
    lines: &Lines<R>,
    token: Option<&str>,
    domain: crate::MeasurementValidator,
) -> Result<f64, MarketError> {
    let value = parse::<f64, _>(lines, token, "invalid real value")?;
    domain.check(crate::Numeric::Float(value))?;
    if matches!(
        domain,
        crate::MeasurementValidator::Counts | crate::MeasurementValidator::Binary
    ) {
        // Decimal fractions and large odd integers may round to integral f64 values.
        let raw = token.unwrap().trim_start_matches(['+', '-']);
        let (digits, exp) = raw.split_once(['e', 'E']).unwrap_or((raw, "0"));
        let exp = exp
            .parse::<i64>()
            .map_err(|_| lines.error("invalid count exponent"))?;
        let (whole, fraction) = digits.split_once('.').unwrap_or((digits, ""));
        let mut significant = whole
            .bytes()
            .chain(fraction.bytes())
            .skip_while(|&b| b == b'0')
            .peekable();
        if significant.peek().is_some() {
            let shift = exp.saturating_sub(fraction.len() as i64);
            let len = significant.clone().count() as i64;
            let keep = len.saturating_add(shift);
            let invalid = || lines.error("inexact count in real field");
            if !(1..=20).contains(&keep) {
                return Err(invalid());
            }
            let mut exact = 0u128;
            for _ in 0..keep {
                exact = 10 * exact + u128::from(significant.next().unwrap_or(b'0') - b'0');
            }
            if significant.any(|b| b != b'0') || exact != value as u128 {
                return Err(invalid());
            }
        }
    }
    Ok(value)
}

/// Verify real MEX tokens before accepting counts returned by an external
/// floating point reader. Integer and pattern readers need only the header.
pub fn validate_mex_tokens(
    reader: impl BufRead,
    limit: usize,
    domain: crate::MeasurementValidator,
) -> Result<(), MarketError> {
    let (mut lines, field, coordinates) = read_header(reader, limit)?;
    if field != Field::Real {
        return Ok(());
    }
    visit_entries(
        &mut lines,
        coordinates,
        |l, t| real_measurement(l, t, domain),
        |x| Some(-x),
        |x| x == 0.0,
        |_, _, x| Ok(domain.check(crate::Numeric::Float(x))?),
    )
}

/// Parse just the coordinate header for axis checks before a streaming pass.
pub fn coordinate_shape(reader: impl BufRead, limit: usize) -> Result<Shape, MarketError> {
    Ok(read_header(reader, limit)?.2.shape)
}

fn read_header<R: BufRead>(reader: R, limit: usize) -> Result<Header<R>, MarketError> {
    let mut lines = Lines {
        input: reader,
        line: 0,
        text: String::new(),
    };
    if !lines.next()? {
        return Err(lines.error("expected a Matrix Market banner"));
    }
    let header = lines.text.to_ascii_lowercase();
    let mut words = header.split_ascii_whitespace();
    if words.next() != Some("%%matrixmarket")
        || words.next() != Some("matrix")
        || words.next() != Some("coordinate")
    {
        return Err(lines.error("expected a Matrix Market coordinate matrix"));
    }
    let field = words
        .next()
        .and_then(Field::parse)
        .ok_or_else(|| lines.error("supported coordinate fields are integer, real, and pattern"))?;
    let symmetry = match words.next() {
        Some("general") => Symmetry::General,
        Some("symmetric") => Symmetry::Symmetric,
        Some("skew-symmetric") if !matches!(field, Field::Pattern) => Symmetry::Skew,
        _ => return Err(lines.error("unsupported symmetry for this coordinate field")),
    };
    if words.next().is_some() {
        return Err(lines.error("unexpected banner field"));
    }
    if !lines.next_record()? {
        return Err(lines.error("missing dimensions"));
    }
    let mut dims = lines.text.split_ascii_whitespace();
    let rows = parse(&lines, dims.next(), "invalid row count")?;
    let cols = parse(&lines, dims.next(), "invalid column count")?;
    let count: usize = parse(&lines, dims.next(), "invalid record count")?;
    if dims.next().is_some() {
        return Err(lines.error("unexpected dimension field"));
    }
    if symmetry != Symmetry::General && rows != cols {
        return Err(lines.error("symmetric matrix must be square"));
    }
    if count > limit {
        return Err(Error::LimitExceeded("Matrix Market stored entries").into());
    }
    let shape = Shape::new(rows, cols);
    Ok((
        lines,
        field,
        Coordinates {
            shape,
            count,
            symmetry,
            limit,
        },
    ))
}

type Header<R> = (Lines<R>, Field, Coordinates);

fn parse<T: std::str::FromStr, R: BufRead>(
    lines: &Lines<R>,
    token: Option<&str>,
    reason: &'static str,
) -> Result<T, MarketError> {
    token
        .and_then(|token| token.parse().ok())
        .ok_or_else(|| lines.error(reason))
}

fn read_entries<T: Copy, R: BufRead>(
    lines: &mut Lines<R>,
    coordinates: Coordinates,
    value: impl FnMut(&Lines<R>, Option<&str>) -> Result<T, MarketError>,
    negate: impl Fn(T) -> Option<T>,
    zero: impl Fn(T) -> bool,
) -> Result<Vec<(u64, u64, T)>, MarketError> {
    // Allocate on demand for truthful and truncated input alike.
    let mut entries = Vec::new();
    visit_entries(
        lines,
        coordinates,
        value,
        negate,
        zero,
        |row, col, value| {
            entries.try_reserve(1).map_err(|_| Error::Allocation)?;
            entries.push((row, col, value));
            Ok(())
        },
    )?;
    Ok(entries)
}

fn visit_entries<T: Copy, R: BufRead>(
    lines: &mut Lines<R>,
    coordinates: Coordinates,
    mut value: impl FnMut(&Lines<R>, Option<&str>) -> Result<T, MarketError>,
    negate: impl Fn(T) -> Option<T>,
    zero: impl Fn(T) -> bool,
    mut visit: impl FnMut(u64, u64, T) -> Result<(), MarketError>,
) -> Result<(), MarketError> {
    let Coordinates {
        shape,
        count,
        symmetry,
        limit,
    } = coordinates;
    let mut visited = 0;
    for _ in 0..count {
        if !lines.next_record()? {
            return Err(lines.error("fewer records than declared"));
        }
        let mut words = lines.text.split_ascii_whitespace();
        let row: u64 = parse(lines, words.next(), "invalid row coordinate")?;
        let col: u64 = parse(lines, words.next(), "invalid column coordinate")?;
        if row == 0 || row > shape.rows || col == 0 || col > shape.cols {
            return Err(lines.error("coordinate outside the one-based shape"));
        }
        if symmetry != Symmetry::General && col > row {
            return Err(lines.error("symmetric input must use the lower triangle"));
        }
        let value = value(lines, words.next())?;
        if words.next().is_some() {
            return Err(lines.error("unexpected coordinate field"));
        }
        let reflected = symmetry != Symmetry::General && row != col;
        if symmetry == Symmetry::Skew && row == col && !zero(value) {
            return Err(lines.error("skew-symmetric diagonal must be zero"));
        }
        let additional = 1 + usize::from(reflected);
        if additional > limit - visited {
            return Err(Error::LimitExceeded("expanded Matrix Market entries").into());
        }
        visited += additional;
        visit(row - 1, col - 1, value)?;
        if reflected {
            let mirrored = if symmetry == Symmetry::Skew {
                negate(value).ok_or(Error::Overflow("skew-symmetric reflection"))?
            } else {
                value
            };
            visit(col - 1, row - 1, mirrored)?;
        }
    }
    if lines.next_record()? {
        return Err(lines.error("more records than declared"));
    }
    Ok(())
}

fn build<T: crate::ExactCast, U>(
    shape: Shape,
    raw: Vec<(u64, u64, U)>,
    mut cast: impl FnMut(U) -> Option<T>,
    options: MarketOptions,
    domain: crate::MeasurementValidator,
) -> Result<SparseMatrix<T, u64>, MarketError> {
    let mut entries = capacity(raw.len())?;
    for (row, col, value) in raw {
        let value = cast(value).ok_or(Error::InvalidValue(
            "integer values require a common i64 or u64 representation",
        ))?;
        entries.push((row, col, value));
    }
    Ok(crate::compress_checked(
        CooMatrix::new(shape, entries)?,
        options.layout,
        options.duplicates,
        options.zeros,
        domain,
    )?)
}

/// Value types supported by the Matrix Market writer.
pub trait MarketValue: Value + std::fmt::Display {
    const FIELD: &'static str;
    fn write_token(self, mut writer: impl Write) -> io::Result<()> {
        writeln!(writer, "{self}")
    }
}

macro_rules! fields {
    ($field:literal; $($ty:ty),+) => {$(
        impl MarketValue for $ty { const FIELD: &'static str = $field; }
    )+};
}
fields!("integer"; u8, u16, u32, u64, i32, i64);
fields!("real"; f64);
impl MarketValue for f32 {
    const FIELD: &'static str = "real";
    fn write_token(self, mut writer: impl Write) -> io::Result<()> {
        writeln!(writer, "{}", f64::from(self))
    }
}
fields!("pattern"; bool);

/// Writes a general coordinate stream in physical traversal order. Pattern
/// output rejects stored false values because the format cannot encode them.
pub fn write_matrix_market<T: MarketValue, I: Index, P: Index>(
    mut writer: impl Write,
    matrix: SparseView<'_, T, I, P>,
) -> Result<(), MarketError> {
    let pattern = T::FIELD == "pattern";
    if pattern && matrix.nnz() != matrix.count_nonzero() {
        return Err(Error::InvalidValue(
            "pattern output cannot represent an explicitly stored false value",
        )
        .into());
    }
    writeln!(
        writer,
        "%%MatrixMarket matrix coordinate {} general",
        T::FIELD
    )?;
    writeln!(
        writer,
        "{} {} {}",
        matrix.shape().rows,
        matrix.shape().cols,
        matrix.nnz()
    )?;
    for (row, col, value) in matrix.entries() {
        if pattern {
            writeln!(writer, "{} {}", row + 1, col + 1)?;
        } else {
            write!(writer, "{} {} ", row + 1, col + 1)?;
            value.write_token(&mut writer)?;
        }
    }
    Ok(())
}

pub use kira_matrix_core::WideSum as StreamSum;

/// Reduces a general coordinate stream in constant managed memory. Coordinates
/// must be strictly increasing in the specified traversal order. Duplicates
/// and symmetric encodings require canonicalization before this operation.
pub fn stream_matrix_market_sum(
    reader: impl BufRead,
    layout: Layout,
    max_records: usize,
) -> Result<StreamSum, MarketError> {
    stream_matrix_market_sum_checked(
        reader,
        layout,
        max_records,
        crate::MeasurementValidator::Finite,
    )
}

pub fn stream_matrix_market_sum_checked(
    reader: impl BufRead,
    layout: Layout,
    max_records: usize,
    domain: crate::MeasurementValidator,
) -> Result<StreamSum, MarketError> {
    let (mut lines, field, coordinates) = read_header(reader, max_records)?;
    if coordinates.symmetry != Symmetry::General {
        return Err(lines.error("streaming sum requires a general coordinate matrix"));
    }
    let mut previous = None;
    let mut validate_order = |row, col| {
        let coordinate = layout.order(row, col);
        if previous.is_some_and(|last| last >= coordinate) {
            return Err(Error::InvalidStructure(
                "streaming coordinates must be strictly increasing in the requested order",
            ));
        }
        previous = Some(coordinate);
        Ok(())
    };
    match field {
        Field::Integer => {
            let mut total = 0_i128;
            let mut negative = false;
            let mut unsigned_only = false;
            visit_entries(
                &mut lines,
                coordinates,
                |lines, token| integer_measurement(lines, token, domain),
                |v| v.checked_neg(),
                |v| v == 0,
                |row, col, value| {
                    validate_order(row, col)?;
                    negative |= value < 0;
                    unsigned_only |= value > i64::MAX as i128;
                    if value < i64::MIN as i128
                        || value > u64::MAX as i128
                        || (negative && unsigned_only)
                    {
                        return Err(Error::InvalidValue(
                            "integer values require a common i64 or u64 representation",
                        )
                        .into());
                    }
                    total = total
                        .checked_add(value)
                        .ok_or(Error::Overflow("streaming integer sum"))?;
                    Ok(())
                },
            )?;
            Ok(StreamSum::Integer(total))
        }
        Field::Real => {
            let mut total = kira_matrix_core::support::CompensatedSum::<f64>::default();
            visit_entries(
                &mut lines,
                coordinates,
                |lines, token| real_measurement(lines, token, domain),
                |v| Some(-v),
                |v| v == 0.0,
                |row, col, value| {
                    validate_order(row, col)?;
                    if !value.is_finite() {
                        return Err(Error::InvalidValue("nonfinite coordinate value").into());
                    }
                    total.push(value)?;
                    Ok(())
                },
            )?;
            Ok(StreamSum::Real(total.finish()?))
        }
        Field::Pattern => {
            visit_entries(
                &mut lines,
                coordinates,
                |lines, token| {
                    if token.is_some() {
                        Err(lines.error("pattern record requires exactly two coordinates"))
                    } else {
                        Ok(true)
                    }
                },
                |_| None,
                |v| !v,
                |row, col, _| Ok(validate_order(row, col)?),
            )?;
            Ok(StreamSum::Integer(coordinates.count as i128))
        }
    }
}
