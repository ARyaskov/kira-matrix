use std::{
    cmp::Reverse,
    collections::BinaryHeap,
    fs::File,
    io::{self, BufRead, BufReader, BufWriter, Read, Seek, Write},
    num::NonZeroUsize,
    path::Path,
};

use tempfile::{NamedTempFile, TempPath};

use super::{Field, MarketError, Symmetry, read_header, visit_entries};
use crate::{DuplicatePolicy, Error, Layout, Value, ZeroPolicy, capacity};

/// Controls run size, number of active merge streams, and temporary bytes.
#[derive(Clone, Copy, Debug)]
pub struct ExternalOptions {
    pub layout: Layout,
    pub duplicates: DuplicatePolicy,
    pub zeros: ZeroPolicy,
    pub run_entries: NonZeroUsize,
    pub merge_fan_in: usize,
    pub max_records: usize,
    pub max_temp_bytes: u64,
}

#[derive(Clone, Copy)]
struct Record {
    key: (u64, u64),
    value: i128,
}

const RECORD_BYTES: u64 = 32;

struct Scratch {
    path: Option<std::path::PathBuf>,
    bytes: u64,
}

impl Scratch {
    fn file(&self) -> Result<NamedTempFile, MarketError> {
        match &self.path {
            Some(path) => Ok(NamedTempFile::new_in(path)?),
            None => Ok(NamedTempFile::new()?),
        }
    }
}

/// Canonicalizes coordinate input with stable external merge sorting.
/// The output is written after the complete input and duplicate policy have
/// been validated. Temporary files are scoped to the call.
pub fn canonicalize_external(
    input: impl BufRead,
    output: impl Write,
    temp_dir: Option<&Path>,
    options: ExternalOptions,
) -> Result<(), MarketError> {
    canonicalize_external_checked(
        input,
        output,
        temp_dir,
        options,
        crate::MeasurementValidator::Finite,
    )
}

pub fn canonicalize_external_checked(
    input: impl BufRead,
    mut output: impl Write,
    temp_dir: Option<&Path>,
    options: ExternalOptions,
    domain: crate::MeasurementValidator,
) -> Result<(), MarketError> {
    if !(2..=128).contains(&options.merge_fan_in) {
        return Err(Error::InvalidValue("external merge fan-in must be between 2 and 128").into());
    }
    let scratch = Scratch {
        path: temp_dir.map(Path::to_path_buf),
        bytes: options.max_temp_bytes,
    };
    let (mut lines, field, header) = read_header(input, options.max_records)?;
    if header.symmetry != Symmetry::General {
        return Err(Error::InvalidStructure(
            "external canonicalization requires general Matrix Market coordinates",
        )
        .into());
    }
    if header.count.div_ceil(options.run_entries.get()) > 65_536 {
        return Err(Error::LimitExceeded("external run count; increase run entries").into());
    }
    let data_bytes = (header.count as u64)
        .checked_mul(RECORD_BYTES)
        .ok_or(Error::Overflow("external run bytes"))?;
    if data_bytes > scratch.bytes {
        return Err(Error::LimitExceeded("external matrix temporary bytes").into());
    }
    let exact_real = field == Field::Real
        && matches!(
            domain,
            crate::MeasurementValidator::Counts | crate::MeasurementValidator::Binary
        );
    let mut buffer = capacity(options.run_entries.get().min(header.count))?;
    let mut runs = Vec::new();
    let mut signed = false;
    let mut unsigned_only = false;
    visit_entries(
        &mut lines,
        header,
        |lines, token| match field {
            Field::Integer => super::integer_measurement(lines, token, domain),
            Field::Real => {
                let x = super::real_measurement(lines, token, domain)?;
                if !x.is_finite() {
                    return Err(lines.error("nonfinite real value"));
                }
                Ok(if exact_real {
                    x as i128
                } else {
                    i128::from(x.to_bits())
                })
            }
            Field::Pattern if token.is_none() => Ok(1),
            Field::Pattern => Err(lines.error("pattern record requires exactly two coordinates")),
        },
        |_| None,
        |_| false,
        |row, col, value| {
            if matches!(field, Field::Integer) {
                signed |= value < 0;
                unsigned_only |= value > i128::from(i64::MAX);
                if value < i128::from(i64::MIN)
                    || value > i128::from(u64::MAX)
                    || (signed && unsigned_only)
                {
                    return Err(Error::InvalidValue(
                        "integer values require a common i64 or u64 representation",
                    )
                    .into());
                }
            }
            buffer.push(Record {
                key: options.layout.order(row, col),
                value,
            });
            if buffer.len() == options.run_entries.get() {
                runs.try_reserve(1).map_err(|_| Error::Allocation)?;
                runs.push(write_run(&scratch, &mut buffer)?);
                buffer.clear();
            }
            Ok(())
        },
    )?;
    if !buffer.is_empty() {
        runs.try_reserve(1).map_err(|_| Error::Allocation)?;
        runs.push(write_run(&scratch, &mut buffer)?);
    }
    drop(buffer);
    while runs.len() > options.merge_fan_in {
        if data_bytes > scratch.bytes - data_bytes {
            return Err(Error::LimitExceeded("external merge temporary bytes").into());
        }
        let mut pending = runs.into_iter();
        let mut next = Vec::new();
        loop {
            let group: Vec<_> = pending.by_ref().take(options.merge_fan_in).collect();
            if group.is_empty() {
                break;
            }
            let mut run = scratch.file()?;
            let mut writer = BufWriter::new(run.as_file_mut());
            merge(&group, |record| Ok(write_record(&mut writer, record)?))?;
            writer.flush()?;
            drop(writer);
            next.try_reserve(1).map_err(|_| Error::Allocation)?;
            next.push(run.into_temp_path());
        }
        runs = next;
    }

    let mut body = scratch.file()?;
    let mut emitter = Emitter {
        output: BufWriter::new(body.as_file_mut()),
        count: 0,
        available_bytes: scratch.bytes - data_bytes,
        field,
        exact_real,
        layout: options.layout,
        signed,
        zeros: options.zeros,
    };
    let mut pending: Option<Record> = None;
    merge(&runs, |record| {
        if let Some(current) = &mut pending {
            if current.key == record.key {
                if options.duplicates == DuplicatePolicy::Reject {
                    let (row, col) = options.layout.order(record.key.0, record.key.1);
                    return Err(Error::Duplicate { row, col }.into());
                }
                current.value = combine(
                    if exact_real { Field::Integer } else { field },
                    current.value,
                    record.value,
                )?;
                domain.check(match field {
                    Field::Real if !exact_real => {
                        crate::Numeric::Float(f64::from_bits(current.value as u64))
                    }
                    _ => crate::Numeric::Integer(current.value),
                })?;
                return Ok(());
            }
            emitter.emit(*current)?;
        }
        pending = Some(record);
        Ok(())
    })?;
    if let Some(record) = pending {
        emitter.emit(record)?;
    }
    let count = emitter.count;
    emitter.output.flush()?;
    drop(emitter);
    drop(runs);
    let field = match field {
        Field::Integer => "integer",
        Field::Real => "real",
        Field::Pattern => "pattern",
    };
    writeln!(output, "%%MatrixMarket matrix coordinate {field} general")?;
    writeln!(
        output,
        "{} {} {count}",
        header.shape.rows, header.shape.cols
    )?;
    body.as_file_mut().rewind()?;
    io::copy(body.as_file_mut(), &mut output)?;
    Ok(())
}

fn write_run(scratch: &Scratch, records: &mut [Record]) -> Result<TempPath, MarketError> {
    records.sort_by_key(|record| record.key);
    let mut run = scratch.file()?;
    let mut writer = BufWriter::new(run.as_file_mut());
    for &record in records.iter() {
        write_record(&mut writer, record)?;
    }
    writer.flush()?;
    drop(writer);
    Ok(run.into_temp_path())
}

fn merge(
    runs: &[TempPath],
    mut visit: impl FnMut(Record) -> Result<(), MarketError>,
) -> Result<(), MarketError> {
    let mut readers = capacity(runs.len())?;
    for run in runs {
        readers.push(BufReader::new(File::open(run)?));
    }
    let mut values = crate::filled(runs.len(), 0_i128)?;
    let mut queue = BinaryHeap::new();
    queue
        .try_reserve(runs.len())
        .map_err(|_| Error::Allocation)?;
    for (index, reader) in readers.iter_mut().enumerate() {
        if let Some(record) = read_record(reader)? {
            values[index] = record.value;
            queue.push(Reverse((record.key, index)));
        }
    }
    while let Some(Reverse((key, index))) = queue.pop() {
        visit(Record {
            key,
            value: values[index],
        })?;
        if let Some(record) = read_record(&mut readers[index])? {
            values[index] = record.value;
            queue.push(Reverse((record.key, index)));
        }
    }
    Ok(())
}

fn write_record(output: &mut impl Write, record: Record) -> io::Result<()> {
    let mut bytes = [0; RECORD_BYTES as usize];
    bytes[..8].copy_from_slice(&record.key.0.to_le_bytes());
    bytes[8..16].copy_from_slice(&record.key.1.to_le_bytes());
    bytes[16..].copy_from_slice(&record.value.to_le_bytes());
    output.write_all(&bytes)
}

fn read_record(reader: &mut BufReader<File>) -> io::Result<Option<Record>> {
    if reader.fill_buf()?.is_empty() {
        return Ok(None);
    }
    let mut bytes = [0; RECORD_BYTES as usize];
    reader.read_exact(&mut bytes)?;
    let major = u64::from_le_bytes(bytes[..8].try_into().expect("fixed-size run record"));
    let minor = u64::from_le_bytes(bytes[8..16].try_into().expect("fixed-size run record"));
    let value = i128::from_le_bytes(bytes[16..].try_into().expect("fixed-size run record"));
    Ok(Some(Record {
        key: (major, minor),
        value,
    }))
}

fn combine(field: Field, left: i128, right: i128) -> Result<i128, Error> {
    match field {
        Field::Integer => left
            .checked_add(right)
            .ok_or(Error::Overflow("external duplicate accumulation")),
        Field::Real => {
            let value = f64::from_bits(left as u64).add(f64::from_bits(right as u64))?;
            Ok(i128::from(value.to_bits()))
        }
        Field::Pattern => Ok(1),
    }
}

struct Emitter<W> {
    output: W,
    count: u64,
    available_bytes: u64,
    field: Field,
    exact_real: bool,
    layout: Layout,
    signed: bool,
    zeros: ZeroPolicy,
}

impl<W: Write> Emitter<W> {
    fn emit(&mut self, record: Record) -> Result<(), MarketError> {
        let (row, col) = self.layout.order(record.key.0, record.key.1);
        let row = row + 1;
        let col = col + 1;
        let data = match self.field {
            Field::Integer => {
                if self.signed {
                    i64::try_from(record.value)
                        .map_err(|_| Error::Overflow("external signed output"))?;
                } else {
                    u64::try_from(record.value)
                        .map_err(|_| Error::Overflow("external unsigned output"))?;
                }
                if self.zeros == ZeroPolicy::Drop && record.value == 0 {
                    return Ok(());
                }
                format!("{row} {col} {}\n", record.value)
            }
            Field::Real => {
                let value = if self.exact_real {
                    <f64 as crate::ExactCast>::from_numeric(crate::Numeric::Integer(record.value))?
                } else {
                    f64::from_bits(record.value as u64)
                };
                if self.zeros == ZeroPolicy::Drop && value == 0.0 {
                    return Ok(());
                }
                format!("{row} {col} {value}\n")
            }
            Field::Pattern => format!("{row} {col}\n"),
        };
        self.available_bytes = self
            .available_bytes
            .checked_sub(data.len() as u64)
            .ok_or(Error::LimitExceeded("external output temporary bytes"))?;
        self.output.write_all(data.as_bytes())?;
        self.count += 1;
        Ok(())
    }
}
