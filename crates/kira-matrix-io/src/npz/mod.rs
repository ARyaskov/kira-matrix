//! SciPy CSR, CSC and COO archives with bounded primitive NPY decoding.

mod npy;

use std::io::{self, Read, Seek, SeekFrom, Write};

pub use npy::NpyValue;
use npy::{Header, Kind, finish_read, read_data, write_header};
use zip::{CompressionMethod, ZipArchive, ZipWriter, result::ZipError, write::SimpleFileOptions};

use crate::{
    CooMatrix, DType, DuplicatePolicy, Error, Index, Layout, Shape, SparseMatrix, SparseView,
    ZeroPolicy, capacity,
};

#[derive(Debug)]
pub enum NpzError {
    Io(io::Error),
    Zip(ZipError),
    Matrix(Error),
    Invalid(&'static str),
}

impl std::fmt::Display for NpzError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "{error}"),
            Self::Zip(error) => write!(f, "{error}"),
            Self::Matrix(error) => write!(f, "{error}"),
            Self::Invalid(reason) => write!(f, "sparse NPZ: {reason}"),
        }
    }
}

impl std::error::Error for NpzError {}

impl From<io::Error> for NpzError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}
impl From<ZipError> for NpzError {
    fn from(value: ZipError) -> Self {
        Self::Zip(value)
    }
}
impl From<Error> for NpzError {
    fn from(value: Error) -> Self {
        Self::Matrix(value)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NpzStorage {
    Csr,
    Csc,
    Coo,
}

#[derive(Clone, Copy, Debug)]
pub struct NpzLimits {
    pub archive_bytes: u64,
    pub uncompressed_bytes: u64,
    pub max_ratio: u64,
    pub max_entries: usize,
    pub max_segments: usize,
}

impl Default for NpzLimits {
    fn default() -> Self {
        Self {
            archive_bytes: 512 << 20,
            uncompressed_bytes: 512 << 20,
            max_ratio: 4096,
            max_entries: 10_000_000,
            max_segments: 10_000_000,
        }
    }
}

pub use crate::TypedSparseMatrix as NpzMatrix;

enum Structure {
    Compressed(Layout, Vec<u64>, Vec<u64>),
    Coordinate(Vec<u64>, Vec<u64>),
}

/// Loads a SciPy sparse matrix or array. Signed bytes and shorts widen to i32.
/// Noncanonical segments use the supplied duplicate and stored-zero policies.
pub fn read_npz<R: Read + Seek>(
    input: R,
    limits: NpzLimits,
    duplicates: DuplicatePolicy,
    zeros: ZeroPolicy,
) -> Result<NpzMatrix, NpzError> {
    read_npz_checked(
        input,
        limits,
        duplicates,
        zeros,
        crate::MeasurementValidator::Finite,
    )
}

pub fn read_npz_checked<R: Read + Seek>(
    mut input: R,
    limits: NpzLimits,
    duplicates: DuplicatePolicy,
    zeros: ZeroPolicy,
    domain: crate::MeasurementValidator,
) -> Result<NpzMatrix, NpzError> {
    let members = check_directory(&mut input, limits.archive_bytes)?;
    let mut archive = ZipArchive::new(input)?;
    if archive.len() != members {
        return Err(NpzError::Invalid("duplicate ZIP member names"));
    }
    let mut total = 0_u64;
    let mut is_array = false;
    for index in 0..archive.len() {
        let member = archive.by_index(index)?;
        let name = member.name()?;
        is_array |= name == "_is_array.npy";
        if !matches!(
            name.as_ref(),
            "format.npy"
                | "shape.npy"
                | "data.npy"
                | "indices.npy"
                | "indptr.npy"
                | "row.npy"
                | "col.npy"
                | "_is_array.npy"
        ) {
            return Err(NpzError::Invalid("unrecognized sparse archive member"));
        }
        if !matches!(
            member.compression(),
            CompressionMethod::Stored | CompressionMethod::Deflated
        ) {
            return Err(NpzError::Invalid("expected stored or DEFLATE members"));
        }
        total = total
            .checked_add(member.size())
            .ok_or(Error::Overflow("archive uncompressed length"))?;
        if total > limits.uncompressed_bytes {
            return Err(Error::LimitExceeded("NPZ uncompressed bytes").into());
        }
        if u128::from(member.size())
            > u128::from(member.compressed_size()) * u128::from(limits.max_ratio)
        {
            return Err(Error::LimitExceeded("NPZ member expansion ratio").into());
        }
    }

    let storage = {
        let mut member = archive.by_name("format.npy")?;
        let size = member.size();
        let header = Header::read(&mut member, size, 1)?;
        if header.kind != Kind::Bytes3 || !header.scalar {
            return Err(NpzError::Invalid(
                "expected a scalar three-byte sparse format descriptor",
            ));
        }
        let mut format = [0; 3];
        member.read_exact(&mut format)?;
        finish_read(member)?;
        match &format {
            b"csr" => NpzStorage::Csr,
            b"csc" => NpzStorage::Csc,
            b"coo" => NpzStorage::Coo,
            _ => {
                return Err(NpzError::Invalid(
                    "supported sparse formats are CSR, CSC and COO",
                ));
            }
        }
    };
    if is_array {
        let mut member = archive.by_name("_is_array.npy")?;
        let size = member.size();
        let header = Header::read(&mut member, size, 1)?;
        if !header.scalar {
            return Err(NpzError::Invalid("expected a scalar sparse array flag"));
        }
        read_data::<bool>(member, &header)?;
    }
    let expected = if is_array { 6 } else { 5 };
    if archive.len() != expected {
        return Err(NpzError::Invalid(
            "unexpected number of sparse archive fields",
        ));
    }

    let dims = read_indexes(&mut archive, "shape.npy", 2)?;
    if dims.len() != 2 {
        return Err(NpzError::Invalid("expected exactly two shape dimensions"));
    }
    let shape = Shape::new(dims[0], dims[1]);
    let structure = match storage {
        NpzStorage::Coo => {
            if shape.rows > limits.max_segments as u64 {
                return Err(Error::LimitExceeded("COO output rows").into());
            }
            Structure::Coordinate(
                read_indexes(&mut archive, "row.npy", limits.max_entries)?,
                read_indexes(&mut archive, "col.npy", limits.max_entries)?,
            )
        }
        NpzStorage::Csr | NpzStorage::Csc => {
            let layout = if storage == NpzStorage::Csr {
                Layout::Csr
            } else {
                Layout::Csc
            };
            let major = layout.major_len(shape)?;
            if major > limits.max_segments {
                return Err(Error::LimitExceeded("NPZ compressed segments").into());
            }
            let offset_limit = major
                .checked_add(1)
                .ok_or(Error::Overflow("NPZ offset count"))?;
            Structure::Compressed(
                layout,
                read_indexes(&mut archive, "indptr.npy", offset_limit)?,
                read_indexes(&mut archive, "indices.npy", limits.max_entries)?,
            )
        }
    };

    let mut member = archive.by_name("data.npy")?;
    let size = member.size();
    let header = Header::read(&mut member, size, limits.max_entries)?;
    if header.scalar {
        return Err(NpzError::Invalid("expected a one-dimensional data array"));
    }
    macro_rules! read {
        ($ty:ty, $kind:ident) => {
            finish_matrix(
                shape,
                structure,
                {
                    let values = read_data::<$ty>(member, &header)?;
                    domain.check_slice(&values)?;
                    values
                },
                duplicates,
                zeros,
                domain,
            )
            .map(NpzMatrix::$kind)
        };
    }
    match header.kind {
        Kind::Number(DType::Bool) => read!(bool, Bool),
        Kind::Number(DType::U8) => read!(u8, U8),
        Kind::Number(DType::U16) => read!(u16, U16),
        Kind::Number(DType::U32) => read!(u32, U32),
        Kind::Number(DType::U64) => read!(u64, U64),
        Kind::SignedByte | Kind::SignedShort => finish_matrix(
            shape,
            structure,
            {
                let values = npy::read_narrow(member, &header)?;
                domain.check_slice(&values)?;
                values
            },
            duplicates,
            zeros,
            domain,
        )
        .map(NpzMatrix::I32),
        Kind::Number(DType::I32) => read!(i32, I32),
        Kind::Number(DType::I64) => read!(i64, I64),
        Kind::Number(DType::F32) => read!(f32, F32),
        Kind::Number(DType::F64) => read!(f64, F64),
        Kind::Bytes3 => Err(NpzError::Invalid("expected a numeric sparse values array")),
    }
}

fn check_directory(input: &mut (impl Read + Seek), limit: u64) -> Result<usize, NpzError> {
    let size = input.seek(SeekFrom::End(0))?;
    if size > limit {
        return Err(Error::LimitExceeded("NPZ archive bytes").into());
    }
    // SciPy produces ordinary, single-disk ZIP archives without a comment.
    // Local ZIP64 size fields are fine. The central directory itself is tiny.
    if size < 22 {
        return Err(NpzError::Invalid("missing ZIP end record"));
    }
    input.seek(SeekFrom::End(-22))?;
    let mut end = [0_u8; 22];
    input.read_exact(&mut end)?;
    if &end[..4] != b"PK\x05\x06" || end[4..8] != [0; 4] || end[20..] != [0; 2] {
        return Err(NpzError::Invalid(
            "expected a single-disk ZIP without an archive comment",
        ));
    }
    let count = u16::from_le_bytes([end[10], end[11]]) as usize;
    let directory_len =
        u32::from_le_bytes(end[12..16].try_into().expect("fixed-size ZIP field")) as u64;
    let directory_start =
        u32::from_le_bytes(end[16..20].try_into().expect("fixed-size ZIP field")) as u64;
    if end[8..10] != end[10..12]
        || !(5..=6).contains(&count)
        || directory_len > 64 << 10
        || directory_start + directory_len + 22 != size
    {
        return Err(NpzError::Invalid(
            "invalid or unsupported sparse ZIP central directory",
        ));
    }
    input.rewind()?;
    Ok(count)
}

fn read_indexes<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    name: &str,
    limit: usize,
) -> Result<Vec<u64>, NpzError> {
    let mut member = archive.by_name(name)?;
    let size = member.size();
    let header = Header::read(&mut member, size, limit)?;
    if header.scalar {
        return Err(NpzError::Invalid(
            "expected one-dimensional sparse index array",
        ));
    }
    let mut result = capacity(header.length)?;
    for _ in 0..header.length {
        let value = match header.kind {
            Kind::Number(DType::I32) => i64::from(i32::read_value(&mut member, header.big_endian)?),
            Kind::Number(DType::I64) => i64::read_value(&mut member, header.big_endian)?,
            _ => {
                return Err(NpzError::Invalid(
                    "sparse indexes must be signed i32 or i64",
                ));
            }
        };
        result.push(
            u64::try_from(value)
                .map_err(|_| NpzError::Invalid("negative sparse index or dimension"))?,
        );
    }
    finish_read(member)?;
    Ok(result)
}

fn finish_matrix<T: NpyValue + crate::ExactCast>(
    shape: Shape,
    structure: Structure,
    values: Vec<T>,
    duplicates: DuplicatePolicy,
    zeros: ZeroPolicy,
    domain: crate::MeasurementValidator,
) -> Result<SparseMatrix<T, u64>, NpzError> {
    let (layout, entries) = match structure {
        Structure::Coordinate(rows, cols) => {
            if rows.len() != values.len() || cols.len() != values.len() {
                return Err(NpzError::Invalid("COO coordinate lengths must match data"));
            }
            let mut entries = capacity(values.len())?;
            entries.extend(
                rows.into_iter()
                    .zip(cols)
                    .zip(values)
                    .map(|((r, c), v)| (r, c, v)),
            );
            (Layout::Csr, entries)
        }
        Structure::Compressed(layout, offsets, indices) => {
            if offsets.len() as u64
                != layout
                    .order(shape.rows, shape.cols)
                    .0
                    .checked_add(1)
                    .ok_or(Error::Overflow("NPZ offset count"))?
                || offsets.first() != Some(&0)
                || offsets.last() != Some(&(values.len() as u64))
                || indices.len() != values.len()
                || !offsets.is_sorted()
            {
                return Err(NpzError::Invalid(
                    "compressed offsets do not match array lengths",
                ));
            }
            let canonical = offsets.windows(2).all(|pair| {
                indices[pair[0] as usize..pair[1] as usize]
                    .windows(2)
                    .all(|keys| keys[0] < keys[1])
            });
            if canonical {
                let matrix = SparseMatrix::new(shape, layout, offsets, indices, values)?;
                if zeros == ZeroPolicy::Drop {
                    return Ok(matrix.view().eliminate_zeros()?);
                }
                return Ok(matrix);
            }
            let mut entries = capacity(values.len())?;
            for (major, pair) in offsets.windows(2).enumerate() {
                let range = pair[0] as usize..pair[1] as usize;
                for (&minor, &value) in indices[range.clone()].iter().zip(&values[range]) {
                    let (row, col) = layout.order(major as u64, minor);
                    entries.push((row, col, value));
                }
            }
            (layout, entries)
        }
    };
    Ok(crate::compress_checked(
        CooMatrix::new(shape, entries)?,
        layout,
        duplicates,
        zeros,
        domain,
    )?)
}

/// Writes a SciPy sparse archive. CSR or CSC output must have the matching
/// physical layout. COO output can be streamed from either layout.
pub fn write_npz<W: Write + Seek, T: NpyValue, I: Index, P: Index>(
    output: W,
    matrix: SparseView<'_, T, I, P>,
    storage: NpzStorage,
) -> Result<W, NpzError> {
    let (format, layout) = match storage {
        NpzStorage::Csr => (b"csr", Some(Layout::Csr)),
        NpzStorage::Csc => (b"csc", Some(Layout::Csc)),
        NpzStorage::Coo => (b"coo", None),
    };
    if layout.is_some_and(|layout| layout != matrix.layout()) {
        return Err(NpzError::Invalid(
            "requested compressed format must match the matrix layout",
        ));
    }
    let shape = matrix.shape();
    let rows = to_signed(shape.rows)?;
    let cols = to_signed(shape.cols)?;
    to_signed(matrix.nnz() as u64)?;

    let mut archive = ZipWriter::new(output);
    let options = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    archive.start_file("format.npy", options)?;
    write_header(&mut archive, "|S3", None)?;
    archive.write_all(format)?;
    archive.start_file("_is_array.npy", options)?;
    write_header(&mut archive, bool::DESCR, None)?;
    true.write_value(&mut archive)?;
    write_member(
        &mut archive,
        "shape.npy",
        options,
        2,
        [rows, cols].into_iter().map(Ok),
    )?;

    if layout.is_some() {
        write_member(
            &mut archive,
            "indices.npy",
            options,
            matrix.nnz(),
            matrix
                .indices()
                .iter()
                .map(|index| to_signed(index.to_u64())),
        )?;
        write_member(
            &mut archive,
            "indptr.npy",
            options,
            matrix.indptr().len(),
            matrix
                .indptr()
                .iter()
                .map(|index| to_signed(index.to_u64())),
        )?;
    } else {
        write_member(
            &mut archive,
            "row.npy",
            options,
            matrix.nnz(),
            matrix.entries().map(|(row, _, _)| to_signed(row)),
        )?;
        write_member(
            &mut archive,
            "col.npy",
            options,
            matrix.nnz(),
            matrix.entries().map(|(_, col, _)| to_signed(col)),
        )?;
    }
    write_member(
        &mut archive,
        "data.npy",
        options,
        matrix.nnz(),
        matrix.data().iter().copied().map(Ok),
    )?;
    Ok(archive.finish()?)
}

fn write_member<T: NpyValue, W: Write + Seek>(
    archive: &mut ZipWriter<W>,
    name: &str,
    options: SimpleFileOptions,
    count: usize,
    values: impl Iterator<Item = Result<T, NpzError>>,
) -> Result<(), NpzError> {
    archive.start_file(name, options)?;
    write_header(&mut *archive, T::DESCR, Some(count))?;
    for value in values {
        value?.write_value(archive)?;
    }
    Ok(())
}

fn to_signed(value: u64) -> Result<i64, NpzError> {
    i64::try_from(value).map_err(|_| NpzError::Invalid("sparse shape or index exceeds signed i64"))
}
