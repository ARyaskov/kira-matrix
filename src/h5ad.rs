//! Exact-dtype, selected sparse matrix reads from AnnData H5AD files.
//!
//! Biological axis metadata remains in the H5AD source. For metadata and
//! f32 ingestion together, use the upstream `kira_scio` reader.

mod write;

pub use write::{H5adValue, copy_h5ad, write_sparse_copy};

use std::{fmt, io, path::Path};

use hdf5_metno::{
    Dataset, File, Group,
    filters::Filter,
    types::{FloatSize, IntSize, TypeDescriptor, VarLenAscii, VarLenUnicode},
};

use crate::{Error, Layout, Shape, SparseMatrix, TypedSparseMatrix};

#[derive(Debug)]
pub enum H5adError {
    Io(io::Error),
    Hdf5(hdf5_metno::Error),
    Matrix(Error),
    Unsupported(&'static str),
}

impl fmt::Display for H5adError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "{error}"),
            Self::Hdf5(error) => write!(f, "{error}"),
            Self::Matrix(error) => write!(f, "{error}"),
            Self::Unsupported(reason) => write!(f, "H5AD: {reason}"),
        }
    }
}

impl std::error::Error for H5adError {}

impl From<io::Error> for H5adError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<hdf5_metno::Error> for H5adError {
    fn from(error: hdf5_metno::Error) -> Self {
        Self::Hdf5(error)
    }
}

impl From<Error> for H5adError {
    fn from(error: Error) -> Self {
        Self::Matrix(error)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MatrixSlot<'a> {
    X,
    RawX,
    Layer(&'a str),
}

impl<'a> MatrixSlot<'a> {
    fn path(self) -> Result<String, H5adError> {
        Ok(match self {
            Self::X => "X".to_owned(),
            Self::RawX => "raw/X".to_owned(),
            Self::Layer(name)
                if !name.is_empty()
                    && !name.contains(['/', '\\', '\0'])
                    && !matches!(name, "." | "..") =>
            {
                format!("layers/{name}")
            }
            Self::Layer(_) => return Err(H5adError::Unsupported("invalid layer name")),
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct H5adLimits {
    pub max_entries: usize,
    pub max_segments: usize,
}

impl Default for H5adLimits {
    fn default() -> Self {
        Self {
            max_entries: 10_000_000,
            max_segments: 10_000_000,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct H5adSparseInfo {
    pub shape: Shape,
    pub layout: Layout,
    pub stored: usize,
}

struct SparseGroup {
    data: Dataset,
    indices: Dataset,
    offsets: Dataset,
    info: H5adSparseInfo,
}

/// Lists layer names without loading any matrix values.
pub fn layers(path: &Path) -> Result<Vec<String>, H5adError> {
    let file = File::open(path)?;
    if !file.link_exists("layers") {
        return Ok(Vec::new());
    }
    let mut layer_names = file.group("layers")?.member_names()?;
    layer_names.sort_unstable();
    Ok(layer_names)
}

/// Checks the structural metadata of a canonical sparse matrix slot.
pub fn inspect_sparse(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: H5adLimits,
) -> Result<H5adSparseInfo, H5adError> {
    Ok(open_sparse(path, slot, limits)?.info)
}

/// Reads canonical CSR/CSC data, retaining the stored value dtype,
/// explicit zeros and observations-by-variables orientation.
pub fn read_sparse(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: H5adLimits,
) -> Result<TypedSparseMatrix, H5adError> {
    let sparse = open_sparse(path, slot, limits)?;
    let shape = sparse.info.shape;
    let layout = sparse.info.layout;
    let offsets = indexes(sparse.offsets)?;
    let indices = indexes(sparse.indices)?;
    macro_rules! read {
        ($type:ty, $kind:ident) => {
            Ok(TypedSparseMatrix::$kind(SparseMatrix::new(
                shape,
                layout,
                offsets,
                indices,
                sparse.data.read_raw::<$type>()?,
            )?))
        };
    }
    match sparse.data.dtype()?.to_descriptor()? {
        TypeDescriptor::Boolean => read!(bool, Bool),
        TypeDescriptor::Unsigned(IntSize::U1) => read!(u8, U8),
        TypeDescriptor::Unsigned(IntSize::U2) => read!(u16, U16),
        TypeDescriptor::Unsigned(IntSize::U4) => read!(u32, U32),
        TypeDescriptor::Unsigned(IntSize::U8) => read!(u64, U64),
        TypeDescriptor::Integer(IntSize::U4) => read!(i32, I32),
        TypeDescriptor::Integer(IntSize::U8) => read!(i64, I64),
        TypeDescriptor::Float(FloatSize::U4) => read!(f32, F32),
        TypeDescriptor::Float(FloatSize::U8) => read!(f64, F64),
        _ => Err(H5adError::Unsupported("unsupported sparse value dtype")),
    }
}

fn open_sparse(
    path: &Path,
    slot: MatrixSlot<'_>,
    limits: H5adLimits,
) -> Result<SparseGroup, H5adError> {
    let file = File::open(path)?;
    let name = slot.path()?;
    if !file.link_exists(&name) {
        return Err(H5adError::Unsupported("selected matrix slot is absent"));
    }
    let group = file.group(&name).map_err(|_| {
        H5adError::Unsupported(
            "selected slot must be a CSR/CSC group; use scio-f32 for a supported dense encoding",
        )
    })?;
    sparse_group(group, limits)
}

fn sparse_group(group: Group, limits: H5adLimits) -> Result<SparseGroup, H5adError> {
    let layout = match string_attribute(&group, "encoding-type")?.as_str() {
        "csr_matrix" => Layout::Csr,
        "csc_matrix" => Layout::Csc,
        _ => {
            return Err(H5adError::Unsupported(
                "expected CSR or CSC matrix encoding",
            ));
        }
    };
    if string_attribute(&group, "encoding-version")? != "0.1.0" {
        return Err(H5adError::Unsupported(
            "unsupported sparse matrix encoding version",
        ));
    }
    let shape_attr = group.attr("shape")?;
    if shape_attr.shape() != [2] {
        return Err(H5adError::Unsupported("expected two shape dimensions"));
    }
    let dims = match shape_attr.dtype()?.to_descriptor()? {
        TypeDescriptor::Integer(IntSize::U4 | IntSize::U8) => shape_attr
            .read_raw::<i64>()?
            .into_iter()
            .map(nonnegative)
            .collect::<Result<Vec<_>, _>>()?,
        TypeDescriptor::Unsigned(IntSize::U4 | IntSize::U8) => shape_attr.read_raw::<u64>()?,
        _ => {
            return Err(H5adError::Unsupported(
                "shape dimensions require 32-bit or 64-bit integers",
            ));
        }
    };
    let shape = Shape::new(dims[0], dims[1]);
    let major = layout.major_len(shape)?;
    if major > limits.max_segments {
        return Err(Error::LimitExceeded("H5AD compressed segments").into());
    }
    let max_offsets = major
        .checked_add(1)
        .ok_or(Error::Overflow("H5AD offset count"))?;
    let data = group.dataset("data")?;
    let indices = group.dataset("indices")?;
    let offsets = group.dataset("indptr")?;
    let stored = vector_len(&data, limits.max_entries)?;
    if vector_len(&indices, limits.max_entries)? != stored
        || vector_len(&offsets, max_offsets)? != max_offsets
    {
        return Err(H5adError::Unsupported("inconsistent sparse array lengths"));
    }
    Ok(SparseGroup {
        data,
        indices,
        offsets,
        info: H5adSparseInfo {
            shape,
            layout,
            stored,
        },
    })
}

fn string_attribute(group: &Group, name: &str) -> Result<String, H5adError> {
    let attribute = group.attr(name)?;
    if !attribute.shape().is_empty() {
        return Err(H5adError::Unsupported(
            "expected a scalar encoding attribute",
        ));
    }
    match attribute.dtype()?.to_descriptor()? {
        TypeDescriptor::VarLenAscii => {
            Ok(attribute.read_scalar::<VarLenAscii>()?.as_str().to_owned())
        }
        TypeDescriptor::VarLenUnicode => Ok(attribute
            .read_scalar::<VarLenUnicode>()?
            .as_str()
            .to_owned()),
        _ => Err(H5adError::Unsupported(
            "expected a string encoding attribute",
        )),
    }
}

fn vector_len(dataset: &Dataset, limit: usize) -> Result<usize, H5adError> {
    if dataset.filters().iter().any(|filter| {
        !matches!(
            filter,
            Filter::Deflate(_) | Filter::Shuffle | Filter::Fletcher32
        )
    }) {
        return Err(H5adError::Unsupported(
            "supported sparse filters are DEFLATE, shuffle and Fletcher32",
        ));
    }
    let shape = dataset.shape();
    let [len] = shape.as_slice() else {
        return Err(H5adError::Unsupported(
            "expected one-dimensional sparse dataset",
        ));
    };
    if *len > limit
        || dataset
            .chunk()
            .is_some_and(|dims| dims.first().is_some_and(|&width| width > limit.max(1024)))
    {
        return Err(Error::LimitExceeded("H5AD sparse array or chunk length").into());
    }
    Ok(*len)
}

fn nonnegative(value: i64) -> Result<u64, H5adError> {
    u64::try_from(value).map_err(|_| H5adError::Unsupported("negative sparse index or dimension"))
}

fn indexes(dataset: Dataset) -> Result<Vec<u64>, H5adError> {
    match dataset.dtype()?.to_descriptor()? {
        TypeDescriptor::Integer(IntSize::U4 | IntSize::U8) => Ok(dataset
            .read_raw::<i64>()?
            .into_iter()
            .map(nonnegative)
            .collect::<Result<_, _>>()?),
        TypeDescriptor::Unsigned(IntSize::U4 | IntSize::U8) => Ok(dataset.read_raw::<u64>()?),
        _ => Err(H5adError::Unsupported(
            "sparse offsets and indexes require 32-bit or 64-bit integers",
        )),
    }
}

/// Reads the selected AnnData observation or feature index. Feature labels
/// for `raw/X` come from `raw/var`. Text index order and duplicates are preserved.
pub fn axis_labels(
    path: &Path,
    slot: MatrixSlot<'_>,
    axis: crate::Axis,
    limit: usize,
) -> Result<Vec<String>, H5adError> {
    let file = File::open(path)?;
    let name = match (slot, axis) {
        (_, crate::Axis::Rows) => "obs",
        (MatrixSlot::RawX, crate::Axis::Columns) => "raw/var",
        (_, crate::Axis::Columns) => "var",
    };
    let group = file.group(name)?;
    let index = string_attribute(&group, "_index")?;
    if index.is_empty() || index.contains(['/', '\\', '\0']) || matches!(index.as_str(), "." | "..")
    {
        return Err(H5adError::Unsupported("invalid AnnData index dataset name"));
    }
    let dataset = group.dataset(&index)?;
    vector_len(&dataset, limit)?;
    let labels = match dataset.dtype()?.to_descriptor()? {
        TypeDescriptor::VarLenAscii => dataset
            .read_raw::<VarLenAscii>()?
            .iter()
            .map(|label| label.as_str().to_owned())
            .collect(),
        TypeDescriptor::VarLenUnicode => dataset
            .read_raw::<VarLenUnicode>()?
            .iter()
            .map(|label| label.as_str().to_owned())
            .collect(),
        _ => {
            return Err(H5adError::Unsupported(
                "expected a variable-length text index",
            ));
        }
    };
    Ok(labels)
}
