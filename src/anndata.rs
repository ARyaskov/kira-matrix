//! Complete AnnData dataset transfer and axis-aware selection.

use std::{collections::BTreeMap, fs, path::Path};

#[cfg(feature = "zarr")]
use std::io;

use serde_json::Value as Json;

#[cfg(feature = "hdf5")]
mod hdf5;
mod select;
#[cfg(feature = "zarr")]
mod zarr;

pub use select::{AxisSelection, SelectionLimits};

pub type TransferError = Box<dyn std::error::Error + Send + Sync>;

type Attrs = serde_json::Map<String, Json>;

struct Node {
    attrs: Attrs,
    kind: Kind,
}

enum Kind {
    Group(BTreeMap<String, Node>),
    Array(Array),
}

struct Array {
    shape: Vec<usize>,
    data: ArrayData,
}

macro_rules! array_types {
    ($handle:ident $(, $argument:expr)*) => {
        $handle! { [$($argument),*];
            (Bool, bool, bool), (I8, i8, int8), (I16, i16, int16),
            (I32, i32, int32), (I64, i64, int64), (U8, u8, uint8),
            (U16, u16, uint16), (U32, u32, uint32), (U64, u64, uint64),
            (F32, f32, float32), (F64, f64, float64), (Text, String, string)
        }
    };
}

macro_rules! declare_arrays {
    ([]; $(($variant:ident, $ty:ty, $zarr:ident)),+) => {
        enum ArrayData { $($variant(Vec<$ty>)),+ }

        impl ArrayData {
            fn len(&self) -> usize {
                match self { $(Self::$variant(values) => values.len()),+ }
            }
        }
    };
}

array_types!(declare_arrays);
use array_types;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AnnDataFormat {
    H5ad,
    Zarr,
}

/// Transfers all supported dataset components through their AnnData encodings.
/// A failed transfer leaves the destination untouched.
pub fn transcode(
    source: &Path,
    source_format: AnnDataFormat,
    destination: &Path,
    destination_format: AnnDataFormat,
) -> Result<(), TransferError> {
    let root = read(source, source_format)?;
    publish(
        source,
        source_format,
        destination,
        destination_format,
        &root,
    )
}

/// Selects observations and variables, updating all aligned dataset components.
pub fn select_axes(
    source: &Path,
    source_format: AnnDataFormat,
    destination: &Path,
    destination_format: AnnDataFormat,
    rows: AxisSelection<'_>,
    cols: AxisSelection<'_>,
    limits: SelectionLimits,
) -> Result<(), TransferError> {
    let mut root = read(source, source_format)?;
    select::select(&mut root, rows, cols, limits)?;
    publish(
        source,
        source_format,
        destination,
        destination_format,
        &root,
    )
}

fn read(path: &Path, format: AnnDataFormat) -> Result<Node, TransferError> {
    let root = match format {
        #[cfg(feature = "hdf5")]
        AnnDataFormat::H5ad => hdf5::read(path)?,
        #[cfg(feature = "zarr")]
        AnnDataFormat::Zarr => zarr::read(path)?,
        #[allow(unreachable_patterns)]
        _ => return Err("AnnData source requires its corresponding build feature".into()),
    };
    if root.attrs.get("encoding-type").and_then(Json::as_str) != Some("anndata")
        || !matches!(root.kind, Kind::Group(_))
    {
        return Err("expected an AnnData root group".into());
    }
    validate_tree(&root, "")?;
    Ok(root)
}

fn validate_tree(node: &Node, path: &str) -> Result<(), TransferError> {
    match &node.kind {
        Kind::Group(children) => {
            if let Some(encoding @ ("csr_matrix" | "csc_matrix")) =
                node.attrs.get("encoding-type").and_then(Json::as_str)
            {
                validate_sparse(node, children, encoding)
                    .map_err(|error| format!("{path}: {error}"))?;
            }
            for (name, child) in children {
                validate_tree(child, &format!("{path}/{name}"))?;
            }
        }
        Kind::Array(array) => {
            if element_count(&array.shape)? != array.data.len() {
                return Err(format!(
                    "{path}: array extent differs from the number of stored values"
                )
                .into());
            }
        }
    }
    Ok(())
}

fn element_count(shape: &[usize]) -> Result<usize, TransferError> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape
        .iter()
        .try_fold(1usize, |count, &size| count.checked_mul(size))
        .ok_or_else(|| "AnnData array extent overflow".into())
}

fn validate_sparse(
    node: &Node,
    children: &BTreeMap<String, Node>,
    encoding: &str,
) -> Result<(), TransferError> {
    let shape = node
        .attrs
        .get("shape")
        .and_then(Json::as_array)
        .filter(|values| values.len() == 2)
        .ok_or("sparse shape must have two dimensions")?;
    let rows = shape[0].as_u64().ok_or("invalid sparse row dimension")?;
    let cols = shape[1].as_u64().ok_or("invalid sparse column dimension")?;
    let (major, minor) = if encoding == "csr_matrix" {
        (rows, cols)
    } else {
        (cols, rows)
    };
    let read = |name| match children.get(name).map(|child| &child.kind) {
        Some(Kind::Array(array)) if array.shape.len() == 1 => Ok(&array.data),
        _ => Err("sparse data, indices and indptr must be one-dimensional arrays"),
    };
    let data = read("data")?;
    let indices = read("indices")?;
    let offsets = read("indptr")?;
    let nnz = data.len() as u64;
    if indices.len() != data.len()
        || major.checked_add(1) != Some(offsets.len() as u64)
        || offsets.index(0) != Some(0)
        || offsets.index(offsets.len() - 1) != Some(nnz)
    {
        return Err(
            "sparse array lengths and terminal offsets must agree with shape and stored count"
                .into(),
        );
    }
    let mut previous = 0;
    for index in 0..offsets.len() {
        let offset = offsets
            .index(index)
            .ok_or("sparse offsets must be nonnegative integers")?;
        if offset < previous || offset > nnz {
            return Err("sparse offsets must be monotone and in bounds".into());
        }
        previous = offset;
    }
    if (0..indices.len()).any(|index| indices.index(index).is_none_or(|value| value >= minor)) {
        return Err(
            "sparse indices must be nonnegative integers within the minor dimension".into(),
        );
    }
    Ok(())
}

impl ArrayData {
    fn index(&self, index: usize) -> Option<u64> {
        match self {
            Self::I8(values) => u64::try_from(*values.get(index)?).ok(),
            Self::I16(values) => u64::try_from(*values.get(index)?).ok(),
            Self::I32(values) => u64::try_from(*values.get(index)?).ok(),
            Self::I64(values) => u64::try_from(*values.get(index)?).ok(),
            Self::U8(values) => values.get(index).copied().map(u64::from),
            Self::U16(values) => values.get(index).copied().map(u64::from),
            Self::U32(values) => values.get(index).copied().map(u64::from),
            Self::U64(values) => values.get(index).copied(),
            _ => None,
        }
    }
}

fn publish(
    source: &Path,
    source_format: AnnDataFormat,
    destination: &Path,
    format: AnnDataFormat,
    root: &Node,
) -> Result<(), TransferError> {
    let parent = destination
        .parent()
        .filter(|part| !part.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
        .canonicalize()?;
    if source_format == AnnDataFormat::Zarr && parent.starts_with(source.canonicalize()?) {
        return Err("destination must be outside the source Zarr store".into());
    }
    match format {
        #[cfg(feature = "hdf5")]
        AnnDataFormat::H5ad => {
            let staged = tempfile::NamedTempFile::new_in(parent)?.into_temp_path();
            hdf5::write(&staged, root)?;
            fs::OpenOptions::new()
                .write(true)
                .open(&staged)?
                .sync_all()?;
            staged.persist(destination).map_err(|error| error.error)?;
        }
        #[cfg(feature = "zarr")]
        AnnDataFormat::Zarr => {
            ensure_absent(destination)?;
            let stage = tempfile::tempdir_in(parent)?;
            let store = stage.path().join("store");
            fs::create_dir(&store)?;
            zarr::write(&store, root)?;
            ensure_absent(destination)?;
            fs::rename(store, destination)?;
        }
        #[allow(unreachable_patterns)]
        _ => return Err("AnnData output requires its corresponding build feature".into()),
    }
    Ok(())
}

#[cfg(feature = "zarr")]
fn ensure_absent(path: &Path) -> io::Result<()> {
    match path.symlink_metadata() {
        Ok(_) => Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "Zarr destination already exists",
        )),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

fn validate_name(name: &str) -> Result<(), TransferError> {
    if name.is_empty()
        || name.contains(['/', '\\', '\0'])
        || matches!(
            name,
            "." | ".." | "zarr.json" | ".zarray" | ".zattrs" | ".zgroup" | ".zmetadata"
        )
    {
        return Err(format!("AnnData member name {name:?} cannot be represented safely").into());
    }
    Ok(())
}
