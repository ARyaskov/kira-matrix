//! Complete AnnData dataset transfer and axis-aware selection.

use std::{fs, num::NonZeroUsize, path::Path};

#[cfg(feature = "zarr")]
use std::io;

use serde_json::Value as Json;

pub(crate) mod coverage;
#[cfg(feature = "hdf5")]
mod hdf5;
mod joined;
mod measurement;
mod portable;
mod select;
mod spool;

/// Maximum concurrent userspace buffer capacity for backed sparse spooling.
pub const SPARSE_SPOOL_BUFFER_BYTES: usize = spool::MAX_BUFFER_BYTES;
mod stream;
#[cfg(feature = "zarr")]
mod zarr;

pub use joined::{
    JoinedMetadata, JoinedWriteOptions, MetadataMergePolicy, MissingExport, write_backed_join,
    write_concatenated,
};
pub use measurement::{SlotMeasurement, slot_measurement};
pub use select::{AxisSelection, SelectionLimits, UnsPolicy};
pub use spool::ScratchOptions;

/// A compact interoperable payload using UTF-8 JSON encoded in a uint8 array.
pub(crate) fn encode_layer_history(
    edit: crate::SparseEdit<'_>,
    replaced: bool,
) -> Result<Option<Vec<u8>>, serde_json::Error> {
    edit.transform
        .map(|transform| {
            let target = if transform.operation=="copy" { SlotMeasurement {
                state: transform.source_state.map(str::to_owned),
                unit: transform.source_unit.map(str::to_owned),
            }} else {SlotMeasurement::for_operation(transform.operation)};
            serde_json::to_vec(&serde_json::json!({
                "schema": "kira.layer-transform/2",
                "source_measurement": {"state": transform.source_state, "unit": transform.source_unit},
                "target_measurement": {"state": target.state, "unit": target.unit},
                "operation": transform.operation,
                "parameters": transform.parameters,
                "source_slot": edit.source.hdf5_lookup_path(),
                "target_slot": edit.target.hdf5_lookup_path(),
                "replaced_existing_slot": replaced,
                "dependent_results_may_be_stale": replaced,
            }))
        })
        .transpose()
}

pub type TransferError = Box<dyn std::error::Error + Send + Sync>;

type Attrs = serde_json::Map<String, Json>;

#[cfg(feature = "hdf5")]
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
        enum ArrayData {
            $($variant(Vec<$ty>)),+,
            Record { fields: Vec<(String, ArrayData)>, len: usize },
            Subarray { shape: Vec<usize>, values: Box<ArrayData>, len: usize },
            FixedText { width: usize, utf8: bool, bytes: Vec<u8> },
        }

        impl ArrayData {
            fn len(&self) -> usize {
                match self {
                    $(Self::$variant(values) => values.len()),+,
                    Self::Record { len, .. } | Self::Subarray { len, .. } => *len,
                    Self::FixedText { width, bytes, .. } => bytes.len().checked_div(*width).unwrap_or(0),
                }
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

/// Controls whole-dataset AnnData writes.
#[derive(Clone, Copy, Debug)]
pub struct WriteOptions {
    /// Maximum values or records per rectangular transfer block.
    pub block_entries: NonZeroUsize,
    /// Write fixed-width UTF-8 compound fields using variable-length HDF5 text.
    pub anndata_compatible: bool,
}

impl Default for WriteOptions {
    fn default() -> Self {
        Self {
            block_entries: NonZeroUsize::new(65_536).unwrap(),
            anndata_compatible: false,
        }
    }
}

/// Transfers all supported dataset components through their AnnData encodings.
/// A failed transfer leaves the destination untouched.
pub fn transcode(
    source: &Path,
    source_format: AnnDataFormat,
    destination: &Path,
    destination_format: AnnDataFormat,
) -> Result<(), TransferError> {
    transcode_with_options(
        source,
        source_format,
        destination,
        destination_format,
        WriteOptions::default(),
    )
}

/// Transfers a dataset in rectangular blocks capped at the given element count.
///
/// Native codec buffers, metadata and variable-length values have separate costs.
pub fn transcode_with_block(
    source: &Path,
    source_format: AnnDataFormat,
    destination: &Path,
    destination_format: AnnDataFormat,
    block_entries: NonZeroUsize,
) -> Result<(), TransferError> {
    transcode_with_options(
        source,
        source_format,
        destination,
        destination_format,
        WriteOptions {
            block_entries,
            ..WriteOptions::default()
        },
    )
}

/// Transfers an AnnData dataset with the requested writer options.
pub fn transcode_with_options(
    source: &Path,
    source_format: AnnDataFormat,
    destination: &Path,
    destination_format: AnnDataFormat,
    options: WriteOptions,
) -> Result<(), TransferError> {
    check_write_options(destination_format, options)?;
    with_codec_pool([source_format, destination_format], || {
        let root = open_stream(source, source_format)?;
        publish_staged(
            source,
            source_format,
            destination,
            destination_format,
            |path| transfer(root, path, destination_format, options),
        )
    })
}

/// Selects observations and variables, updating all aligned dataset components.
pub fn select_axes(
    source: &Path,
    source_format: AnnDataFormat,
    destination: &Path,
    destination_format: AnnDataFormat,
    rows: AxisSelection<'_>,
    cols: AxisSelection<'_>,
    limits: SelectionLimits<'_>,
) -> Result<(), TransferError> {
    select_axes_with_options(
        source,
        source_format,
        destination,
        destination_format,
        (rows, cols),
        limits,
        WriteOptions::default(),
    )
}

/// Applies annotation-aware selection with an explicit block size.
///
/// Sparse coordinate projection uses temporary files next to the destination.
pub fn select_axes_with_block(
    source: &Path,
    source_format: AnnDataFormat,
    destination: &Path,
    destination_format: AnnDataFormat,
    axes: (AxisSelection<'_>, AxisSelection<'_>),
    limits: SelectionLimits<'_>,
    block_entries: NonZeroUsize,
) -> Result<(), TransferError> {
    select_axes_with_options(
        source,
        source_format,
        destination,
        destination_format,
        axes,
        limits,
        WriteOptions {
            block_entries,
            ..WriteOptions::default()
        },
    )
}

/// Projects both axes using the requested AnnData writer options.
pub fn select_axes_with_options(
    source: &Path,
    source_format: AnnDataFormat,
    destination: &Path,
    destination_format: AnnDataFormat,
    axes: (AxisSelection<'_>, AxisSelection<'_>),
    limits: SelectionLimits<'_>,
    options: WriteOptions,
) -> Result<(), TransferError> {
    check_write_options(destination_format, options)?;
    with_codec_pool([source_format, destination_format], || {
        let mut root = open_stream(source, source_format)?;
        publish_staged(
            source,
            source_format,
            destination,
            destination_format,
            |path| {
                let parent = path.parent().ok_or("staging path has no parent")?;
                let scratch = spool::Scratch::new(parent, limits.scratch);
                select::select(
                    &mut root,
                    axes.0,
                    axes.1,
                    limits.max_segments,
                    &select::SelectionContext {
                        max_entries: limits.max_entries,
                        block: options.block_entries.get(),
                        scratch: &scratch,
                        uns_policy: limits.uns_policy,
                    },
                )?;
                transfer(root, path, destination_format, options)
            },
        )
    })
}

fn with_codec_pool(
    formats: [AnnDataFormat; 2],
    run: impl FnOnce() -> Result<(), TransferError> + Send,
) -> Result<(), TransferError> {
    #[cfg(feature = "zarr")]
    if formats.contains(&AnnDataFormat::Zarr) {
        // Zarr initializes its codec defaults from the active Rayon pool.
        // Supply a local pool before any adapter operation reaches that code.
        return rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()?
            .install(run);
    }
    let _ = formats;
    run()
}

fn open_stream(path: &Path, format: AnnDataFormat) -> Result<stream::InputNode, TransferError> {
    match format {
        #[cfg(feature = "hdf5")]
        AnnDataFormat::H5ad => hdf5::open_stream(path),
        #[cfg(feature = "zarr")]
        AnnDataFormat::Zarr => zarr::open_stream(path),
        #[allow(unreachable_patterns)]
        _ => Err("AnnData source requires its corresponding build feature".into()),
    }
}

fn check_write_options(format: AnnDataFormat, options: WriteOptions) -> Result<(), TransferError> {
    if options.anndata_compatible && format != AnnDataFormat::H5ad {
        return Err("AnnData-compatible string storage requires H5AD output".into());
    }
    Ok(())
}

fn transfer(
    root: stream::InputNode,
    path: &Path,
    format: AnnDataFormat,
    options: WriteOptions,
) -> Result<(), TransferError> {
    let output = match format {
        #[cfg(feature = "hdf5")]
        AnnDataFormat::H5ad => hdf5::create_stream(path, options.anndata_compatible)?,
        #[cfg(feature = "zarr")]
        AnnDataFormat::Zarr => zarr::create_stream(path)?,
        #[allow(unreachable_patterns)]
        _ => return Err("AnnData output requires its corresponding build feature".into()),
    };
    stream::copy(root, output.as_ref(), options.block_entries)?;
    output.finish()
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

fn sparse_dimensions(attrs: &Attrs, encoding: &str) -> Result<(u64, u64), TransferError> {
    let shape = attrs
        .get("shape")
        .and_then(Json::as_array)
        .filter(|values| values.len() == 2)
        .ok_or("sparse shape must have two dimensions")?;
    let rows = shape[0].as_u64().ok_or("invalid sparse row dimension")?;
    let cols = shape[1].as_u64().ok_or("invalid sparse column dimension")?;
    Ok(if encoding == "csr_matrix" {
        (rows, cols)
    } else {
        (cols, rows)
    })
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

fn publish_staged(
    source: &Path,
    source_format: AnnDataFormat,
    destination: &Path,
    format: AnnDataFormat,
    write: impl FnOnce(&Path) -> Result<(), TransferError>,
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
            write(&staged)?;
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
            write(&store)?;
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
