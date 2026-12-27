use std::{
    collections::BTreeMap,
    fs, io,
    ops::Range,
    path::{Path, PathBuf},
    sync::Arc,
};

mod records;

use zarrs::{
    array::{
        Array as ZarrArray, ArrayBuilder, ArrayMetadataOptions, CodecOptions, Element, FillValue,
        data_type,
    },
    filesystem::{FilesystemStore, FilesystemStoreOptions},
    group::{Group, GroupBuilder},
};

use super::{
    ArrayData, Attrs, TransferError, array_types, element_count,
    portable::check_zarr_attrs,
    stream::{Dtype, InputArray, InputKind, InputNode, Output, OutputArray},
    validate_name,
};

type Store = Arc<FilesystemStore>;
type StoredArray = ZarrArray<FilesystemStore>;

fn open(path: &Path) -> Result<Store, TransferError> {
    let mut options = FilesystemStoreOptions::default();
    options.file_handle_cache_size(0);
    Ok(Arc::new(FilesystemStore::new_with_options(path, options)?))
}

pub(super) fn open_stream(path: &Path) -> Result<InputNode, TransferError> {
    let path = path.canonicalize()?;
    let store = open(&path)?;
    read_node(&store, &path, "/", 0)
}

pub(super) fn open_axis(path: &Path, key: &str) -> Result<InputNode, TransferError> {
    let root = path.canonicalize()?;
    let mut dir = root.clone();
    for part in key.split('/') {
        dir.push(part);
        if !fs::symlink_metadata(&dir)?.file_type().is_dir() {
            return Err(format!("AnnData /{key} requires local Zarr groups").into());
        }
    }
    read_node(&open(&root)?, &dir, &format!("/{key}"), 0)
}

fn read_node(
    store: &Store,
    dir: &Path,
    key: &str,
    depth: usize,
) -> Result<InputNode, TransferError> {
    if depth > 128 {
        return Err(format!("{key}: Zarr hierarchy exceeds the depth limit").into());
    }
    let manifest = dir.join("zarr.json");
    let v3 = if is_metadata_file(&manifest)? {
        Some(serde_json::from_slice::<serde_json::Value>(&fs::read(
            manifest,
        )?)?)
    } else {
        None
    };
    let array = if let Some(metadata) = &v3 {
        match metadata["node_type"].as_str() {
            Some("array") => true,
            Some("group") => false,
            _ => return Err(format!("{key}: invalid Zarr node type").into()),
        }
    } else if is_metadata_file(&dir.join(".zarray"))? {
        true
    } else if is_metadata_file(&dir.join(".zgroup"))? {
        false
    } else {
        return Err(format!("{key}: missing Zarr node metadata").into());
    };
    if array {
        verify_chunk_paths(dir, depth)?;
        if let Some(record) =
            records::open(store, dir, key, v3).map_err(|error| format!("{key}: {error}"))?
        {
            return Ok(record);
        }
        let array =
            ZarrArray::open(store.clone(), key).map_err(|error| format!("{key}: {error}"))?;
        let attrs = array.attributes().clone();
        check_zarr_attrs(&attrs)?;
        let shape = array
            .shape()
            .iter()
            .map(|&value| usize::try_from(value))
            .collect::<Result<Vec<_>, _>>()?;
        let dtype = dtype(&array).map_err(|error| format!("{key}: {error}"))?;
        return Ok(InputNode {
            attrs,
            kind: InputKind::Array(Box::new(SourceArray {
                array,
                shape,
                dtype,
            })),
        });
    }

    let mut children = BTreeMap::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let kind = regular_kind(&entry)?;
        let name = entry
            .file_name()
            .into_string()
            .map_err(|_| "Zarr store member name must be UTF-8")?;
        if matches!(&*name, "zarr.json" | ".zgroup" | ".zattrs" | ".zmetadata") && kind.is_file() {
            continue;
        }
        validate_name(&name)?;
        if !kind.is_dir() {
            return Err(format!("{key}: unexpected file {name:?} in Zarr group").into());
        }
        let child_key = format!("{}/{name}", key.trim_end_matches('/'));
        children.insert(
            name,
            read_node(store, &entry.path(), &child_key, depth + 1)?,
        );
    }
    let group = Group::open(store.clone(), key)?;
    let attrs = group.attributes().clone();
    check_zarr_attrs(&attrs)?;
    Ok(InputNode {
        attrs,
        kind: InputKind::Group(children),
    })
}

fn is_metadata_file(path: &Path) -> Result<bool, TransferError> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.is_file() => Ok(true),
        Ok(_) => Err(format!("Zarr manifest {path:?} is not a regular file").into()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error.into()),
    }
}

fn regular_kind(entry: &fs::DirEntry) -> Result<fs::FileType, TransferError> {
    let kind = entry.file_type()?;
    if !kind.is_file() && !kind.is_dir() {
        return Err(format!(
            "Zarr store member {:?} is not a regular file or directory",
            entry.path()
        )
        .into());
    }
    if entry.file_name().to_str().is_none() {
        return Err("Zarr store member name must be UTF-8".into());
    }
    Ok(kind)
}

fn verify_chunk_paths(dir: &Path, depth: usize) -> Result<(), TransferError> {
    if depth > 256 {
        return Err("Zarr chunk directory hierarchy exceeds the depth limit".into());
    }
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        if regular_kind(&entry)?.is_dir() {
            verify_chunk_paths(&entry.path(), depth + 1)?;
        }
    }
    Ok(())
}

fn dtype(array: &StoredArray) -> Result<Dtype, TransferError> {
    macro_rules! detect {
        ([]; $(($variant:ident, $ty:ty, $zarr:ident)),+) => {
            $(if array.data_type() == &data_type::$zarr() {
                return Ok(Dtype::$variant);
            })+
        };
    }
    array_types!(detect);
    Err(format!("unsupported Zarr array dtype {}", array.data_type()).into())
}

struct SourceArray {
    array: StoredArray,
    shape: Vec<usize>,
    dtype: Dtype,
}

impl InputArray for SourceArray {
    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn dtype(&self) -> Dtype {
        self.dtype.clone()
    }

    fn read(&self, ranges: &[Range<usize>]) -> Result<ArrayData, TransferError> {
        let shape: Vec<_> = ranges.iter().map(Range::len).collect();
        let count = element_count(&shape)?;
        let subset = zarr_ranges(ranges);
        let options = CodecOptions::default().with_concurrent_target(1);
        macro_rules! read {
            ([]; $(($variant:ident, $ty:ty, $zarr:ident)),+) => {
                match self.dtype {
                    $(Dtype::$variant => {
                        if count > isize::MAX as usize / std::mem::size_of::<$ty>() {
                            return Err("Zarr array exceeds the addressable extent for its dtype".into());
                        }
                        let values = if count == 0 {
                            Vec::new()
                        } else {
                            self.array.retrieve_array_subset_opt::<Vec<$ty>>(&subset, &options)?
                        };
                        Ok(ArrayData::$variant(values))
                    }),+,
                    _ => Err("Zarr extended dtypes require a structured reader".into()),
                }
            };
        }
        array_types!(read)
    }
}

pub(super) fn create_stream(path: &Path) -> Result<Box<dyn Output>, TransferError> {
    Ok(Box::new(ZarrOutput::new(path)?))
}

struct ZarrOutput {
    store: Store,
    root: PathBuf,
}

impl Output for ZarrOutput {
    fn uses_fixed_record_text(&self) -> bool {
        true
    }

    fn group(&self, key: &str, attrs: &Attrs) -> Result<(), TransferError> {
        let mut group = GroupBuilder::new().build(self.store.clone(), key)?;
        *group.attributes_mut() = attrs.clone();
        group.store_metadata()?;
        Ok(())
    }

    fn array(
        &self,
        key: &str,
        attrs: &Attrs,
        shape: &[usize],
        dtype: Dtype,
        chunks: &[usize],
    ) -> Result<Box<dyn OutputArray>, TransferError> {
        match dtype {
            dtype @ (Dtype::Record(_) | Dtype::Subarray { .. } | Dtype::FixedText { .. }) => {
                Ok(Box::new(records::create(
                    &self.store,
                    &self.root,
                    key,
                    attrs,
                    shape,
                    dtype,
                    chunks,
                )?))
            }
            dtype => Ok(Box::new(
                self.create_array(key, attrs, shape, dtype, chunks)?,
            )),
        }
    }

    fn finish(self: Box<Self>) -> Result<(), TransferError> {
        Ok(())
    }
}

impl ZarrOutput {
    fn new(path: &Path) -> Result<Self, TransferError> {
        Ok(Self {
            store: open(path)?,
            root: path.to_owned(),
        })
    }

    fn create_array(
        &self,
        key: &str,
        attrs: &Attrs,
        shape: &[usize],
        dtype: Dtype,
        chunks: &[usize],
    ) -> Result<StoredArray, TransferError> {
        macro_rules! encoding {
            ([]; $(($variant:ident, $ty:ty, $zarr:ident)),+) => {
                match dtype {
                    $(Dtype::$variant => (data_type::$zarr(), FillValue::from(<$ty>::default()))),+,
                    _ => return Err("Zarr extended dtypes require a structured writer".into()),
                }
            };
        }
        let (data_type, fill) = array_types!(encoding);
        let shape = shape
            .iter()
            .map(|&length| length as u64)
            .collect::<Vec<_>>();
        let chunks = chunks
            .iter()
            .map(|&length| length as u64)
            .collect::<Vec<_>>();
        let mut array =
            ArrayBuilder::new(shape, chunks, data_type, fill).build(self.store.clone(), key)?;
        *array.attributes_mut() = attrs.clone();
        array.store_metadata_opt(
            &ArrayMetadataOptions::default().with_include_zarrs_metadata(false),
        )?;
        Ok(array)
    }
}

impl OutputArray for StoredArray {
    fn write(&self, ranges: &[Range<usize>], data: ArrayData) -> Result<(), TransferError> {
        write_subset(self, ranges, &data)
    }
}

fn write_subset(
    array: &StoredArray,
    ranges: &[Range<usize>],
    data: &ArrayData,
) -> Result<(), TransferError> {
    if data.len() == 0 {
        return Ok(());
    }
    let subset = zarr_ranges(ranges);
    macro_rules! write {
        ([]; $(($variant:ident, $ty:ty, $zarr:ident)),+) => {
            match data {
                $(ArrayData::$variant(values) => store_values(array, &subset, values)),+,
                _ => Err("Zarr extended dtypes require a structured writer".into()),
            }
        };
    }
    array_types!(write)
}

fn store_values<T: Element>(
    array: &StoredArray,
    ranges: &[Range<u64>],
    values: &[T],
) -> Result<(), TransferError> {
    array.store_array_subset_opt(
        &ranges,
        values,
        &CodecOptions::default().with_concurrent_target(1),
    )?;
    Ok(())
}

fn zarr_ranges(ranges: &[Range<usize>]) -> Vec<Range<u64>> {
    ranges
        .iter()
        .map(|range| range.start as u64..range.end as u64)
        .collect()
}
