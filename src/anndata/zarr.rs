use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};

use zarrs::{
    array::{Array as ZarrArray, ArrayBuilder, CodecOptions, Element, FillValue, data_type},
    filesystem::{FilesystemStore, FilesystemStoreOptions},
    group::{Group, GroupBuilder},
};

use super::{
    Array, ArrayData, Kind, Node, TransferError, array_types, element_count, validate_name,
};

type Store = Arc<FilesystemStore>;

fn open(path: &Path) -> Result<Store, TransferError> {
    let mut options = FilesystemStoreOptions::default();
    options.file_handle_cache_size(0);
    Ok(Arc::new(FilesystemStore::new_with_options(path, options)?))
}

pub(super) fn read(path: &Path) -> Result<Node, TransferError> {
    let path = path.canonicalize()?;
    let store = open(&path)?;
    read_node(&store, &path, "/", 0)
}

fn read_node(store: &Store, dir: &Path, key: &str, depth: usize) -> Result<Node, TransferError> {
    if depth > 128 {
        return Err(format!("{key}: Zarr hierarchy exceeds the depth limit").into());
    }
    let entries = entries(dir)?;
    let array = if let Some(metadata) = entries.get("zarr.json") {
        let json: serde_json::Value = serde_json::from_slice(&fs::read(metadata)?)?;
        match json.get("node_type").and_then(serde_json::Value::as_str) {
            Some("array") => true,
            Some("group") => false,
            _ => return Err(format!("{key}: invalid Zarr node type").into()),
        }
    } else if entries.contains_key(".zarray") {
        true
    } else if entries.contains_key(".zgroup") {
        false
    } else {
        return Err(format!("{key}: missing Zarr node metadata").into());
    };
    if array {
        verify_chunk_paths(entries.into_values(), depth)?;
        let array =
            ZarrArray::open(store.clone(), key).map_err(|error| format!("{key}: {error}"))?;
        let attrs = array.attributes().clone();
        let shape = array
            .shape()
            .iter()
            .map(|&value| usize::try_from(value))
            .collect::<Result<Vec<_>, _>>()?;
        let count = element_count(&shape).map_err(|error| format!("{key}: {error}"))?;
        let data = read_array(&array, count).map_err(|error| format!("{key}: {error}"))?;
        return Ok(Node {
            attrs,
            kind: Kind::Array(Array { shape, data }),
        });
    }

    let group = Group::open(store.clone(), key)?;
    let mut children = BTreeMap::new();
    for (name, path) in entries {
        if matches!(&*name, "zarr.json" | ".zgroup" | ".zattrs" | ".zmetadata") && path.is_file() {
            continue;
        }
        validate_name(&name)?;
        if !path.is_dir() {
            return Err(format!("{key}: unexpected file {name:?} in Zarr group").into());
        }
        let child_key = format!("{}/{name}", key.trim_end_matches('/'));
        children.insert(name, read_node(store, &path, &child_key, depth + 1)?);
    }
    Ok(Node {
        attrs: group.attributes().clone(),
        kind: Kind::Group(children),
    })
}

fn entries(dir: &Path) -> Result<BTreeMap<String, PathBuf>, TransferError> {
    fs::read_dir(dir)?
        .map(|entry| {
            let entry = entry?;
            let kind = entry.file_type()?;
            if !kind.is_file() && !kind.is_dir() {
                return Err(format!(
                    "Zarr store member {:?} is not a regular file or directory",
                    entry.path()
                )
                .into());
            }
            let name = entry
                .file_name()
                .into_string()
                .map_err(|_| "Zarr store member name must be UTF-8")?;
            Ok((name, entry.path()))
        })
        .collect()
}

fn verify_chunk_paths(
    paths: impl IntoIterator<Item = PathBuf>,
    depth: usize,
) -> Result<(), TransferError> {
    if depth > 256 {
        return Err("Zarr chunk directory hierarchy exceeds the depth limit".into());
    }
    for path in paths {
        if path.is_dir() {
            verify_chunk_paths(entries(&path)?.into_values(), depth + 1)?;
        }
    }
    Ok(())
}

fn read_array(
    array: &ZarrArray<FilesystemStore>,
    count: usize,
) -> Result<ArrayData, TransferError> {
    let subset = array
        .shape()
        .iter()
        .map(|&length| 0..length)
        .collect::<Vec<_>>();
    let options = CodecOptions::default().with_concurrent_target(1);
    macro_rules! read {
        ([]; $(($variant:ident, $ty:ty, $zarr:ident)),+) => {
            $(if array.data_type() == &data_type::$zarr() {
                if count > isize::MAX as usize / std::mem::size_of::<$ty>() {
                    return Err("Zarr array exceeds the addressable extent for its dtype".into());
                }
                let values = if count == 0 {
                    Vec::new()
                } else {
                    array.retrieve_array_subset_opt::<Vec<$ty>>(&subset, &options)?
                };
                return Ok(ArrayData::$variant(values));
            })+
        };
    }
    array_types!(read);
    Err(format!("unsupported Zarr array dtype {}", array.data_type()).into())
}

pub(super) fn write(path: &Path, root: &Node) -> Result<(), TransferError> {
    write_node(&open(path)?, "/", root)
}

fn write_node(store: &Store, key: &str, node: &Node) -> Result<(), TransferError> {
    match &node.kind {
        Kind::Group(children) => {
            let mut group = GroupBuilder::new().build(store.clone(), key)?;
            *group.attributes_mut() = node.attrs.clone();
            group.store_metadata()?;
            for (name, child) in children {
                validate_name(name)?;
                let child_key = format!("{}/{name}", key.trim_end_matches('/'));
                write_node(store, &child_key, child)
                    .map_err(|error| format!("{child_key}: {error}"))?;
            }
            Ok(())
        }
        Kind::Array(array) => {
            macro_rules! write {
                ([]; $(($variant:ident, $ty:ty, $zarr:ident)),+) => {
                    match &array.data {
                        $(ArrayData::$variant(values) => write_array(
                            store, key, &array.shape, data_type::$zarr(), <$ty>::default().into(),
                            &node.attrs, values
                        )),+
                    }
                };
            }
            array_types!(write)
        }
    }
}

fn write_array<T: Element>(
    store: &Store,
    key: &str,
    shape: &[usize],
    dtype: zarrs::array::DataType,
    fill: FillValue,
    attrs: &super::Attrs,
    values: &[T],
) -> Result<(), TransferError> {
    let mut budget = 65_536;
    let mut chunks: Vec<_> = shape
        .iter()
        .rev()
        .map(|&length| {
            let extent = length.clamp(1, budget);
            budget /= extent;
            extent as u64
        })
        .collect();
    chunks.reverse();
    let shape = shape
        .iter()
        .map(|&length| length as u64)
        .collect::<Vec<_>>();
    let mut array =
        ArrayBuilder::new(shape.clone(), chunks, dtype, fill).build(store.clone(), key)?;
    *array.attributes_mut() = attrs.clone();
    array.store_metadata()?;
    if !values.is_empty() {
        let subset = shape
            .into_iter()
            .map(|length| 0..length)
            .collect::<Vec<_>>();
        array.store_array_subset_opt(
            &subset,
            values,
            &CodecOptions::default().with_concurrent_target(1),
        )?;
    }
    Ok(())
}
