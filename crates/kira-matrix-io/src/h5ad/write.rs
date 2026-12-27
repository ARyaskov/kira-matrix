use std::{fs, io, path::Path, str::FromStr};

use hdf5_metno::{
    File, Group, H5Type, LinkType,
    types::{TypeDescriptor, VarLenAscii, VarLenUnicode},
};

use crate::{Error, Index, Layout, SparseEdit, SparseView, Value, capacity};

use super::{H5adError, H5adLimits, MatrixSlot, sparse_group, string_attribute};

/// Primitive values that can be written to an AnnData sparse slot.
pub trait H5adValue: Value + H5Type {}
impl<T: Value + H5Type> H5adValue for T {}

/// Creates an atomic byte-for-byte copy of an AnnData H5AD file.
pub fn copy_h5ad(source: &Path, destination: &Path) -> Result<(), H5adError> {
    publish_copy(source, destination, |_| Ok(()))
}

/// Copies a dataset, then replaces an axis-preserving sparse matrix in the copy.
/// Named destinations can be added without replacing the original slot.
pub fn write_sparse_copy<T: H5adValue, I: Index, P: Index>(
    source: &Path,
    destination: &Path,
    source_slot: MatrixSlot<'_>,
    target_slot: MatrixSlot<'_>,
    matrix: SparseView<'_, T, I, P>,
    limits: H5adLimits,
) -> Result<(), H5adError> {
    write_sparse_copy_with_edit(
        source,
        destination,
        matrix,
        limits,
        SparseEdit {
            source: source_slot,
            target: target_slot,
            overwrite: true,
            transform: None,
        },
    )
}

/// Sparse copy with explicit overwrite policy and provenance.
pub fn write_sparse_copy_with_edit<T: H5adValue, I: Index, P: Index>(
    source: &Path,
    destination: &Path,
    matrix: SparseView<'_, T, I, P>,
    limits: H5adLimits,
    edit: SparseEdit<'_>,
) -> Result<(), H5adError> {
    let (source_slot, target_slot) = (edit.source, edit.target);
    if source_slot != target_slot
        && (!matches!(target_slot, MatrixSlot::Layer(_)) || matches!(source_slot, MatrixSlot::RawX))
    {
        return Err(H5adError::Unsupported(
            "a different destination must be a named layer on the primary axes",
        ));
    }
    let path = target_slot.path()?;
    if matrix.nnz() > limits.max_entries
        || matrix.layout().major_len(matrix.shape())? > limits.max_segments
    {
        return Err(Error::LimitExceeded("H5AD output entries or segments").into());
    }
    publish_copy(source, destination, |copied| {
        let file = File::open_rw(copied)?;
        let original_path = source_slot.path()?;
        let original = local_group(&file, &original_path)?;
        let stored = sparse_group(original, limits)?;
        let expected = stored.info.shape;
        drop(stored);
        if matrix.shape() != expected {
            return Err(Error::ShapeMismatch {
                left: expected,
                right: matrix.shape(),
            }
            .into());
        }

        let (parent, name) = match path.split_once('/') {
            Some((parent, name)) => (local_group(&file, parent)?, name),
            None => (file.group("/")?, path.as_str()),
        };
        let replaced = parent.link_exists(name);
        if replaced && !edit.overwrite {
            return Err(H5adError::Unsupported(
                "output slot already exists; choose another layer or use --overwrite-slot",
            ));
        }
        let group = if replaced {
            let group = local_group(&parent, name)?;
            let stored = sparse_group(group.clone(), limits)?;
            if stored.info.shape != expected {
                return Err(Error::ShapeMismatch {
                    left: expected,
                    right: stored.info.shape,
                }
                .into());
            }
            for (name, dataset) in [
                ("data", stored.data),
                ("indices", stored.indices),
                ("indptr", stored.offsets),
            ] {
                unique_hard_link(&group, name)?;
                if dataset.loc_info()?.num_attrs != 0 {
                    return Err(H5adError::Unsupported(
                        "sparse arrays with custom attributes cannot be replaced",
                    ));
                }
            }
            for name in ["data", "indices", "indptr"] {
                group.unlink(name)?;
            }
            group
        } else {
            let group = parent.create_group(name)?;
            add_string(&group, "encoding-type", "csr_matrix")?;
            add_string(&group, "encoding-version", "0.1.0")?;
            let shape = [signed(matrix.shape().rows)?, signed(matrix.shape().cols)?];
            group.new_attr_builder().with_data(&shape).create("shape")?;
            group
        };
        let encoding = match matrix.layout() {
            Layout::Csr => "csr_matrix",
            Layout::Csc => "csc_matrix",
        };
        if string_attribute(&group, "encoding-type")? != encoding {
            let attr = group.attr("encoding-type")?;
            match attr.dtype()?.to_descriptor()? {
                TypeDescriptor::VarLenUnicode => attr.write_scalar(&unicode(encoding)?)?,
                TypeDescriptor::VarLenAscii => attr.write_scalar(
                    &VarLenAscii::from_ascii(encoding)
                        .map_err(|_| H5adError::Unsupported("invalid ASCII matrix encoding"))?,
                )?,
                _ => {
                    return Err(H5adError::Unsupported(
                        "unsupported encoding attribute dtype",
                    ));
                }
            }
        }
        group
            .new_dataset_builder()
            .with_data(matrix.data())
            .create("data")?;
        write_indexes(&group, "indices", matrix.indices())?;
        write_indexes(&group, "indptr", matrix.indptr())?;
        if let Some(record) = crate::anndata::encode_layer_history(edit, replaced)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?
        {
            write_layer_history(&file, &record)?;
        }
        file.flush()?;
        drop(group);
        drop(parent);
        file.close()?;
        Ok(())
    })
}

fn write_layer_history(file: &File, record: &[u8]) -> Result<(), H5adError> {
    fn dict(parent: &Group, name: &str) -> Result<Group, H5adError> {
        if parent.link_exists(name) {
            let group = local_group(parent, name)?;
            if string_attribute(&group, "encoding-type")? != "dict" {
                return Err(H5adError::Unsupported(
                    "layer history requires an AnnData dict",
                ));
            }
            return Ok(group);
        }
        let group = parent.create_group(name)?;
        add_string(&group, "encoding-type", "dict")?;
        add_string(&group, "encoding-version", "0.1.0")?;
        Ok(group)
    }
    let uns = dict(&file.group("/")?, "uns")?;
    let history = dict(&uns, "kira_layer_history")?;
    let mut index = history.member_names()?.len();
    let name = loop {
        let candidate = format!("record_{index}");
        if !history.link_exists(&candidate) {
            break candidate;
        }
        index = index
            .checked_add(1)
            .ok_or(Error::Overflow("layer history index"))?;
    };
    let dataset = history
        .new_dataset_builder()
        .with_data(record)
        .create(name.as_str())?;
    for (key, value) in [("encoding-type", "array"), ("encoding-version", "0.2.0")] {
        dataset
            .new_attr::<VarLenUnicode>()
            .shape(())
            .create(key)?
            .write_scalar(&unicode(value)?)?;
    }
    Ok(())
}

fn publish_copy(
    source: &Path,
    destination: &Path,
    update: impl FnOnce(&Path) -> Result<(), H5adError>,
) -> Result<(), H5adError> {
    // Hold the read-only HDF5 handle (and its shared file lock) while copying.
    let original = File::open(source)?;
    if string_attribute(&original, "encoding-type")? != "anndata" {
        return Err(H5adError::Unsupported("expected an AnnData root encoding"));
    }
    let parent = destination
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut staged = tempfile::NamedTempFile::new_in(parent)?;
    io::copy(&mut fs::File::open(source)?, staged.as_file_mut())?;
    original.close()?;
    let staged = staged.into_temp_path();
    update(&staged)?;
    fs::OpenOptions::new()
        .write(true)
        .open(&staged)?
        .sync_all()?;
    staged.persist(destination).map_err(|error| error.error)?;
    Ok(())
}

fn local_group(parent: &Group, path: &str) -> Result<Group, H5adError> {
    let mut group = parent.clone();
    for name in path.split('/') {
        unique_hard_link(&group, name)?;
        group = group.group(name)?;
    }
    Ok(group)
}

fn unique_hard_link(group: &Group, name: &str) -> Result<(), H5adError> {
    let mut kind = None;
    group.iter_visit_default(|candidate, info| {
        if candidate == name {
            kind = Some(info.link_type);
        }
        Ok(())
    })?;
    if kind != Some(LinkType::Hard) || group.loc_info_by_name(name)?.num_links != 1 {
        return Err(H5adError::Unsupported(
            "matrix update requires unique local HDF5 links",
        ));
    }
    Ok(())
}

fn signed(value: u64) -> Result<i64, H5adError> {
    i64::try_from(value).map_err(|_| Error::Overflow("H5AD signed integer").into())
}

fn write_indexes<I: Index>(group: &Group, name: &str, indexes: &[I]) -> Result<(), H5adError> {
    let dataset = group
        .new_dataset::<i64>()
        .shape(indexes.len())
        .create(name)?;
    let mut buffer = capacity(indexes.len().min(8192))?;
    let mut start = 0;
    for chunk in indexes.chunks(8192) {
        buffer.clear();
        for index in chunk {
            buffer.push(signed(index.to_u64())?);
        }
        let end = start + buffer.len();
        dataset.write_slice(buffer.as_slice(), start..end)?;
        start = end;
    }
    Ok(())
}

fn unicode(value: &str) -> Result<VarLenUnicode, H5adError> {
    VarLenUnicode::from_str(value).map_err(|_| H5adError::Unsupported("invalid encoding string"))
}

fn add_string(group: &Group, name: &str, value: &str) -> Result<(), H5adError> {
    group
        .new_attr::<VarLenUnicode>()
        .shape(())
        .create(name)?
        .write_scalar(&unicode(value)?)?;
    Ok(())
}
