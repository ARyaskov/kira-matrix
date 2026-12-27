use std::ops::Range;

use hdf5_metno::{Hyperslab, SliceOrIndex};
use ndarray::{ArrayViewD, IxDyn};

use super::{
    ArrayData, Attrs, Dataset, Extents, File, Group, H5Type, Path, TransferError, TypeDescriptor,
    VarLenUnicode, compat, dataset_attrs, is_null_encoding, read_attrs, read_members, read_payload,
    records, validate_name, write_attrs,
};
use crate::anndata::{
    array_types, element_count,
    stream::{Dtype, InputArray, InputKind, InputNode, Output, OutputArray},
};

pub(in crate::anndata) fn open_stream(path: &Path) -> Result<InputNode, TransferError> {
    let file = File::open(path)?;
    open_group(&file.group("/")?, 0)
}

pub(in crate::anndata) fn open_axis(path: &Path, key: &str) -> Result<InputNode, TransferError> {
    let file = File::open(path)?;
    // Do not traverse unrelated assay slots, embeddings or analysis metadata.
    let mut group = file.group("/")?;
    for part in key.split('/') {
        let mut local = false;
        group.iter_visit_default(|name, info| {
            if name == part && info.link_type == hdf5_metno::LinkType::Hard {
                local = true;
            }
            Ok(())
        })?;
        if !local || group.loc_info_by_name(part)?.num_links != 1 {
            return Err(format!("AnnData /{key} requires unique local hard links").into());
        }
        group = group.group(part)?;
    }
    open_group(&group, 0)
}

fn open_group(group: &Group, depth: usize) -> Result<InputNode, TransferError> {
    let attrs = read_attrs(group)?;
    let children = read_members(group, depth, open_group, open_dataset)?;
    Ok(InputNode {
        attrs,
        kind: InputKind::Group(children),
    })
}

fn open_dataset(dataset: &Dataset) -> Result<InputNode, TransferError> {
    let attrs = dataset_attrs(dataset)?;
    let space = dataset.space()?;
    let is_null = is_null_encoding(&attrs);
    if space.is_null() != is_null {
        return Err("HDF5 null dataspace and AnnData null encoding disagree".into());
    }
    let file_type = dataset.dtype()?;
    let (dtype, layout) = if is_null {
        (Dtype::Bool, InputLayout::Null)
    } else if records::uses_layout(&file_type)? {
        let layout = records::Layout::from_file(&file_type)?;
        (layout.dtype().clone(), InputLayout::Dynamic(layout))
    } else {
        let descriptor = file_type.to_descriptor()?;
        (
            records::primitive_dtype(&descriptor)?,
            InputLayout::Primitive(descriptor),
        )
    };
    Ok(InputNode {
        attrs,
        kind: InputKind::Array(Box::new(Hdf5InputArray {
            dataset: dataset.clone(),
            shape: space.shape(),
            dtype,
            layout,
        })),
    })
}

struct Hdf5InputArray {
    dataset: Dataset,
    shape: Vec<usize>,
    dtype: Dtype,
    layout: InputLayout,
}

enum InputLayout {
    Null,
    Primitive(TypeDescriptor),
    Dynamic(records::Layout),
}

impl InputArray for Hdf5InputArray {
    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn dtype(&self) -> Dtype {
        self.dtype.clone()
    }

    fn read(&self, ranges: &[Range<usize>]) -> Result<ArrayData, TransferError> {
        let selection = (!ranges.is_empty()).then(|| hyperslab(ranges));
        match &self.layout {
            InputLayout::Null => Ok(ArrayData::Bool(vec![false])),
            InputLayout::Primitive(descriptor) => {
                read_payload(&self.dataset, descriptor, selection.as_ref())
            }
            InputLayout::Dynamic(layout) => {
                let lengths = ranges.iter().map(Range::len).collect::<Vec<_>>();
                layout.read(&self.dataset, selection.as_ref(), element_count(&lengths)?)
            }
        }
    }
}

pub(in crate::anndata) fn create_stream(
    path: &Path,
    anndata_compatible: bool,
) -> Result<Box<dyn Output>, TransferError> {
    Ok(Box::new(Hdf5Output {
        file: File::create(path)?,
        anndata_compatible,
    }))
}

struct Hdf5Output {
    file: File,
    anndata_compatible: bool,
}

impl Output for Hdf5Output {
    fn group(&self, key: &str, attrs: &Attrs) -> Result<(), TransferError> {
        let group = if key == "/" {
            self.file.group("/")?
        } else {
            let (parent, name) = parent_group(&self.file, key)?;
            parent.create_group(name)?
        };
        write_attrs(&group, attrs)
    }

    fn array(
        &self,
        key: &str,
        attrs: &Attrs,
        shape: &[usize],
        mut dtype: Dtype,
        chunks: &[usize],
    ) -> Result<Box<dyn OutputArray>, TransferError> {
        let rewrite_records = self.anndata_compatible && compat::prepare(&mut dtype)?;
        let (parent, name) = parent_group(&self.file, key)?;
        let is_null = is_null_encoding(attrs);
        let (dataset, dynamic_layout) = if is_null {
            if !shape.is_empty() || dtype != Dtype::Bool {
                return Err("AnnData null encoding expects a false scalar placeholder".into());
            }
            (
                parent
                    .new_dataset::<f32>()
                    .shape(Extents::Null)
                    .create(name)?,
                None,
            )
        } else if matches!(
            dtype,
            Dtype::Record(_) | Dtype::Subarray { .. } | Dtype::FixedText { .. }
        ) {
            let (dataset, layout) = records::Layout::create(&parent, name, shape, chunks, &dtype)?;
            (dataset, Some(layout))
        } else {
            (create_dataset(&parent, name, shape, &dtype, chunks)?, None)
        };
        write_attrs(&dataset, attrs)?;
        Ok(Box::new(Hdf5OutputArray {
            dataset,
            is_null,
            dynamic_layout,
            rewrite_records,
        }))
    }

    fn finish(self: Box<Self>) -> Result<(), TransferError> {
        self.file.flush()?;
        self.file.close()?;
        Ok(())
    }
}

fn parent_group<'a>(file: &File, key: &'a str) -> Result<(Group, &'a str), TransferError> {
    let (parent, name) = key
        .rsplit_once('/')
        .ok_or("expected absolute AnnData key")?;
    validate_name(name)?;
    Ok((
        file.group(if parent.is_empty() { "/" } else { parent })?,
        name,
    ))
}

fn create_dataset(
    group: &Group,
    name: &str,
    shape: &[usize],
    dtype: &Dtype,
    chunks: &[usize],
) -> Result<Dataset, TransferError> {
    fn create<T: H5Type>(
        group: &Group,
        name: &str,
        shape: &[usize],
        chunks: &[usize],
    ) -> Result<Dataset, TransferError> {
        let dataset = group.new_dataset::<T>();
        let dataset = if shape.is_empty() || shape.contains(&0) {
            dataset
        } else {
            dataset.chunk(chunks)
        };
        Ok(dataset.shape(shape).create(name)?)
    }
    macro_rules! create_numeric {
        ([]; $(($variant:ident, $ty:ty, $zarr:ident)),+) => {
            match dtype {
                $(Dtype::$variant => create::<hdf5_type!($variant, $ty)>(group, name, shape, chunks)),+,
                _ => Err("HDF5 datatype requires a dynamic layout".into()),
            }
        };
    }
    macro_rules! hdf5_type {
        (Text, $ty:ty) => {
            VarLenUnicode
        };
        ($variant:ident, $ty:ty) => {
            $ty
        };
    }
    array_types!(create_numeric)
}

struct Hdf5OutputArray {
    dataset: Dataset,
    is_null: bool,
    dynamic_layout: Option<records::Layout>,
    rewrite_records: bool,
}

impl OutputArray for Hdf5OutputArray {
    fn write(&self, ranges: &[Range<usize>], mut data: ArrayData) -> Result<(), TransferError> {
        if self.is_null {
            return match data {
                ArrayData::Bool(values) if ranges.is_empty() && values == [false] => Ok(()),
                _ => Err("AnnData null encoding expects a false scalar placeholder".into()),
            };
        }
        if let Some(layout) = &self.dynamic_layout {
            if self.rewrite_records {
                compat::rewrite(&mut data)?;
            }
            return layout.write(&self.dataset, ranges, &data);
        }
        let shape = ranges.iter().map(Range::len).collect::<Vec<_>>();
        let selection = hyperslab(ranges);
        macro_rules! write {
            ([]; $(($variant:ident, $ty:ty, $zarr:ident)),+) => {
                match data {
                    $(ArrayData::$variant(values) =>
                        write_block!($variant, &self.dataset, values, &shape, selection)),+,
                    _ => Err("HDF5 payload requires a dynamic layout".into()),
                }
            };
        }
        macro_rules! write_block {
            (Text, $dataset:expr, $values:expr, $shape:expr, $selection:expr) => {{
                let text = $values
                    .iter()
                    .map(|value| value.parse::<VarLenUnicode>())
                    .collect::<Result<Vec<_>, _>>()?;
                write_values($dataset, &text, $shape, $selection)
            }};
            ($variant:ident, $dataset:expr, $values:expr, $shape:expr, $selection:expr) => {
                write_values($dataset, &$values, $shape, $selection)
            };
        }
        array_types!(write)
    }
}

pub(super) fn hyperslab(ranges: &[Range<usize>]) -> Hyperslab {
    ranges
        .iter()
        .cloned()
        .map(SliceOrIndex::from)
        .collect::<Vec<_>>()
        .into()
}

fn write_values<T: H5Type>(
    dataset: &Dataset,
    values: &[T],
    shape: &[usize],
    selection: Hyperslab,
) -> Result<(), TransferError> {
    let view = ArrayViewD::from_shape(IxDyn(shape), values)?;
    if view.ndim() == 0 {
        dataset.write_scalar(&values[0])?;
    } else {
        dataset.write_slice(view, selection)?;
    }
    Ok(())
}
