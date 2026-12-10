use std::ops::Range;

use hdf5_metno::{Hyperslab, SliceOrIndex};
use ndarray::{ArrayViewD, IxDyn};

use super::{
    ArrayData, Attrs, Dataset, Extents, File, Group, H5Type, Path, TransferError, TypeDescriptor,
    VarLenUnicode, dataset_attrs, is_null_encoding, read_attrs, read_members, read_payload,
    records, validate_name, write_attrs,
};
use crate::anndata::{
    array_types, element_count,
    stream::{Dtype, InputArray, InputKind, InputNode, Output, OutputArray, RecordField},
};

pub(in crate::anndata) fn open_stream(path: &Path) -> Result<InputNode, TransferError> {
    let file = File::open(path)?;
    open_group(&file.group("/")?, 0)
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
    let descriptor = file_type.to_descriptor()?;
    if matches!(descriptor, TypeDescriptor::Compound(_)) {
        // The projection relies on HDF5 finding each exact name. This API
        // rejects member names that are not valid UTF-8.
        file_type.compound_members()?;
    }
    let dtype = if is_null {
        Dtype::Bool
    } else {
        records::describe(&descriptor)?
    };
    Ok(InputNode {
        attrs,
        kind: InputKind::Array(Box::new(Hdf5InputArray {
            dataset: dataset.clone(),
            shape: space.shape(),
            dtype,
            descriptor,
            is_null,
        })),
    })
}

struct Hdf5InputArray {
    dataset: Dataset,
    shape: Vec<usize>,
    dtype: Dtype,
    descriptor: TypeDescriptor,
    is_null: bool,
}

impl InputArray for Hdf5InputArray {
    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn dtype(&self) -> Dtype {
        self.dtype.clone()
    }

    fn read(&self, ranges: &[Range<usize>]) -> Result<ArrayData, TransferError> {
        if self.is_null {
            return Ok(ArrayData::Bool(vec![false]));
        }
        let selection = (!ranges.is_empty()).then(|| hyperslab(ranges));
        let lengths = ranges.iter().map(Range::len).collect::<Vec<_>>();
        let len = element_count(&lengths)?;
        read_payload(&self.dataset, &self.descriptor, selection.as_ref(), len)
    }
}

pub(in crate::anndata) fn create_stream(path: &Path) -> Result<Box<dyn Output>, TransferError> {
    Ok(Box::new(Hdf5Output(File::create(path)?)))
}

struct Hdf5Output(File);

impl Output for Hdf5Output {
    fn group(&self, key: &str, attrs: &Attrs) -> Result<(), TransferError> {
        let group = if key == "/" {
            self.0.group("/")?
        } else {
            let (parent, name) = parent_group(&self.0, key)?;
            parent.create_group(name)?
        };
        write_attrs(&group, attrs)
    }

    fn array(
        &self,
        key: &str,
        attrs: &Attrs,
        shape: &[usize],
        dtype: Dtype,
        chunks: &[usize],
    ) -> Result<Box<dyn OutputArray>, TransferError> {
        let (parent, name) = parent_group(&self.0, key)?;
        let is_null = is_null_encoding(attrs);
        let dataset = if is_null {
            if !shape.is_empty() || dtype != Dtype::Bool {
                return Err("AnnData null encoding expects a false scalar placeholder".into());
            }
            parent
                .new_dataset::<f32>()
                .shape(Extents::Null)
                .create(name)?
        } else {
            create_dataset(&parent, name, shape, &dtype, chunks)?
        };
        write_attrs(&dataset, attrs)?;
        let record_schema = match dtype {
            Dtype::Record(fields) => Some(fields),
            _ => None,
        };
        Ok(Box::new(Hdf5OutputArray {
            dataset,
            is_null,
            record_schema,
        }))
    }

    fn finish(self: Box<Self>) -> Result<(), TransferError> {
        self.0.flush()?;
        self.0.close()?;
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
                Dtype::Record(fields) => records::create(group, name, shape, Some(chunks), fields),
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
    record_schema: Option<Vec<RecordField>>,
}

impl OutputArray for Hdf5OutputArray {
    fn write(&self, ranges: &[Range<usize>], data: ArrayData) -> Result<(), TransferError> {
        if self.is_null {
            return match data {
                ArrayData::Bool(values) if ranges.is_empty() && values == [false] => Ok(()),
                _ => Err("AnnData null encoding expects a false scalar placeholder".into()),
            };
        }
        let shape = ranges.iter().map(Range::len).collect::<Vec<_>>();
        let selection = hyperslab(ranges);
        macro_rules! write {
            ([]; $(($variant:ident, $ty:ty, $zarr:ident)),+) => {
                match data {
                    $(ArrayData::$variant(values) =>
                        write_block!($variant, &self.dataset, values, &shape, selection)),+,
                    ArrayData::Record { fields, len } => {
                        let schema = self.record_schema.as_deref()
                            .ok_or("HDF5 record payload requires a compound dataset")?;
                        records::write(&self.dataset, schema, &fields, len, Some(ranges))
                    }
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
