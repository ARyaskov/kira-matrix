//! HDF5 compound fields projected into typed Rust arrays.

use std::{cell::RefCell, mem::size_of, ops::Range};

use hdf5_metno::{
    Container, Dataset, Group, H5Type, Hyperslab,
    types::{
        CompoundField, CompoundType, FloatSize, IntSize, TypeDescriptor, VarLenAscii, VarLenUnicode,
    },
};
use ndarray::{ArrayViewD, IxDyn};

use crate::anndata::{
    ArrayData, TransferError, array_types, element_count,
    stream::{Dtype, RecordField},
};

use super::decode_text;

thread_local! {
    static FIELD_NAME: RefCell<Option<String>> = const { RefCell::new(None) };
}

#[repr(transparent)]
struct ProjectedField<T>(T);

// SAFETY: This type has exactly the representation of T. Its descriptor has
// one T-valued field at byte zero and the same size as T. A name is supplied
// by with_field for each synchronous HDF5 call.
unsafe impl<T: H5Type> H5Type for ProjectedField<T> {
    fn type_descriptor() -> TypeDescriptor {
        let field = FIELD_NAME.with_borrow(|name| {
            CompoundField::typed::<T>(name.as_ref().expect("active HDF5 compound field"), 0, 0)
        });
        TypeDescriptor::Compound(CompoundType {
            fields: vec![field],
            size: size_of::<T>(),
        })
    }
}

fn with_field<T>(
    name: &str,
    use_name: impl FnOnce() -> Result<T, TransferError>,
) -> Result<T, TransferError> {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            FIELD_NAME.with_borrow_mut(|name| *name = None);
        }
    }
    let installed = FIELD_NAME.with_borrow_mut(|current| {
        if current.is_some() {
            return false;
        }
        *current = Some(name.to_owned());
        true
    });
    if !installed {
        return Err("HDF5 compound field transfer cannot be reentrant".into());
    }
    let _reset = Reset;
    use_name()
}

pub(super) fn describe(descriptor: &TypeDescriptor) -> Result<Dtype, TransferError> {
    Ok(match descriptor {
        TypeDescriptor::Boolean => Dtype::Bool,
        TypeDescriptor::Integer(IntSize::U1) => Dtype::I8,
        TypeDescriptor::Integer(IntSize::U2) => Dtype::I16,
        TypeDescriptor::Integer(IntSize::U4) => Dtype::I32,
        TypeDescriptor::Integer(IntSize::U8) => Dtype::I64,
        TypeDescriptor::Unsigned(IntSize::U1) => Dtype::U8,
        TypeDescriptor::Unsigned(IntSize::U2) => Dtype::U16,
        TypeDescriptor::Unsigned(IntSize::U4) => Dtype::U32,
        TypeDescriptor::Unsigned(IntSize::U8) => Dtype::U64,
        TypeDescriptor::Float(FloatSize::U4) => Dtype::F32,
        TypeDescriptor::Float(FloatSize::U8) => Dtype::F64,
        TypeDescriptor::VarLenAscii | TypeDescriptor::VarLenUnicode => Dtype::Text,
        TypeDescriptor::Compound(record) => Dtype::Record(
            record
                .fields
                .iter()
                .map(|field| {
                    if matches!(field.ty, TypeDescriptor::Compound(_)) {
                        return Err(format!(
                            "unsupported nested HDF5 compound field {:?}",
                            field.name
                        )
                        .into());
                    }
                    let dtype = describe(&field.ty)
                        .map_err(|error| format!("field {:?}: {error}", field.name))?;
                    Ok(RecordField {
                        name: field.name.clone(),
                        dtype,
                        text_width: None,
                    })
                })
                .collect::<Result<_, TransferError>>()?,
        ),
        _ => return Err(format!("unsupported HDF5 datatype {descriptor}").into()),
    })
}

fn descriptor(dtype: &Dtype) -> Result<TypeDescriptor, TransferError> {
    macro_rules! native {
        ([]; $(($variant:ident, $ty:ty, $zarr:ident)),+) => {
            match dtype {
                $(Dtype::$variant => Ok(descriptor_for!($variant, $ty))),+,
                Dtype::Record(_) => Err("nested HDF5 compound fields are unsupported".into()),
            }
        };
    }
    macro_rules! descriptor_for {
        (Text, $ty:ty) => {
            VarLenUnicode::type_descriptor()
        };
        ($variant:ident, $ty:ty) => {
            <$ty as H5Type>::type_descriptor()
        };
    }
    array_types!(native)
}

pub(super) fn read(
    container: &Container,
    dtype: &CompoundType,
    selection: Option<&Hyperslab>,
    len: usize,
) -> Result<ArrayData, TransferError> {
    let mut fields = Vec::new();
    fields.try_reserve_exact(dtype.fields.len())?;
    for field in &dtype.fields {
        let data = with_field(&field.name, || read_field(container, &field.ty, selection))
            .map_err(|error| format!("HDF5 field {:?}: {error}", field.name))?;
        if data.len() != len {
            return Err(format!("HDF5 field {:?} record count mismatch", field.name).into());
        }
        fields.push((field.name.clone(), data));
    }
    Ok(ArrayData::Record { fields, len })
}

fn read_field(
    container: &Container,
    dtype: &TypeDescriptor,
    selection: Option<&Hyperslab>,
) -> Result<ArrayData, TransferError> {
    fn get<T: H5Type>(
        container: &Container,
        selection: Option<&Hyperslab>,
    ) -> Result<Vec<T>, TransferError> {
        let values: Vec<ProjectedField<T>> = if let Some(selection) = selection {
            container
                .read_slice::<_, _, IxDyn>(selection.clone())?
                .into_raw_vec_and_offset()
                .0
        } else {
            container.read_raw()?
        };
        Ok(values.into_iter().map(|field| field.0).collect())
    }

    Ok(match dtype {
        TypeDescriptor::Boolean => ArrayData::Bool(get(container, selection)?),
        TypeDescriptor::Integer(IntSize::U1) => ArrayData::I8(get(container, selection)?),
        TypeDescriptor::Integer(IntSize::U2) => ArrayData::I16(get(container, selection)?),
        TypeDescriptor::Integer(IntSize::U4) => ArrayData::I32(get(container, selection)?),
        TypeDescriptor::Integer(IntSize::U8) => ArrayData::I64(get(container, selection)?),
        TypeDescriptor::Unsigned(IntSize::U1) => ArrayData::U8(get(container, selection)?),
        TypeDescriptor::Unsigned(IntSize::U2) => ArrayData::U16(get(container, selection)?),
        TypeDescriptor::Unsigned(IntSize::U4) => ArrayData::U32(get(container, selection)?),
        TypeDescriptor::Unsigned(IntSize::U8) => ArrayData::U64(get(container, selection)?),
        TypeDescriptor::Float(FloatSize::U4) => ArrayData::F32(get(container, selection)?),
        TypeDescriptor::Float(FloatSize::U8) => ArrayData::F64(get(container, selection)?),
        TypeDescriptor::VarLenAscii => ArrayData::Text(
            get::<VarLenAscii>(container, selection)?
                .iter()
                .map(|value| decode_text(value.as_bytes()))
                .collect::<Result<_, _>>()?,
        ),
        TypeDescriptor::VarLenUnicode => ArrayData::Text(
            get::<VarLenUnicode>(container, selection)?
                .iter()
                .map(|value| decode_text(value.as_bytes()))
                .collect::<Result<_, _>>()?,
        ),
        _ => return Err(format!("unsupported HDF5 compound field type {dtype}").into()),
    })
}

pub(super) fn create(
    group: &Group,
    name: &str,
    shape: &[usize],
    chunks: Option<&[usize]>,
    fields: &[RecordField],
) -> Result<Dataset, TransferError> {
    if fields.is_empty() {
        return Err("HDF5 compound array requires at least one field".into());
    }
    let mut offset = 0_usize;
    let mut descriptors = Vec::new();
    descriptors.try_reserve_exact(fields.len())?;
    for (index, field) in fields.iter().enumerate() {
        let dtype = descriptor(&field.dtype)?;
        let size = dtype.size();
        descriptors.push(CompoundField::new(&field.name, dtype, offset, index));
        offset = offset
            .checked_add(size)
            .ok_or("HDF5 record extent overflow")?;
    }
    let dtype = TypeDescriptor::Compound(CompoundType {
        fields: descriptors,
        size: offset,
    });
    let builder = group.new_dataset_builder().empty_as(&dtype).packed(true);
    let builder = if let Some(chunks) = chunks {
        if shape.is_empty() || shape.contains(&0) {
            builder
        } else {
            builder.chunk(chunks)
        }
    } else {
        builder
    };
    Ok(builder.shape(shape).create(name)?)
}

pub(super) fn write(
    dataset: &Dataset,
    schema: &[RecordField],
    fields: &[(String, ArrayData)],
    len: usize,
    ranges: Option<&[Range<usize>]>,
) -> Result<(), TransferError> {
    let shape = ranges.map_or_else(
        || dataset.shape(),
        |ranges| ranges.iter().map(Range::len).collect::<Vec<_>>(),
    );
    if len != element_count(&shape)? || fields.len() != schema.len() {
        return Err("HDF5 compound payload shape or field count differs from its schema".into());
    }
    if len == 0 {
        return Ok(());
    }
    for (expected, (name, values)) in schema.iter().zip(fields) {
        if expected.name != *name || expected.dtype != values.dtype() || values.len() != len {
            return Err(format!("HDF5 compound field {name:?} differs from its schema").into());
        }
        with_field(name, || write_field(dataset, &shape, ranges, values))
            .map_err(|error| format!("HDF5 field {name:?}: {error}"))?;
    }
    Ok(())
}

fn write_field(
    dataset: &Dataset,
    shape: &[usize],
    ranges: Option<&[Range<usize>]>,
    values: &ArrayData,
) -> Result<(), TransferError> {
    fn put<T: H5Type>(
        dataset: &Dataset,
        shape: &[usize],
        ranges: Option<&[Range<usize>]>,
        data: impl Iterator<Item = ProjectedField<T>>,
    ) -> Result<(), TransferError> {
        let values = data.collect::<Vec<_>>();
        if shape.is_empty() {
            dataset.write_scalar(&values[0])?;
        } else if let Some(ranges) = ranges {
            let view = ArrayViewD::from_shape(IxDyn(shape), &values)?;
            dataset.write_slice(view, super::stream::hyperslab(ranges))?;
        } else {
            dataset.write_raw(&values)?;
        }
        Ok(())
    }

    macro_rules! write {
        ([]; $(($variant:ident, $ty:ty, $zarr:ident)),+) => {
            match values {
                $(ArrayData::$variant(values) => write_typed!($variant, values)),+,
                ArrayData::Record { .. } => Err("nested HDF5 compound field is unsupported".into()),
            }
        };
    }
    macro_rules! write_typed {
        (Text, $values:expr) => {{
            let text = $values
                .iter()
                .map(|value| value.parse::<VarLenUnicode>())
                .map(|value| value.map(ProjectedField))
                .collect::<Result<Vec<_>, _>>()?;
            put(dataset, shape, ranges, text.into_iter())
        }};
        ($variant:ident, $values:expr) => {
            put(
                dataset,
                shape,
                ranges,
                $values.iter().copied().map(ProjectedField),
            )
        };
    }
    array_types!(write)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projected_compound_writes_keep_other_fields_and_rows() -> Result<(), TransferError> {
        let directory = tempfile::tempdir()?;
        let file = hdf5_metno::File::create(directory.path().join("records.h5"))?;
        let schema = [
            RecordField {
                name: "count".into(),
                dtype: Dtype::U64,
                text_width: None,
            },
            RecordField {
                name: "label".into(),
                dtype: Dtype::Text,
                text_width: None,
            },
            RecordField {
                name: "score".into(),
                dtype: Dtype::F32,
                text_width: None,
            },
        ];
        let dataset = create(&file, "records", &[2, 2], Some(&[1, 2]), &schema)?;
        let large = (1_u64 << 63) + 5;
        write(
            &dataset,
            &schema,
            &[
                ("count".into(), ArrayData::U64(vec![large, 4])),
                (
                    "label".into(),
                    ArrayData::Text(vec!["first".into(), "cell-\u{03b1}".into()]),
                ),
                ("score".into(), ArrayData::F32(vec![-4.5, -0.0])),
            ],
            2,
            Some(&[0..1, 0..2]),
        )?;
        write(
            &dataset,
            &schema,
            &[
                ("count".into(), ArrayData::U64(vec![3, large + 1])),
                (
                    "label".into(),
                    ArrayData::Text(vec!["".into(), "third".into()]),
                ),
                ("score".into(), ArrayData::F32(vec![2.0, 0.5])),
            ],
            2,
            Some(&[1..2, 0..2]),
        )?;

        let TypeDescriptor::Compound(dtype) = dataset.dtype()?.to_descriptor()? else {
            panic!("expected compound output");
        };
        let ArrayData::Record { fields, len } = read(&dataset, &dtype, None, 4)? else {
            panic!("expected compound read");
        };
        assert_eq!(len, 4);
        assert!(
            matches!(&fields[0].1, ArrayData::U64(values) if values == &[large, 4, 3, large + 1])
        );
        assert!(
            matches!(&fields[1].1, ArrayData::Text(values) if values == &["first", "cell-\u{03b1}", "", "third"])
        );
        assert!(
            matches!(&fields[2].1, ArrayData::F32(values) if values == &[-4.5, -0.0, 2.0, 0.5] && values[1].is_sign_negative())
        );
        let selection = super::super::stream::hyperslab(&[0..2, 1..2]);
        let ArrayData::Record { fields, len } = read(&dataset, &dtype, Some(&selection), 2)? else {
            panic!("expected compound selection");
        };
        assert_eq!(len, 2);
        assert!(matches!(&fields[0].1, ArrayData::U64(values) if values == &[4, large + 1]));
        Ok(())
    }
}
