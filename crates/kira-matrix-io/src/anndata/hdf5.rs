//! Translation between HDF5 objects and the portable AnnData tree.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

use hdf5_metno::{
    Attribute, Container, Dataset, Extents, File, Group, H5Type, LinkType, Location, LocationType,
    dataset::Layout,
    filters::Filter,
    types::{FloatSize, IntSize, TypeDescriptor, VarLenAscii, VarLenUnicode},
};
use serde_json::{Number, Value};

use super::{
    Array, ArrayData, Attrs, TransferError,
    portable::{HDF5_ATTRS, ZARR_ATTRS, can_wrap, encode_zarr_attrs, restore_zarr_attrs},
    validate_name,
};

mod attributes;
mod compat;
mod records;
mod stream;
pub(super) use stream::{create_stream, open_axis, open_stream};

const MAX_DEPTH: usize = 128;

fn read_members<T>(
    group: &Group,
    depth: usize,
    read_group: impl Fn(&Group, usize) -> Result<T, TransferError>,
    read_dataset: impl Fn(&Dataset) -> Result<T, TransferError>,
) -> Result<BTreeMap<String, T>, TransferError> {
    if depth > MAX_DEPTH {
        return Err(format!("{}: HDF5 group nesting exceeds {MAX_DEPTH}", group.name()).into());
    }
    let mut links = Vec::new();
    group.iter_visit_default(|name, info| {
        links.push((name.to_owned(), info.link_type));
        Ok(())
    })?;
    let mut children = BTreeMap::new();
    for (name, link) in links {
        let object_path = format!("{}/{}", group.name().trim_end_matches('/'), name);
        let read_child = || -> Result<T, TransferError> {
            validate_name(&name)?;
            if link != LinkType::Hard {
                return Err("only unique local hard links can be transcoded".into());
            }
            let info = group.loc_info_by_name(&name)?;
            if info.num_links != 1 {
                return Err("shared or cyclic HDF5 hard link".into());
            }
            match info.loc_type {
                LocationType::Group => read_group(&group.group(&name)?, depth + 1),
                LocationType::Dataset => read_dataset(&group.dataset(&name)?),
                _ => Err("unsupported named HDF5 object type".into()),
            }
        };
        let node = read_child().map_err(|error| format!("{object_path}: {error}"))?;
        if children.insert(name, node).is_some() {
            return Err(
                format!("{object_path}: duplicate object name after UTF-8 decoding").into(),
            );
        }
    }
    Ok(children)
}

fn dataset_attrs(dataset: &Dataset) -> Result<Attrs, TransferError> {
    let properties = dataset.dcpl()?;
    if properties.get_layout()? == Layout::Virtual || !properties.get_external()?.is_empty() {
        return Err(
            "virtual datasets and datasets using external files cannot be transcoded".into(),
        );
    }
    if properties.get_filters()?.iter().any(|filter| {
        !matches!(
            filter,
            Filter::Deflate(_)
                | Filter::Shuffle
                | Filter::Fletcher32
                | Filter::SZip(_, _)
                | Filter::NBit
                | Filter::ScaleOffset(_)
        )
    }) {
        return Err("unsupported HDF5 dataset filter".into());
    }
    read_attrs(dataset)
}

fn is_null_encoding(attrs: &Attrs) -> bool {
    attrs.get("encoding-type").and_then(Value::as_str) == Some("null")
        && attrs.get("encoding-version").and_then(Value::as_str) == Some("0.1.0")
}

fn checked_count(shape: &[usize]) -> Result<usize, TransferError> {
    shape
        .iter()
        .try_fold(1_usize, |count, &len| count.checked_mul(len))
        .ok_or_else(|| "HDF5 array extent overflow".into())
}

fn read_attribute(container: &Attribute) -> Result<Array, TransferError> {
    let space = container.space()?;
    if space.is_null() {
        return Err("HDF5 null dataspace has no portable array shape".into());
    }
    let shape = space.shape();
    let count = checked_count(&shape)?;
    let descriptor = container.dtype()?.to_descriptor()?;
    let element_size = match descriptor {
        TypeDescriptor::VarLenAscii | TypeDescriptor::VarLenUnicode => {
            std::mem::size_of::<String>()
        }
        _ => descriptor.size().max(1),
    };
    if count > isize::MAX as usize / element_size {
        return Err("HDF5 array exceeds the addressable payload size".into());
    }
    if matches!(descriptor, TypeDescriptor::Compound(_)) {
        return Err("compound HDF5 attributes are unsupported".into());
    }
    let data = match descriptor {
        TypeDescriptor::FixedAscii(_) | TypeDescriptor::FixedUnicode(_) => {
            records::read_fixed_attribute(container, &descriptor, count)?
        }
        _ => read_payload(container, &descriptor, None)?,
    };
    Ok(Array { shape, data })
}

fn read_payload(
    container: &Container,
    descriptor: &TypeDescriptor,
    selection: Option<&hdf5_metno::Hyperslab>,
) -> Result<ArrayData, TransferError> {
    fn read<T: H5Type>(
        selection: Option<&hdf5_metno::Hyperslab>,
        container: &Container,
    ) -> Result<Vec<T>, TransferError> {
        if let Some(selection) = selection {
            // Use dynamically shaped reads for rectangular blocks, with the same
            // ndarray version as the HDF5 binding.
            return Ok(container
                .read_slice::<T, _, ndarray::IxDyn>(selection.clone())?
                .into_raw_vec_and_offset()
                .0);
        }
        Ok(container.read_raw()?)
    }
    Ok(match descriptor {
        TypeDescriptor::Boolean => ArrayData::Bool(read(selection, container)?),
        TypeDescriptor::Integer(IntSize::U1) => ArrayData::I8(read(selection, container)?),
        TypeDescriptor::Integer(IntSize::U2) => ArrayData::I16(read(selection, container)?),
        TypeDescriptor::Integer(IntSize::U4) => ArrayData::I32(read(selection, container)?),
        TypeDescriptor::Integer(IntSize::U8) => ArrayData::I64(read(selection, container)?),
        TypeDescriptor::Unsigned(IntSize::U1) => ArrayData::U8(read(selection, container)?),
        TypeDescriptor::Unsigned(IntSize::U2) => ArrayData::U16(read(selection, container)?),
        TypeDescriptor::Unsigned(IntSize::U4) => ArrayData::U32(read(selection, container)?),
        TypeDescriptor::Unsigned(IntSize::U8) => ArrayData::U64(read(selection, container)?),
        TypeDescriptor::Float(FloatSize::U4) => ArrayData::F32(read(selection, container)?),
        TypeDescriptor::Float(FloatSize::U8) => ArrayData::F64(read(selection, container)?),
        TypeDescriptor::VarLenUnicode => ArrayData::Text(
            read::<VarLenUnicode>(selection, container)?
                .iter()
                .map(|value| decode_text(value.as_bytes()))
                .collect::<Result<_, _>>()?,
        ),
        TypeDescriptor::VarLenAscii => ArrayData::Text(
            read::<VarLenAscii>(selection, container)?
                .iter()
                .map(|value| decode_text(value.as_bytes()))
                .collect::<Result<_, _>>()?,
        ),
        _ => return Err(format!("unsupported HDF5 datatype {descriptor}").into()),
    })
}

fn decode_text(bytes: &[u8]) -> Result<String, TransferError> {
    Ok(std::str::from_utf8(bytes)?.to_owned())
}

fn read_attrs(location: &Location) -> Result<Attrs, TransferError> {
    let mut result = Attrs::new();
    let mut packed = Vec::new();
    let mut names = BTreeSet::new();
    let mut packed_names = Vec::new();
    for name in location.attr_names()? {
        if !names.insert(name.clone()) {
            return Err(format!(
                "{}: duplicate HDF5 attribute {name:?} after UTF-8 decoding",
                location.name()
            )
            .into());
        }
        let value = (|| {
            if name == HDF5_ATTRS {
                return Err("reserved native HDF5 attribute envelope name".into());
            }
            let attribute = location.attr(&name)?;
            let array = read_attribute(&attribute)?;
            if attributes::needs_envelope(&array) {
                packed.push(attributes::encode(&name, array)?);
                packed_names.push(name.clone());
                Ok(None)
            } else {
                attribute_to_json(array).map(Some)
            }
        })()
        .map_err(|error: TransferError| {
            format!("{} attribute {name:?}: {error}", location.name())
        })?;
        if let Some(value) = value {
            result.insert(name, value);
        }
    }
    if let Some(envelope) = result.remove(ZARR_ATTRS) {
        restore_zarr_attrs(&mut result, &envelope)
            .map_err(|error| format!("{} attribute {ZARR_ATTRS:?}: {error}", location.name()))?;
    }
    if !packed.is_empty() {
        if let Some(name) = packed_names
            .into_iter()
            .find(|name| result.contains_key(name))
        {
            return Err(format!(
                "{}: native HDF5 attribute {name:?} conflicts with a restored Zarr attribute",
                location.name()
            )
            .into());
        }
        result.insert(HDF5_ATTRS.to_owned(), attributes::pack(packed));
    }
    Ok(result)
}

fn attribute_to_json(array: Array) -> Result<Value, TransferError> {
    let Array { shape, data } = array;
    let leaves: Vec<_> = match data {
        ArrayData::Bool(values) => values.into_iter().map(Value::from).collect(),
        ArrayData::I8(values) => values.into_iter().map(Value::from).collect(),
        ArrayData::I16(values) => values.into_iter().map(Value::from).collect(),
        ArrayData::I32(values) => values.into_iter().map(Value::from).collect(),
        ArrayData::I64(values) => values.into_iter().map(Value::from).collect(),
        ArrayData::U8(values) => values.into_iter().map(Value::from).collect(),
        ArrayData::U16(values) => values.into_iter().map(Value::from).collect(),
        ArrayData::U32(values) => values.into_iter().map(Value::from).collect(),
        ArrayData::U64(values) => values.into_iter().map(Value::from).collect(),
        ArrayData::F32(values) => float_attr(values.into_iter().map(f64::from))?,
        ArrayData::F64(values) => float_attr(values.into_iter())?,
        ArrayData::Text(values) => values.into_iter().map(Value::from).collect(),
        _ => {
            return Err("compound HDF5 attributes cannot be stored as JSON".into());
        }
    };
    nest_attribute(&shape, &mut leaves.into_iter())
}

fn float_attr(values: impl Iterator<Item = f64>) -> Result<Vec<Value>, TransferError> {
    values
        .map(|value| {
            Number::from_f64(value)
                .map(Value::Number)
                .ok_or_else(|| "nonfinite HDF5 attribute cannot be stored as JSON".into())
        })
        .collect()
}

fn nest_attribute(
    shape: &[usize],
    values: &mut impl Iterator<Item = Value>,
) -> Result<Value, TransferError> {
    if let Some((&len, tail)) = shape.split_first() {
        let values = (0..len)
            .map(|_| nest_attribute(tail, values))
            .collect::<Result<_, _>>()?;
        Ok(Value::Array(values))
    } else {
        values
            .next()
            .ok_or_else(|| "missing HDF5 attribute element".into())
    }
}

fn write_attrs(location: &Location, attrs: &Attrs) -> Result<(), TransferError> {
    let restored = attrs
        .get(HDF5_ATTRS)
        .map(|value| attributes::restore(value, attrs))
        .transpose()
        .map_err(|error| format!("{} attribute {HDF5_ATTRS:?}: {error}", location.name()))?
        .unwrap_or_default();
    let mut portable = Attrs::new();
    for (name, value) in attrs {
        if name == HDF5_ATTRS {
            continue;
        }
        if name == ZARR_ATTRS {
            return Err(format!("{}: reserved attribute name {name:?}", location.name()).into());
        }
        let prepared = match prepare_attribute(name, value) {
            Ok(prepared) => prepared,
            Err(_) if can_wrap(name) => {
                portable.insert(name.clone(), value.clone());
                continue;
            }
            Err(error) => {
                return Err(format!("{} attribute {name:?}: {error}", location.name()).into());
            }
        };
        write_attr(location, name, &prepared)
            .map_err(|error| format!("{} attribute {name:?}: {error}", location.name()))?;
    }
    for (name, array) in restored {
        write_attr(location, &name, &array)
            .map_err(|error| format!("{} attribute {name:?}: {error}", location.name()))?;
    }
    if !portable.is_empty() {
        let packed = Array {
            shape: Vec::new(),
            data: ArrayData::Text(vec![encode_zarr_attrs(portable)?]),
        };
        write_attr(location, ZARR_ATTRS, &packed)
            .map_err(|error| format!("{} attribute {ZARR_ATTRS:?}: {error}", location.name()))?;
    }
    Ok(())
}

fn prepare_attribute(name: &str, value: &Value) -> Result<Array, TransferError> {
    if name.is_empty() || name.contains('\0') {
        return Err("attribute name cannot be represented in HDF5".into());
    }
    let mut shape = Vec::new();
    let mut leaves = Vec::new();
    flatten_attribute(value, 0, &mut shape, &mut leaves)?;
    let data = if leaves.iter().all(|value| value.is_string()) {
        // JSON provides no element type for an empty array. AnnData expects
        // text for empty column-order attributes.
        let values = leaves
            .iter()
            .map(|value| value.as_str().expect("string leaf"))
            .map(|value| {
                if value.contains('\0') {
                    return Err("attribute string contains a NUL byte");
                }
                Ok(value.to_owned())
            })
            .collect::<Result<_, _>>()?;
        ArrayData::Text(values)
    } else if let Some(values) = leaves.iter().map(|value| value.as_bool()).collect() {
        ArrayData::Bool(values)
    } else if let Some(values) = leaves.iter().map(|value| value.as_i64()).collect() {
        ArrayData::I64(values)
    } else if let Some(values) = leaves.iter().map(|value| value.as_u64()).collect() {
        ArrayData::U64(values)
    } else if leaves.iter().all(|value| value.is_f64()) {
        // Mixed JSON integer and floating leaves need the envelope to keep
        // their original numeric types regardless of numeric exactness.
        ArrayData::F64(
            leaves
                .iter()
                .map(|value| {
                    let float = value
                        .as_f64()
                        .ok_or("floating attribute is outside f64 range")?;
                    if can_wrap(name) && Number::from_f64(float).as_ref() != value.as_number() {
                        return Err("floating attribute requires exact JSON decimal storage");
                    }
                    Ok(float)
                })
                .collect::<Result<_, _>>()?,
        )
    } else {
        return Err(
            "attribute requires homogeneous HDF5 scalar or rectangular array values".into(),
        );
    };
    Ok(Array { shape, data })
}

fn write_attr(location: &Location, name: &str, array: &Array) -> Result<(), TransferError> {
    fn write_values<T: H5Type>(
        location: &Location,
        name: &str,
        shape: &[usize],
        values: &[T],
    ) -> Result<(), TransferError> {
        let attribute = location.new_attr::<T>().shape(shape).create(name)?;
        if !values.is_empty() {
            attribute.write_raw(values)?;
        }
        Ok(())
    }
    let Array { shape, data } = array;
    macro_rules! write {
        ([]; $(($variant:ident, $ty:ty, $zarr:ident)),+) => {
            match data {
                $(ArrayData::$variant(values) => write_prepared!($variant, values)),+,
                _ => Err("compound HDF5 attributes are unsupported".into()),
            }
        };
    }
    macro_rules! write_prepared {
        (Text, $values:expr) => {{
            let values = $values
                .iter()
                .map(|value| value.parse::<VarLenUnicode>())
                .collect::<Result<Vec<_>, _>>()?;
            write_values(location, name, shape, &values)
        }};
        ($variant:ident, $values:expr) => {
            write_values(location, name, shape, $values)
        };
    }
    super::array_types!(write)
}

fn flatten_attribute<'a>(
    value: &'a Value,
    depth: usize,
    shape: &mut Vec<usize>,
    leaves: &mut Vec<&'a Value>,
) -> Result<(), TransferError> {
    if depth > 32 {
        return Err("attribute exceeds the HDF5 rank limit".into());
    }
    if let Some(items) = value.as_array() {
        match shape.get(depth) {
            Some(&len) if len == items.len() => {}
            None if leaves.is_empty() => shape.push(items.len()),
            _ => return Err("ragged JSON attribute cannot be stored in HDF5".into()),
        }
        for item in items {
            flatten_attribute(item, depth + 1, shape, leaves)?;
        }
    } else if depth == shape.len() {
        leaves.push(value);
    } else {
        return Err("ragged JSON attribute cannot be stored in HDF5".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_attr_envelope_recovers_nonfinite_bits_and_empty_shape() -> Result<(), TransferError> {
        let directory = tempfile::tempdir()?;
        let source = File::create(directory.path().join("source.h5"))?;
        let nan = 0x7fc0_1234;
        source
            .new_attr::<f32>()
            .shape([2])
            .create("nonfinite")?
            .write_raw(&[f32::from_bits(nan), f32::NEG_INFINITY])?;
        source.new_attr::<i16>().shape([2, 0, 3]).create("empty")?;
        source
            .new_attr::<u64>()
            .shape(())
            .create("native-id")?
            .write_scalar(&((1_u64 << 63) + 5))?;

        let attrs = read_attrs(&source)?;
        assert_eq!(attrs["native-id"].as_u64(), Some((1_u64 << 63) + 5));
        assert!(attrs.contains_key(HDF5_ATTRS));
        assert!(!attrs.contains_key("nonfinite"));
        assert!(!attrs.contains_key("empty"));

        let wire = serde_json::to_string(&attrs)?;
        let attrs: Attrs = serde_json::from_str(&wire)?;
        let output = File::create(directory.path().join("output.h5"))?;
        write_attrs(&output, &attrs)?;
        let attr = output.attr("nonfinite")?;
        assert_eq!(
            attr.read_raw::<f32>()?
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            [nan, f32::NEG_INFINITY.to_bits()]
        );
        let attr = output.attr("empty")?;
        assert_eq!(attr.shape(), vec![2, 0, 3]);
        assert_eq!(
            attr.dtype()?.to_descriptor()?,
            TypeDescriptor::Integer(IntSize::U2)
        );

        let mut conflict = attrs;
        conflict.insert("empty".to_owned(), Value::from(1));
        assert!(
            write_attrs(&output, &conflict)
                .unwrap_err()
                .to_string()
                .contains("conflicts")
        );
        Ok(())
    }
}
