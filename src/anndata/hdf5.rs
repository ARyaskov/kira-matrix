//! Translation between HDF5 objects and the portable AnnData tree.

use std::{collections::BTreeMap, path::Path, str::FromStr};

use hdf5_metno::{
    Container, Dataset, Extents, File, Group, H5Type, LinkType, Location, LocationType,
    dataset::Layout,
    filters::Filter,
    types::{FloatSize, IntSize, TypeDescriptor, VarLenAscii, VarLenUnicode},
};
use serde_json::{Number, Value};

use super::{Array, ArrayData, Attrs, Kind, Node, TransferError, validate_name};

const MAX_DEPTH: usize = 128;

pub(super) fn read(path: &Path) -> Result<Node, TransferError> {
    let file = File::open(path)?;
    read_group(&file.group("/")?, 0)
}

pub(super) fn write(path: &Path, root: &Node) -> Result<(), TransferError> {
    let Kind::Group(children) = &root.kind else {
        return Err("the HDF5 root must be a group".into());
    };
    let file = File::create(path)?;
    write_group(&file.group("/")?, &root.attrs, children, 0)?;
    file.flush()?;
    file.close()?;
    Ok(())
}

fn read_group(group: &Group, depth: usize) -> Result<Node, TransferError> {
    if depth > MAX_DEPTH {
        return Err(format!("{}: HDF5 group nesting exceeds {MAX_DEPTH}", group.name()).into());
    }
    let attrs = read_attrs(group)?;
    let mut links = Vec::new();
    group.iter_visit_default(|name, info| {
        links.push((name.to_owned(), info.link_type));
        Ok(())
    })?;
    let mut children = BTreeMap::new();
    for (name, link) in links {
        let object_path = format!("{}/{}", group.name().trim_end_matches('/'), name);
        let read_child = || -> Result<Node, TransferError> {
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
    Ok(Node {
        attrs,
        kind: Kind::Group(children),
    })
}

fn read_dataset(dataset: &Dataset) -> Result<Node, TransferError> {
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
    let attrs = read_attrs(dataset)?;
    let array = if is_null_encoding(&attrs) {
        if !dataset.space()?.is_null() {
            return Err("HDF5 AnnData null encoding requires a null dataspace".into());
        }
        Array {
            shape: Vec::new(),
            data: ArrayData::Bool(vec![false]),
        }
    } else {
        read_array(dataset)?
    };
    Ok(Node {
        attrs,
        kind: Kind::Array(array),
    })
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

fn read_array(container: &Container) -> Result<Array, TransferError> {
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
    let data = match descriptor {
        TypeDescriptor::Boolean => ArrayData::Bool(container.read_raw()?),
        TypeDescriptor::Integer(IntSize::U1) => ArrayData::I8(container.read_raw()?),
        TypeDescriptor::Integer(IntSize::U2) => ArrayData::I16(container.read_raw()?),
        TypeDescriptor::Integer(IntSize::U4) => ArrayData::I32(container.read_raw()?),
        TypeDescriptor::Integer(IntSize::U8) => ArrayData::I64(container.read_raw()?),
        TypeDescriptor::Unsigned(IntSize::U1) => ArrayData::U8(container.read_raw()?),
        TypeDescriptor::Unsigned(IntSize::U2) => ArrayData::U16(container.read_raw()?),
        TypeDescriptor::Unsigned(IntSize::U4) => ArrayData::U32(container.read_raw()?),
        TypeDescriptor::Unsigned(IntSize::U8) => ArrayData::U64(container.read_raw()?),
        TypeDescriptor::Float(FloatSize::U4) => ArrayData::F32(container.read_raw()?),
        TypeDescriptor::Float(FloatSize::U8) => ArrayData::F64(container.read_raw()?),
        TypeDescriptor::VarLenUnicode => ArrayData::Text(
            container
                .read_raw::<VarLenUnicode>()?
                .iter()
                .map(|value| decode_text(value.as_bytes()))
                .collect::<Result<_, _>>()?,
        ),
        TypeDescriptor::VarLenAscii => ArrayData::Text(
            container
                .read_raw::<VarLenAscii>()?
                .iter()
                .map(|value| decode_text(value.as_bytes()))
                .collect::<Result<_, _>>()?,
        ),
        _ => return Err(format!("unsupported HDF5 datatype {descriptor}").into()),
    };
    Ok(Array { shape, data })
}

fn decode_text(bytes: &[u8]) -> Result<String, TransferError> {
    Ok(std::str::from_utf8(bytes)?.to_owned())
}

fn read_attrs(location: &Location) -> Result<Attrs, TransferError> {
    let mut result = Attrs::new();
    for name in location.attr_names()? {
        let value = (|| {
            let attribute = location.attr(&name)?;
            attribute_to_json(read_array(&attribute)?)
        })()
        .map_err(|error| format!("{} attribute {name:?}: {error}", location.name()))?;
        if result.insert(name.clone(), value).is_some() {
            return Err(format!(
                "{}: duplicate HDF5 attribute {name:?} after UTF-8 decoding",
                location.name()
            )
            .into());
        }
    }
    Ok(result)
}

fn attribute_to_json(array: Array) -> Result<Value, TransferError> {
    let Array { shape, data } = array;
    if shape
        .iter()
        .position(|&len| len == 0)
        .is_some_and(|axis| axis + 1 < shape.len())
    {
        return Err("empty HDF5 attribute dimensions would be lost in JSON".into());
    }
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

fn write_group(
    group: &Group,
    attrs: &Attrs,
    children: &BTreeMap<String, Node>,
    depth: usize,
) -> Result<(), TransferError> {
    if depth > MAX_DEPTH {
        return Err(format!("{}: HDF5 group nesting exceeds {MAX_DEPTH}", group.name()).into());
    }
    write_attrs(group, attrs)?;
    for (name, node) in children {
        let write_child = || -> Result<(), TransferError> {
            validate_name(name)?;
            match &node.kind {
                Kind::Group(children) => {
                    write_group(&group.create_group(name)?, &node.attrs, children, depth + 1)
                }
                Kind::Array(array) => {
                    let dataset = if is_null_encoding(&node.attrs) {
                        if !array.shape.is_empty()
                            || !matches!(&array.data, ArrayData::Bool(values) if values == &[false])
                        {
                            return Err(
                                "AnnData null encoding expects a false scalar placeholder".into()
                            );
                        }
                        group
                            .new_dataset::<f32>()
                            .shape(Extents::Null)
                            .create(name.as_str())?
                    } else {
                        write_dataset(group, name, array)?
                    };
                    write_attrs(&dataset, &node.attrs)
                }
            }
        };
        write_child()
            .map_err(|error| format!("{}/{}: {error}", group.name().trim_end_matches('/'), name))?;
    }
    Ok(())
}

fn write_dataset(group: &Group, name: &str, array: &Array) -> Result<Dataset, TransferError> {
    fn write_values<T: H5Type>(
        group: &Group,
        name: &str,
        shape: &[usize],
        values: &[T],
    ) -> Result<Dataset, TransferError> {
        if checked_count(shape)? != values.len() {
            return Err("HDF5 array shape disagrees with its payload".into());
        }
        let dataset = group.new_dataset::<T>().shape(shape).create(name)?;
        if !values.is_empty() {
            dataset.write_raw(values)?;
        }
        Ok(dataset)
    }
    let Array { shape, data } = array;
    match data {
        ArrayData::Bool(values) => write_values(group, name, shape, values),
        ArrayData::I8(values) => write_values(group, name, shape, values),
        ArrayData::I16(values) => write_values(group, name, shape, values),
        ArrayData::I32(values) => write_values(group, name, shape, values),
        ArrayData::I64(values) => write_values(group, name, shape, values),
        ArrayData::U8(values) => write_values(group, name, shape, values),
        ArrayData::U16(values) => write_values(group, name, shape, values),
        ArrayData::U32(values) => write_values(group, name, shape, values),
        ArrayData::U64(values) => write_values(group, name, shape, values),
        ArrayData::F32(values) => write_values(group, name, shape, values),
        ArrayData::F64(values) => write_values(group, name, shape, values),
        ArrayData::Text(values) => {
            let values = values
                .iter()
                .map(|value| VarLenUnicode::from_str(value))
                .collect::<Result<Vec<_>, _>>()?;
            write_values(group, name, shape, &values)
        }
    }
}

fn write_attrs(location: &Location, attrs: &Attrs) -> Result<(), TransferError> {
    for (name, value) in attrs {
        write_attr(location, name, value)
            .map_err(|error| format!("{} attribute {name:?}: {error}", location.name()))?;
    }
    Ok(())
}

fn write_attr(location: &Location, name: &str, value: &Value) -> Result<(), TransferError> {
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
    let mut shape = Vec::new();
    let mut leaves = Vec::new();
    flatten_attribute(value, 0, &mut shape, &mut leaves)?;
    // JSON provides no element type for an empty array. AnnData expects text for
    // empty column-order attributes, and an empty text array has the same JSON value.
    if leaves.iter().all(|value| value.is_string()) {
        let values = leaves
            .iter()
            .map(|value| VarLenUnicode::from_str(value.as_str().expect("string leaf")))
            .collect::<Result<Vec<_>, _>>()?;
        return write_values(location, name, &shape, &values);
    }
    if let Some(values) = leaves
        .iter()
        .map(|value| value.as_bool())
        .collect::<Option<Vec<_>>>()
    {
        return write_values(location, name, &shape, &values);
    }
    if let Some(values) = leaves
        .iter()
        .map(|value| value.as_i64())
        .collect::<Option<Vec<_>>>()
    {
        return write_values(location, name, &shape, &values);
    }
    if let Some(values) = leaves
        .iter()
        .map(|value| value.as_u64())
        .collect::<Option<Vec<_>>>()
    {
        return write_values(location, name, &shape, &values);
    }
    if leaves.iter().any(|value| value.is_f64())
        && let Some(values) = leaves
            .iter()
            .map(|value| lossless_float(value))
            .collect::<Option<Vec<_>>>()
    {
        return write_values(location, name, &shape, &values);
    }
    Err("attribute requires homogeneous HDF5 scalar or rectangular array values".into())
}

fn lossless_float(value: &Value) -> Option<f64> {
    let candidate = value.as_f64()?;
    if let Some(unsigned) = value.as_u64() {
        (candidate as u128 == u128::from(unsigned)).then_some(candidate)
    } else if let Some(signed) = value.as_i64() {
        (candidate as i128 == i128::from(signed)).then_some(candidate)
    } else {
        Some(candidate)
    }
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
