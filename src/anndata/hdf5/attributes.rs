//! Versioned transport for native attributes that do not map to JSON values.

use serde_json::{Value, json};

use crate::anndata::{
    Array, ArrayData, Attrs, TransferError, array_types, element_count,
    portable::{HDF5_ATTRS, can_wrap},
};

pub(super) fn needs_envelope(array: &Array) -> bool {
    let Array { shape, data } = array;
    shape
        .iter()
        .position(|&len| len == 0)
        .is_some_and(|axis| axis + 1 < shape.len())
        || match data {
            ArrayData::F32(values) => values.iter().any(|value| !value.is_finite()),
            ArrayData::F64(values) => values.iter().any(|value| !value.is_finite()),
            _ => false,
        }
}

pub(super) fn pack(entries: Vec<Value>) -> Value {
    json!({"source": "hdf5", "version": 1, "attrs": entries})
}

pub(super) fn encode(name: &str, array: Array) -> Result<Value, TransferError> {
    if !portable_name(name) {
        return Err("required or reserved AnnData attribute cannot be wrapped".into());
    }
    let Array { shape, data } = array;
    macro_rules! encode {
        ([]; $(($variant:ident, $ty:ty, $zarr:ident)),+) => {
            match data {
                $(ArrayData::$variant(values) => (stringify!($zarr), encode_values!($variant, values))),+,
                ArrayData::Record { .. } => return Err("compound HDF5 attributes cannot be wrapped".into()),
            }
        };
    }
    macro_rules! encode_values {
        (F32, $values:expr) => {
            json!(
                $values
                    .into_iter()
                    .map(|value| format!("{:08x}", value.to_bits()))
                    .collect::<Vec<_>>()
            )
        };
        (F64, $values:expr) => {
            json!(
                $values
                    .into_iter()
                    .map(|value| format!("{:016x}", value.to_bits()))
                    .collect::<Vec<_>>()
            )
        };
        ($variant:ident, $values:expr) => {
            json!($values)
        };
    }
    let (dtype, values) = array_types!(encode);
    Ok(json!({"name": name, "dtype": dtype, "shape": shape, "values": values}))
}

pub(super) fn restore(value: &Value, attrs: &Attrs) -> Result<Vec<(String, Array)>, TransferError> {
    let envelope = value
        .as_object()
        .filter(|object| object.len() == 3)
        .ok_or("invalid native HDF5 attribute envelope")?;
    if envelope.get("source").and_then(Value::as_str) != Some("hdf5")
        || envelope.get("version").and_then(Value::as_u64) != Some(1)
    {
        return Err("unsupported native HDF5 attribute envelope".into());
    }
    let entries = envelope
        .get("attrs")
        .and_then(Value::as_array)
        .ok_or("native HDF5 attribute envelope has no entries")?;
    let mut restored = Vec::new();
    let mut names = std::collections::BTreeSet::new();
    for entry in entries {
        let entry = entry
            .as_object()
            .filter(|object| object.len() == 4)
            .ok_or("invalid native HDF5 attribute entry")?;
        let name = entry
            .get("name")
            .and_then(Value::as_str)
            .filter(|name| portable_name(name))
            .ok_or("required, reserved or invalid HDF5 attribute name")?;
        if attrs.contains_key(name) || !names.insert(name) {
            return Err(
                format!("native HDF5 attribute {name:?} conflicts with another attribute").into(),
            );
        }
        let dtype = entry
            .get("dtype")
            .and_then(Value::as_str)
            .ok_or("native HDF5 attribute has no dtype")?;
        let shape: Vec<usize> = serde_json::from_value(
            entry
                .get("shape")
                .ok_or("native HDF5 attribute has no shape")?
                .clone(),
        )?;
        if shape.len() > 32 {
            return Err("native HDF5 attribute rank exceeds supported extent".into());
        }
        let values = entry
            .get("values")
            .and_then(Value::as_array)
            .ok_or("native HDF5 attribute has no values")?;
        if element_count(&shape)? != values.len() {
            return Err("native HDF5 attribute value count differs from shape".into());
        }
        let data = decode(dtype, values)
            .map_err(|error| format!("native HDF5 attribute {name:?}: {error}"))?;
        let array = Array { shape, data };
        if !needs_envelope(&array) {
            return Err(
                format!("native HDF5 attribute {name:?} has a direct JSON representation").into(),
            );
        }
        restored.push((name.to_owned(), array));
    }
    Ok(restored)
}

fn portable_name(name: &str) -> bool {
    can_wrap(name) && name != HDF5_ATTRS && !name.is_empty() && !name.contains('\0')
}

fn decode(dtype: &str, values: &[Value]) -> Result<ArrayData, TransferError> {
    macro_rules! decode {
        ([]; $(($variant:ident, $ty:ty, $zarr:ident)),+) => {
            match dtype {
                $(stringify!($zarr) => Ok(ArrayData::$variant(decode_values!($variant, $ty)))),+,
                _ => Err(format!("unsupported native HDF5 attribute dtype {dtype:?}").into()),
            }
        };
    }
    macro_rules! decode_values {
        (F32, $ty:ty) => {
            values
                .iter()
                .map(|value| {
                    u32::from_str_radix(hex_bits(value, 8)?, 16)
                        .map(f32::from_bits)
                        .map_err(Into::into)
                })
                .collect::<Result<_, TransferError>>()?
        };
        (F64, $ty:ty) => {
            values
                .iter()
                .map(|value| {
                    u64::from_str_radix(hex_bits(value, 16)?, 16)
                        .map(f64::from_bits)
                        .map_err(Into::into)
                })
                .collect::<Result<_, TransferError>>()?
        };
        ($variant:ident, $ty:ty) => {
            values
                .iter()
                .map(|value| serde_json::from_value::<$ty>(value.clone()))
                .collect::<Result<_, _>>()?
        };
    }
    array_types!(decode)
}

fn hex_bits(value: &Value, width: usize) -> Result<&str, TransferError> {
    value
        .as_str()
        .filter(|text| text.len() == width && text.bytes().all(|byte| byte.is_ascii_hexdigit()))
        .ok_or_else(|| {
            "native floating-point attribute requires fixed-width hexadecimal bits".into()
        })
}
