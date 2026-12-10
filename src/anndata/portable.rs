//! Reversible storage for JSON attributes without a native HDF5 representation.

#[cfg(feature = "hdf5")]
use serde_json::{Value, json};

use super::{Attrs, TransferError};

pub(super) const ZARR_ATTRS: &str = "kira-matrix:zarr-attrs:v1";
#[cfg(feature = "hdf5")]
pub(super) const HDF5_ATTRS: &str = "kira-matrix:hdf5-attrs:v1";

#[cfg(feature = "hdf5")]
const NATIVE_ATTRS: &[&str] = &[
    "encoding-type",
    "encoding-version",
    "shape",
    "_index",
    "column-order",
    "ordered",
    "na-value",
    "df:shape",
    "df:index",
    "df:columns",
    "dict:keys",
];

#[cfg(feature = "hdf5")]
pub(super) fn can_wrap(name: &str) -> bool {
    name != ZARR_ATTRS && name != HDF5_ATTRS && !NATIVE_ATTRS.contains(&name)
}

#[cfg(feature = "hdf5")]
pub(super) fn encode_zarr_attrs(values: Attrs) -> Result<String, TransferError> {
    debug_assert!(values.keys().all(|name| can_wrap(name)));
    Ok(serde_json::to_string(&json!({
        "source": "zarr",
        "version": 1,
        "attrs": values.into_iter().collect::<Vec<_>>(),
    }))?)
}

#[cfg(feature = "hdf5")]
pub(super) fn restore_zarr_attrs(attrs: &mut Attrs, packed: &Value) -> Result<(), TransferError> {
    let value: Value = serde_json::from_str(
        packed
            .as_str()
            .ok_or("portable attribute envelope must be a string")?,
    )?;
    let envelope = value
        .as_object()
        .filter(|object| object.len() == 3)
        .ok_or("invalid portable attribute envelope")?;
    if envelope.get("source").and_then(Value::as_str) != Some("zarr")
        || envelope.get("version").and_then(Value::as_u64) != Some(1)
    {
        return Err("unsupported portable attribute envelope".into());
    }
    let entries = envelope
        .get("attrs")
        .and_then(Value::as_array)
        .ok_or("portable attribute envelope has no entries")?;
    for entry in entries {
        let entry = entry
            .as_array()
            .filter(|entry| entry.len() == 2)
            .ok_or("invalid portable attribute entry")?;
        let name = entry[0]
            .as_str()
            .filter(|name| can_wrap(name))
            .ok_or("reserved or invalid portable attribute name")?;
        if attrs.contains_key(name) {
            return Err(format!(
                "portable attribute {name:?} conflicts with an existing attribute"
            )
            .into());
        }
        attrs.insert(name.to_owned(), entry[1].clone());
    }
    Ok(())
}

#[cfg(feature = "zarr")]
pub(super) fn check_zarr_attrs(attrs: &Attrs) -> Result<(), TransferError> {
    if attrs.contains_key(ZARR_ATTRS) {
        return Err(format!("reserved attribute name {ZARR_ATTRS:?}").into());
    }
    Ok(())
}
