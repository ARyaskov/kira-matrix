//! Measurement declarations attached to individual AnnData sparse slots.

use std::path::Path;

use serde_json::Value;

use crate::MatrixSlot;

use super::{AnnDataFormat, ArrayData, TransferError, coverage, select, stream::InputNode};

/// The recorded domain and unit of an AnnData slot. A present record with
/// no domain or unit explicitly supersedes legacy variable-level metadata.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SlotMeasurement {
    pub state: Option<String>,
    pub unit: Option<String>,
}

impl SlotMeasurement {
    fn parse(value: &Value) -> Result<Self, TransferError> {
        let field = |key| -> Result<Option<String>, TransferError> {
            match value.get(key) {
                Some(Value::Null) => Ok(None),
                Some(Value::String(text)) if !text.trim().is_empty() => Ok(Some(text.clone())),
                _ => Err(format!("invalid {key} in AnnData measurement record").into()),
            }
        };
        Ok(Self {
            state: field("state")?,
            unit: field("unit")?,
        })
    }

    pub(crate) fn for_operation(operation: &str) -> Self {
        let (state, unit) = match operation {
            "normalize" | "tfidf" => (Some("normalized"), None),
            "log1p" => (Some("log-transformed"), None),
            "binarize" => (Some("binary"), Some("indicator")),
            _ => (None, None),
        };
        Self {
            state: state.map(str::to_owned),
            unit: unit.map(str::to_owned),
        }
    }
}

/// Return the recorded measurement for the selected slot. Older histories
/// keep their meaning for transformations with a known output domain.
pub fn slot_measurement(
    path: &Path,
    format: AnnDataFormat,
    slot: MatrixSlot<'_>,
) -> Result<Option<SlotMeasurement>, TransferError> {
    let selected = slot.hdf5_lookup_path();
    let Some(history) = layer_history(path, format)? else {
        return Ok(None);
    };
    let children = select::group(&history, "/uns/kira_layer_history")?;
    let mut records = Vec::with_capacity(children.len());
    for (name, node) in children {
        let sequence = name
            .strip_prefix("record_")
            .ok_or("invalid layer history entry name")?
            .parse::<u64>()?;
        records.push((sequence, node));
    }
    records.sort_unstable_by_key(|(index, _)| *index);
    if records.windows(2).any(|pair| pair[0].0 == pair[1].0) {
        return Err("duplicate AnnData layer history sequence".into());
    }
    for (_, node) in records.into_iter().rev() {
        let array = select::array(node, "/uns/kira_layer_history")?;
        let [size] = array.shape() else {
            return Err("invalid layer history record shape".into());
        };
        if *size > 65536 {
            return Err("AnnData layer history record exceeds 64 KiB".into());
        }
        let ArrayData::U8(bytes) = array.read(std::slice::from_ref(&(0..*size)))? else {
            return Err("expected an AnnData layer history byte array".into());
        };
        let record: Value = serde_json::from_slice(&bytes)?;
        let target = record["target_slot"]
            .as_str()
            .ok_or("missing layer history target slot")?;
        if target == selected {
            return match record["schema"].as_str() {
                Some("kira.layer-transform/1") => Ok(Some(SlotMeasurement::for_operation(
                    record["operation"]
                        .as_str()
                        .ok_or("missing layer history operation")?,
                ))),
                Some("kira.layer-transform/2") => {
                    Ok(Some(SlotMeasurement::parse(&record["target_measurement"])?))
                }
                _ => Err("unknown AnnData layer history schema".into()),
            };
        }
    }
    Ok(None)
}

fn layer_history(path: &Path, format: AnnDataFormat) -> Result<Option<InputNode>, TransferError> {
    let open_axis: fn(&Path, &str) -> Result<InputNode, TransferError> = match format {
        #[cfg(feature = "hdf5")]
        AnnDataFormat::H5ad => super::hdf5::open_axis,
        #[cfg(feature = "zarr")]
        AnnDataFormat::Zarr => super::zarr::open_axis,
        #[allow(unreachable_patterns)]
        _ => return Err("AnnData source requires its corresponding build feature".into()),
    };
    let (indexed, plain_history) = match format {
        #[cfg(feature = "hdf5")]
        AnnDataFormat::H5ad => crate::h5ad::history_location(path)?,
        #[cfg(feature = "zarr")]
        AnnDataFormat::Zarr => crate::zarr::history_location(path)?,
        #[allow(unreachable_patterns)]
        _ => unreachable!(),
    };
    if indexed {
        let mut uns = open_axis(path, "uns")?;
        return coverage::take_logical_child(&mut uns, "kira_layer_history", "/uns");
    }
    if plain_history {
        return Ok(Some(open_axis(path, "uns/kira_layer_history")?));
    }
    Ok(None)
}
