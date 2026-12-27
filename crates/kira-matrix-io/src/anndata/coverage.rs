//! Decode compact coverage using logical names independently of physical layout.

use std::{collections::HashSet, path::Path};

use crate::{Axis, ConcatenateOptions, ConcatenationAxes, FillPolicy, MatrixSlot, SparseLimits};

use super::{AnnDataFormat, ArrayData, TransferError, select, stream::InputNode};

pub(super) fn logical_child<'a>(
    node: &'a InputNode,
    key: &str,
    path: &str,
) -> Result<Option<&'a InputNode>, TransferError> {
    let name = physical_child_name(node, key, path)?;
    let children = select::group(node, path)?;
    Ok(name.and_then(|name| children.get(&name)))
}

pub(super) fn take_logical_child(
    node: &mut InputNode,
    key: &str,
    path: &str,
) -> Result<Option<InputNode>, TransferError> {
    let name = physical_child_name(node, key, path)?;
    let super::stream::InputKind::Group(children) = &mut node.kind else {
        return Err(format!("{path}: expected a group").into());
    };
    Ok(name.and_then(|name| children.remove(&name)))
}

fn physical_child_name(
    node: &InputNode,
    key: &str,
    path: &str,
) -> Result<Option<String>, TransferError> {
    let children = select::group(node, path)?;
    match select::encoding(node) {
        ("dict", "0.1.0") | ("", "") => Ok(children.contains_key(key).then(|| key.to_owned())),
        ("dict", "0.2.0") => {
            let names = select::indexed_names(node, "dict:keys", "keys", path)?;
            let mut seen = HashSet::with_capacity(names.len());
            let mut found = None;
            for (index, name) in names.iter().enumerate() {
                if !seen.insert(name) {
                    return Err(format!("{path}: duplicate indexed metadata key").into());
                }
                let physical = format!("item_{index}");
                if !children.contains_key(&physical) {
                    return Err(format!("{path}: indexed metadata entry is absent").into());
                }
                if name == key {
                    found = Some(physical);
                }
            }
            let expected = names.len() + usize::from(children.contains_key("keys"));
            if children.len() != expected {
                return Err(format!("{path}: unexpected indexed metadata entry").into());
            }
            Ok(found)
        }
        _ => Err(format!("{path}: unsupported AnnData mapping encoding").into()),
    }
}

fn required<'a>(
    node: &'a InputNode,
    key: &str,
    path: &str,
) -> Result<&'a InputNode, TransferError> {
    logical_child(node, key, path)?.ok_or_else(|| format!("{path}: missing {key}").into())
}

pub(super) fn text(node: &InputNode, path: &str) -> Result<String, TransferError> {
    let array = select::array(node, path)?;
    if !array.shape().is_empty() {
        return Err(format!("{path}: expected scalar text").into());
    }
    match array.read(&[])? {
        ArrayData::Text(mut values) if values.len() == 1 => Ok(values.remove(0)),
        _ => Err(format!("{path}: expected scalar text").into()),
    }
}

pub(crate) struct CompactCoverage {
    axis: Axis,
    measured: [Vec<bool>; 2],
}

pub(crate) fn read_missing(
    source: &Path,
    format: AnnDataFormat,
    indexed_uns: bool,
) -> Result<Option<CompactCoverage>, TransferError> {
    let path = "/uns/kira_concat";
    let group_path = if indexed_uns {
        "uns"
    } else {
        "uns/kira_concat"
    };
    let node = match format {
        #[cfg(feature = "hdf5")]
        AnnDataFormat::H5ad => super::hdf5::open_axis(source, group_path)?,
        #[cfg(feature = "zarr")]
        AnnDataFormat::Zarr => super::zarr::open_axis(source, group_path)?,
        #[allow(unreachable_patterns)]
        _ => return Err("AnnData source requires its corresponding build feature".into()),
    };
    let coverage = if indexed_uns {
        let Some(coverage) = logical_child(&node, "kira_concat", "/uns")? else {
            return Ok(None);
        };
        coverage
    } else {
        &node
    };
    let policy = text(required(coverage, "fill_policy", path)?, path)?;
    if !matches!(policy.as_str(), "reject" | "zero" | "missing") {
        return Err("unknown AnnData coverage fill policy".into());
    }
    let stacked = match text(required(coverage, "stacked_axis", path)?, path)?.as_str() {
        "obs" => Axis::Rows,
        "var" => Axis::Columns,
        _ => return Err("invalid AnnData coverage axis".into()),
    };
    let limits = SparseLimits {
        max_entries: usize::MAX,
        max_segments: usize::MAX,
    };
    let shape = match format {
        #[cfg(feature = "hdf5")]
        AnnDataFormat::H5ad => crate::h5ad::sparse_shape(source, MatrixSlot::X, limits)?,
        #[cfg(feature = "zarr")]
        AnnDataFormat::Zarr => crate::zarr::sparse_shape(source, MatrixSlot::X, limits)?,
        #[allow(unreachable_patterns)]
        _ => unreachable!(),
    };
    let shared = stacked.order(shape.rows, shape.cols).1;
    let mut measured = [Vec::new(), Vec::new()];
    for (side, output) in ["left", "right"].into_iter().zip(&mut measured) {
        let array = select::array(required(coverage, side, path)?, path)?;
        if array.dtype() != super::stream::Dtype::Bool
            || array.shape().len() != 1
            || array.shape()[0] as u64 != shared
        {
            return Err("coverage vector differs from the shared axis".into());
        }
        if policy == "missing" {
            let ArrayData::Bool(values) =
                array.read(std::slice::from_ref(&(0..array.shape()[0])))?
            else {
                return Err("coverage vector is not boolean".into());
            };
            *output = values;
        }
    }
    Ok((policy == "missing").then_some(CompactCoverage {
        axis: stacked,
        measured,
    }))
}

/// Compact joins store one shared-axis pattern per input. Compare each
/// prior pattern after restricting it to the retained coordinates.
pub(crate) fn apply_existing(
    axes: &mut ConcatenationAxes,
    side: usize,
    coverage: CompactCoverage,
    source_labels: impl FnOnce() -> Result<Vec<String>, TransferError>,
    options: ConcatenateOptions<'_>,
) -> Result<(), TransferError> {
    if options.treat_unmeasured_as_zero {
        axes.zero_imputed_inputs[side] = true;
        return Ok(());
    }
    if options.axis != coverage.axis {
        return Err(
            "join source has unavailable measurements with a different stacked axis".into(),
        );
    }
    let sides = source_labels()?;
    let mut active = [false; 2];
    let source_len = if side == 0 {
        axes.left_len
    } else {
        axes.stacked.len() - axes.left_len
    };
    if sides.len() != source_len {
        return Err("coverage source labels differ from the stacked axis".into());
    }
    let mapping = axes.shared_positions.as_ref().map(|maps| &maps[side]);
    let shared_len = mapping.map_or(axes.shared.len(), Vec::len);
    if shared_len != coverage.measured[0].len() {
        return Err("prior coverage does not match the shared input axis".into());
    }
    for side in sides {
        match side.as_str() {
            "left" => active[0] = true,
            "right" => active[1] = true,
            _ => return Err("invalid prior coverage source label".into()),
        }
    }
    for (position, (&left, &right)) in coverage.measured[0]
        .iter()
        .zip(&coverage.measured[1])
        .enumerate()
    {
        let target = mapping.map_or(Some(position as u64), |map| map[position]);
        if let Some(target) = target {
            if active == [true, true] && left != right {
                return Err(
                    "join source has unavailable measurements with multiple coverage patterns"
                        .into(),
                );
            }
            if (active[0] && !left) || (active[1] && !right) {
                if options.fill != FillPolicy::Missing {
                    return Err("join source has unavailable measurements; use missing fill to preserve coverage".into());
                }
                axes.coverage[side][target as usize] = false;
            }
        }
    }
    axes.composed_inputs[side] = true;
    Ok(())
}
