//! Record selections and distinguish coverage from dependent analysis metadata.

use std::collections::BTreeMap;

use serde_json::json;

use super::{
    ImplicitIndex, PositionOrder, Positions, SelectionContext, child, child_mut, encoding,
    group_mut, indexed_names, invalid, projection, select_vector,
};
use crate::anndata::{
    ArrayData, TransferError,
    joined::{array, encoding as attrs, group, text_scalar},
    stream::{InputKind, InputNode},
};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum UnsPolicy {
    /// Preserve all analysis data and record the axis selection.
    Preserve,
    /// Preserve analysis data and record which known entries may be stale.
    #[default]
    Mark,
    /// Remove known stale analysis entries while preserving other metadata.
    DropKnown,
}

const HISTORY: &str = "kira_axis_history";
const COVERAGE: &str = "kira_concat";

pub(super) fn select(
    root: &mut BTreeMap<String, InputNode>,
    rows: &Positions,
    cols: &Positions,
    context: &SelectionContext<'_>,
) -> Result<(), TransferError> {
    let uns = root.entry("uns".into()).or_insert_with(empty_mapping);
    edit_mapping(uns, context, |mapping| {
        if let Some(coverage) = mapping.get_mut(COVERAGE) {
            select_coverage(coverage, rows, cols, context)?;
        }
        let policy = context.uns_policy;
        let stale: Vec<_> = if policy == UnsPolicy::Preserve {
            Vec::new()
        } else {
            mapping
                .keys()
                .filter(|key| known_analysis(key))
                .cloned()
                .collect()
        };
        if policy == UnsPolicy::DropKnown {
            for key in &stale {
                mapping.remove(key);
            }
        }
        let history = mapping.entry(HISTORY.into()).or_insert_with(empty_mapping);
        if encoding(history) != ("dict", "0.1.0") {
            return Err(invalid(
                "/uns/kira_axis_history",
                "unexpected history encoding",
            ));
        }
        let history = group_mut(history, "/uns/kira_axis_history")?;
        if history
            .keys()
            .enumerate()
            .any(|(i, key)| *key != record_name(i))
        {
            return Err(invalid(
                "/uns/kira_axis_history",
                "unexpected history entry",
            ));
        }
        let event = group(
            attrs("dict", "0.1.0"),
            [
                ("schema", text_scalar("kira.axis-selection/1")),
                ("obs", positions(rows, context.max_entries)?),
                ("var", positions(cols, context.max_entries)?),
                (
                    "policy",
                    text_scalar(match policy {
                        UnsPolicy::Preserve => "preserve",
                        UnsPolicy::Mark => "mark",
                        UnsPolicy::DropKnown => "drop_known",
                    }),
                ),
                (
                    "dependent_results_may_be_stale",
                    scalar(ArrayData::Bool(vec![true])),
                ),
                ("known_stale_entries", array(ArrayData::Text(stale))),
            ],
        );
        history.insert(record_name(history.len()), event);
        Ok(())
    })
}

fn record_name(index: usize) -> String {
    format!("selection_{index:020}")
}

fn empty_mapping() -> InputNode {
    group(attrs("dict", "0.1.0"), [])
}

fn known_analysis(key: &str) -> bool {
    matches!(
        key,
        "pca"
            | "neighbors"
            | "rank_genes_groups"
            | "hvg"
            | "umap"
            | "leiden"
            | "louvain"
            | "tsne"
            | "paga"
            | "diffmap"
            | "draw_graph"
    ) || key.starts_with("dendrogram_")
}

fn scalar(values: ArrayData) -> InputNode {
    InputNode {
        attrs: attrs("numeric-scalar", "0.2.0"),
        kind: InputKind::Array(projection::memory(vec![], values)),
    }
}

fn positions(positions: &Positions, max_entries: usize) -> Result<InputNode, TransferError> {
    let mut fields = vec![
        (
            "source_len",
            scalar(ArrayData::U64(vec![positions.source as u64])),
        ),
        (
            "selected_len",
            scalar(ArrayData::U64(vec![positions.len as u64])),
        ),
    ];
    let kind = match &positions.order {
        PositionOrder::All => "all",
        PositionOrder::Range(range) => {
            fields.push(("start", scalar(ArrayData::U64(vec![range.start]))));
            fields.push(("end", scalar(ArrayData::U64(vec![range.end]))));
            "range"
        }
        PositionOrder::Indices(_) => {
            if positions.len > max_entries {
                return Err(invalid(
                    "/uns/kira_axis_history",
                    "selection indices exceed the entry limit",
                ));
            }
            fields.push((
                "indices",
                InputNode {
                    attrs: attrs("array", "0.2.0"),
                    kind: InputKind::Array(Box::new(ImplicitIndex {
                        shape: [positions.len],
                        rows: positions.clone(),
                    })),
                },
            ));
            "indices"
        }
    };
    fields.push(("kind", text_scalar(kind)));
    Ok(group(attrs("dict", "0.1.0"), fields))
}

fn select_coverage(
    coverage: &mut InputNode,
    rows: &Positions,
    cols: &Positions,
    context: &SelectionContext<'_>,
) -> Result<(), TransferError> {
    edit_mapping(coverage, context, |mapping| {
        let path = "/uns/kira_concat";
        let axis = super::array(child(mapping, "stacked_axis", path)?, path)?;
        let ArrayData::Text(values) = axis.read(&[])? else {
            return Err(invalid(path, "expected a stacked-axis string"));
        };
        let shared = match values.as_slice() {
            [axis] if axis == "obs" => cols,
            [axis] if axis == "var" => rows,
            _ => return Err(invalid(path, "invalid stacked axis in coverage metadata")),
        };
        for side in ["left", "right"] {
            let node = child_mut(mapping, side, path)?;
            select_vector(node, shared, context, &format!("{path}/{side}"))?;
        }
        Ok(())
    })
}

/// Update a mapping while retaining the name encoding chosen by the source.
fn edit_mapping(
    node: &mut InputNode,
    context: &SelectionContext<'_>,
    edit: impl FnOnce(&mut BTreeMap<String, InputNode>) -> Result<(), TransferError>,
) -> Result<(), TransferError> {
    match encoding(node) {
        ("dict", "0.1.0") => edit(group_mut(node, "/uns")?),
        ("dict", "0.2.0") => {
            let path = "/uns";
            let as_attribute = node.attrs.contains_key("dict:keys");
            let names = indexed_names(node, "dict:keys", "keys", path)?;
            if names.len() > context.max_entries {
                return Err(invalid(
                    path,
                    "unstructured metadata keys exceed the entry limit",
                ));
            }
            let children = group_mut(node, path)?;
            children.remove("keys");
            let mut mapped = BTreeMap::new();
            for (index, key) in names.into_iter().enumerate() {
                let value = children
                    .remove(&format!("item_{index}"))
                    .ok_or_else(|| invalid(path, "missing indexed unstructured entry"))?;
                if mapped.insert(key, value).is_some() {
                    return Err(invalid(path, "duplicate unstructured keys"));
                }
            }
            if !children.is_empty() {
                return Err(invalid(path, "unexpected indexed unstructured entries"));
            }
            edit(&mut mapped)?;
            if mapped.len() > context.max_entries {
                return Err(invalid(
                    path,
                    "unstructured metadata keys exceed the entry limit",
                ));
            }
            let mut keys = Vec::new();
            for (index, (key, value)) in mapped.into_iter().enumerate() {
                keys.push(key);
                children.insert(format!("item_{index}"), value);
            }
            if as_attribute {
                node.attrs.insert("dict:keys".into(), json!(keys));
            } else {
                children.insert("keys".into(), array(ArrayData::Text(keys)));
            }
            Ok(())
        }
        _ => Err(invalid("/uns", "unsupported unstructured mapping encoding")),
    }
}
