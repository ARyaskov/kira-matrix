use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
    sync::Arc,
};

use serde_json::{Value as Json, json};

use super::{
    ArrayData, ScratchOptions, TransferError,
    spool::Scratch,
    stream::{Dtype, InputArray, InputKind as Kind, InputNode as Node},
};
use crate::{Error, Layout};

pub(super) mod projection;
mod sparse;
mod unstructured;

pub use unstructured::UnsPolicy;

/// Positional selection for one AnnData axis.
#[derive(Clone, Debug)]
pub enum AxisSelection<'a> {
    All,
    Range(Range<u64>),
    Indices(&'a [u64]),
}

/// Limits for an axis-aware transformation.
#[derive(Clone, Copy, Debug)]
pub struct SelectionLimits<'a> {
    /// Maximum number of entries in each selected array.
    pub max_entries: usize,
    /// Maximum length of each selected axis.
    pub max_segments: usize,
    /// Policy for known analysis artifacts on changed axes.
    pub uns_policy: UnsPolicy,
    /// Quota and directory for temporary sparse files.
    pub scratch: ScratchOptions<'a>,
}

#[derive(Clone)]
enum PositionOrder {
    All,
    Range(Range<u64>),
    Indices(Arc<[u64]>),
}

#[derive(Clone)]
struct Positions {
    source: usize,
    order: PositionOrder,
    len: usize,
}

impl Positions {
    fn new(source: usize, order: AxisSelection<'_>, limit: usize) -> Result<Self, TransferError> {
        let len = match &order {
            AxisSelection::All => source,
            AxisSelection::Range(range)
                if range.start <= range.end && range.end <= source as u64 =>
            {
                (range.end - range.start) as usize
            }
            AxisSelection::Indices(indices)
                if indices.iter().all(|&index| index < source as u64) =>
            {
                indices.len()
            }
            _ => {
                return Err(Error::InvalidStructure(
                    "AnnData selection is outside the source axis",
                )
                .into());
            }
        };
        if len > limit {
            return Err(Error::LimitExceeded("AnnData selected axis length").into());
        }
        let order = match order {
            AxisSelection::All => PositionOrder::All,
            AxisSelection::Range(range) => PositionOrder::Range(range),
            AxisSelection::Indices(indices) => PositionOrder::Indices(Arc::from(indices)),
        };
        Ok(Self { source, order, len })
    }

    fn at(&self, index: usize) -> usize {
        match &self.order {
            PositionOrder::All => index,
            PositionOrder::Range(range) => range.start as usize + index,
            PositionOrder::Indices(indices) => indices[index] as usize,
        }
    }

    fn is_identity(&self) -> bool {
        self.source == self.len
            && match &self.order {
                PositionOrder::All | PositionOrder::Range(_) => true,
                PositionOrder::Indices(indices) => indices.iter().copied().eq(0..self.len as u64),
            }
    }

    fn contiguous_range(&self) -> Option<Range<u64>> {
        match &self.order {
            PositionOrder::All => Some(0..self.source as u64),
            PositionOrder::Range(range) => Some(range.clone()),
            PositionOrder::Indices(_) => None,
        }
    }

    fn indices(&self) -> Option<&[u64]> {
        match &self.order {
            PositionOrder::Indices(indices) => Some(indices),
            _ => None,
        }
    }
}

pub(super) struct SelectionContext<'a> {
    pub max_entries: usize,
    pub block: usize,
    pub scratch: &'a Scratch<'a>,
    pub uns_policy: UnsPolicy,
}

pub(super) fn select(
    root: &mut Node,
    rows: AxisSelection<'_>,
    cols: AxisSelection<'_>,
    max_segments: usize,
    ctx: &SelectionContext<'_>,
) -> Result<(), TransferError> {
    let root = group_mut(root, "/")?;
    let obs_count = dataframe_len(child(root, "obs", "/")?, "/obs")?;
    let var_count = dataframe_len(child(root, "var", "/")?, "/var")?;
    let rows = Positions::new(obs_count, rows, max_segments)?;
    let cols = Positions::new(var_count, cols, max_segments)?;

    for (name, row, col) in [
        ("obs", &rows, None),
        ("var", &cols, None),
        ("X", &rows, Some(&cols)),
    ] {
        if let Some(node) = root.get_mut(name) {
            select_node(node, row, col, ctx, &format!("/{name}"))?;
        }
    }
    for (name, row, col) in [
        ("layers", &rows, Some(&cols)),
        ("obsm", &rows, None),
        ("varm", &cols, None),
        ("obsp", &rows, Some(&rows)),
        ("varp", &cols, Some(&cols)),
    ] {
        if let Some(node) = root.get_mut(name) {
            select_mapping(node, row, col, ctx, &format!("/{name}"))?;
        }
    }
    if let Some(raw) = root.get_mut("raw")
        && encoding(raw) != ("null", "0.1.0")
    {
        if encoding(raw) != ("raw", "0.1.0") {
            return Err(invalid("/raw", "unsupported raw encoding"));
        }
        let children = group_mut(raw, "/raw")?;
        let raw_count = dataframe_len(child(children, "var", "/raw")?, "/raw/var")?;
        let raw_cols = Positions::new(raw_count, AxisSelection::All, usize::MAX)?;
        select_node(
            child_mut(children, "X", "/raw")?,
            &rows,
            Some(&raw_cols),
            ctx,
            "/raw/X",
        )?;
    }
    if !rows.is_identity() || !cols.is_identity() {
        unstructured::select(root, &rows, &cols, ctx)?;
    }
    Ok(())
}

fn select_node(
    node: &mut Node,
    rows: &Positions,
    cols: Option<&Positions>,
    ctx: &SelectionContext<'_>,
    path: &str,
) -> Result<(), TransferError> {
    match (encoding(node), cols) {
        (("null", "0.1.0"), _) => Ok(()),
        (("array" | "string-array" | "rec-array", "0.2.0"), cols) => {
            let source = take_array(node, path)?;
            node.kind = Kind::Array(projection::project(
                source,
                rows,
                cols,
                ctx.max_entries,
                path,
            )?);
            Ok(())
        }
        (("csr_matrix", "0.1.0"), _) => select_sparse(node, rows, cols, Layout::Csr, ctx, path),
        (("csc_matrix", "0.1.0"), _) => select_sparse(node, rows, cols, Layout::Csc, ctx, path),
        (("dataframe", "0.2.0" | "0.3.0"), None) => select_dataframe(node, rows, ctx, path),
        (("categorical", "0.2.0"), None) => select_children(node, &["codes"], rows, ctx, path),
        (("nullable-boolean" | "nullable-integer" | "nullable-string-array", "0.1.0"), None) => {
            select_children(node, &["values", "mask"], rows, ctx, path)
        }
        (_, cols) if rows.is_identity() && cols.is_none_or(Positions::is_identity) => Ok(()),
        ((kind, version), _) => Err(invalid(
            path,
            &format!("unsupported aligned encoding {kind:?} {version:?}"),
        )),
    }
}

fn select_children(
    node: &mut Node,
    names: &[&str],
    rows: &Positions,
    ctx: &SelectionContext<'_>,
    path: &str,
) -> Result<(), TransferError> {
    let group = group_mut(node, path)?;
    for &name in names {
        select_vector(
            child_mut(group, name, path)?,
            rows,
            ctx,
            &format!("{path}/{name}"),
        )?;
    }
    Ok(())
}

fn select_mapping(
    node: &mut Node,
    rows: &Positions,
    cols: Option<&Positions>,
    ctx: &SelectionContext<'_>,
    path: &str,
) -> Result<(), TransferError> {
    let keys: Vec<String> = match encoding(node) {
        ("dict", "0.1.0") => group(node, path)?.keys().cloned().collect(),
        ("dict", "0.2.0") => (0..indexed_names(node, "dict:keys", "keys", path)?.len())
            .map(|index| format!("item_{index}"))
            .collect(),
        _ if rows.is_identity() && cols.is_none_or(Positions::is_identity) => return Ok(()),
        _ => return Err(invalid(path, "unsupported aligned mapping encoding")),
    };
    let children = group_mut(node, path)?;
    for name in keys {
        select_node(
            child_mut(children, &name, path)?,
            rows,
            cols,
            ctx,
            &format!("{path}/{name}"),
        )?;
    }
    Ok(())
}

pub(super) fn dataframe_len(node: &Node, path: &str) -> Result<usize, TransferError> {
    match encoding(node) {
        ("dataframe", "0.2.0") => {
            let index = node
                .attrs
                .get("_index")
                .and_then(Json::as_str)
                .ok_or_else(|| invalid(path, "missing dataframe index name"))?;
            vector_len(
                child(group(node, path)?, index, path)?,
                &format!("{path}/{index}"),
            )
        }
        ("dataframe", "0.3.0") => dataframe_shape(node, path).map(|shape| shape[0]),
        _ => Err(invalid(path, "unsupported dataframe encoding")),
    }
}

pub(super) fn dataframe_shape(node: &Node, path: &str) -> Result<[usize; 2], TransferError> {
    let shape = node
        .attrs
        .get("df:shape")
        .and_then(Json::as_array)
        .filter(|shape| shape.len() == 2)
        .ok_or_else(|| invalid(path, "missing two-dimensional dataframe shape"))?;
    Ok([extent(&shape[0], path)?, extent(&shape[1], path)?])
}

pub(super) fn vector_len(node: &Node, path: &str) -> Result<usize, TransferError> {
    match &node.kind {
        Kind::Array(array) if array.shape().len() == 1 => Ok(array.shape()[0]),
        Kind::Group(children) => {
            let name = match encoding(node) {
                ("categorical", "0.2.0") => "codes",
                ("nullable-boolean" | "nullable-integer" | "nullable-string-array", "0.1.0") => {
                    "values"
                }
                _ => return Err(invalid(path, "unsupported dataframe vector encoding")),
            };
            vector_len(child(children, name, path)?, &format!("{path}/{name}"))
        }
        _ => Err(invalid(path, "expected a one-dimensional dataframe vector")),
    }
}

fn select_dataframe(
    node: &mut Node,
    rows: &Positions,
    ctx: &SelectionContext<'_>,
    path: &str,
) -> Result<(), TransferError> {
    if dataframe_len(node, path)? != rows.source {
        return Err(invalid(path, "dataframe rows do not match the source axis"));
    }
    match encoding(node) {
        ("dataframe", "0.2.0") => {
            let mut names = attr_strings(&node.attrs, "column-order", path)?
                .into_iter()
                .collect::<BTreeSet<_>>();
            let index = node.attrs["_index"]
                .as_str()
                .ok_or_else(|| invalid(path, "missing dataframe index name"))?;
            names.insert(index.to_owned());
            let children = group_mut(node, path)?;
            for name in names {
                select_vector(
                    child_mut(children, &name, path)?,
                    rows,
                    ctx,
                    &format!("{path}/{name}"),
                )?;
            }
        }
        ("dataframe", "0.3.0") => {
            let names = indexed_names(node, "df:columns", "columns", path)?;
            if names.len() != dataframe_shape(node, path)?[1] {
                return Err(invalid(
                    path,
                    "dataframe column count does not match its shape",
                ));
            }
            let index = node
                .attrs
                .get("df:index")
                .map(|value| extent(value, path))
                .transpose()?;
            if index.is_some_and(|index| index >= names.len()) {
                return Err(invalid(path, "dataframe index is outside its columns"));
            }
            let children = group_mut(node, path)?;
            for column in 0..names.len() {
                let name = format!("column_{column}");
                select_vector(
                    child_mut(children, &name, path)?,
                    rows,
                    ctx,
                    &format!("{path}/{name}"),
                )?;
            }
            let mut columns = names.len();
            if index.is_none() && !rows.is_identity() {
                materialize_index(node, names, rows, ctx, path)?;
                columns += 1;
            }
            node.attrs
                .insert("df:shape".to_owned(), json!([rows.len, columns]));
        }
        _ => return Err(invalid(path, "unsupported dataframe encoding")),
    }
    Ok(())
}

fn select_vector(
    node: &mut Node,
    rows: &Positions,
    ctx: &SelectionContext<'_>,
    path: &str,
) -> Result<(), TransferError> {
    if vector_len(node, path)? != rows.source {
        return Err(invalid(
            path,
            "dataframe vector length does not match its rows",
        ));
    }
    select_node(node, rows, None, ctx, path)
}

fn materialize_index(
    node: &mut Node,
    mut names: Vec<String>,
    rows: &Positions,
    ctx: &SelectionContext<'_>,
    path: &str,
) -> Result<(), TransferError> {
    if rows.len > ctx.max_entries {
        return Err(invalid(
            path,
            "implicit index selection exceeds the entry limit",
        ));
    }
    let index = names.len();
    let name = format!("column_{index}");
    let in_attrs = node.attrs.contains_key("df:columns");
    let children = group_mut(node, path)?;
    if children.contains_key(&name) {
        return Err(invalid(
            path,
            "cannot materialize index over an existing dataframe member",
        ));
    }
    children.insert(
        name,
        Node {
            attrs: [
                ("encoding-type".to_owned(), json!("array")),
                ("encoding-version".to_owned(), json!("0.2.0")),
            ]
            .into_iter()
            .collect(),
            kind: Kind::Array(Box::new(ImplicitIndex {
                shape: [rows.len],
                rows: rows.clone(),
            })),
        },
    );
    names.push(String::new());
    if in_attrs {
        node.attrs.insert("df:columns".to_owned(), json!(names));
    } else {
        child_mut(children, "columns", path)?.kind = Kind::Array(projection::memory(
            vec![names.len()],
            ArrayData::Text(names),
        ));
    }
    node.attrs.insert("df:index".to_owned(), json!(index));
    Ok(())
}

pub(super) fn indexed_names(
    node: &Node,
    attr: &str,
    name: &str,
    path: &str,
) -> Result<Vec<String>, TransferError> {
    let group = group(node, path)?;
    if node.attrs.contains_key(attr) {
        if group.contains_key(name) {
            return Err(invalid(
                path,
                "indexed names appear in both an array and an attribute",
            ));
        }
        return attr_strings(&node.attrs, attr, path);
    }
    let names = array(child(group, name, path)?, path)?;
    if names.shape().len() != 1 || names.dtype() != Dtype::Text {
        return Err(invalid(
            path,
            "indexed names must be a one-dimensional text array",
        ));
    }
    match projection::read_full(names)? {
        ArrayData::Text(values) => Ok(values),
        _ => Err(invalid(path, "indexed names must be a text array")),
    }
}

pub(super) fn attr_strings(
    attrs: &super::Attrs,
    name: &str,
    path: &str,
) -> Result<Vec<String>, TransferError> {
    attrs
        .get(name)
        .and_then(Json::as_array)
        .ok_or_else(|| invalid(path, &format!("missing {name:?} text array attribute")))?
        .iter()
        .map(|value| {
            value
                .as_str()
                .map(str::to_owned)
                .ok_or_else(|| invalid(path, "expected text in names attribute"))
        })
        .collect()
}

fn select_sparse(
    node: &mut Node,
    rows: &Positions,
    cols: Option<&Positions>,
    layout: Layout,
    ctx: &SelectionContext<'_>,
    path: &str,
) -> Result<(), TransferError> {
    let shape = node
        .attrs
        .get("shape")
        .and_then(Json::as_array)
        .filter(|shape| shape.len() == 2)
        .ok_or_else(|| invalid(path, "missing two-dimensional sparse shape"))?;
    let old_rows = extent(&shape[0], path)?;
    let old_cols = extent(&shape[1], path)?;
    if old_rows != rows.source || cols.is_some_and(|cols| cols.source != old_cols) {
        return Err(invalid(
            path,
            "sparse dimensions do not match the source axes",
        ));
    }
    let local_cols = Positions::new(old_cols, AxisSelection::All, usize::MAX)?;
    let cols = cols.unwrap_or(&local_cols);

    if rows.is_identity() && cols.is_identity() {
        return Ok(());
    }
    let (major, minor) = match layout {
        Layout::Csr => (rows, cols),
        Layout::Csc => (cols, rows),
    };
    sparse::project(group_mut(node, path)?, major, minor, ctx, path)?;
    node.attrs
        .insert("shape".to_owned(), json!([rows.len, cols.len]));
    Ok(())
}

fn extent(value: &Json, path: &str) -> Result<usize, TransferError> {
    value
        .as_u64()
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| invalid(path, "expected a nonnegative dimension"))
}

pub(super) fn group<'a>(
    node: &'a Node,
    path: &str,
) -> Result<&'a BTreeMap<String, Node>, TransferError> {
    match &node.kind {
        Kind::Group(children) => Ok(children),
        _ => Err(invalid(path, "expected a group")),
    }
}

fn group_mut<'a>(
    node: &'a mut Node,
    path: &str,
) -> Result<&'a mut BTreeMap<String, Node>, TransferError> {
    match &mut node.kind {
        Kind::Group(children) => Ok(children),
        _ => Err(invalid(path, "expected a group")),
    }
}

pub(super) fn array<'a>(node: &'a Node, path: &str) -> Result<&'a dyn InputArray, TransferError> {
    match &node.kind {
        Kind::Array(array) => Ok(array.as_ref()),
        _ => Err(invalid(path, "expected an array")),
    }
}

fn take_array(node: &mut Node, path: &str) -> Result<Box<dyn InputArray>, TransferError> {
    array(node, path)?;
    match std::mem::replace(&mut node.kind, Kind::Group(BTreeMap::new())) {
        Kind::Array(array) => Ok(array),
        _ => unreachable!("checked above"),
    }
}

struct ImplicitIndex {
    rows: Positions,
    shape: [usize; 1],
}

impl InputArray for ImplicitIndex {
    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn dtype(&self) -> Dtype {
        Dtype::I64
    }

    fn read(&self, ranges: &[Range<usize>]) -> Result<ArrayData, TransferError> {
        let [range] = ranges else {
            return Err("implicit index requires a vector range".into());
        };
        let values = range
            .clone()
            .map(|row| i64::try_from(self.rows.at(row)))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(ArrayData::I64(values))
    }
}

pub(super) fn child<'a>(
    group: &'a BTreeMap<String, Node>,
    name: &str,
    path: &str,
) -> Result<&'a Node, TransferError> {
    group
        .get(name)
        .ok_or_else(|| invalid(path, &format!("missing member {name:?}")))
}

fn child_mut<'a>(
    group: &'a mut BTreeMap<String, Node>,
    name: &str,
    path: &str,
) -> Result<&'a mut Node, TransferError> {
    group
        .get_mut(name)
        .ok_or_else(|| invalid(path, &format!("missing member {name:?}")))
}

pub(super) fn encoding(node: &Node) -> (&str, &str) {
    let attr = |key| {
        node.attrs
            .get(key)
            .and_then(Json::as_str)
            .unwrap_or_default()
    };
    (attr("encoding-type"), attr("encoding-version"))
}

fn invalid(path: &str, message: &str) -> TransferError {
    format!("AnnData {path}: {message}").into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_selection_spills_and_keeps_duplicate_records() -> Result<(), TransferError> {
        let directory = tempfile::tempdir()?;
        let mut children = BTreeMap::new();
        for (name, values) in [
            ("indptr", vec![0, 3, 4]),
            ("indices", vec![2, 0, 2, 1]),
            ("data", vec![10, 11, 12, 13]),
        ] {
            children.insert(
                name.to_owned(),
                Node {
                    attrs: super::super::Attrs::new(),
                    kind: Kind::Array(projection::memory(
                        vec![values.len()],
                        ArrayData::I32(values),
                    )),
                },
            );
        }
        let major = Positions::new(2, AxisSelection::Indices(&[1, 0, 0]), 3)?;
        let minor = Positions::new(3, AxisSelection::Indices(&[2, 1, 2]), 3)?;
        let mut ctx = SelectionContext {
            max_entries: 8,
            block: 1,
            scratch: &Scratch::new(directory.path(), ScratchOptions::default()),
            uns_policy: UnsPolicy::Mark,
        };
        assert!(sparse::project(&mut children, &major, &minor, &ctx, "/X").is_err());
        ctx.max_entries = 9;
        sparse::project(&mut children, &major, &minor, &ctx, "/X")?;
        for (name, expected) in [
            ("indptr", vec![0, 1, 5, 9]),
            ("indices", vec![1, 0, 0, 2, 2, 0, 0, 2, 2]),
            ("data", vec![13, 10, 12, 10, 12, 10, 12, 10, 12]),
        ] {
            let array = array(child(&children, name, "/X")?, "/X")?;
            let ArrayData::I32(actual) = projection::read_full(array)? else {
                panic!("expected i32");
            };
            assert_eq!(actual, expected);
        }
        Ok(())
    }
}
