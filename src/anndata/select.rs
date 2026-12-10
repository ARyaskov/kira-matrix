use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};

use serde_json::{Value as Json, json};

use super::{Array, ArrayData, Kind, Node, TransferError, array_types, element_count};
use crate::{Error, Layout, capacity, operations::selection_positions};

/// Positional selection for one AnnData axis.
#[derive(Clone, Debug)]
pub enum AxisSelection<'a> {
    All,
    Range(Range<u64>),
    Indices(&'a [u64]),
}

/// Limits for an axis-aware transformation.
#[derive(Clone, Copy, Debug)]
pub struct SelectionLimits {
    /// Maximum number of entries in each selected array.
    pub max_entries: usize,
    /// Maximum length of each selected axis.
    pub max_segments: usize,
}

struct Positions<'a> {
    source: usize,
    order: AxisSelection<'a>,
    len: usize,
}

impl<'a> Positions<'a> {
    fn new(source: usize, order: AxisSelection<'a>, limit: usize) -> Result<Self, TransferError> {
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
        Ok(Self { source, order, len })
    }

    fn at(&self, index: usize) -> usize {
        match &self.order {
            AxisSelection::All => index,
            AxisSelection::Range(range) => range.start as usize + index,
            AxisSelection::Indices(indices) => indices[index] as usize,
        }
    }

    fn is_identity(&self) -> bool {
        self.source == self.len
            && match &self.order {
                AxisSelection::All | AxisSelection::Range(_) => true,
                AxisSelection::Indices(indices) => indices.iter().copied().eq(0..self.len as u64),
            }
    }

    fn contiguous_range(&self) -> Option<Range<u64>> {
        match &self.order {
            AxisSelection::All => Some(0..self.source as u64),
            AxisSelection::Range(range) => Some(range.clone()),
            AxisSelection::Indices(_) => None,
        }
    }
}

pub(super) fn select(
    root: &mut Node,
    rows: AxisSelection<'_>,
    cols: AxisSelection<'_>,
    limits: SelectionLimits,
) -> Result<(), TransferError> {
    let root = group_mut(root, "/")?;
    let obs_count = dataframe_len(child(root, "obs", "/")?, "/obs")?;
    let var_count = dataframe_len(child(root, "var", "/")?, "/var")?;
    let rows = Positions::new(obs_count, rows, limits.max_segments)?;
    let cols = Positions::new(var_count, cols, limits.max_segments)?;
    let max = limits.max_entries;

    for (name, row, col) in [
        ("obs", &rows, None),
        ("var", &cols, None),
        ("X", &rows, Some(&cols)),
    ] {
        if let Some(node) = root.get_mut(name) {
            select_node(node, row, col, max, &format!("/{name}"))?;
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
            select_mapping(node, row, col, max, &format!("/{name}"))?;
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
            max,
            "/raw/X",
        )?;
    }
    Ok(())
}

fn select_node(
    node: &mut Node,
    rows: &Positions<'_>,
    cols: Option<&Positions<'_>>,
    max: usize,
    path: &str,
) -> Result<(), TransferError> {
    match (encoding(node), cols) {
        (("null", "0.1.0"), _) => Ok(()),
        (("array" | "string-array" | "rec-array", "0.2.0"), cols) => {
            select_dense(array_mut(node, path)?, rows, cols, max, path)
        }
        (("csr_matrix", "0.1.0"), _) => select_sparse(node, rows, cols, Layout::Csr, max, path),
        (("csc_matrix", "0.1.0"), _) => select_sparse(node, rows, cols, Layout::Csc, max, path),
        (("dataframe", "0.2.0" | "0.3.0"), None) => select_dataframe(node, rows, max, path),
        (("categorical", "0.2.0"), None) => select_children(node, &["codes"], rows, max, path),
        (("nullable-boolean" | "nullable-integer" | "nullable-string-array", "0.1.0"), None) => {
            select_children(node, &["values", "mask"], rows, max, path)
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
    rows: &Positions<'_>,
    max: usize,
    path: &str,
) -> Result<(), TransferError> {
    let group = group_mut(node, path)?;
    for &name in names {
        select_vector(
            child_mut(group, name, path)?,
            rows,
            max,
            &format!("{path}/{name}"),
        )?;
    }
    Ok(())
}

fn select_mapping(
    node: &mut Node,
    rows: &Positions<'_>,
    cols: Option<&Positions<'_>>,
    max: usize,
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
            max,
            &format!("{path}/{name}"),
        )?;
    }
    Ok(())
}

fn dataframe_len(node: &Node, path: &str) -> Result<usize, TransferError> {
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

fn dataframe_shape(node: &Node, path: &str) -> Result<[usize; 2], TransferError> {
    let shape = node
        .attrs
        .get("df:shape")
        .and_then(Json::as_array)
        .filter(|shape| shape.len() == 2)
        .ok_or_else(|| invalid(path, "missing two-dimensional dataframe shape"))?;
    Ok([extent(&shape[0], path)?, extent(&shape[1], path)?])
}

fn vector_len(node: &Node, path: &str) -> Result<usize, TransferError> {
    match &node.kind {
        Kind::Array(array) if array.shape.len() == 1 && array.shape[0] == array.data.len() => {
            Ok(array.shape[0])
        }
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
    rows: &Positions<'_>,
    max: usize,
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
                    max,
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
                    max,
                    &format!("{path}/{name}"),
                )?;
            }
            let mut columns = names.len();
            if index.is_none() && !rows.is_identity() {
                materialize_index(node, names, rows, max, path)?;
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
    rows: &Positions<'_>,
    max: usize,
    path: &str,
) -> Result<(), TransferError> {
    if vector_len(node, path)? != rows.source {
        return Err(invalid(
            path,
            "dataframe vector length does not match its rows",
        ));
    }
    select_node(node, rows, None, max, path)
}

fn materialize_index(
    node: &mut Node,
    mut names: Vec<String>,
    rows: &Positions<'_>,
    max: usize,
    path: &str,
) -> Result<(), TransferError> {
    if rows.len > max {
        return Err(invalid(
            path,
            "implicit index selection exceeds the entry limit",
        ));
    }
    let index = names.len();
    let mut values = capacity(rows.len)?;
    for row in 0..rows.len {
        values.push(i64::try_from(rows.at(row))?);
    }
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
            kind: Kind::Array(Array {
                shape: vec![rows.len],
                data: ArrayData::I64(values),
            }),
        },
    );
    names.push(String::new());
    if in_attrs {
        node.attrs.insert("df:columns".to_owned(), json!(names));
    } else {
        let array = array_mut(child_mut(children, "columns", path)?, path)?;
        array.shape[0] = names.len();
        array.data = ArrayData::Text(names);
    }
    node.attrs.insert("df:index".to_owned(), json!(index));
    Ok(())
}

fn indexed_names(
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
    match &child(group, name, path)?.kind {
        Kind::Array(Array {
            shape,
            data: ArrayData::Text(values),
        }) if shape.as_slice() == [values.len()] => Ok(values.clone()),
        _ => Err(invalid(
            path,
            "indexed names must be a one-dimensional text array",
        )),
    }
}

fn attr_strings(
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

fn select_dense(
    array: &mut Array,
    rows: &Positions<'_>,
    cols: Option<&Positions<'_>>,
    max: usize,
    path: &str,
) -> Result<(), TransferError> {
    if array.shape.first() != Some(&rows.source)
        || cols.is_some_and(|c| array.shape.get(1) != Some(&c.source))
    {
        return Err(invalid(
            path,
            "array dimensions do not match the source axes",
        ));
    }
    if element_count(&array.shape)? != array.data.len() {
        return Err(invalid(path, "array data length does not match its shape"));
    }
    let cols = cols.filter(|cols| !cols.is_identity());
    if rows.is_identity() && cols.is_none() {
        return Ok(());
    }
    let tail = element_count(&array.shape[if cols.is_some() { 2 } else { 1 }..])?;
    let mut shape = array.shape.clone();
    shape[0] = rows.len;
    if let Some(cols) = cols {
        shape[1] = cols.len;
    }
    let count = element_count(&shape)?;
    if count > max {
        return Err(invalid(path, "selected array exceeds the entry limit"));
    }
    macro_rules! gather {
        ([]; $(($variant:ident, $ty:ty, $zarr:ident)),+) => {
            match &array.data {
                $(ArrayData::$variant(values) => {
                    let mut selected = capacity(count)?;
                    if count != 0 {
                        for row in 0..rows.len {
                            let row = rows.at(row);
                            if let Some(cols) = cols {
                                for col in 0..cols.len {
                                    let start = (row * cols.source + cols.at(col)) * tail;
                                    selected.extend_from_slice(&values[start..start + tail]);
                                }
                            } else {
                                let start = row * tail;
                                selected.extend_from_slice(&values[start..start + tail]);
                            }
                        }
                    }
                    array.data = ArrayData::$variant(selected);
                }),+
            }
        };
    }
    array_types!(gather);
    array.shape = shape;
    Ok(())
}

fn select_sparse(
    node: &mut Node,
    rows: &Positions<'_>,
    cols: Option<&Positions<'_>>,
    layout: Layout,
    max: usize,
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
    let children = group_mut(node, path)?;
    let indptr = read_indexes(child(children, "indptr", path)?, &format!("{path}/indptr"))?;
    let indices = read_indexes(
        child(children, "indices", path)?,
        &format!("{path}/indices"),
    )?;
    let (major, minor) = match layout {
        Layout::Csr => (rows, cols),
        Layout::Csc => (cols, rows),
    };
    let (indptr, indices, positions) = select_compressed(indptr, indices, major, minor, max, path)?;
    let values = array_mut(child_mut(children, "data", path)?, &format!("{path}/data"))?;
    macro_rules! gather {
        ([]; $(($variant:ident, $ty:ty, $zarr:ident)),+) => {
            match &values.data {
                $(ArrayData::$variant(data) => {
                    let mut selected = capacity(positions.len())?;
                    selected.extend(positions.iter().map(|&position| &data[position]).cloned());
                    values.data = ArrayData::$variant(selected);
                }),+
            }
        };
    }
    array_types!(gather);
    values.shape[0] = positions.len();
    replace_indexes(child_mut(children, "indices", path)?, indices, path)?;
    replace_indexes(child_mut(children, "indptr", path)?, indptr, path)?;
    node.attrs
        .insert("shape".to_owned(), json!([rows.len, cols.len]));
    Ok(())
}

type CompressedSelection = (Vec<u64>, Vec<u64>, Vec<usize>);

fn select_compressed(
    offsets: &ArrayData,
    source_indices: &ArrayData,
    major: &Positions<'_>,
    minor: &Positions<'_>,
    max: usize,
    path: &str,
) -> Result<CompressedSelection, TransferError> {
    let cap = major
        .len
        .checked_add(1)
        .ok_or(Error::Overflow("selected sparse offset count"))?;
    let mut indptr = capacity(cap)?;
    let mut indices = Vec::new();
    let mut positions = Vec::new();
    let mut matches = Vec::new();
    let range = minor.contiguous_range();
    let lookup = match &minor.order {
        AxisSelection::Indices(indices) => Some(selection_positions(indices)?),
        _ => None,
    };

    indptr.push(0);
    for target in 0..major.len {
        let source = major.at(target);
        // The shared transfer reader validated offsets and indices before selection.
        let start = offsets
            .index(source)
            .ok_or_else(|| invalid(path, "invalid sparse offset"))? as usize;
        let end = offsets
            .index(source + 1)
            .ok_or_else(|| invalid(path, "invalid sparse offset"))? as usize;
        for position in start..end {
            let index = source_indices
                .index(position)
                .ok_or_else(|| invalid(path, "invalid sparse index"))?;
            let singleton;
            let targets = match (&range, &lookup) {
                (Some(range), _) if range.contains(&index) => {
                    singleton = index - range.start;
                    std::slice::from_ref(&singleton)
                }
                (_, Some(lookup)) => lookup.get(&index).map(Vec::as_slice).unwrap_or_default(),
                _ => &[],
            };
            if targets.len() > max - indices.len() - matches.len() {
                return Err(invalid(
                    path,
                    "selected sparse entries exceed the entry limit",
                ));
            }
            matches
                .try_reserve(targets.len())
                .map_err(|_| Error::Allocation)?;
            matches.extend(targets.iter().map(|&index| (index, position)));
        }

        // Original positions break ties so repeated input coordinates and their
        // numerical accumulation order remain intact.
        if !matches.is_sorted() {
            matches.sort_unstable();
        }
        indices
            .try_reserve(matches.len())
            .map_err(|_| Error::Allocation)?;
        positions
            .try_reserve(matches.len())
            .map_err(|_| Error::Allocation)?;
        for (index, position) in matches.drain(..) {
            indices.push(index);
            positions.push(position);
        }
        indptr.push(indices.len() as u64);
    }
    Ok((indptr, indices, positions))
}

fn read_indexes<'a>(node: &'a Node, path: &str) -> Result<&'a ArrayData, TransferError> {
    let Kind::Array(array) = &node.kind else {
        return Err(invalid(path, "sparse index must be an integer array"));
    };
    if array.shape.as_slice() != [array.data.len()] {
        return Err(invalid(
            path,
            "sparse indexes must be one-dimensional arrays",
        ));
    }
    Ok(&array.data)
}

fn replace_indexes(node: &mut Node, indexes: Vec<u64>, path: &str) -> Result<(), TransferError> {
    let array = array_mut(node, path)?;
    let largest = indexes.iter().copied().max().unwrap_or(0);
    macro_rules! narrow {
        ($variant:ident, $type:ty) => {{
            let mut converted = capacity(indexes.len())?;
            for &index in &indexes {
                converted.push(<$type>::try_from(index)?);
            }
            ArrayData::$variant(converted)
        }};
    }
    array.shape[0] = indexes.len();
    array.data = match &array.data {
        ArrayData::I8(_) if largest <= i8::MAX as u64 => narrow!(I8, i8),
        ArrayData::I16(_) if largest <= i16::MAX as u64 => narrow!(I16, i16),
        ArrayData::I32(_) if largest <= i32::MAX as u64 => narrow!(I32, i32),
        ArrayData::I8(_) | ArrayData::I16(_) | ArrayData::I32(_) | ArrayData::I64(_) => {
            narrow!(I64, i64)
        }
        ArrayData::U8(_) if largest <= u8::MAX as u64 => narrow!(U8, u8),
        ArrayData::U16(_) if largest <= u16::MAX as u64 => narrow!(U16, u16),
        ArrayData::U32(_) if largest <= u32::MAX as u64 => narrow!(U32, u32),
        ArrayData::U8(_) | ArrayData::U16(_) | ArrayData::U32(_) | ArrayData::U64(_) => {
            ArrayData::U64(indexes)
        }
        _ => return Err(invalid(path, "sparse index must be an integer array")),
    };
    Ok(())
}

fn extent(value: &Json, path: &str) -> Result<usize, TransferError> {
    value
        .as_u64()
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| invalid(path, "expected a nonnegative dimension"))
}

fn group<'a>(node: &'a Node, path: &str) -> Result<&'a BTreeMap<String, Node>, TransferError> {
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

fn array_mut<'a>(node: &'a mut Node, path: &str) -> Result<&'a mut Array, TransferError> {
    match &mut node.kind {
        Kind::Array(array) => Ok(array),
        _ => Err(invalid(path, "expected an array")),
    }
}

fn child<'a>(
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

fn encoding(node: &Node) -> (&str, &str) {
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
    fn sparse_selection_keeps_duplicate_records_in_source_order() -> Result<(), TransferError> {
        // First segment contains a repeated coordinate and is not sorted.
        let offsets = ArrayData::I32(vec![0, 3, 4]);
        let indices = ArrayData::I32(vec![2, 0, 2, 1]);
        let major = Positions::new(2, AxisSelection::Indices(&[1, 0, 0]), 3)?;
        let minor = Positions::new(3, AxisSelection::Indices(&[2, 1, 2]), 3)?;
        let result = select_compressed(&offsets, &indices, &major, &minor, 9, "/X")?;
        assert_eq!(result.0, [0, 1, 5, 9]);
        assert_eq!(result.1, [1, 0, 0, 2, 2, 0, 0, 2, 2]);
        assert_eq!(result.2, [3, 0, 2, 0, 2, 0, 2, 0, 2]);
        assert!(select_compressed(&offsets, &indices, &major, &minor, 8, "/X").is_err());
        Ok(())
    }
}
