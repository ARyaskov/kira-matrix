//! Merge typed dataframe columns by their aligned axis positions.

use std::{
    cell::Cell as Counter,
    collections::{BTreeMap, BTreeSet, HashMap},
    path::Path,
};

use kira_matrix_core::Axis;

use super::{JoinedMetadata, array, encoding, group};
use crate::{
    ConcatenationAxes,
    anndata::{
        AnnDataFormat, ArrayData, TransferError, array_types, select,
        stream::{Dtype, InputArray, InputNode},
    },
};

/// Policy for preserving annotations while concatenating datasets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MetadataMergePolicy {
    /// Require the same columns on both inputs and equal values at shared keys.
    RequireEqual,
    /// Preserve compatible columns without introducing missing values.
    #[default]
    PreserveCompatible,
    /// Preserve one-sided columns with missing entries for uncovered positions.
    AllowMissing,
    /// Discard all input columns. Retain output axis IDs and join coverage.
    DropExplicitly,
}

pub(super) fn read_joined(
    left_path: &Path,
    format: AnnDataFormat,
    metadata: JoinedMetadata<'_>,
    axes: &ConcatenationAxes,
    block: usize,
    max_metadata_bytes: Option<usize>,
) -> Result<[BTreeMap<String, InputNode>; 2], TransferError> {
    if metadata.policy == MetadataMergePolicy::DropExplicitly {
        return Ok([BTreeMap::new(), BTreeMap::new()]);
    }
    let budget = DataframeBudget(Counter::new(max_metadata_bytes.unwrap_or(usize::MAX)));
    let [left_slot, right_slot] = metadata.slots;
    let read = |axis: Axis, name: &str, left_key: &str, right_key: &str| {
        let left = open_axis(left_path, format, left_key)?;
        let right = open_axis(metadata.right_path, format, right_key)?;
        let maps = AxisMaps::new(
            axes,
            axis,
            [
                select::dataframe_len(&left, name)?,
                select::dataframe_len(&right, name)?,
            ],
        )?;
        merge(
            name,
            &left,
            &right,
            &maps,
            axes.labels(axis),
            metadata.policy,
            (block, &budget),
        )
    };
    Ok([
        read(Axis::Rows, "obs", "obs", "obs")?,
        read(
            Axis::Columns,
            "var",
            left_slot.var_path(),
            right_slot.var_path(),
        )?,
    ])
}

fn open_axis(path: &Path, format: AnnDataFormat, key: &str) -> Result<InputNode, TransferError> {
    use crate::anndata::{self};
    match format {
        #[cfg(feature = "hdf5")]
        AnnDataFormat::H5ad => anndata::hdf5::open_axis(path, key),
        #[cfg(feature = "zarr")]
        AnnDataFormat::Zarr => anndata::zarr::open_axis(path, key),
        #[allow(unreachable_patterns)]
        _ => Err("AnnData source requires its corresponding build feature".into()),
    }
}

struct AxisMaps {
    target: [Vec<Option<usize>>; 2],
    length: usize,
    stacked: bool,
}

impl AxisMaps {
    fn new(
        axes: &ConcatenationAxes,
        axis: Axis,
        lengths: [usize; 2],
    ) -> Result<Self, TransferError> {
        let length = axes.labels(axis).len();
        let stacked = axis == axes.axis;
        let target = if stacked {
            if lengths[0] != axes.left_len || lengths[1] != length - axes.left_len {
                return Err("AnnData stacked metadata rows do not match matrix dimensions".into());
            }
            [
                (0..axes.left_len).map(Some).collect(),
                (axes.left_len..length).map(Some).collect(),
            ]
        } else if let Some(maps) = &axes.shared_positions {
            let cast = |side: usize| -> Result<Vec<Option<usize>>, TransferError> {
                if maps[side].len() != lengths[side] {
                    return Err("AnnData shared metadata rows do not match alignment".into());
                }
                Ok(maps[side]
                    .iter()
                    .map(|value| value.map(|i| i as usize))
                    .collect())
            };
            [cast(0)?, cast(1)?]
        } else {
            if lengths != [length; 2] {
                return Err("AnnData shared metadata rows do not match positional join".into());
            }
            std::array::from_fn(|_| (0..length).map(Some).collect())
        };
        Ok(Self {
            target,
            length,
            stacked,
        })
    }
}

fn columns<'a>(
    node: &'a InputNode,
    axis: &str,
) -> Result<BTreeMap<String, &'a InputNode>, TransferError> {
    let children = select::group(node, axis)?;
    let mut fields = BTreeMap::new();
    let mut insert = |column: String, link: &str| -> Result<(), TransferError> {
        super::super::validate_name(&column)?;
        if fields
            .insert(column.clone(), select::child(children, link, axis)?)
            .is_some()
        {
            return Err(format!("AnnData /{axis} has duplicate column {column:?}").into());
        }
        Ok(())
    };
    match select::encoding(node) {
        ("dataframe", "0.2.0") => {
            for column in select::attr_strings(&node.attrs, "column-order", axis)? {
                insert(column.clone(), &column)?;
            }
        }
        ("dataframe", "0.3.0") => {
            let names = select::indexed_names(node, "df:columns", "columns", axis)?;
            let index = node.attrs.get("df:index").and_then(|v| v.as_u64());
            if names.len() != select::dataframe_shape(node, axis)?[1] {
                return Err(
                    format!("AnnData /{axis} dataframe has inconsistent column counts").into(),
                );
            }
            for (position, column) in names.into_iter().enumerate() {
                if index == Some(position as u64) {
                    continue;
                }
                insert(column, &format!("column_{position}"))?;
            }
        }
        _ => return Err(format!("AnnData /{axis} has an unsupported dataframe encoding").into()),
    }
    Ok(fields)
}

struct DataframeBudget(Counter<usize>);

impl DataframeBudget {
    fn charge(&self, count: usize, width: usize, path: &str) -> Result<(), TransferError> {
        let remaining = count
            .checked_mul(width)
            .and_then(|bytes| self.0.get().checked_sub(bytes))
            .ok_or_else(|| {
                format!("AnnData {path}: decoded dataframe exceeds --max-metadata-bytes")
            })?;
        self.0.set(remaining);
        Ok(())
    }
}

fn merge(
    axis_name: &str,
    left: &InputNode,
    right: &InputNode,
    maps: &AxisMaps,
    labels: &[String],
    policy: MetadataMergePolicy,
    (block, budget): (usize, &DataframeBudget),
) -> Result<BTreeMap<String, InputNode>, TransferError> {
    let [left, right] = [columns(left, axis_name)?, columns(right, axis_name)?];
    let names = left.keys().chain(right.keys()).collect::<BTreeSet<_>>();
    let mut fields = BTreeMap::new();
    for name in names {
        let path = format!("/{axis_name}/{name}");
        if name == "_index"
            || (maps.stacked && matches!(name.as_str(), "kira_source" | "kira_original_id"))
        {
            return Err(format!("AnnData {path}: name is reserved in the joined output; rename the input field or use --metadata-merge drop-explicitly").into());
        }
        let columns = [left.get(name), right.get(name)];
        if policy == MetadataMergePolicy::RequireEqual && columns.iter().any(Option::is_none) {
            return Err(
                format!("AnnData {path}: require-equal needs the column on both inputs").into(),
            );
        }
        // Include the aligned cells, presence flags, and temporary encoding arrays.
        budget.charge(maps.length, 4 * size_of::<Option<Cell>>(), &path)?;
        let mut cells = kira_matrix_core::filled(maps.length, None::<Cell>)?;
        let mut supplied = kira_matrix_core::filled(maps.length, false)?;
        let mut column_kind = None;
        for (side, column) in columns.into_iter().enumerate() {
            let Some(column) = column else { continue };
            let targets = &maps.target[side];
            let reader = Column::new(column, targets.len(), block, budget, &path)?;
            for (batch, targets) in targets.chunks(block).enumerate() {
                let start = batch * block;
                let values = reader.read(start..start + targets.len(), budget, &path)?;
                for (target, cell) in targets.iter().zip(values) {
                    let Some(index) = *target else { continue };
                    if supplied[index]
                        && cells[index] != cell
                        && (policy == MetadataMergePolicy::RequireEqual
                            || (cells[index].is_some() && cell.is_some()))
                    {
                        return Err(format!(
                            "AnnData {path}: conflicting metadata at axis key {:?}",
                            labels[index]
                        )
                        .into());
                    }
                    if cells[index].is_none() {
                        cells[index] = cell;
                    }
                    supplied[index] = true;
                }
            }
            let kind = reader.into_kind();
            if column_kind.as_ref().is_some_and(|old| *old != kind) {
                return Err(format!(
                    "AnnData {path}: incompatible metadata dtypes or category order"
                )
                .into());
            }
            column_kind = Some(kind);
        }
        if policy != MetadataMergePolicy::AllowMissing
            && let Some(index) = supplied.iter().position(|value| !*value)
        {
            return Err(format!("AnnData {path}: no metadata at axis key {:?}; choose --metadata-merge allow-missing or drop-explicitly", labels[index]).into());
        }
        fields.insert(
            name.to_owned(),
            encode(column_kind.expect("a column exists"), cells)?,
        );
    }
    Ok(fields)
}

macro_rules! cells {
    ([]; $(($variant:ident, $ty:ty, $unused:ident)),+) => {
        #[derive(Clone, Debug, PartialEq)]
        enum Cell {
            $($variant($ty)),+
        }

        fn decode_block(data: ArrayData, out: &mut Vec<Option<Cell>>, path: &str) -> Result<(), TransferError> {
            match data {
                $(ArrayData::$variant(values) => out.extend(values.into_iter().map(|value| Some(Cell::$variant(value)))),)+
                ArrayData::FixedText { width, bytes, .. } if width != 0 => {
                    for row in bytes.chunks_exact(width) {
                        let end = row.iter().position(|&byte| byte == 0).unwrap_or(width);
                        out.push(Some(Cell::Text(std::str::from_utf8(&row[..end])?.to_owned())));
                    }
                }
                _ => return Err(format!("AnnData {path}: unsupported metadata payload").into()),
            }
            Ok(())
        }

        fn values(dtype: Dtype, cells: Vec<Option<Cell>>) -> Result<ArrayData, TransferError> {
            Ok(match dtype {
                $(Dtype::$variant => ArrayData::$variant(cells.into_iter().map(|cell| {
                    match cell {
                        Some(Cell::$variant(value)) => Ok(value),
                        None => Ok(<$ty>::default()),
                        _ => Err("metadata payload differs from its dtype"),
                    }
                }).collect::<Result<_, _>>()?),)+
                _ => return Err("unsupported metadata data type".into()),
            })
        }
    };
}
array_types!(cells);

fn value_array<'a>(
    node: &'a InputNode,
    len: usize,
    path: &str,
) -> Result<&'a dyn InputArray, TransferError> {
    let array = select::array(node, path)?;
    if array.shape() != [len] {
        return Err(format!("AnnData {path}: metadata length does not match its axis").into());
    }
    Ok(array)
}

fn output_dtype(array: &dyn InputArray, path: &str) -> Result<Dtype, TransferError> {
    match array.dtype() {
        Dtype::FixedText { .. } => Ok(Dtype::Text),
        dtype if dtype.numeric() || dtype == Dtype::Text => Ok(dtype),
        _ => Err(format!("AnnData {path}: unsupported metadata dtype").into()),
    }
}

fn read_block(
    array: &dyn InputArray,
    range: std::ops::Range<usize>,
    budget: &DataframeBudget,
    path: &str,
) -> Result<Vec<Option<Cell>>, TransferError> {
    let len = range.len();
    budget.charge(len, size_of::<Option<Cell>>(), path)?;
    let mut out = crate::capacity(len)?;
    decode_block(array.read(&[range])?, &mut out, path)?;
    if out.len() != len {
        return Err(format!("AnnData {path}: invalid metadata payload length").into());
    }
    for cell in &mut out {
        if matches!(cell, Some(Cell::F32(value)) if value.is_nan())
            || matches!(cell, Some(Cell::F64(value)) if value.is_nan())
        {
            *cell = None;
        }
        if let Some(Cell::Text(text)) = cell {
            // Include future copies in encoded labels and the category lookup.
            budget.charge(text.capacity(), 3, path)?;
        }
    }
    Ok(out)
}

#[derive(PartialEq)]
enum ColumnKind {
    Plain(Dtype),
    Ordered(Dtype, Vec<Option<Cell>>),
}

#[derive(Hash, PartialEq, Eq)]
enum CellKey<'a> {
    Boolean(bool),
    Integer(i128),
    Float(u64),
    Text(&'a str),
}

impl Cell {
    fn key(&self) -> CellKey<'_> {
        fn float_key(value: f64) -> CellKey<'static> {
            CellKey::Float(if value == 0.0 { 0 } else { value.to_bits() })
        }
        match self {
            Self::Bool(value) => CellKey::Boolean(*value),
            Self::I8(value) => CellKey::Integer(i128::from(*value)),
            Self::I16(value) => CellKey::Integer(i128::from(*value)),
            Self::I32(value) => CellKey::Integer(i128::from(*value)),
            Self::I64(value) => CellKey::Integer(i128::from(*value)),
            Self::U8(value) => CellKey::Integer(i128::from(*value)),
            Self::U16(value) => CellKey::Integer(i128::from(*value)),
            Self::U32(value) => CellKey::Integer(i128::from(*value)),
            Self::U64(value) => CellKey::Integer(i128::from(*value)),
            Self::F32(value) => float_key(f64::from(*value)),
            Self::F64(value) => float_key(*value),
            Self::Text(value) => CellKey::Text(value),
        }
    }
}

struct Column<'a> {
    dtype: Dtype,
    values: &'a dyn InputArray,
    annotation: ColumnEncoding<'a>,
}

enum ColumnEncoding<'a> {
    Plain,
    Nullable(&'a dyn InputArray),
    Categorical {
        ordered: bool,
        categories: Vec<Option<Cell>>,
    },
}

impl<'a> Column<'a> {
    fn new(
        node: &'a InputNode,
        len: usize,
        block: usize,
        budget: &DataframeBudget,
        path: &str,
    ) -> Result<Self, TransferError> {
        let (values, annotation, dtype) = match select::encoding(node) {
            ("array" | "string-array", "0.2.0") => {
                let values = value_array(node, len, path)?;
                (values, ColumnEncoding::Plain, output_dtype(values, path)?)
            }
            ("categorical", "0.2.0") => {
                let group = select::group(node, path)?;
                let node_categories = select::child(group, "categories", path)?;
                let count = select::vector_len(node_categories, path)?;
                let array = value_array(node_categories, count, path)?;
                budget.charge(count, 2 * size_of::<Option<Cell>>(), path)?;
                let mut categories = crate::capacity(count)?;
                for start in (0..count).step_by(block) {
                    let end = start.saturating_add(block).min(count);
                    categories.extend(read_block(array, start..end, budget, path)?);
                }
                if categories.iter().any(Option::is_none) {
                    return Err(
                        format!("AnnData {path}: categorical levels must be nonmissing").into(),
                    );
                }
                (
                    value_array(select::child(group, "codes", path)?, len, path)?,
                    ColumnEncoding::Categorical {
                        ordered: node.attrs.get("ordered").and_then(|value| value.as_bool())
                            == Some(true),
                        categories,
                    },
                    output_dtype(array, path)?,
                )
            }
            ("nullable-boolean" | "nullable-integer" | "nullable-string-array", "0.1.0") => {
                let group = select::group(node, path)?;
                let values = value_array(select::child(group, "values", path)?, len, path)?;
                let mask = value_array(select::child(group, "mask", path)?, len, path)?;
                if mask.dtype() != Dtype::Bool {
                    return Err(format!("AnnData {path}: expected a boolean null mask").into());
                }
                (
                    values,
                    ColumnEncoding::Nullable(mask),
                    output_dtype(values, path)?,
                )
            }
            _ => {
                return Err(format!(
                    "AnnData {path}: unsupported column encoding {:?}",
                    select::encoding(node)
                )
                .into());
            }
        };
        Ok(Self {
            dtype,
            values,
            annotation,
        })
    }

    fn read(
        &self,
        range: std::ops::Range<usize>,
        budget: &DataframeBudget,
        path: &str,
    ) -> Result<Vec<Option<Cell>>, TransferError> {
        let mut cells = read_block(self.values, range.clone(), budget, path)?;
        match &self.annotation {
            ColumnEncoding::Plain => {}
            ColumnEncoding::Nullable(mask) => {
                for (cell, masked) in cells
                    .iter_mut()
                    .zip(read_block(*mask, range, budget, path)?)
                {
                    if masked == Some(Cell::Bool(true)) {
                        *cell = None;
                    }
                }
            }
            ColumnEncoding::Categorical { categories, .. } => {
                for cell in &mut cells {
                    let code = match *cell {
                        Some(Cell::I8(i)) => i as i64,
                        Some(Cell::I16(i)) => i as i64,
                        Some(Cell::I32(i)) => i as i64,
                        Some(Cell::I64(i)) => i,
                        _ => {
                            return Err(format!(
                                "AnnData {path}: categorical codes must be signed integers"
                            )
                            .into());
                        }
                    };
                    *cell = if code == -1 {
                        None
                    } else {
                        let value = usize::try_from(code)
                            .ok()
                            .and_then(|i| categories.get(i))
                            .ok_or_else(|| {
                                format!("AnnData {path}: categorical code is out of bounds")
                            })?;
                        if let Some(Cell::Text(text)) = value {
                            budget.charge(text.len(), 3, path)?;
                        }
                        value.clone()
                    };
                }
            }
        }
        Ok(cells)
    }

    fn into_kind(self) -> ColumnKind {
        match self.annotation {
            ColumnEncoding::Categorical {
                ordered: true,
                categories,
            } => ColumnKind::Ordered(self.dtype, categories),
            _ => ColumnKind::Plain(self.dtype),
        }
    }
}

fn encode(kind: ColumnKind, cells: Vec<Option<Cell>>) -> Result<InputNode, TransferError> {
    let dtype = match kind {
        ColumnKind::Plain(dtype) => dtype,
        ColumnKind::Ordered(dtype, categories) => {
            let mut lookup = HashMap::with_capacity(categories.len());
            for (index, category) in categories.iter().enumerate() {
                let key = category.as_ref().ok_or("missing category level")?.key();
                if lookup.insert(key, i64::try_from(index)?).is_some() {
                    return Err("duplicate ordered category level".into());
                }
            }
            let mut codes = crate::capacity(cells.len())?;
            for cell in &cells {
                codes.push(match cell {
                    Some(cell) => *lookup.get(&cell.key()).ok_or("unknown category level")?,
                    None => -1,
                });
            }
            return Ok(categorical(values(dtype, categories)?, codes, true));
        }
    };
    if cells.iter().all(Option::is_some) {
        return Ok(array(values(dtype, cells)?));
    }
    if dtype == Dtype::Text {
        // Categorical strings with code -1 are readable without opt-in
        // support for pandas' nullable string arrays.
        let mut categories = Vec::new();
        let mut index = HashMap::new();
        let mut codes = Vec::with_capacity(cells.len());
        for cell in cells {
            codes.push(match cell {
                Some(Cell::Text(text)) => *index.entry(text.clone()).or_insert_with(|| {
                    let code = categories.len() as i64;
                    categories.push(text);
                    code
                }),
                None => -1,
                _ => return Err("metadata payload differs from its text dtype".into()),
            });
        }
        return Ok(categorical(ArrayData::Text(categories), codes, false));
    }
    if matches!(dtype, Dtype::F32 | Dtype::F64) {
        let missing = if dtype == Dtype::F32 {
            Cell::F32(f32::NAN)
        } else {
            Cell::F64(f64::NAN)
        };
        return Ok(array(values(
            dtype,
            cells
                .into_iter()
                .map(|v| v.or_else(|| Some(missing.clone())))
                .collect(),
        )?));
    }
    let tag = if dtype == Dtype::Bool {
        "nullable-boolean"
    } else if dtype.clone().integer() {
        "nullable-integer"
    } else {
        return Err("unsupported nullable AnnData column type".into());
    };
    let mask = cells.iter().map(Option::is_none).collect();
    Ok(group(
        encoding(tag, "0.1.0"),
        [
            ("mask", array(ArrayData::Bool(mask))),
            ("values", array(values(dtype, cells)?)),
        ],
    ))
}

fn categorical(categories: ArrayData, codes: Vec<i64>, ordered: bool) -> InputNode {
    let mut attrs = encoding("categorical", "0.2.0");
    attrs.insert("ordered".into(), ordered.into());
    group(
        attrs,
        [
            ("categories", array(categories)),
            ("codes", array(ArrayData::I64(codes))),
        ],
    )
}
