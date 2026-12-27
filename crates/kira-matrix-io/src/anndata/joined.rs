//! A standalone AnnData result built from an aligned typed sparse join.

use std::{collections::BTreeMap, path::Path};

use kira_matrix_core::{Axis, Layout, TypedSparseMatrix};
use serde_json::json;

use crate::{
    ConcatenateOptions, ConcatenationAxes, FillPolicy, MatrixSlot, SparseLimits,
    backed::PreparedConcatenation,
};

use super::{
    AnnDataFormat, ArrayData, Attrs, ScratchOptions, TransferError, WriteOptions,
    check_write_options, publish_staged,
    select::projection::memory,
    spool::Scratch,
    stream::{Dtype, InputArray, InputKind, InputNode},
    transfer, with_codec_pool,
};

mod metadata;
mod sparse;

pub use metadata::MetadataMergePolicy;

/// Source slots and policy for copying aligned observations and variables.
#[derive(Clone, Copy)]
pub struct JoinedMetadata<'a> {
    pub slots: [MatrixSlot<'a>; 2],
    pub right_path: &'a Path,
    pub policy: MetadataMergePolicy,
}

/// Output representation for a missing-fill join.
#[derive(Clone, Copy, Debug, Default)]
pub enum MissingExport {
    /// Require an explicit choice for a missing-fill join.
    #[default]
    Reject,
    /// Keep only the source coverage vectors. The consumer must apply them.
    Compact,
    /// Also store the boolean layer `kira_observed` using bounded tiles.
    MaskLayer { max_bytes: usize },
}

/// Writes a newly joined sparse matrix, both axis identities and compact
/// per-input shared-axis coverage. Analysis artifacts of the source files are
/// omitted because they describe a different set of observations or variables.
pub fn write_concatenated(
    source: (&Path, AnnDataFormat),
    destination: (&Path, AnnDataFormat),
    matrix: TypedSparseMatrix,
    axes: ConcatenationAxes,
    options: WriteOptions,
    metadata: JoinedMetadata<'_>,
    missing_export: MissingExport,
) -> Result<(), TransferError> {
    let (source_path, source_format) = source;
    let (destination_path, destination_format) = destination;
    check_write_options(destination_format, options)?;
    for (side, path) in [source_path, metadata.right_path].into_iter().enumerate() {
        let has_missing = match source_format {
            #[cfg(feature = "hdf5")]
            AnnDataFormat::H5ad => crate::h5ad::has_missing_coverage(path)?,
            #[cfg(feature = "zarr")]
            AnnDataFormat::Zarr => crate::zarr::has_missing_coverage(path)?,
            #[cfg(not(all(feature = "hdf5", feature = "zarr")))]
            _ => return Err("join source requires its corresponding build feature".into()),
        };
        if has_missing && !axes.zero_imputed_inputs[side] && !axes.composed_inputs[side] {
            return Err("join source has unavailable measurements".into());
        }
    }
    with_codec_pool([source_format, destination_format], || {
        let fields = metadata::read_joined(
            source_path,
            source_format,
            metadata,
            &axes,
            options.block_entries.get(),
            None,
        )?;
        let shape = [
            axes.labels(Axis::Rows).len() as u64,
            axes.labels(Axis::Columns).len() as u64,
        ];
        let matrix = in_memory_node(matrix, shape)?;
        let root = joined_tree(matrix, axes, fields, missing_export)?;
        publish_staged(
            source_path,
            source_format,
            destination_path,
            destination_format,
            |path| transfer(root, path, destination_format, options),
        )
    })
}

fn in_memory_node(
    matrix: TypedSparseMatrix,
    shape_out: [u64; 2],
) -> Result<InputNode, TransferError> {
    macro_rules! slots {
        ($($variant:ident),+) => {{
            match matrix {
                $(TypedSparseMatrix::$variant(matrix) => {
                    let view = matrix.view();
                    let shape = view.shape();
                    if [shape.rows, shape.cols] != shape_out {
                        return Err("joined labels do not match sparse result".into());
                    }
                    let encoding_name = match view.layout() {
                        Layout::Csr => "csr_matrix",
                        Layout::Csc => "csc_matrix",
                    };
                    let (offsets, indices, values) = matrix.into_parts();
                    // SciPy's compressed constructors expect signed indexes.
                    let signed = |values: Vec<u64>| -> Result<Vec<i64>, TransferError> {
                        Ok(values.into_iter().map(i64::try_from).collect::<Result<_, _>>()?)
                    };
                    let mut attrs = encoding(encoding_name, "0.1.0");
                    attrs.insert("shape".into(), json!(shape_out));
                    group(attrs, [
                        ("indptr", array(ArrayData::I64(signed(offsets)?))),
                        ("indices", array(ArrayData::I64(signed(indices)?))),
                        ("data", array(ArrayData::$variant(values))),
                    ])
                }),+
            }
        }};
    }
    Ok(slots!(Bool, U8, U16, U32, U64, I32, I64, F32, F64))
}

#[derive(Clone, Copy, Debug, Default)]
pub struct JoinedWriteOptions<'a> {
    pub writer: WriteOptions,
    pub metadata_merge: MetadataMergePolicy,
    pub missing_export: MissingExport,
    /// Quota and directory for temporary sparse files.
    pub scratch: ScratchOptions<'a>,
    /// Conservative budget for decoded joined dataframe data.
    pub max_metadata_bytes: Option<usize>,
}

/// Stream the aligned sparse payload from two backed AnnData input slots.
/// Coordinate reordering and compression use bounded sort runs on disk.
pub fn write_backed_join(
    source_format: AnnDataFormat,
    [left_input, right_input]: [(&Path, MatrixSlot<'_>); 2],
    (destination, destination_format): (&Path, AnnDataFormat),
    source_limits: SparseLimits,
    join: ConcatenateOptions<'_>,
    max_output_entries: usize,
    options: JoinedWriteOptions<'_>,
) -> Result<(), TransferError> {
    check_write_options(destination_format, options.writer)?;
    if join.fill == FillPolicy::Missing && matches!(options.missing_export, MissingExport::Reject) {
        return Err("missing-fill AnnData output requires an explicit missing export mode".into());
    }
    // Check both sources even when the library is called outside the CLI.
    for (path, slot) in [left_input, right_input] {
        slot.path()?;
        let input = path.canonicalize()?;
        if destination
            .canonicalize()
            .is_ok_and(|output| output == input)
        {
            return Err("joined output must be outside the input datasets".into());
        }
        if source_format == AnnDataFormat::Zarr {
            let parent = destination
                .parent()
                .filter(|path| !path.as_os_str().is_empty())
                .unwrap_or(Path::new("."))
                .canonicalize()?;
            if parent.starts_with(&input) {
                return Err("joined output must be outside the input datasets".into());
            }
        }
    }
    let metadata = JoinedMetadata {
        slots: [left_input.1, right_input.1],
        right_path: right_input.0,
        policy: options.metadata_merge,
    };
    with_codec_pool([source_format, destination_format], || {
        publish_staged(
            left_input.0,
            source_format,
            destination,
            destination_format,
            |path| {
                let parent = path
                    .parent()
                    .ok_or("staged dataset has no parent directory")?;
                let scratch = Scratch::new(parent, options.scratch);
                macro_rules! read {
                    ($backend:ident) => {{
                        let PreparedConcatenation {
                            left,
                            right,
                            kind,
                            axes,
                            alignment,
                        } = crate::$backend::prepare_concatenation(
                            left_input,
                            right_input,
                            source_limits,
                            join,
                        )?;
                        macro_rules! write {
                            ($ty:ty, $kind:ident) => {
                                sparse::spool_join(
                                    [&left.backing::<$ty>(), &right.backing::<$ty>()],
                                    &axes,
                                    alignment.as_ref(),
                                    join,
                                    max_output_entries,
                                    &scratch,
                                )?
                            };
                        }
                        let matrix = crate::backed::dispatch_dtype!(kind, write);
                        (matrix, axes)
                    }};
                }
                let (matrix, axes) = match source_format {
                    #[cfg(feature = "hdf5")]
                    AnnDataFormat::H5ad => read!(h5ad),
                    #[cfg(feature = "zarr")]
                    AnnDataFormat::Zarr => read!(zarr),
                    #[allow(unreachable_patterns)]
                    _ => {
                        return Err(
                            "AnnData source requires its corresponding build feature".into()
                        );
                    }
                };
                let fields = metadata::read_joined(
                    left_input.0,
                    source_format,
                    metadata,
                    &axes,
                    options.writer.block_entries.get(),
                    options.max_metadata_bytes,
                )?;
                let root = joined_tree(matrix, axes, fields, options.missing_export)?;
                transfer(root, path, destination_format, options.writer)
            },
        )
    })
}

fn joined_tree(
    matrix: InputNode,
    axes: ConcatenationAxes,
    fields: [BTreeMap<String, InputNode>; 2],
    missing_export: MissingExport,
) -> Result<InputNode, TransferError> {
    let ConcatenationAxes {
        axis,
        shared,
        stacked,
        original_ids,
        left_len,
        coverage,
        fill,
        zero_imputed_inputs,
        measurement,
        ..
    } = axes;
    let fill_name = match fill {
        FillPolicy::Reject => "reject",
        FillPolicy::Zero => "zero",
        FillPolicy::Missing => "missing",
    };
    let stacked_axis = if axis == Axis::Rows { "obs" } else { "var" };
    let coverage_len = shared.len();
    let stacked_len = stacked.len();
    let [left, right] = coverage;
    if left.len() != coverage_len
        || right.len() != coverage_len
        || original_ids.len() != stacked_len
        || left_len > stacked_len
    {
        return Err("invalid joined axis or coverage length".into());
    }
    let mask = match (fill, missing_export) {
        (FillPolicy::Missing, MissingExport::Reject) => {
            return Err(
                "missing-fill AnnData output requires --missing-export compact or mask-layer"
                    .into(),
            );
        }
        (FillPolicy::Missing, MissingExport::Compact) => None,
        (FillPolicy::Missing, MissingExport::MaskLayer { max_bytes }) => {
            if stacked_len
                .checked_mul(coverage_len)
                .is_none_or(|n| n > max_bytes)
            {
                return Err("AnnData observed mask layer exceeds --missing-mask-bytes".into());
            }
            let shape = if axis == Axis::Rows {
                [stacked_len, coverage_len]
            } else {
                [coverage_len, stacked_len]
            };
            Some(InputNode {
                attrs: encoding("array", "0.2.0"),
                kind: InputKind::Array(Box::new(ObservedMask {
                    axis,
                    shape,
                    left_len,
                    coverage: [left.clone(), right.clone()],
                })),
            })
        }
        (_, MissingExport::Reject) => None,
        _ => return Err("missing export mode requires missing fill".into()),
    };
    let coverage_table = group(
        encoding("dict", "0.1.0"),
        [
            ("left", array(ArrayData::Bool(left))),
            ("right", array(ArrayData::Bool(right))),
            ("stacked_axis", text_scalar(stacked_axis)),
            ("fill_policy", text_scalar(fill_name)),
            (
                "zero_imputed_inputs",
                array(ArrayData::Bool(zero_imputed_inputs.to_vec())),
            ),
            (
                "missing_export",
                text_scalar(match missing_export {
                    MissingExport::Reject => "not_applicable",
                    MissingExport::Compact => "compact",
                    MissingExport::MaskLayer { .. } => "mask_layer",
                }),
            ),
        ],
    );
    let source_ids = (0..stacked_len)
        .map(|index| if index < left_len { "left" } else { "right" }.to_owned())
        .collect();
    let [mut obs_fields, mut var_fields] = fields;
    let (stacked_fields, shared_fields) = if axis == Axis::Rows {
        (&mut obs_fields, &mut var_fields)
    } else {
        (&mut var_fields, &mut obs_fields)
    };
    stacked_fields.insert("kira_source".into(), array(ArrayData::Text(source_ids)));
    stacked_fields.insert(
        "kira_original_id".into(),
        array(ArrayData::Text(original_ids)),
    );
    let stacked = dataframe(stacked, std::mem::take(stacked_fields));
    let shared = dataframe(shared, std::mem::take(shared_fields));
    let (obs, var) = if axis == Axis::Rows {
        (stacked, shared)
    } else {
        (shared, stacked)
    };

    let empty_mapping = || group(encoding("dict", "0.1.0"), []);
    let mut uns = vec![("kira_concat", coverage_table)];
    if let Some(measurement) = measurement {
        let record = serde_json::to_vec(&json!({
            "schema": "kira.layer-transform/2",
            "operation": "join",
            "target_slot": "X",
            "target_measurement": {"state": measurement.state, "unit": measurement.unit},
        }))?;
        uns.push((
            "kira_layer_history",
            group(
                encoding("dict", "0.1.0"),
                [("record_0", array(ArrayData::U8(record)))],
            ),
        ));
    }
    Ok(group(
        encoding("anndata", "0.1.0"),
        [
            ("X", matrix),
            ("obs", obs),
            ("var", var),
            ("obsm", empty_mapping()),
            ("varm", empty_mapping()),
            ("obsp", empty_mapping()),
            ("varp", empty_mapping()),
            (
                "layers",
                group(
                    encoding("dict", "0.1.0"),
                    mask.map(|node| ("kira_observed", node)),
                ),
            ),
            ("uns", group(encoding("dict", "0.1.0"), uns)),
        ],
    ))
}

struct ObservedMask {
    axis: Axis,
    shape: [usize; 2],
    left_len: usize,
    coverage: [Vec<bool>; 2],
}

impl InputArray for ObservedMask {
    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn dtype(&self) -> Dtype {
        Dtype::Bool
    }

    fn read(&self, ranges: &[std::ops::Range<usize>]) -> Result<ArrayData, TransferError> {
        let [rows, cols] = ranges else {
            return Err("observed mask requires a two-dimensional block".into());
        };
        let count = rows
            .len()
            .checked_mul(cols.len())
            .ok_or("observed mask block overflow")?;
        let mut values = crate::capacity(count)?;
        for row in rows.clone() {
            for col in cols.clone() {
                let (stacked, shared) = if self.axis == Axis::Rows {
                    (row, col)
                } else {
                    (col, row)
                };
                values.push(self.coverage[usize::from(stacked >= self.left_len)][shared]);
            }
        }
        Ok(ArrayData::Bool(values))
    }
}

pub(super) fn encoding(name: &str, version: &str) -> Attrs {
    [
        ("encoding-type".into(), json!(name)),
        ("encoding-version".into(), json!(version)),
    ]
    .into_iter()
    .collect()
}

pub(super) fn group<'a>(
    attrs: Attrs,
    children: impl IntoIterator<Item = (&'a str, InputNode)>,
) -> InputNode {
    InputNode {
        attrs,
        kind: InputKind::Group(
            children
                .into_iter()
                .map(|(name, child)| (name.into(), child))
                .collect(),
        ),
    }
}

pub(super) fn array(values: ArrayData) -> InputNode {
    let attrs = if matches!(&values, ArrayData::Text(_)) {
        encoding("string-array", "0.2.0")
    } else {
        encoding("array", "0.2.0")
    };
    InputNode {
        attrs,
        kind: InputKind::Array(memory(vec![values.len()], values)),
    }
}

pub(super) fn text_scalar(value: &str) -> InputNode {
    InputNode {
        attrs: encoding("string", "0.2.0"),
        kind: InputKind::Array(memory(vec![], ArrayData::Text(vec![value.into()]))),
    }
}

fn dataframe(labels: Vec<String>, mut fields: BTreeMap<String, InputNode>) -> InputNode {
    let mut attrs = encoding("dataframe", "0.2.0");
    attrs.insert("_index".into(), json!("_index"));
    attrs.insert(
        "column-order".into(),
        json!(fields.keys().collect::<Vec<_>>()),
    );
    fields.insert("_index".to_owned(), array(ArrayData::Text(labels)));
    InputNode {
        attrs,
        kind: InputKind::Group(fields),
    }
}
