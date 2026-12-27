//! A standalone AnnData result built from an aligned typed sparse join.

use std::{collections::BTreeMap, path::Path};

use kira_matrix_core::{Axis, Layout, TypedSparseMatrix};
use serde_json::json;

use crate::{ConcatenationAxes, FillPolicy, MatrixSlot};

use super::{
    AnnDataFormat, ArrayData, Attrs, TransferError, WriteOptions, check_write_options,
    publish_staged,
    select::projection::memory,
    stream::{InputKind, InputNode},
    transfer, with_codec_pool,
};

mod metadata;

pub use metadata::MetadataMergePolicy;

/// Source slots and policy for copying aligned observations and variables.
#[derive(Clone, Copy)]
pub struct JoinedMetadata<'a> {
    pub slots: [MatrixSlot<'a>; 2],
    pub right_path: &'a Path,
    pub policy: MetadataMergePolicy,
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
) -> Result<(), TransferError> {
    let (source_path, source_format) = source;
    let (destination_path, destination_format) = destination;
    check_write_options(destination_format, options)?;
    with_codec_pool([source_format, destination_format], || {
        let fields = metadata::read_joined(
            source_path,
            source_format,
            metadata,
            &axes,
            options.block_entries.get(),
        )?;
        let root = joined_tree(matrix, axes, fields)?;
        publish_staged(
            source_path,
            source_format,
            destination_path,
            destination_format,
            |path| transfer(root, path, destination_format, options),
        )
    })
}

fn joined_tree(
    matrix: TypedSparseMatrix,
    axes: ConcatenationAxes,
    fields: [BTreeMap<String, InputNode>; 2],
) -> Result<InputNode, TransferError> {
    let ConcatenationAxes {
        axis,
        shared,
        stacked,
        original_ids,
        left_len,
        coverage,
        fill,
        ..
    } = axes;
    let fill = match fill {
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
    let coverage_table = group(
        encoding("dict", "0.1.0"),
        [
            ("left", array(ArrayData::Bool(left))),
            ("right", array(ArrayData::Bool(right))),
            ("stacked_axis", text_scalar(stacked_axis)),
            ("fill_policy", text_scalar(fill)),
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
    let (obs, var, rows, cols) = if axis == Axis::Rows {
        (stacked, shared, stacked_len, coverage_len)
    } else {
        (shared, stacked, coverage_len, stacked_len)
    };

    macro_rules! slots {
        ($($variant:ident),+) => {{
            match matrix {
                $(TypedSparseMatrix::$variant(matrix) => {
                    let view = matrix.view();
                    let shape = view.shape();
                    if shape.rows != rows as u64 || shape.cols != cols as u64 {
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
                    attrs.insert("shape".into(), json!([rows, cols]));
                    group(attrs, [
                        ("indptr", array(ArrayData::I64(signed(offsets)?))),
                        ("indices", array(ArrayData::I64(signed(indices)?))),
                        ("data", array(ArrayData::$variant(values))),
                    ])
                }),+
            }
        }};
    }
    let matrix = slots!(Bool, U8, U16, U32, U64, I32, I64, F32, F64);
    let empty_mapping = || group(encoding("dict", "0.1.0"), []);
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
            ("layers", empty_mapping()),
            (
                "uns",
                group(encoding("dict", "0.1.0"), [("kira_concat", coverage_table)]),
            ),
        ],
    ))
}

fn encoding(name: &str, version: &str) -> Attrs {
    [
        ("encoding-type".into(), json!(name)),
        ("encoding-version".into(), json!(version)),
    ]
    .into_iter()
    .collect()
}

fn group<'a>(attrs: Attrs, children: impl IntoIterator<Item = (&'a str, InputNode)>) -> InputNode {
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

fn array(values: ArrayData) -> InputNode {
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

fn text_scalar(value: &str) -> InputNode {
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
