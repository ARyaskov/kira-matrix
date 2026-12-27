//! Consumer-facing contracts across the workspace.
use kira_matrix::{CooMatrix, Error, Layout, Shape, ZeroPolicy};

#[test]
fn custom_compression_rejects_nonfinite_results() {
    let coo = CooMatrix::new(Shape::new(1, 1), vec![(0_u32, 0, 1_f32)]).unwrap();
    let result = coo.compress_with(Layout::Csc, ZeroPolicy::Drop, |_| Ok::<_, Error>(f32::NAN));
    assert!(matches!(result, Err(Error::InvalidValue(_))));
}

#[cfg(feature = "kira")]
mod single_cell {
    use super::*;
    use kira_matrix::{
        Axis, SparseView,
        integration::{
            kira_scio::{ErrorCode, FeatureTypeFilter, ReadLimits, Reader, ReaderOptions},
            scio,
        },
    };
    use std::fs;

    #[test]
    fn transposed_10x_preserves_axis_labels_and_exact_filtered_counts() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        fs::write(root.join("matrix.mtx"),
            "%%MatrixMarket matrix coordinate integer general\n2 3 5\n2 3 9\n1 2 13\n1 1 9007199254740993\n1 1 2\n2 1 0\n").unwrap();
        fs::write(
            root.join("features.tsv"),
            "g1\tA\tGene Expression\ng2\tB\tAntibody Capture\ng3\tC\tGene Expression\n",
        )
        .unwrap();
        fs::write(root.join("barcodes.tsv"), "c1\nc2\n").unwrap();
        let reader = Reader::with_options(
            root,
            ReaderOptions {
                feature_types: FeatureTypeFilter::GeneExpression,
                strict: true,
                ..Default::default()
            },
        );
        let data = reader.read_typed::<u64>().unwrap();
        assert_eq!(data.metadata.gene_ids, ["g1", "g3"]);
        assert_eq!(data.metadata.barcodes, ["c1", "c2"]);
        assert!(data.metadata.report.transposed);
        assert_eq!(data.metadata.report.merged_duplicates, 1);
        assert_eq!(data.metadata.report.excluded_features, 1);
        assert_eq!(data.metadata.report.explicit_zeros, 1);
        let view: SparseView<'_, u64> = scio(&data.matrix).unwrap();
        assert!(std::ptr::eq(view.data(), data.matrix.values()));
        assert!(std::ptr::eq(view.indptr(), data.matrix.col_ptr()));
        assert!(std::ptr::eq(view.indices(), data.matrix.row_idx()));
        let counts = reader.read_mtx_counts().unwrap();
        let exact = scio(&counts).unwrap();
        assert_eq!(exact.layout(), Layout::Csc);
        assert_eq!(exact.shape(), Shape::new(2, 2));
        assert_eq!(
            exact.sums(Axis::Columns).unwrap(),
            [9_007_199_254_740_995, 9]
        );
        assert_eq!(exact.indices(), [0, 1]);
        let full = Reader::new(root).read_mtx_counts().unwrap();
        assert_eq!(scio(&full).unwrap().shape(), Shape::new(3, 2));
        assert_eq!(scio(&full).unwrap().get(1, 0).unwrap(), 13);
        assert_eq!(scio(&full).unwrap().get(2, 1).unwrap(), 9);
        let limited = reader.with_limits(ReadLimits {
            max_entries: 4,
            ..Default::default()
        });
        assert_eq!(
            limited.read_mtx_counts().unwrap_err().code,
            ErrorCode::ResourceLimit
        );
    }

    #[test]
    fn exact_reader_never_rounds_or_wraps_counts() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("matrix.mtx");
        let reader = Reader::new(&input);
        for (field, records, code) in [
            (
                "integer",
                "1 1 18446744073709551615\n1 1 1",
                ErrorCode::ValidationError,
            ),
            ("integer", "1 1 -1\n1 1 3", ErrorCode::ValidationError),
            ("integer", "1 1 0.25\n1 1 3", ErrorCode::ParseError),
            ("real", "1 1 1.0\n1 1 3", ErrorCode::ParseError),
        ] {
            fs::write(
                &input,
                format!("%%MatrixMarket matrix coordinate {field} general\n1 1 2\n{records}\n"),
            )
            .unwrap();
            assert_eq!(reader.read_mtx_counts().unwrap_err().code, code);
        }
        fs::write(
            &input,
            "%%MatrixMarket matrix coordinate pattern general\n1 1 2\n1 1\n1 1\n",
        )
        .unwrap();
        assert_eq!(reader.read_mtx_counts().unwrap().values(), [2]);
    }
}

#[test]
fn workspace_dependencies_are_portable() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .canonicalize()
        .unwrap();
    let output = std::process::Command::new(env!("CARGO"))
        .current_dir(&root)
        .args(["metadata", "--format-version", "1", "--no-deps", "--locked"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let metadata: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    for package in metadata["packages"].as_array().unwrap() {
        for dep in package["dependencies"].as_array().unwrap() {
            if let Some(path) = dep["path"].as_str() {
                assert!(
                    std::path::Path::new(path)
                        .canonicalize()
                        .unwrap()
                        .starts_with(&root),
                    "{dep}"
                );
            }
            if dep["name"] == "kira-scio" {
                assert!(
                    dep["source"]
                        .as_str()
                        .is_some_and(|s| s.starts_with("registry+"))
                );
            }
        }
    }
}

#[cfg(feature = "kira")]
#[test]
fn registry_reader_counts_zero_duplicates() {
    let d = tempfile::tempdir().unwrap();
    let path = d.path().join("matrix.mtx");
    std::fs::write(
        &path,
        "%%MatrixMarket matrix coordinate integer general\n1 1 2\n1 1 0\n1 1 5\n",
    )
    .unwrap();
    let data = kira_matrix::integration::kira_scio::Reader::new(&path)
        .read_typed::<u64>()
        .unwrap();
    assert_eq!(data.metadata.report.merged_duplicates, 1);
    assert_eq!(data.matrix.values(), &[5]);
}
