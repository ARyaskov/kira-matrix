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
        Axis, SparseMatrix, SparseView,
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
        let old = reader.read_all().unwrap();
        assert_eq!(old.metadata.gene_ids, ["g1", "g3"]);
        assert_eq!(old.metadata.barcodes, ["c1", "c2"]);
        assert!(old.metadata.report.transposed);
        assert_eq!(old.metadata.report.merged_duplicates, 1);
        assert_eq!(old.metadata.report.excluded_features, 1);
        assert_eq!(old.metadata.report.explicit_zeros, 1);
        let view: SparseView<'_, f32> = scio(&old.matrix).unwrap();
        assert!(std::ptr::eq(view.data(), old.matrix.values()));
        assert!(std::ptr::eq(view.indptr(), old.matrix.col_ptr()));
        assert!(std::ptr::eq(view.indices(), old.matrix.row_idx()));
        let counts: SparseMatrix<u64> = reader.read_mtx_counts().unwrap();
        let exact = counts.view();
        assert_eq!(exact.layout(), Layout::Csc);
        assert_eq!(exact.shape(), Shape::new(2, 2));
        assert_eq!(
            exact.sums(Axis::Columns).unwrap(),
            [9_007_199_254_740_995, 9]
        );
        assert_eq!(exact.indices(), [0, 1]);
        let full = Reader::new(root).read_mtx_counts().unwrap();
        assert_eq!(full.view().shape(), Shape::new(3, 2));
        assert_eq!(full.view().get(1, 0).unwrap(), 13);
        assert_eq!(full.view().get(2, 1).unwrap(), 9);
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
            ("integer", "1 1 -1\n1 1 3", ErrorCode::ParseError),
            ("integer", "1 1 0.25\n1 1 3", ErrorCode::ParseError),
            ("real", "1 1 1.0\n1 1 3", ErrorCode::UnsupportedFormat),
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
        assert_eq!(reader.read_mtx_counts().unwrap().view().data(), [2]);
    }
}
