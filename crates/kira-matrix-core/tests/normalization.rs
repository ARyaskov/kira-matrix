use kira_matrix_core::{Axis, CooMatrix, DuplicatePolicy, Layout, Shape, SparseMatrix, ZeroPolicy};

#[test]
fn normalization_retains_compressed_layout_and_explicit_zeros() {
    let shape = Shape::new(2, 3);
    for layout in [Layout::Csr, Layout::Csc] {
        let matrix = CooMatrix::new(
            shape,
            vec![(0_u32, 0, 1_u32), (0, 2, 0), (1, 0, 3), (1, 1, 6)],
        )
        .unwrap()
        .compress(layout, DuplicatePolicy::Reject, ZeroPolicy::Keep)
        .unwrap();
        let columns: SparseMatrix<f64, u32> = matrix
            .view()
            .normalize_on_axis(Axis::Columns, 100.0)
            .unwrap();
        let columns = columns.view();
        assert_eq!(columns.layout(), layout);
        assert_eq!(columns.indptr(), matrix.view().indptr());
        assert_eq!(columns.indices(), matrix.view().indices());
        assert_eq!(columns.get(0, 0).unwrap(), 25.0);
        assert_eq!(columns.get(1, 0).unwrap(), 75.0);
        assert_eq!(columns.get(1, 1).unwrap(), 100.0);
        assert_eq!(columns.get(0, 2).unwrap(), 0.0);
        let rows = matrix.view().normalize_rows(9.0).unwrap();
        assert_eq!(rows.view().get(0, 0).unwrap(), 9.0);
        assert_eq!(rows.view().get(1, 0).unwrap(), 3.0);
        assert_eq!(rows.view().get(1, 1).unwrap(), 6.0);
    }
}

#[test]
fn tfidf_uses_nonzero_document_frequency_in_both_layouts() {
    for layout in [Layout::Csr, Layout::Csc] {
        let matrix = CooMatrix::new(
            Shape::new(3, 2),
            vec![(0_u32, 0, 1_u32), (0, 1, 3), (1, 0, 2), (2, 1, 0)],
        )
        .unwrap()
        .compress(layout, DuplicatePolicy::Reject, ZeroPolicy::Keep)
        .unwrap();
        let output: SparseMatrix<f64, u32> = matrix.view().tfidf_compact(100.0).unwrap();
        let output = output.view();
        assert_eq!(output.layout(), layout);
        assert_eq!(output.nnz(), 3);
        let expected = [
            (0, 0, 25.0 * (1.0 + (4.0_f64 / 3.0).ln())),
            (0, 1, 75.0 * (1.0 + 2.0_f64.ln())),
            (1, 0, 100.0 * (1.0 + (4.0_f64 / 3.0).ln())),
        ];
        for (row, col, expected) in expected {
            assert!((output.get(row, col).unwrap() - expected).abs() < 1e-12);
        }
    }
}
