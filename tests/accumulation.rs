use std::{fs, num::NonZeroUsize, process::Command};

use kira_matrix::{
    AccumulationMode, Axis, CooMatrix, DuplicatePolicy, Layout, ProductLimits, Shape, SparseMatrix,
    TfidfProfile, ZeroPolicy, dataset::MaskedMatrixView, spgemm, spgemm_with_mode,
    spmm_parallel_with_mode, spmm_with_mode, tfidf,
};

fn matrix(shape: Shape, layout: Layout, entries: Vec<(u32, u32, f64)>) -> SparseMatrix<f64> {
    CooMatrix::new(shape, entries)
        .unwrap()
        .compress(layout, DuplicatePolicy::Reject, ZeroPolicy::Keep)
        .unwrap()
}

#[test]
fn cancellation_is_recovered_in_sparse_and_dense_products() {
    let left = matrix(
        Shape::new(2, 3),
        Layout::Csr,
        vec![(0, 0, 1e16), (0, 1, 1.0), (0, 2, -1e16), (1, 1, 3.0)],
    );
    let right = matrix(
        Shape::new(3, 1),
        Layout::Csr,
        vec![(0, 0, 1.0), (1, 0, 1.0), (2, 0, 1.0)],
    );
    let limits = ProductLimits {
        output_entries: 2,
        row_candidates: 1,
        products: 4,
    };
    assert_eq!(
        spgemm(left.view(), right.view(), limits)
            .unwrap()
            .view()
            .data(),
        [1.0, 3.0]
    );
    assert_eq!(
        spgemm_with_mode(left.view(), right.view(), limits, AccumulationMode::Fast)
            .unwrap()
            .view()
            .get(0, 0)
            .unwrap(),
        0.0
    );
    let panel = [1.0, 2.0, 1.0, 2.0, 1.0, 2.0];
    let multiply = |mode| spmm_with_mode(left.view(), &panel, 2, 4, mode).unwrap();
    assert_eq!(multiply(AccumulationMode::Fast), [0.0, 0.0, 3.0, 6.0]);
    assert_eq!(
        multiply(AccumulationMode::Compensated),
        [1.0, 2.0, 3.0, 6.0]
    );
    assert_eq!(
        spmm_parallel_with_mode(
            left.view(),
            &panel,
            2,
            4,
            NonZeroUsize::new(4).unwrap(),
            AccumulationMode::Reproducible
        )
        .unwrap(),
        [1.0, 2.0, 3.0, 6.0]
    );
}

#[test]
fn grouped_and_masked_sums_preserve_small_values_across_layouts() {
    let shape = Shape::new(4, 1);
    for layout in [Layout::Csr, Layout::Csc] {
        let values = matrix(
            shape,
            layout,
            vec![(0, 0, 1e16), (1, 0, 1.0), (2, 0, -1e16), (3, 0, 100.0)],
        );
        let mask = CooMatrix::new(shape, vec![(3_u32, 0, true)])
            .unwrap()
            .compress(Layout::Csc, DuplicatePolicy::Reject, ZeroPolicy::Drop)
            .unwrap();
        let grouped = values.view().group_rows(&[0, 0, 0, 1], 2).unwrap();
        assert_eq!(grouped.view().data(), [1.0, 100.0]);
        let view = MaskedMatrixView::new(values.view(), Some(mask.view())).unwrap();
        assert_eq!(view.sums(Axis::Columns).unwrap(), [Some(1.0)]);
        assert_eq!(
            view.sums_with_mode(Axis::Columns, AccumulationMode::Fast)
                .unwrap(),
            [Some(0.0)]
        );
        assert_eq!(
            view.group_rows(&[0, 0, 0, 0], 1)
                .unwrap()
                .get(0, 0)
                .unwrap(),
            Some(1.0)
        );
    }
}

#[test]
fn normalization_and_tfidf_keep_small_positive_contributions() {
    let total = 10_000_000_000_000_002.0;
    for layout in [Layout::Csr, Layout::Csc] {
        let values = matrix(
            Shape::new(1, 3),
            layout,
            vec![(0, 0, 1e16), (0, 1, 1.0), (0, 2, 1.0)],
        );
        let view = values.view();
        let normalized = view.normalize_on_axis(Axis::Rows, 1.0).unwrap();
        let fast = view
            .normalize_on_axis_with_mode(Axis::Rows, 1.0, AccumulationMode::Fast)
            .unwrap();
        assert_eq!(normalized.view().get(0, 0).unwrap(), 1e16 / total);
        assert_eq!(fast.view().get(0, 0).unwrap(), 1.0);
        assert_eq!(
            view.tfidf(1.0).unwrap().view().get(0, 0).unwrap(),
            1e16 / total
        );
        assert_eq!(
            tfidf(view, 1.0, TfidfProfile::KiraNative)
                .unwrap()
                .view()
                .get(0, 0)
                .unwrap(),
            1e16 / total
        );
        let signac = tfidf(view.transpose(), 1.0, TfidfProfile::Signac4).unwrap();
        assert_eq!(signac.view().get(1, 0).unwrap(), 3.0 / total);
    }
}

#[test]
fn crossprod_cli_retains_the_cancelled_off_diagonal_value() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("input.mtx");
    let output = tmp.path().join("gram.mtx");
    fs::write(&input, "%%MatrixMarket matrix coordinate real general\n3 2 6\n1 1 1e16\n1 2 1\n2 1 1\n2 2 1\n3 1 -1e16\n3 2 1\n").unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
        .args(["crossprod", "--input"])
        .arg(input)
        .arg("--output")
        .arg(&output)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let data = fs::read_to_string(output).unwrap();
    assert!(data.contains("\n1 2 1\n"), "{data}");
    assert!(data.contains("\n2 1 1\n"), "{data}");
}
