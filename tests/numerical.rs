use kira_matrix::{
    Axis, CooMatrix, DuplicatePolicy, Elementwise, Error, Layout, ProductLimits, Shape,
    SparseMatrix, Value, ZeroPolicy, concatenate, elementwise, matvec, spgemm, spmm,
};

fn matrix<T: Value>(rows: u64, cols: u64, values: Vec<(u32, u32, T)>) -> SparseMatrix<T> {
    CooMatrix::new(Shape::new(rows, cols), values)
        .unwrap()
        .compress(Layout::Csr, DuplicatePolicy::Reject, ZeroPolicy::Keep)
        .unwrap()
}

#[test]
fn reordered_selection_and_concat_preserve_coordinates() {
    let matrix = matrix(
        3,
        4,
        vec![(0, 0, 2_i32), (0, 3, 7), (1, 1, 9), (2, 0, -3), (2, 3, 0)],
    );
    let csc = matrix.view().to_layout::<u32, u64>(Layout::Csc).unwrap();
    for view in [matrix.view(), csc.view()] {
        let selected = view.select(&[2, 0, 2], &[3, 0, 3], 9).unwrap();
        let dense: [[i32; 3]; 3] = [[0, -3, 0], [7, 2, 7], [0, -3, 0]];
        assert_eq!(selected.view().nnz(), 9);
        for (r, row) in dense.into_iter().enumerate() {
            for (c, expected) in row.into_iter().enumerate() {
                assert_eq!(selected.view().get(r as u64, c as u64).unwrap(), expected);
            }
        }
        assert!(matches!(
            view.select(&[2, 0, 2], &[3, 0, 3], 8),
            Err(Error::LimitExceeded(_))
        ));
        let slice = view.slice(1..3, 0..2).unwrap();
        assert_eq!(slice.view().sums(Axis::Rows).unwrap(), [9, -3]);
    }

    let combined = concatenate(&[matrix.view(), csc.view()], Axis::Columns, Layout::Csr).unwrap();
    assert_eq!(combined.view().shape(), Shape::new(3, 8));
    assert_eq!(
        combined.view().sums(Axis::Columns).unwrap(),
        [-1, 9, 0, 7, -1, 9, 0, 7]
    );
    assert_eq!(combined.view().eliminate_zeros().unwrap().view().nnz(), 8);
}

#[test]
fn reductions_widen_and_group_rows_exactly() {
    let input = matrix(
        4,
        2,
        vec![(0, 1, u32::MAX), (1, 1, 4), (2, 0, 9), (3, 1, 3)],
    );
    let output = input.view().group_rows(&[2, 2, 0, 2], 4).unwrap();
    assert_eq!(output.view().shape(), Shape::new(4, 2));
    assert_eq!(
        output.view().sums(Axis::Rows).unwrap(),
        [9, 0, u64::from(u32::MAX) + 7, 0]
    );
    assert_eq!(input.view().sum().unwrap(), u64::from(u32::MAX) + 16);
}

#[test]
fn sparse_arithmetic_matches_dense_matrix_and_checks_limits() {
    let a = matrix(2, 3, vec![(0, 0, 2_i32), (0, 2, 3), (1, 1, -2), (1, 2, 4)]);
    let b = matrix(3, 2, vec![(0, 1, 2), (1, 0, 5), (2, 0, 1), (2, 1, -1)]);
    let limits = ProductLimits {
        output_entries: 4,
        row_candidates: 2,
        products: 6,
    };
    let out = spgemm(a.view(), b.view(), limits).unwrap();
    assert_eq!(out.view().data(), [3, 1, -6, -4]);
    for limit in [
        ProductLimits {
            output_entries: 3,
            ..limits
        },
        ProductLimits {
            row_candidates: 1,
            ..limits
        },
        ProductLimits {
            products: 5,
            ..limits
        },
    ] {
        assert!(matches!(
            spgemm(a.view(), b.view(), limit),
            Err(Error::LimitExceeded(_))
        ));
    }
    let a_csc = a.view().to_layout(Layout::Csc).unwrap();
    assert_eq!(matvec(a.view(), &[4, 5, 6]).unwrap(), [26, 14]);
    assert_eq!(matvec(a_csc.view(), &[4, 5, 6]).unwrap(), [26, 14]);
    let doubled = elementwise(a.view(), a_csc.view(), Elementwise::Add, ZeroPolicy::Drop).unwrap();
    assert_eq!(doubled.view().data(), [4, 6, -4, 8]);
    let cancel = elementwise(
        a.view(),
        a_csc.view(),
        Elementwise::Subtract,
        ZeroPolicy::Drop,
    )
    .unwrap();
    assert_eq!(cancel.view().nnz(), 0);
    let squared = elementwise(
        a.view(),
        a_csc.view(),
        Elementwise::Multiply,
        ZeroPolicy::Keep,
    )
    .unwrap();
    assert_eq!(squared.view().data(), [4, 9, 4, 16]);
}

#[test]
fn spmm_vector_lanes_and_tail_match_dense_reference() {
    let a = matrix(2, 3, vec![(0, 0, 2_i32), (0, 2, 3), (1, 1, -2), (1, 2, 4)]);
    let dense_a = [[2.0, 0.0, 3.0], [0.0, -2.0, 4.0]];
    for width in [1, 2, 3, 4, 5, 9] {
        let b: Vec<f64> = (0..3 * width).map(|i| f64::from(i as i32) - 4.0).collect();
        let result = spmm(a.view(), &b, width, 2 * width).unwrap();
        for row in 0..2 {
            for col in 0..width {
                let expected: f64 = (0..3).map(|k| dense_a[row][k] * b[k * width + col]).sum();
                assert_eq!(result[row * width + col], expected);
            }
        }
        assert!(matches!(
            spmm(a.view(), &b, width, 2 * width - 1),
            Err(Error::LimitExceeded(_))
        ));
    }
}

#[test]
fn moments_include_implicit_zeros_and_reject_lossy_casts() {
    let input = matrix(3, 4, vec![(0, 0, 4_i64), (0, 3, 0), (2, 1, -4), (2, 3, -4)]);
    let moments = input.view().moments(Axis::Rows, 1).unwrap();
    assert_eq!(moments[0].stored, 2);
    assert_eq!(moments[0].nonzero, 1);
    assert_eq!(moments[0].mean, Some(1.0));
    assert_eq!(moments[0].variance, Some(4.0));
    assert_eq!(moments[1].variance, Some(0.0));
    assert_eq!(moments[2].max, Some(0.0));
    assert_eq!(moments[2].min, Some(-4.0));
    assert!((moments[2].variance.unwrap() - 16.0 / 3.0).abs() < 1e-14);
    let counts = matrix(1, 1, vec![(0, 0, (1_u64 << 63) + 1)]);
    assert!(counts.view().moments(Axis::Rows, 0).is_err());
    assert!(counts.view().log1p().is_err());
    let normalized = matrix(2, 2, vec![(0, 0, 1_u32), (0, 1, 3)])
        .view()
        .normalize_rows(8.0)
        .unwrap();
    assert_eq!(normalized.view().data(), [2.0, 6.0]);
    assert_eq!(normalized.view().sums(Axis::Rows).unwrap(), [8.0, 0.0]);
}
