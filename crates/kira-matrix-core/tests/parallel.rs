use std::num::NonZeroUsize;

use kira_matrix_core::{Axis, Error, Layout, Shape, SparseView, spmm, spmm_parallel};

#[test]
fn parallel_axis_sums_preserve_order_and_overflow_checks() {
    let matrix = SparseView::new(
        Shape::new(4, 3),
        Layout::Csr,
        &[0_u64, 3, 3, 4, 6],
        &[0_u32, 1, 2, 1, 0, 2],
        &[1e16, -1e16, 1.0, 3.0, 4.0, -4.0],
    )
    .unwrap();
    for workers in [1, 2, 4].map(|count| NonZeroUsize::new(count).unwrap()) {
        assert_eq!(
            matrix.sums_parallel(Axis::Rows, workers).unwrap(),
            [1.0, 0.0, 3.0, 0.0]
        );
        assert_eq!(
            matrix
                .transpose()
                .sums_parallel(Axis::Columns, workers)
                .unwrap(),
            [1.0, 0.0, 3.0, 0.0]
        );
        assert_eq!(
            matrix.sums_parallel(Axis::Columns, workers).unwrap(),
            matrix.sums(Axis::Columns).unwrap()
        );
    }
    let overflow = SparseView::new(
        Shape::new(3, 2),
        Layout::Csr,
        &[0_u64, 1, 1, 3],
        &[0_u32, 0, 1],
        &[0, u64::MAX, 1],
    )
    .unwrap();
    assert!(matches!(
        overflow.sums_parallel(Axis::Rows, NonZeroUsize::new(3).unwrap()),
        Err(Error::Overflow("integer addition"))
    ));
}

#[test]
fn parallel_spmm_matches_expected_rows_with_simd_tail_and_empty_segments() {
    let matrix = SparseView::new(
        Shape::new(3, 2),
        Layout::Csr,
        &[0_u64, 2, 2, 3],
        &[0_u32, 1, 1],
        &[4.0_f64, -2.0, 3.0],
    )
    .unwrap();
    let right = [1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 4.0, 3.0, 2.0, 1.0];
    let workers = NonZeroUsize::new(3).unwrap();
    let serial = spmm(matrix, &right, 5, 15).unwrap();
    let parallel = spmm_parallel(matrix, &right, 5, 15, workers).unwrap();
    assert_eq!(parallel, serial);
    assert_eq!(
        parallel,
        [
            -6.0, 0.0, 6.0, 12.0, 18.0, 0.0, 0.0, 0.0, 0.0, 0.0, 15.0, 12.0, 9.0, 6.0, 3.0
        ]
    );
    assert!(matches!(
        spmm_parallel(matrix, &right, 5, 14, workers),
        Err(Error::LimitExceeded("dense product output entries"))
    ));
    assert!(
        spmm_parallel(matrix, &[], 0, 0, workers)
            .unwrap()
            .is_empty()
    );
}
