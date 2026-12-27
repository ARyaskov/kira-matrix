use kira_matrix_core::{
    Axis, CooMatrix, DuplicatePolicy, Error, Layout, Shape, SparseMatrix, ZeroPolicy, concatenate,
};

fn matrix<T: kira_matrix_core::Value>(
    shape: Shape,
    entries: Vec<(u32, u32, T)>,
    layout: Layout,
) -> SparseMatrix<T> {
    CooMatrix::new(shape, entries)
        .unwrap()
        .compress(layout, DuplicatePolicy::Reject, ZeroPolicy::Keep)
        .unwrap()
}

#[test]
fn groups_reduce_in_source_order_and_keep_empty_groups() {
    for layout in [Layout::Csr, Layout::Csc] {
        let matrix = matrix(
            Shape::new(4, 3),
            vec![
                (0, 0, 1e16),
                (1, 0, -1e16),
                (2, 0, 3.0),
                (0, 1, -2.0),
                (2, 1, 2.0),
                (3, 1, 5.0),
                (3, 2, 0.0),
            ],
            layout,
        );
        let groups = [2, 2, 2, 0];
        let by_row = matrix.view().group_rows(&groups, 4).unwrap();
        assert_eq!(by_row.view().layout(), Layout::Csr);
        assert_eq!(by_row.view().indptr(), [0, 1, 1, 2, 2]);
        assert_eq!(by_row.view().indices(), [1, 0]);
        assert_eq!(by_row.view().data(), [5.0, 3.0]);

        let by_col = matrix.view().transpose().group_columns(&groups, 4).unwrap();
        let transposed = by_col.view().transpose();
        assert_eq!(by_col.view().layout(), Layout::Csc);
        assert_eq!(transposed.shape(), by_row.view().shape());
        assert_eq!(transposed.indptr(), by_row.view().indptr());
        assert_eq!(transposed.indices(), by_row.view().indices());
        assert_eq!(transposed.data(), by_row.view().data());
    }
}

#[test]
fn group_reductions_widen_counts_and_report_overflow() {
    for layout in [Layout::Csr, Layout::Csc] {
        let counts = matrix(Shape::new(2, 1), vec![(0, 0, u32::MAX), (1, 0, 1)], layout);
        let grouped = counts.view().group_rows(&[0, 0], 1).unwrap();
        assert_eq!(grouped.view().data(), [u64::from(u32::MAX) + 1]);
        let overflow = matrix(Shape::new(2, 1), vec![(0, 0, u64::MAX), (1, 0, 1)], layout);
        assert!(matches!(
            overflow.view().group_rows(&[0, 0], 1),
            Err(Error::Overflow("integer addition"))
        ));
    }
}

#[test]
fn aligned_concatenation_copies_segments_including_explicit_zeros() {
    let left = matrix(Shape::new(2, 3), vec![(0, 1, 0_u32)], Layout::Csr);
    let empty = matrix::<u32>(Shape::new(0, 3), vec![], Layout::Csr);
    let right = matrix(
        Shape::new(2, 3),
        vec![(1, 0, 9_u32), (1, 2, 2)],
        Layout::Csr,
    );

    let row_join = concatenate(
        &[left.view(), empty.view(), right.view()],
        Axis::Rows,
        Layout::Csr,
    )
    .unwrap();
    assert_eq!(row_join.view().shape(), Shape::new(4, 3));
    assert_eq!(row_join.view().indptr(), [0, 1, 1, 1, 3]);
    assert_eq!(row_join.view().indices(), [1, 0, 2]);
    assert_eq!(row_join.view().data(), [0, 9, 2]);
    let column_join = concatenate(
        &[
            left.view().transpose(),
            empty.view().transpose(),
            right.view().transpose(),
        ],
        Axis::Columns,
        Layout::Csc,
    )
    .unwrap();
    assert_eq!(column_join.view().shape(), Shape::new(3, 4));
    assert_eq!(column_join.view().indptr(), row_join.view().indptr());
    assert_eq!(column_join.view().indices(), row_join.view().indices());
    assert_eq!(column_join.view().data(), row_join.view().data());

    let right_csc = right.view().to_layout::<u32, u64>(Layout::Csc).unwrap();
    let mixed = concatenate(
        &[left.view(), empty.view(), right_csc.view()],
        Axis::Rows,
        Layout::Csr,
    )
    .unwrap();
    assert_eq!(mixed.view().indptr(), row_join.view().indptr());
    assert_eq!(mixed.view().indices(), row_join.view().indices());
    assert_eq!(mixed.view().data(), row_join.view().data());
}
