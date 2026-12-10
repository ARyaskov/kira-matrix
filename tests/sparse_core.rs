use kira_matrix::{
    CooMatrix, DuplicatePolicy, Error, Layout, Shape, SparseMatrix, SparseView, ZeroPolicy,
};

#[test]
fn compressed_views_reject_malformed_buffers() {
    let shape = Shape::new(2, 3);
    let invalid = [
        (&[][..], &[][..], &[][..]),
        (&[1_u64, 1, 1][..], &[0_u32][..], &[1_f64][..]),
        (&[0, 2, 1][..], &[0][..], &[1.0][..]),
        (&[0, 1, 2][..], &[0, 1][..], &[1.0][..]),
        (&[0, 2, 2][..], &[0, 0][..], &[1.0, 1.0][..]),
        (&[0, 2, 2][..], &[2, 1][..], &[1.0, 1.0][..]),
        (&[0, 1, 1][..], &[3][..], &[1.0][..]),
        (&[0, 1, 1][..], &[0][..], &[f64::NAN][..]),
    ];
    for (indptr, indices, data) in invalid {
        assert!(SparseView::new(shape, Layout::Csr, indptr, indices, data).is_err());
    }
}

#[test]
fn construction_preserves_counts_and_distinguishes_stored_zeros() {
    let count = (1_u64 << 53) + 1;
    let coo = CooMatrix::new(
        Shape::new(3, 5),
        vec![(2_u32, 4, count), (0, 2, 0), (2, 4, 1)],
    )
    .unwrap();
    assert!(matches!(
        coo.clone()
            .compress(Layout::Csr, DuplicatePolicy::Reject, ZeroPolicy::Keep),
        Err(Error::Duplicate { row: 2, col: 4 })
    ));
    let kept = coo
        .clone()
        .compress(Layout::Csr, DuplicatePolicy::Sum, ZeroPolicy::Keep)
        .unwrap();
    assert_eq!(kept.view().indptr(), [0, 1, 1, 2]);
    assert_eq!(kept.view().data(), [0, count + 1]);
    assert_eq!(kept.view().nnz(), 2);
    assert_eq!(kept.view().count_nonzero(), 1);
    let dropped = coo
        .compress(Layout::Csc, DuplicatePolicy::Sum, ZeroPolicy::Drop)
        .unwrap();
    assert_eq!(dropped.view().indptr(), [0, 0, 0, 0, 0, 1]);
    assert_eq!(dropped.view().get(2, 4).unwrap(), count + 1);
    let overflow = CooMatrix::new(Shape::new(1, 1), vec![(0_u32, 0, u64::MAX), (0, 0, 1)]).unwrap();
    assert!(matches!(
        overflow.compress(Layout::Csr, DuplicatePolicy::Sum, ZeroPolicy::Drop),
        Err(Error::Overflow(_))
    ));
}

#[test]
fn layout_conversion_matches_dense_oracle_and_transpose_borrows() {
    let shape = Shape::new(3, 5);
    let csr = SparseMatrix::new(
        shape,
        Layout::Csr,
        vec![0_u32, 2, 2, 4],
        vec![0_u32, 3, 1, 4],
        vec![8_i32, 0, -2, 5],
    )
    .unwrap();
    let csc = csr.view().to_layout::<u64, u64>(Layout::Csc).unwrap();
    let dense = [[8, 0, 0, 0, 0], [0; 5], [0, -2, 0, 0, 5]];
    assert_eq!(csc.view().indptr(), [0, 1, 2, 2, 3, 4]);
    assert_eq!(csc.view().indices(), [0, 2, 0, 2]);
    let transposed = csc.view().transpose();
    assert_eq!(transposed.shape(), Shape::new(5, 3));
    assert!(std::ptr::eq(transposed.data(), csc.view().data()));
    for (row, row_values) in dense.iter().enumerate() {
        for (col, &expected) in row_values.iter().enumerate() {
            assert_eq!(csc.view().get(row as u64, col as u64).unwrap(), expected);
            assert_eq!(transposed.get(col as u64, row as u64).unwrap(), expected);
        }
    }
}

#[test]
fn large_minor_dimension_needs_no_large_buffer() {
    let col = u64::from(u32::MAX) + 7;
    let shape = Shape::new(2, col + 1);
    let indices = [col];
    let matrix = SparseView::new(shape, Layout::Csr, &[0_u64, 1, 1], &indices, &[17_u8]).unwrap();
    assert_eq!(matrix.get(0, col).unwrap(), 17);
    assert!(matches!(
        matrix.to_layout::<u32, u64>(Layout::Csr),
        Err(Error::Overflow(_))
    ));
    assert!(matrix.get(0, col + 1).is_err());
}

#[test]
fn blocks_keep_nonzero_based_offsets_and_yield_complete_segments() {
    use std::num::NonZeroUsize;
    let matrix = SparseMatrix::new(
        Shape::new(4, 4),
        Layout::Csc,
        vec![0_u32, 1, 1, 3, 4],
        vec![0_u32, 2, 3, 1],
        vec![3_u32, 4, 5, 6],
    )
    .unwrap();
    let mut blocks = matrix.view().blocks(NonZeroUsize::new(2).unwrap(), 2);
    let first = blocks.next().unwrap().unwrap();
    let second = blocks.next().unwrap().unwrap();
    let third = blocks.next().unwrap().unwrap();
    assert_eq!(first.major_range(), 0..2);
    assert_eq!(second.major_range(), 2..3);
    assert_eq!(second.indptr(), [1, 3]);
    assert_eq!(second.entry_base(), 1);
    assert_eq!(second.entries().collect::<Vec<_>>(), [(2, 2, 4), (3, 2, 5)]);
    assert_eq!(third.entries().collect::<Vec<_>>(), [(1, 3, 6)]);
    assert!(blocks.next().is_none());
    let mut too_small = matrix.view().blocks(NonZeroUsize::new(2).unwrap(), 1);
    assert!(too_small.next().unwrap().is_ok());
    assert!(matches!(
        too_small.next().unwrap(),
        Err(Error::LimitExceeded(_))
    ));
    assert!(too_small.next().is_none());
}
