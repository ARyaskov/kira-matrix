use kira_matrix_core::{Axis, Layout, Shape, SparseView};

#[test]
fn order_statistics_match_sorted_dense_values_with_implicit_and_explicit_zeros() {
    let matrix = SparseView::new(
        Shape::new(3, 8),
        Layout::Csr,
        &[0_u64, 5, 10, 10],
        &[0_u32, 1, 3, 5, 6, 0, 1, 3, 5, 6],
        &[4.0, -8.0, 0.0, 3.0, -2.0, -2.0, -3.0, -5.0, -1.0, -8.0],
    )
    .unwrap();
    let mut rows: [[f64; 8]; 3] = [
        [4.0, -8.0, 0.0, 0.0, 0.0, 3.0, -2.0, 0.0],
        [-2.0, -3.0, 0.0, -5.0, 0.0, -1.0, -8.0, 0.0],
        [0.0; 8],
    ];
    for row in &mut rows {
        row.sort_unstable_by(f64::total_cmp);
    }
    for step in 0..=70 {
        let q = f64::from(step) / 70.0;
        let position = q * 7.0;
        let low = position.floor() as usize;
        let high = position.ceil() as usize;
        let w = position.fract();
        let got = matrix.quantile(Axis::Rows, q).unwrap();
        for (got, expected) in got.into_iter().zip(rows) {
            let expected = expected[low] * (1.0 - w) + expected[high] * w;
            assert!((got.unwrap() - expected).abs() < 1e-12, "q={q}");
        }
    }

    let opposite = matrix.to_layout::<u32, u64>(Layout::Csc).unwrap();
    assert_eq!(
        opposite.view().quantile(Axis::Rows, 0.15).unwrap(),
        matrix.quantile(Axis::Rows, 0.15).unwrap()
    );
    assert_eq!(
        matrix.transpose().quantile(Axis::Columns, 0.5).unwrap(),
        matrix.quantile(Axis::Rows, 0.5).unwrap()
    );
}

#[test]
fn quantiles_reject_lossy_values_even_when_the_rank_is_an_implicit_zero() {
    let matrix = SparseView::new(
        Shape::new(1, 9),
        Layout::Csr,
        &[0_u64, 1],
        &[0_u32],
        &[(1_u64 << 53) + 1],
    )
    .unwrap();
    assert!(matrix.quantile(Axis::Rows, 0.5).is_err());
}
