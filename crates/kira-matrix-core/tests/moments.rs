use kira_matrix_core::{Axis, Layout, Shape, SparseView, support::Running};

#[test]
fn variance_preserves_small_differences_between_large_values() {
    let high = 1_u64 << 53;
    for values in [[high - 1, high], [high, high - 1]] {
        let matrix = SparseView::new(
            Shape::new(1, 2),
            Layout::Csr,
            &[0_u64, 2],
            &[0_u32, 1],
            &values,
        )
        .unwrap();
        let result = matrix.moments(Axis::Rows, 1).unwrap();
        assert_eq!(result[0].variance, Some(0.5));

        let mut streamed = Running::default();
        for value in values {
            streamed.observe(value as f64);
        }
        assert_eq!(streamed.finish(2, 1).unwrap(), result[0]);
    }
}

#[test]
fn shifted_moments_include_implicit_zeros() {
    let matrix = SparseView::new(
        Shape::new(3, 2),
        Layout::Csc,
        &[0_u64, 2, 2],
        &[0_u32, 2],
        &[3.0, 6.0],
    )
    .unwrap();
    let result = matrix.moments(Axis::Columns, 1).unwrap();
    assert_eq!(result[0].mean, Some(3.0));
    assert_eq!(result[0].variance, Some(9.0));
    assert_eq!(result[0].min, Some(0.0));
    assert_eq!(result[0].nonzero, 2);
    assert_eq!(result[1].mean, Some(0.0));
    assert_eq!(result[1].variance, Some(0.0));
}
