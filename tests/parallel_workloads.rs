use std::num::NonZeroUsize;

use kira_matrix::{Axis, Layout, Shape, SparseMatrix, spmm_parallel};

#[test]
fn skewed_segments_produce_exact_parallel_reductions_and_panels() {
    let rows = 2048_u64;
    let cols = 1024_u32;
    let mut offsets = vec![0_u64];
    let mut indices = Vec::new();
    let mut values = Vec::new();
    let mut expected_rows = Vec::new();
    for row in 0..rows {
        let count = if row < 128 {
            cols
        } else if row == rows - 1 {
            1
        } else {
            0
        };
        let value = 1 + (row % 4) as u32;
        indices.extend(0..count);
        values.extend(std::iter::repeat_n(value, count as usize));
        offsets.push(values.len() as u64);
        expected_rows.push(u64::from(count) * u64::from(value));
    }
    let matrix = SparseMatrix::new(
        Shape::new(rows, u64::from(cols)),
        Layout::Csr,
        offsets,
        indices,
        values,
    )
    .unwrap();
    let panel_cols = 8;
    let panel: Vec<_> = (0..(cols as usize) * panel_cols)
        .map(|i| f64::from(i as u32 % panel_cols as u32))
        .collect();
    let output_limit = rows as usize * panel_cols;
    for requested in [1, 4] {
        let workers = NonZeroUsize::new(requested).unwrap();
        let sums = matrix.view().sums_parallel(Axis::Rows, workers).unwrap();
        assert_eq!(sums, expected_rows);
        let product =
            spmm_parallel(matrix.view(), &panel, panel_cols, output_limit, workers).unwrap();
        for (segment, expected_sum) in product.chunks_exact(panel_cols).zip(&expected_rows) {
            for (column, &actual) in segment.iter().enumerate() {
                assert_eq!(actual, *expected_sum as f64 * column as f64);
            }
        }
    }
}
