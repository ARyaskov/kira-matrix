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

#[test]
fn parallel_grain_cli_override_preserves_compressed_axis_sums() {
    use std::{fs, process::Command};

    let temporary = tempfile::tempdir().unwrap();
    let matrix = temporary.path().join("workload.mtx");
    fs::write(
        &matrix,
        "%%MatrixMarket matrix coordinate integer general\n4 2 4\n1 2 3\n2 1 11\n3 1 17\n4 2 41\n",
    )
    .unwrap();
    let sum = |work: &str| {
        Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
            .args([
                "sum",
                "--axis",
                "rows",
                "--threads",
                "4",
                "--parallel-min-work",
                work,
                "--input",
            ])
            .arg(&matrix)
            .output()
            .unwrap()
    };
    let output = sum("1");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(output.stdout, b"3\n11\n17\n41\n");
    assert_eq!(sum("10000000").stdout, output.stdout);
    assert!(!sum("0").status.success());
}
