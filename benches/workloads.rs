use std::{hint::black_box, time::Instant};

use kira_matrix::dataset::MaskedMatrixView;
use kira_matrix::{
    Axis, CooMatrix, DuplicatePolicy, Elementwise, Layout, ProductLimits, Shape, ZeroPolicy,
    elementwise, matvec, spgemm, spmm,
};

fn measure<T>(operation: &str, kernel: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let value = black_box(kernel());
    println!("{operation}\t{:.6}", start.elapsed().as_secs_f64());
    value
}

fn main() {
    let side = std::env::var("KIRA_MATRIX_BENCH_SIDE").map_or(128, |size| {
        size.parse::<u32>().expect("integer benchmark dimension")
    });
    assert!(side >= 8);
    let width = 8_u32;
    let entries = (0..side)
        .flat_map(|row| {
            (0..width)
                .rev()
                .map(move |k| (row, (row + k) % side, k + 1))
        })
        .collect();
    let nnz = u64::from(side) * u64::from(width);
    println!("rows\t{side}\ncolumns\t{side}\nentries\t{nnz}\noperation\tseconds");
    let matrix = measure("construct_csr", || {
        CooMatrix::new(Shape::new(u64::from(side), u64::from(side)), entries)
            .unwrap()
            .compress(Layout::Csr, DuplicatePolicy::Reject, ZeroPolicy::Keep)
            .unwrap()
    });
    let view = matrix.view();
    assert_eq!(view.count_nonzero() as u64, nnz);
    let sum = measure("row_sum", || view.sums(Axis::Rows).unwrap());
    assert!(sum.iter().all(|&value| value == 36));
    let csc = measure("csr_to_csc", || {
        view.to_layout::<u32, u64>(Layout::Csc).unwrap()
    });
    assert_eq!(csc.view().get(0, 7).unwrap(), 8);
    assert_eq!(csc.view().get(u64::from(side) - 1, 0).unwrap(), 2);
    let dense_vec = vec![1_u64; side as usize];
    let weighted = measure("spmv", || matvec(view, &dense_vec).unwrap());
    assert_eq!(weighted, sum);
    let rhs = vec![2.0; side as usize * 16];
    let dense = measure("spmm_16", || spmm(view, &rhs, 16, rhs.len()).unwrap());
    assert!(dense.iter().all(|&value| value == 72.0));
    let limit = ProductLimits {
        output_entries: side as usize * 15,
        row_candidates: 15,
        products: u64::from(side) * 64,
    };
    let product = measure("spgemm", || spgemm(view, view, limit).unwrap());
    assert_eq!(
        product.view().nnz(),
        side as usize * (side as usize).min(15)
    );
    assert_eq!(product.view().sum().unwrap(), u64::from(side) * 36 * 36);
    let rhs_wide = view.cast::<u64>().unwrap();
    let add_widened = measure("add_native_left", || {
        elementwise(view, rhs_wide.view(), Elementwise::Add, ZeroPolicy::Drop).unwrap()
    });
    let add_precast = measure("add_precast_left", || {
        let lhs_wide = view.cast::<u64>().unwrap();
        elementwise(
            lhs_wide.view(),
            rhs_wide.view(),
            Elementwise::Add,
            ZeroPolicy::Drop,
        )
        .unwrap()
    });
    assert_eq!(add_widened.view().data(), add_precast.view().data());
    assert_eq!(add_widened.view().sum().unwrap(), u64::from(side) * 72);

    let groups = vec![0_u64; side as usize];
    let benchmark = |label, missing_count| {
        let mask = CooMatrix::new(
            view.shape(),
            (0..side)
                .flat_map(|row| (0..width).map(move |k| (row, (row + k) % side, true)))
                .take(missing_count)
                .collect(),
        )
        .unwrap()
        .compress(Layout::Csc, DuplicatePolicy::Reject, ZeroPolicy::Drop)
        .unwrap();
        let masked = MaskedMatrixView::new(view, Some(mask.view())).unwrap();
        let result = measure(label, || masked.group_rows(&groups, 1).unwrap());
        let actual: u64 = (0..u64::from(side))
            .map(|col| result.get(0, col).unwrap().unwrap_or(0))
            .sum();
        let excluded: u64 = (0..missing_count)
            .map(|i| i as u64 % u64::from(width) + 1)
            .sum();
        assert_eq!(actual, u64::from(side) * 36 - excluded);
    };
    benchmark("group_no_missing", 0);
    benchmark("group_one_missing", 1);
    benchmark("group_missing_0_1_pct", (nnz / 1000) as usize);
    benchmark("group_missing_1_pct", (nnz / 100) as usize);
    benchmark("group_missing_10_pct", (nnz / 10) as usize);
    parallel_workloads(side);
}

fn parallel_workloads(side: u32) {
    use kira_matrix::{SparseMatrix, spmm_parallel};
    use std::num::NonZeroUsize;

    let rows = side as usize;
    let panel_width = 16;
    let right = vec![2.0; rows * panel_width];
    for skewed in [false, true] {
        let mut offsets = vec![0_u64];
        let mut indices = Vec::new();
        let mut values = Vec::new();
        let widths: Vec<_> = (0..side)
            .map(|row| {
                if skewed {
                    if row < side / 8 { side.min(256) } else { 1 }
                } else {
                    8
                }
            })
            .collect();
        for &row_width in &widths {
            for index in 0..row_width {
                indices.push(index);
                values.push(1_u32);
            }
            offsets.push(values.len() as u64);
        }
        let matrix = SparseMatrix::new(
            Shape::new(u64::from(side), u64::from(side)),
            Layout::Csr,
            offsets,
            indices,
            values,
        )
        .unwrap();
        for requested in [1, 4] {
            let workers = NonZeroUsize::new(requested).unwrap();
            let distribution = if skewed { "skewed" } else { "uniform" };
            let sums = measure(&format!("sums_{distribution}_{requested}"), || {
                matrix.view().sums_parallel(Axis::Rows, workers).unwrap()
            });
            assert!(
                sums.iter()
                    .copied()
                    .eq(widths.iter().copied().map(u64::from))
            );
            let product = measure(&format!("spmm_{distribution}_{requested}"), || {
                spmm_parallel(matrix.view(), &right, panel_width, right.len(), workers).unwrap()
            });
            assert!(
                product
                    .chunks_exact(panel_width)
                    .zip(&widths)
                    .all(|(row, &n)| { row.iter().all(|&value| value == 2.0 * f64::from(n)) })
            );
        }
    }
}
