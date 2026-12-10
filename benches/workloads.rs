use std::{hint::black_box, time::Instant};

use kira_matrix::{
    Axis, CooMatrix, DuplicatePolicy, Layout, ProductLimits, Shape, ZeroPolicy, matvec, spgemm,
    spmm,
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
}
