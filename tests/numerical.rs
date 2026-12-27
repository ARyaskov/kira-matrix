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
    let a_csc = a.view().to_layout::<u32, u64>(Layout::Csc).unwrap();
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

#[test]
fn exact_casts_quantiles_and_fused_transforms_preserve_sparse_contracts() {
    let count = matrix(1, 2, vec![(0, 1, (1_u64 << 53) + 1)]);
    assert!(count.view().cast::<f64>().is_err());
    assert!(count.view().cast::<u32>().is_err());
    assert_eq!(
        count.view().cast::<i64>().unwrap().view().data(),
        [(1_i64 << 53) + 1]
    );
    let input = matrix(2, 6, vec![(0, 0, -5_i64), (0, 5, 7), (0, 3, 0), (1, 2, 4)]);
    assert_eq!(
        input.view().quantile(Axis::Rows, 0.5).unwrap(),
        [Some(0.0), Some(0.0)]
    );
    assert_eq!(
        input.view().quantile(Axis::Rows, 0.9).unwrap(),
        [Some(3.5), Some(2.0)]
    );
    assert_eq!(
        input.view().quantile(Axis::Columns, 0.5).unwrap()[2],
        Some(2.0)
    );
    let plan = kira_matrix::TransformPlan::new(vec![
        kira_matrix::Transform::Clip { min: 0.0, max: 4.0 },
        kira_matrix::Transform::Scale(4.0),
        kira_matrix::Transform::Sqrt,
    ])
    .unwrap();
    let out = plan.execute(input.view()).unwrap();
    assert_eq!(out.view().data(), [0.0, 0.0, 4.0, 4.0]);
    assert_eq!(out.view().nnz(), input.view().nnz());
}

#[test]
fn annotated_selection_reindexes_independent_patterns_and_missing_mask() {
    use kira_matrix::dataset::TypedMatrixLayer;
    use kira_matrix::{AnnotatedMatrix, AxisMetadata, MatrixLayer, MatrixState, MetadataColumn};
    use std::collections::BTreeMap;
    let ids = |values: &[&str]| values.iter().map(|value| (*value).to_owned()).collect();
    let obs = AxisMetadata::new(
        ids(&["s1", "s2"]),
        BTreeMap::from([(
            "sample".to_owned(),
            MetadataColumn::Text(vec![Some("control".to_owned()), None]),
        )]),
    )
    .unwrap();
    let var = AxisMetadata::new(ids(&["f1", "f2", "f3"]), BTreeMap::new()).unwrap();
    let missing = matrix(2, 3, vec![(1, 0, true)]);
    let primary =
        MatrixLayer::new(matrix(2, 3, vec![(0, 1, 3_u64)]), MatrixState::Counts, None).unwrap();
    let mut dataset = AnnotatedMatrix::new(primary, obs, var, Some(missing)).unwrap();
    dataset
        .insert_layer(
            "corrected".to_owned(),
            MatrixLayer::new(
                matrix(2, 3, vec![(0, 1, 4_u64), (1, 2, 9)]),
                MatrixState::Counts,
                None,
            )
            .unwrap(),
        )
        .unwrap();
    let selected = dataset.select(&[1, 0], &[2, 0], 4).unwrap();
    assert_eq!(selected.obs().ids(), ["s2", "s1"]);
    assert_eq!(selected.var().ids(), ["f3", "f1"]);
    assert_eq!(selected.primary().matrix().view().nnz(), 0);
    let TypedMatrixLayer::U64(corrected) = &selected.layers()["corrected"] else {
        panic!("integer layer type must survive selection");
    };
    assert_eq!(corrected.matrix().view().get(0, 0).unwrap(), 9);
    assert!(selected.missing().unwrap().view().get(0, 1).unwrap());
    assert_eq!(
        selected.obs().fields()["sample"],
        MetadataColumn::Text(vec![None, Some("control".to_owned())])
    );
    assert!(dataset.select(&[0, 0], &[2], 4).is_err());
}

#[test]
fn generated_sparse_products_match_an_independent_dense_oracle() {
    fn next(state: &mut u64) -> u64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        *state >> 32
    }
    fn from_dense<const R: usize, const C: usize>(dense: [[i32; C]; R]) -> SparseMatrix<i32> {
        let entries = dense
            .into_iter()
            .enumerate()
            .flat_map(|(row, values)| {
                values
                    .into_iter()
                    .enumerate()
                    .filter(|&(_, value)| value != 0)
                    .map(move |(col, value)| (row as u32, col as u32, value))
            })
            .collect();
        matrix(R as u64, C as u64, entries)
    }
    let mut seed = 173_u64;
    for _ in 0..100 {
        let mut small_value = || {
            let generated = next(&mut seed);
            if generated.is_multiple_of(3) {
                (generated % 7) as i32 - 3
            } else {
                0
            }
        };
        let dense_a: [[i32; 5]; 3] =
            std::array::from_fn(|_| std::array::from_fn(|_| small_value()));
        let dense_b: [[i32; 4]; 5] =
            std::array::from_fn(|_| std::array::from_fn(|_| small_value()));
        let left = from_dense(dense_a);
        let right = from_dense(dense_b);
        let limits = ProductLimits {
            output_entries: 12,
            row_candidates: 4,
            products: 60,
        };
        let product = spgemm(left.view(), right.view(), limits).unwrap();
        for (row, values) in dense_a.into_iter().enumerate() {
            for col in 0..4 {
                let expected: i64 = values
                    .into_iter()
                    .zip(dense_b)
                    .map(|(a, b)| i64::from(a) * i64::from(b[col as usize]))
                    .sum();
                assert_eq!(product.view().get(row as u64, col).unwrap(), expected);
            }
        }
    }
}

#[test]
fn moments_scale_accumulation_when_variance_fits_but_sum_of_squares_overflows() {
    for keep_zeros in [false, true] {
        let records = (0..100_u32)
            .filter_map(|col| {
                if col % 2 == 1 {
                    Some((0_u32, col, 1e154_f64))
                } else if keep_zeros {
                    Some((0, col, 0.0))
                } else {
                    None
                }
            })
            .collect();
        let matrix = kira_matrix::CooMatrix::new(kira_matrix::Shape::new(1, 100), records)
            .unwrap()
            .compress(
                kira_matrix::Layout::Csr,
                kira_matrix::DuplicatePolicy::Reject,
                kira_matrix::ZeroPolicy::Keep,
            )
            .unwrap();
        for ddof in [0, 1] {
            let per_row = matrix
                .view()
                .moments(kira_matrix::Axis::Rows, ddof)
                .unwrap();
            let result = per_row[0];
            let expected = 2.5e307 * (100.0 / (100 - ddof) as f64);
            assert_eq!(result.count, 100);
            assert_eq!(result.nonzero, 50);
            assert_eq!(result.stored, if keep_zeros { 100 } else { 50 });
            assert!((result.mean.unwrap() / 5e153 - 1.0).abs() < 1e-14);
            assert!((result.variance.unwrap() / expected - 1.0).abs() < 1e-14);
        }
    }
}

#[test]
fn moments_distinguish_undefined_from_unrepresentable_variance() {
    let matrix = kira_matrix::CooMatrix::new(
        kira_matrix::Shape::new(1, 2),
        vec![(0_u32, 0, f64::MAX), (0, 1, -f64::MAX)],
    )
    .unwrap()
    .compress(
        kira_matrix::Layout::Csc,
        kira_matrix::DuplicatePolicy::Reject,
        kira_matrix::ZeroPolicy::Keep,
    )
    .unwrap();
    let without_variance = matrix.view().moments(kira_matrix::Axis::Rows, 2).unwrap();
    assert_eq!(without_variance[0].mean, Some(0.0));
    assert_eq!(without_variance[0].variance, None);
    assert!(matrix.view().moments(kira_matrix::Axis::Rows, 0).is_err());
}
