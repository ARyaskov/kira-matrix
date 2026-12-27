use kira_matrix::dataset::CoveragePolicy;
use kira_matrix::dataset::MaskedMatrixView;
use kira_matrix::{
    AnnotatedMatrix, Axis, AxisMetadata, CooMatrix, DuplicatePolicy, Layout, MatrixLayer,
    MatrixState, Shape, SparseMatrix, Value, ZeroPolicy,
};

fn matrix<T: Value>(shape: Shape, layout: Layout, values: Vec<(u32, u32, T)>) -> SparseMatrix<T> {
    CooMatrix::new(shape, values)
        .unwrap()
        .compress(layout, DuplicatePolicy::Reject, ZeroPolicy::Keep)
        .unwrap()
}

#[test]
fn annotated_reductions_distinguish_missing_from_measured_zeros() {
    let shape = Shape::new(3, 3);
    let input = matrix(
        shape,
        Layout::Csr,
        vec![(0, 0, 4_u32), (0, 1, 100), (2, 1, 8), (2, 2, 0)],
    );
    let axes = |ids: [&str; 3]| {
        AxisMetadata::new(
            ids.into_iter().map(str::to_owned).collect(),
            Default::default(),
        )
        .unwrap()
    };
    let mask = matrix(
        shape,
        Layout::Csc,
        vec![
            (0, 1, true),
            (1, 0, true),
            (1, 1, true),
            (1, 2, true),
            (2, 0, false),
        ],
    );
    let dataset = AnnotatedMatrix::new(
        MatrixLayer::new(input, MatrixState::Counts, None).unwrap(),
        axes(["A", "B", "C"]),
        axes(["x", "y", "z"]),
        Some(mask),
    )
    .unwrap();
    let view = dataset.masked_primary().unwrap();
    assert_eq!(view.get(0, 1).unwrap(), None);
    assert_eq!(view.get(0, 2).unwrap(), Some(0));
    assert_eq!(view.get(2, 2).unwrap(), Some(0));
    assert_eq!(view.sums(Axis::Rows).unwrap(), [Some(4), None, Some(8)]);
    assert_eq!(
        view.sums(Axis::Columns).unwrap(),
        [Some(4), Some(8), Some(0)]
    );
    assert_eq!(
        view.detection_fractions_with_policy(Axis::Rows, CoveragePolicy::KeepPartial)
            .unwrap(),
        [Some(0.5), None, Some(1.0 / 3.0)]
    );
    assert_eq!(
        view.fraction_in_features_with_policy(&[true, false, false], CoveragePolicy::KeepPartial)
            .unwrap(),
        [Some(1.0), None, Some(0.0)]
    );
    let rows = view
        .moments_with_policy(Axis::Rows, 1, CoveragePolicy::KeepPartial)
        .unwrap();
    assert_eq!(
        (
            rows[0].count,
            rows[0].stored,
            rows[0].mean,
            rows[0].variance
        ),
        (2, 1, Some(2.0), Some(8.0))
    );
    assert_eq!(
        (rows[1].count, rows[1].mean, rows[1].variance),
        (0, None, None)
    );
    assert_eq!(
        (rows[2].count, rows[2].stored, rows[2].min),
        (3, 2, Some(0.0))
    );

    let selected = dataset.select(&[2, 1, 0], &[1, 2], 12).unwrap();
    assert_eq!(selected.obs().ids(), ["C", "B", "A"]);
    assert_eq!(selected.var().ids(), ["y", "z"]);
    assert_eq!(
        selected.masked_primary().unwrap().sums(Axis::Rows).unwrap(),
        [Some(8), None, Some(0)]
    );
}

#[test]
fn grouped_sums_preserve_exact_counts_and_distinguish_empty_groups() {
    let shape = Shape::new(4, 3);
    let large_count = 9_007_199_254_740_993_u64;
    let input = matrix(
        shape,
        Layout::Csc,
        vec![(0, 0, large_count), (1, 0, 17), (3, 1, 13)],
    );
    let mask = matrix(
        shape,
        Layout::Csr,
        vec![(0, 1, true), (1, 0, true), (1, 1, true), (2, 1, true)],
    );
    let grouped = MaskedMatrixView::new(input.view(), Some(mask.view()))
        .unwrap()
        .group_rows(&[1, 1, 1, 2], 3)
        .unwrap();
    assert_eq!(grouped.shape(), Shape::new(3, 3));
    assert_eq!(grouped.get(0, 0).unwrap(), None);
    assert_eq!(grouped.get(1, 0).unwrap(), Some(large_count));
    assert_eq!(grouped.observed_count(1, 0).unwrap(), 2);
    assert_eq!(grouped.get(1, 1).unwrap(), None);
    assert_eq!(grouped.get(1, 2).unwrap(), Some(0));
    assert_eq!(grouped.get(2, 1).unwrap(), Some(13));
    assert!(grouped.get(3, 1).is_err());

    let unmasked = MaskedMatrixView::new(input.view(), None)
        .unwrap()
        .group_rows(&[1, 1, 1, 2], 3)
        .unwrap();
    assert_eq!(unmasked.get(1, 0).unwrap(), Some(large_count + 17));
    assert_eq!(unmasked.get(1, 1).unwrap(), Some(0));
    assert_eq!(unmasked.get(0, 0).unwrap(), None);
}

#[test]
fn concentration_fractions_reject_measured_negative_values() {
    let shape = Shape::new(1, 3);
    let input = matrix(shape, Layout::Csc, vec![(0, 0, -1.0), (0, 1, 3.0)]);
    let view = MaskedMatrixView::new(input.view(), None).unwrap();
    assert!(view.fraction_in_features(&[false, true, false]).is_err());
    let mask = matrix(shape, Layout::Csr, vec![(0, 0, true)]);
    let view = MaskedMatrixView::new(input.view(), Some(mask.view())).unwrap();
    assert_eq!(
        view.fraction_in_features_with_policy(&[false, true, false], CoveragePolicy::KeepPartial)
            .unwrap(),
        [Some(1.0)]
    );
    let mask = matrix(Shape::new(2, 3), Layout::Csr, vec![(0, 0, true)]);
    assert!(MaskedMatrixView::new(input.view(), Some(mask.view())).is_err());
}

#[test]
fn layer_operations_preserve_mask_and_ignore_hidden_values() {
    let shape = Shape::new(3, 2);
    let values = matrix(
        shape,
        Layout::Csr,
        vec![(0, 0, 4_u32), (0, 1, 100), (1, 0, 77), (1, 1, 55)],
    );
    let missing = matrix(
        shape,
        Layout::Csc,
        vec![(0, 1, true), (1, 0, true), (1, 1, true), (2, 0, false)],
    );
    let ids = |names: &[&str]| {
        AxisMetadata::new(
            names.iter().map(|s| s.to_string()).collect(),
            Default::default(),
        )
        .unwrap()
    };
    let mut dataset = AnnotatedMatrix::new(
        MatrixLayer::new(values, MatrixState::Counts, None).unwrap(),
        ids(&["a", "b", "c"]),
        ids(&["x", "y"]),
        Some(missing),
    )
    .unwrap();
    let named = MatrixLayer::new(
        matrix(shape, Layout::Csc, vec![(0, 0, 7.0_f64), (0, 1, 9.0)]),
        MatrixState::FractionalCounts,
        None,
    )
    .unwrap()
    .with_missing(matrix(shape, Layout::Csr, vec![(0, 0, true)]))
    .unwrap();
    dataset.insert_layer("weighted".into(), named).unwrap();

    let raw = dataset.primary();
    assert!(raw.complete_view().is_err());
    let binary = raw.binarize_nonzero().unwrap();
    assert_eq!(binary.masked().unwrap().get(0, 0).unwrap(), Some(true));
    assert_eq!(binary.masked().unwrap().get(0, 1).unwrap(), None);
    assert_eq!(binary.masked().unwrap().get(2, 0).unwrap(), Some(false));

    let grouped = dataset
        .aggregate_primary_rows(&[0, 1, 0], ids(&["g0", "g1"]))
        .unwrap();
    assert_eq!(grouped.obs().ids(), ["g0", "g1"]);
    let view = grouped.masked_primary().unwrap();
    assert_eq!(view.get(0, 0).unwrap(), Some(4));
    assert_eq!(view.get(0, 1).unwrap(), Some(0));
    assert_eq!(view.get(1, 0).unwrap(), None);
    assert_eq!(view.get(1, 1).unwrap(), None);

    let selected = dataset.select(&[2, 1, 0], &[1, 0], 20).unwrap();
    let normalized = selected
        .normalize_rows_with_policy(104.0, CoveragePolicy::KeepPartial)
        .unwrap();
    assert_eq!(normalized.obs().ids(), ["c", "b", "a"]);
    let view = normalized.masked_primary().unwrap();
    assert_eq!(
        view.sums(Axis::Rows).unwrap(),
        [Some(0.0), None, Some(104.0)]
    );
    assert_eq!(view.get(2, 0).unwrap(), None);
    assert_eq!(view.get(2, 1).unwrap(), Some(104.0));
    let logged = normalized.log1p().unwrap();
    let view = logged.masked_primary().unwrap();
    assert_eq!(view.get(2, 0).unwrap(), None);
    assert_eq!(view.get(2, 1).unwrap(), Some(104.0_f64.ln_1p()));

    use kira_matrix::dataset::TypedMatrixLayer;
    let TypedMatrixLayer::F64(weighted) = &logged.layers()["weighted"] else {
        panic!("weighted layer type changed");
    };
    assert_eq!(weighted.masked().unwrap().get(2, 0).unwrap(), Some(9.0));
    assert_eq!(weighted.masked().unwrap().get(2, 1).unwrap(), None);
}

#[test]
fn all_observed_layer_can_supply_complete_view() {
    let shape = Shape::new(1, 2);
    let complete = MatrixLayer::new(
        matrix(shape, Layout::Csc, vec![(0, 1, 3_u32)]),
        MatrixState::Counts,
        None,
    )
    .unwrap()
    .with_missing(matrix(shape, Layout::Csc, vec![(0, 1, false)]))
    .unwrap();
    assert_eq!(complete.complete_view().unwrap().get(0, 1).unwrap(), 3);
}

#[test]
fn compressed_grouping_merges_masks_across_layouts() {
    let shape = Shape::new(3, 4);
    for value_layout in [Layout::Csr, Layout::Csc] {
        for mask_layout in [Layout::Csr, Layout::Csc] {
            let values = matrix(
                shape,
                value_layout,
                vec![(0, 0, 4_u32), (0, 2, 40), (0, 3, 22), (1, 0, 8), (2, 0, 1)],
            );
            let mask = matrix(
                shape,
                mask_layout,
                vec![
                    (0, 0, true),
                    (0, 1, true),
                    (0, 2, false),
                    (1, 3, true),
                    (2, 3, true),
                ],
            );
            let view = MaskedMatrixView::new(values.view(), Some(mask.view())).unwrap();
            let grouped = view.group_rows(&[1, 1, 0], 3).unwrap();
            assert_eq!(grouped.get(1, 0).unwrap(), Some(8));
            assert_eq!(grouped.observed_count(1, 0).unwrap(), 1);
            assert_eq!(grouped.get(1, 2).unwrap(), Some(40));
            assert_eq!(grouped.observed_count(1, 2).unwrap(), 2);
            assert_eq!(grouped.get(1, 3).unwrap(), Some(22));
            assert_eq!(grouped.get(0, 3).unwrap(), None);
            assert_eq!(grouped.get(2, 0).unwrap(), None);
        }
    }
}

#[test]
fn layer_coverage_survives_regroup_selection_and_transforms() {
    let shape = Shape::new(3, 3);
    let layer = MatrixLayer::new(
        matrix(
            shape,
            Layout::Csc,
            vec![(0, 0, 9_u64), (1, 0, 7), (2, 1, 5)],
        ),
        MatrixState::Counts,
        None,
    )
    .unwrap()
    .with_missing(matrix(
        shape,
        Layout::Csr,
        vec![(0, 0, true), (0, 2, true), (1, 2, true), (2, 2, true)],
    ))
    .unwrap();
    let annotations = |names: &[&str]| {
        AxisMetadata::new(
            names.iter().map(|name| (*name).to_owned()).collect(),
            Default::default(),
        )
        .unwrap()
    };
    let data = AnnotatedMatrix::new(
        layer,
        annotations(&["cell-a", "cell-b", "cell-c"]),
        annotations(&["gene-a", "gene-b", "gene-c"]),
        None,
    )
    .unwrap();
    let grouped = data
        .aggregate_primary_counts_rows(&[1, 1, 0], annotations(&["control", "case", "empty"]))
        .unwrap();
    let coverage = grouped.primary().coverage().unwrap();
    assert_eq!(coverage.group_sizes(), [1, 2, 0]);
    assert_eq!(coverage.observed_count(1, 0).unwrap(), 1);
    assert_eq!(coverage.observed_count(1, 1).unwrap(), 2);
    assert_eq!(coverage.observed_count(1, 2).unwrap(), 0);
    assert_eq!(coverage.observed_count(2, 0).unwrap(), 0);
    assert_eq!(coverage.missing_counts().view().nnz(), 3);
    assert_eq!(
        grouped.masked_primary().unwrap().get(1, 0).unwrap(),
        Some(7)
    );
    assert_eq!(grouped.masked_primary().unwrap().get(2, 2).unwrap(), None);
    assert_eq!(
        grouped
            .masked_primary()
            .unwrap()
            .sums(Axis::Columns)
            .unwrap(),
        [Some(7), Some(5), None],
    );

    let regrouped = grouped
        .aggregate_primary_counts_rows(&[0, 0, 0], annotations(&["all"]))
        .unwrap();
    let coverage = regrouped.primary().coverage().unwrap();
    assert_eq!(coverage.group_sizes(), [3]);
    assert_eq!(coverage.observed_count(0, 0).unwrap(), 2);
    assert_eq!(coverage.observed_count(0, 2).unwrap(), 0);

    assert!(grouped.select(&[1, 2], &[0, 1], 1).is_err());
    let selected = grouped.select(&[2, 1], &[1, 0], 2).unwrap();
    assert!(selected.primary().complete_view().is_err());
    let normalized = selected
        .normalize_rows_with_policy(14.0, CoveragePolicy::KeepPartial)
        .unwrap();
    assert_eq!(
        normalized.masked_primary().unwrap().get(0, 1).unwrap(),
        None
    );
    assert_eq!(
        normalized.masked_primary().unwrap().get(1, 1).unwrap(),
        Some(14.0)
    );
    let logged = normalized.log1p().unwrap();
    let binary = logged.primary().binarize_nonzero().unwrap();
    assert_eq!(binary.coverage().unwrap().group_sizes(), [0, 2]);
    assert_eq!(binary.coverage().unwrap().observed_count(1, 0).unwrap(), 2);
    assert_eq!(binary.coverage().unwrap().observed_count(1, 1).unwrap(), 1);
}

#[test]
fn group_coverage_policies_apply_to_empty_and_partial_groups() {
    let shape = Shape::new(2, 1);
    let raw = || {
        MatrixLayer::new(
            matrix(shape, Layout::Csr, vec![(0, 0, 100_u64), (1, 0, 3)]),
            MatrixState::Counts,
            None,
        )
        .unwrap()
    };
    let layer = raw()
        .with_missing(matrix(shape, Layout::Csc, vec![(0, 0, true)]))
        .unwrap();
    let partial = layer.aggregate_counts_rows(&[0, 0], 1).unwrap();
    assert!(partial.masked().unwrap().has_missing());
    assert!(partial.complete_view().is_err());
    assert!(
        layer
            .aggregate_counts_rows_with_policy(&[0, 0], 1, CoveragePolicy::RequireComplete)
            .is_err()
    );

    let minimum = |min_observed_fraction| CoveragePolicy::RequireMinimum {
        min_observed_count: 1,
        min_observed_fraction,
    };
    assert!(
        layer
            .aggregate_counts_rows_with_policy(&[0, 0], 1, minimum(0.5))
            .is_ok()
    );
    for fraction in [0.51, f64::NAN, -0.25, 1.1] {
        assert!(
            layer
                .aggregate_counts_rows_with_policy(&[0, 0], 1, minimum(fraction))
                .is_err()
        );
    }
    assert!(
        raw()
            .aggregate_counts_rows_with_policy(&[0, 0], 2, minimum(0.0))
            .is_err()
    );

    let empty = raw().aggregate_counts_rows(&[0, 0], 2).unwrap();
    assert!(empty.masked().unwrap().has_missing());
    assert_eq!(empty.masked().unwrap().get(1, 0).unwrap(), None);
    assert!(
        raw()
            .aggregate_counts_rows_with_policy(&[0, 0], 2, CoveragePolicy::RequireComplete)
            .is_err()
    );
    let dropped = layer
        .aggregate_counts_rows_with_policy(&[0, 0], 2, CoveragePolicy::DropCoverage)
        .unwrap();
    assert!(dropped.coverage().is_none());
    assert!(dropped.complete_view().is_ok());
    assert_eq!(dropped.masked().unwrap().get(0, 0).unwrap(), Some(3));
    assert_eq!(dropped.masked().unwrap().get(1, 0).unwrap(), Some(0));
}

#[test]
fn mask_filter_merges_long_sparse_segments_in_both_layouts() {
    let shape = Shape::new(3, 8192);
    let source: Vec<_> = (0..8192)
        .step_by(2)
        .map(|col| (1, col, if col % 5 == 0 { 0_u32 } else { col + 1 }))
        .collect();
    let flags: Vec<_> = (0..8192)
        .step_by(3)
        .map(|col| (1, col, col % 4 != 0))
        .collect();
    let expected: Vec<_> = source
        .iter()
        .copied()
        .filter(|&(_, col, _)| col % 3 != 0 || col % 4 == 0)
        .collect();
    let expected_sum: u64 = expected.iter().map(|&(_, _, value)| u64::from(value)).sum();
    for layout in [Layout::Csr, Layout::Csc] {
        let values = matrix(shape, layout, source.clone());
        for mask_layout in [Layout::Csr, Layout::Csc] {
            let mask = matrix(shape, mask_layout, flags.clone());
            let filtered = values.view().exclude_mask(mask.view()).unwrap();
            assert_eq!(filtered.view().layout(), layout);
            assert_eq!(filtered.view().nnz(), expected.len());
            assert!(
                filtered
                    .view()
                    .entries()
                    .eq(expected.iter().map(|&(row, col, value)| (
                        u64::from(row),
                        u64::from(col),
                        value
                    )))
            );
            let measured = MaskedMatrixView::new(values.view(), Some(mask.view())).unwrap();
            assert_eq!(
                measured.sums(Axis::Rows).unwrap(),
                [Some(0), Some(expected_sum), Some(0)]
            );
            assert!(measured.get(1, 3).unwrap().is_none());
            assert_eq!(measured.get(0, 3).unwrap(), Some(0));
        }
    }
}

#[test]
fn partial_coverage_requires_a_reduction_policy() {
    let shape = Shape::new(2, 3);
    let counts = matrix(
        shape,
        Layout::Csr,
        vec![(0, 0, 10u64), (0, 1, 10), (1, 0, 10)],
    );
    let counts = MatrixLayer::new(counts, MatrixState::Counts, None)
        .unwrap()
        .with_missing(matrix(
            shape,
            Layout::Csc,
            vec![(1, 1, true), (0, 2, true), (1, 2, true)],
        ))
        .unwrap();
    let grouped = counts.aggregate_counts_rows(&[0, 0], 1).unwrap();
    let view = grouped.masked().unwrap();

    assert!(view.has_incomplete_coverage());
    assert!(grouped.normalize_rows(30.0).is_err());
    assert!(view.detection_fractions(Axis::Rows).is_err());
    assert!(view.moments(Axis::Rows, 0).is_err());
    assert!(view.fraction_in_features(&[false, true, false]).is_err());

    let observed = CoveragePolicy::KeepPartial;
    let imputed = CoveragePolicy::DropCoverage;
    assert_eq!(
        view.detection_fractions_with_policy(Axis::Rows, observed)
            .unwrap(),
        [Some(1.0)]
    );
    assert_eq!(
        view.detection_fractions_with_policy(Axis::Rows, imputed)
            .unwrap(),
        [Some(2.0 / 3.0)]
    );
    assert_eq!(
        view.fraction_in_features_with_policy(&[false, true, false], observed)
            .unwrap(),
        [Some(1.0 / 3.0)]
    );
    let normalized = grouped.normalize_rows_with_policy(30.0, observed).unwrap();
    assert_eq!(normalized.masked().unwrap().get(0, 1).unwrap(), Some(10.0));
    assert_eq!(
        normalized.coverage().unwrap().observed_count(0, 1).unwrap(),
        1
    );
    assert_eq!(normalized.masked().unwrap().get(0, 2).unwrap(), None);
    let imputed = grouped.normalize_rows_with_policy(30.0, imputed).unwrap();
    assert!(imputed.coverage().is_none());
    assert_eq!(imputed.complete_view().unwrap().get(0, 2).unwrap(), 0.0);

    let minimum = CoveragePolicy::RequireMinimum {
        min_observed_count: 1,
        min_observed_fraction: 0.5,
    };
    assert!(grouped.normalize_rows_with_policy(30.0, minimum).is_err());

    let complete = MatrixLayer::new(
        matrix(
            Shape::new(2, 2),
            Layout::Csr,
            vec![(0, 0, 10u64), (0, 1, 10), (1, 0, 10)],
        ),
        MatrixState::Counts,
        None,
    )
    .unwrap()
    .aggregate_counts_rows(&[0, 0], 1)
    .unwrap();
    let normalized = complete.normalize_rows(30.0).unwrap();
    assert_eq!(normalized.complete_view().unwrap().get(0, 1).unwrap(), 10.0);
}
