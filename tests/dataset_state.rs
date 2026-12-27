use kira_matrix::dataset::{
    LayerOperation, LayerProvenance, LayerSource, MeasurementUnit, ScaleEvidence,
};
use kira_matrix::{
    CooMatrix, DuplicatePolicy, Layout, MatrixLayer, MatrixState, Shape, SparseMatrix, Value,
    ZeroPolicy,
};

fn matrix<T: Value>(values: Vec<(u32, u32, T)>) -> SparseMatrix<T> {
    CooMatrix::new(Shape::new(2, 3), values)
        .unwrap()
        .compress(Layout::Csc, DuplicatePolicy::Reject, ZeroPolicy::Keep)
        .unwrap()
}

#[test]
fn layer_state_validation_checks_domains_without_rounding_integers() {
    for value in [-1.0, 1.5] {
        assert!(MatrixLayer::new(matrix(vec![(0, 0, value)]), MatrixState::Counts, None).is_err());
    }
    assert!(
        MatrixLayer::new(
            matrix(vec![(0, 0, -0.25_f32)]),
            MatrixState::FractionalCounts,
            None
        )
        .is_err()
    );
    assert!(MatrixLayer::new(matrix(vec![(0, 0, 2_u8)]), MatrixState::Binary, None).is_err());
    let provenance = LayerProvenance::unknown(LayerSource::default());
    assert!(
        MatrixLayer::new(
            matrix(vec![(0, 0, 1_u64)]),
            MatrixState::Counts,
            Some(provenance)
        )
        .is_err()
    );
    let counts = MatrixLayer::new(
        matrix(vec![(0, 0, 9_007_199_254_740_993_u64), (1, 0, 7)]),
        MatrixState::Counts,
        None,
    )
    .unwrap();
    assert_eq!(
        counts
            .aggregate_rows(&[1, 1], 3)
            .unwrap()
            .matrix()
            .view()
            .get(1, 0)
            .unwrap(),
        9_007_199_254_741_000,
    );
}

#[test]
fn state_transitions_record_source_and_parameters_and_reject_reapplication() {
    let provenance = LayerProvenance::declared(
        LayerSource {
            layer: Some("layers/weighted".to_owned()),
            ..LayerSource::default()
        },
        MatrixState::FractionalCounts,
        MeasurementUnit::WeightedCount,
        ScaleEvidence::Producer,
    )
    .unwrap();
    let raw = MatrixLayer::from_source(
        matrix(vec![(0, 0, 0.25_f64), (0, 1, 0.75), (1, 1, 0.25)]),
        provenance,
    )
    .unwrap();

    let normalized = raw.normalize_rows(4.0).unwrap();
    assert_eq!(normalized.state(), MatrixState::Normalized);
    assert_eq!(normalized.matrix().view().get(0, 1).unwrap(), 3.0);
    assert!(normalized.normalize_rows(4.0).is_err());
    assert!(normalized.aggregate_rows(&[0, 0], 1).is_err());

    let logged = normalized.log1p().unwrap();
    assert_eq!(logged.state(), MatrixState::LogTransformed);
    assert_eq!(logged.matrix().view().get(0, 1).unwrap(), 3.0_f64.ln_1p());
    assert!(logged.log1p().is_err());
    let binary = logged.binarize_nonzero().unwrap();
    assert_eq!(binary.state(), MatrixState::Binary);
    assert!(!binary.matrix().view().get(0, 2).unwrap());
    assert!(binary.matrix().view().get(0, 1).unwrap());
    let lineage = binary.provenance().unwrap();
    assert_eq!(lineage.source().layer.as_deref(), Some("layers/weighted"));
    assert_eq!(lineage.source_unit(), MeasurementUnit::WeightedCount);
    assert_eq!(lineage.current_state(), MatrixState::Binary);
    assert_eq!(
        lineage.history(),
        [
            LayerOperation::NormalizeRows {
                target_sum: 4.0,
                coverage_policy: kira_matrix::dataset::CoveragePolicy::RequireComplete,
            },
            LayerOperation::Log1p,
            LayerOperation::BinarizeNonzero,
        ]
    );
    let grouped = raw.aggregate_rows(&[0, 0], 1).unwrap();
    assert_eq!(grouped.state(), MatrixState::FractionalCounts);
    assert_eq!(grouped.matrix().view().get(0, 1).unwrap(), 1.0);
    assert_eq!(
        grouped.provenance().unwrap().history(),
        [LayerOperation::AggregateRows {
            groups: vec![0, 0],
            group_count: 1,
            coverage_policy: kira_matrix::dataset::CoveragePolicy::KeepPartial,
        },]
    );
}

#[test]
fn integer_counts_in_float_storage_are_grouped_exactly_or_rejected() {
    let large = 9_007_199_254_740_992_f64;
    let counts = MatrixLayer::new(
        matrix(vec![(0, 0, large), (1, 0, 1.0)]),
        MatrixState::Counts,
        None,
    )
    .unwrap();
    let exact = counts.aggregate_counts_rows(&[0, 0], 1).unwrap();
    assert_eq!(exact.state(), MatrixState::Counts);
    assert_eq!(
        exact.matrix().view().get(0, 0).unwrap(),
        9_007_199_254_740_993
    );
    assert!(counts.aggregate_rows(&[0, 0], 1).is_err());

    let masked = counts.with_missing(matrix(vec![(0, 0, true)])).unwrap();
    let exact = masked.aggregate_counts_rows(&[0, 0], 1).unwrap();
    assert_eq!(exact.masked().unwrap().get(0, 0).unwrap(), Some(1));
    assert_eq!(
        masked
            .aggregate_rows(&[0, 0], 1)
            .unwrap()
            .matrix()
            .view()
            .get(0, 0)
            .unwrap(),
        1.0
    );

    let too_wide = MatrixLayer::new(
        matrix(vec![(0, 0, 18_446_744_073_709_551_616.0_f64)]),
        MatrixState::Counts,
        None,
    );
    assert!(too_wide.is_err());
}

#[cfg(feature = "kira")]
#[test]
fn masked_table_count_parser_preserves_integer_tokens() {
    use kira_matrix::integration::masked_table_typed;
    let text = "gene\tcell-a\tcell-b\nG1\t9007199254740993\t\nG2\t0\t5\n";
    let table = masked_table_typed::<u64>(text, '\t', 4, MatrixState::Counts).unwrap();
    let view = table.masked_primary().unwrap();
    assert_eq!(view.get(0, 0).unwrap(), Some(9_007_199_254_740_993));
    assert_eq!(view.get(1, 0).unwrap(), None);
    assert_eq!(view.get(0, 1).unwrap(), Some(0));
    assert!(masked_table_typed::<f64>(text, '\t', 4, MatrixState::Counts).is_err());
    let fractional = "gene\tcell-a\tcell-b\nG1\t0.25\t\n";
    let table =
        masked_table_typed::<f64>(fractional, '\t', 2, MatrixState::FractionalCounts).unwrap();
    assert_eq!(
        table.masked_primary().unwrap().get(0, 0).unwrap(),
        Some(0.25)
    );
    assert!(masked_table_typed::<u64>(fractional, '\t', 2, MatrixState::Counts).is_err());
}
