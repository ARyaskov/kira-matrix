use kira_matrix::dataset::{LayerProvenance, LayerSource, MeasurementUnit, ScaleEvidence};
use kira_matrix::{
    CooMatrix, DuplicatePolicy, Layout, MatrixLayer, MatrixState, Shape, ZeroPolicy,
};

#[test]
fn integral_values_and_a_layer_name_do_not_establish_count_units() {
    let matrix = CooMatrix::new(Shape::new(1, 1), vec![(0_u32, 0, 1_u64)])
        .unwrap()
        .compress(Layout::Csr, DuplicatePolicy::Reject, ZeroPolicy::Drop)
        .unwrap();
    let source = LayerSource {
        layer: Some("layers/counts".to_owned()),
        ..LayerSource::default()
    };
    let layer = MatrixLayer::from_source(matrix, LayerProvenance::unknown(source.clone())).unwrap();
    assert_eq!(layer.state(), MatrixState::General);
    let provenance = layer.provenance().unwrap();
    assert_eq!(provenance.source(), &source);
    assert_eq!(provenance.source_unit(), MeasurementUnit::Unknown);
    assert_eq!(provenance.scale_evidence(), ScaleEvidence::Unspecified);
}

#[test]
fn expression_declarations_require_evidence_and_compatible_units() {
    for (state, unit, evidence) in [
        (
            MatrixState::Normalized,
            MeasurementUnit::Umi,
            ScaleEvidence::Producer,
        ),
        (
            MatrixState::Counts,
            MeasurementUnit::Read,
            ScaleEvidence::Unspecified,
        ),
    ] {
        assert!(LayerProvenance::declared(LayerSource::default(), state, unit, evidence).is_err());
    }
    let declared = LayerProvenance::declared(
        LayerSource::default(),
        MatrixState::FractionalCounts,
        MeasurementUnit::WeightedCount,
        ScaleEvidence::Producer,
    )
    .unwrap();
    assert_eq!(declared.source_state(), MatrixState::FractionalCounts);
    assert_eq!(declared.source_unit(), MeasurementUnit::WeightedCount);
}

#[cfg(feature = "kira")]
#[test]
fn scio_declared_weighted_counts_preserve_units_and_source_identity() {
    use kira_matrix::integration::kira_scio::{ExpressionScale, Reader};
    use std::fs;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("matrix.mtx");
    fs::write(
        &path,
        "%%MatrixMarket matrix coordinate real general\n1 1 1\n1 1 0.25\n",
    )
    .unwrap();
    let features = dir.path().join("features.tsv");
    let barcodes = dir.path().join("barcodes.tsv");
    fs::write(&features, "gene01\tGene 01\tGene Expression\n").unwrap();
    fs::write(&barcodes, "cell01\n").unwrap();

    let result = Reader::new(&path)
        .with_expression_scale(ExpressionScale::WeightedCounts)
        .read_typed::<f64>()
        .unwrap();
    let source = LayerProvenance::from(&result.metadata.provenance);
    assert_eq!(result.matrix.values(), [0.25]);
    assert_eq!(source.source_state(), MatrixState::FractionalCounts);
    assert_eq!(source.source_unit(), MeasurementUnit::WeightedCount);
    assert_eq!(source.scale_evidence(), ScaleEvidence::Caller);
    assert_eq!(source.source().path.as_ref(), Some(&path));
    assert_eq!(source.source().feature_path.as_ref(), Some(&features));
    assert_eq!(source.source().barcode_path.as_ref(), Some(&barcodes));
}
