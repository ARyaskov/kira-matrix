use kira_matrix::dataset::TypedMatrixLayer;
use kira_matrix::{
    AnnotatedMatrix, AxisMetadata, CooMatrix, DuplicatePolicy, Layout, MatrixLayer, MatrixState,
    Shape, SparseMatrix, Value, ZeroPolicy,
};

fn matrix<T: Value>(shape: Shape, values: Vec<(u32, u32, T)>) -> SparseMatrix<T> {
    CooMatrix::new(shape, values)
        .unwrap()
        .compress(Layout::Csr, DuplicatePolicy::Reject, ZeroPolicy::Keep)
        .unwrap()
}

#[test]
fn selection_preserves_mixed_layer_types_and_independent_patterns() {
    let shape = Shape::new(2, 3);
    let axes = |names: &[&str]| {
        AxisMetadata::new(
            names.iter().map(|name| (*name).to_owned()).collect(),
            Default::default(),
        )
        .unwrap()
    };
    let primary = MatrixLayer::new(
        matrix(shape, vec![(1, 2, 9_007_199_254_740_993_u64)]),
        MatrixState::Counts,
        None,
    )
    .unwrap();
    let mut dataset =
        AnnotatedMatrix::new(primary, axes(&["b", "a"]), axes(&["g3", "g2", "g1"]), None).unwrap();
    let normalized = |shape| {
        MatrixLayer::new(
            matrix(shape, vec![(0, 0, 0.125_f32), (1, 1, 0.75)]),
            MatrixState::Normalized,
            None,
        )
        .unwrap()
    };
    assert!(
        dataset
            .insert_layer("wrong".to_owned(), normalized(Shape::new(2, 2)))
            .is_err()
    );
    dataset
        .insert_layer("normalized".to_owned(), normalized(shape))
        .unwrap();
    assert!(
        dataset
            .insert_layer("normalized".to_owned(), normalized(shape))
            .is_err()
    );
    dataset
        .insert_layer(
            "detected".to_owned(),
            MatrixLayer::new(matrix(shape, vec![(0, 2, true)]), MatrixState::Binary, None).unwrap(),
        )
        .unwrap();

    assert!(dataset.select(&[1, 0], &[2, 0], 2).is_err());
    let selected = dataset.select(&[1, 0], &[2, 0], 4).unwrap();
    assert_eq!(
        selected.primary().provenance().unwrap().history().last(),
        Some(&kira_matrix::dataset::LayerOperation::Select {
            observations: vec![1, 0],
            variables: vec![2, 0]
        })
    );
    assert_eq!(selected.obs().ids(), ["a", "b"]);
    assert_eq!(selected.var().ids(), ["g1", "g3"]);
    assert_eq!(
        selected.primary().matrix().view().get(0, 0).unwrap(),
        9_007_199_254_740_993
    );
    let TypedMatrixLayer::F32(normalized) = &selected.layers()["normalized"] else {
        panic!("expected original f32 layer");
    };
    assert_eq!(normalized.matrix().view().get(1, 1).unwrap(), 0.125);
    assert_eq!(normalized.matrix().view().nnz(), 1);
    let TypedMatrixLayer::Bool(detected) = &selected.layers()["detected"] else {
        panic!("expected original boolean layer");
    };
    assert!(detected.matrix().view().get(1, 0).unwrap());
}
