#![cfg(feature = "linalg")]

use kira_matrix::{
    Layout, ProjectionModel, ProjectionPreprocessing, Shape, SparseMatrix, SvdOptions, TfidfProfile,
};

#[test]
fn saved_pca_projects_query_using_reference_centers() {
    let matrix = SparseMatrix::<f64>::new(
        Shape::new(3, 1),
        Layout::Csr,
        vec![0, 1, 2, 3],
        vec![0, 0, 0],
        vec![10.0, 12.0, 14.0],
    )
    .unwrap();
    let options = SvdOptions {
        rank: 1,
        ..SvdOptions::default()
    };
    let model = ProjectionModel::fit_pca(matrix.view(), vec!["TP53".into()], options).unwrap();
    let mut saved = Vec::new();
    model.write(&mut saved).unwrap();
    let loaded = ProjectionModel::read(&saved[..], saved.len() as u64).unwrap();
    assert_eq!(model, loaded);
    let query = SparseMatrix::<f64>::new(
        Shape::new(2, 1),
        Layout::Csc,
        vec![0, 1],
        vec![0],
        vec![17.0],
    )
    .unwrap();
    let scores = loaded
        .transform(query.view(), loaded.features(), 2)
        .unwrap();
    assert!((scores[0] - 5.0).abs() < 1e-12);
    assert!((scores[1] + 12.0).abs() < 1e-12);
    assert!(
        loaded
            .transform(query.view(), loaded.features(), 1)
            .is_err()
    );
    assert!(
        loaded
            .transform(query.view(), &["BRCA1".into()], 2)
            .is_err()
    );
    assert!(ProjectionModel::read(&saved[..], saved.len() as u64 - 1).is_err());
    assert!(ProjectionModel::read(&saved[..saved.len() - 1], saved.len() as u64).is_err());
    saved[7] = b'2';
    assert!(ProjectionModel::read(&saved[..], saved.len() as u64).is_err());
}

#[test]
fn saved_lsi_projects_query_using_frozen_feature_weights() {
    let matrix = SparseMatrix::<u32>::new(
        Shape::new(3, 2),
        Layout::Csr,
        vec![0, 1, 2, 3],
        vec![0, 1, 1],
        vec![20, 2, 2],
    )
    .unwrap();
    let features = vec!["peak-1".into(), "peak-2".into()];
    let options = SvdOptions {
        rank: 1,
        ..SvdOptions::default()
    };
    let model = ProjectionModel::fit_lsi(
        matrix.view(),
        features.clone(),
        10_000.0,
        TfidfProfile::Signac4,
        options,
    )
    .unwrap();
    let mut saved = Vec::new();
    model.write(&mut saved).unwrap();
    let loaded = ProjectionModel::read(&saved[..], saved.len() as u64).unwrap();
    assert_eq!(model, loaded);
    let ProjectionPreprocessing::Lsi(tfidf) = loaded.preprocessing() else {
        panic!("expected LSI preprocessing");
    };
    assert_eq!(tfidf.idf(), &[0.15, 0.75]);
    let query = SparseMatrix::<u32>::new(
        Shape::new(1, 2),
        Layout::Csr,
        vec![0, 2],
        vec![0, 1],
        vec![10, 1],
    )
    .unwrap();
    let scores = loaded.transform(query.view(), &features, 1).unwrap();
    assert!((scores[0] - 1.5).abs() < 1e-12);
    let mut wrong_order = features;
    wrong_order.reverse();
    assert!(loaded.transform(query.view(), &wrong_order, 1).is_err());
}

#[test]
fn projection_preserves_split_center_for_sparse_queries() {
    let reference = SparseMatrix::<f64>::new(
        Shape::new(2, 1),
        Layout::Csr,
        vec![0, 1, 2],
        vec![0, 0],
        vec![1e16, 1e16 + 2.0],
    )
    .unwrap();
    let features = vec!["feature".into()];
    let model = ProjectionModel::fit_pca(
        reference.view(),
        features.clone(),
        SvdOptions {
            rank: 1,
            ..SvdOptions::default()
        },
    )
    .unwrap();
    let single = SparseMatrix::<f64>::new(
        Shape::new(1, 1),
        Layout::Csr,
        vec![0, 1],
        vec![0],
        vec![1e16],
    )
    .unwrap();
    let alone = model.transform(single.view(), &features, 1).unwrap()[0];
    assert_eq!(alone, -1.0);
    for (layout, ptr, index) in [
        (Layout::Csr, vec![0, 0, 1, 1, 2, 2], vec![0, 0]),
        (Layout::Csc, vec![0, 2], vec![1, 3]),
    ] {
        let batch =
            SparseMatrix::<f64>::new(Shape::new(5, 1), layout, ptr, index, vec![1e16, 1e16 + 2.0])
                .unwrap();
        let scores = model.transform(batch.view(), &features, 5).unwrap();
        assert_eq!(scores, [-1e16, alone, -1e16, 1.0, -1e16]);
    }
}
