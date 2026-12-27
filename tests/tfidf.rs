use kira_matrix::{Error, Layout, Shape, SparseMatrix, TfidfProfile, tfidf};

fn input() -> SparseMatrix<u32> {
    SparseMatrix::new(
        Shape::new(3, 4),
        Layout::Csr,
        vec![0, 3, 5, 5],
        vec![0, 1, 2, 0, 3],
        vec![4, 1, 0, 2, 1],
    )
    .unwrap()
}

#[test]
fn profiles_distinguish_count_sums_from_document_frequencies() {
    let matrix = input();
    let csc = matrix.view().to_layout::<u32, u64>(Layout::Csc).unwrap();
    let positions = [(0, 0), (0, 1), (1, 0), (1, 3)];
    for source in [matrix.view(), csc.view()] {
        for (profile, expected) in [
            (
                TfidfProfile::KiraNative,
                [
                    8.0 * (1.0 + (4.0_f64 / 3.0).ln()),
                    2.0 * (1.0 + 2.0_f64.ln()),
                    (20.0 / 3.0) * (1.0 + (4.0_f64 / 3.0).ln()),
                    (10.0 / 3.0) * (1.0 + 2.0_f64.ln()),
                ],
            ),
            (
                TfidfProfile::Signac1,
                [
                    5.0_f64.ln(),
                    7.0_f64.ln(),
                    (13.0_f64 / 3.0).ln(),
                    11.0_f64.ln(),
                ],
            ),
            (
                TfidfProfile::Signac2,
                [
                    0.8 * 1.5_f64.ln(),
                    0.2 * 4.0_f64.ln(),
                    (2.0 / 3.0) * 1.5_f64.ln(),
                    (1.0 / 3.0) * 4.0_f64.ln(),
                ],
            ),
            (
                TfidfProfile::Signac3,
                [
                    9.0_f64.ln() * 1.5_f64.ln(),
                    3.0_f64.ln() * 4.0_f64.ln(),
                    (23.0_f64 / 3.0).ln() * 1.5_f64.ln(),
                    (13.0_f64 / 3.0).ln() * 4.0_f64.ln(),
                ],
            ),
            (TfidfProfile::Signac4, [2.0, 3.0, 1.0, 3.0]),
        ] {
            let result = tfidf(source, 10.0, profile).unwrap();
            let view = result.view();
            assert_eq!(view.layout(), source.layout());
            assert_eq!(view.shape(), source.shape());
            assert_eq!(view.nnz(), positions.len());
            assert_eq!(view.get(0, 2).unwrap(), 0.0);
            assert_eq!(view.get(2, 3).unwrap(), 0.0);
            for ((row, col), expected) in positions.into_iter().zip(expected) {
                assert!((view.get(row, col).unwrap() - expected).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn signac_method_two_is_independent_of_scale() {
    let source = input();
    let first = tfidf(source.view(), 1.0, TfidfProfile::Signac2).unwrap();
    let scaled = tfidf(source.view(), 1e4, TfidfProfile::Signac2).unwrap();
    assert_eq!(first.view().data(), scaled.view().data());
}

#[test]
fn profiles_reject_invalid_scale_and_negative_values() {
    let positive = input();
    let negative =
        SparseMatrix::<i32>::new(Shape::new(1, 1), Layout::Csr, vec![0, 1], vec![0], vec![-1])
            .unwrap();
    for profile in [
        TfidfProfile::KiraNative,
        TfidfProfile::Signac1,
        TfidfProfile::Signac2,
        TfidfProfile::Signac3,
        TfidfProfile::Signac4,
    ] {
        assert!(matches!(
            tfidf(positive.view(), f64::INFINITY, profile),
            Err(Error::InvalidValue(_))
        ));
        assert!(matches!(
            tfidf(negative.view(), 1.0, profile),
            Err(Error::InvalidValue(_))
        ));
    }
}

#[test]
fn lazy_tfidf_matches_forward_and_adjoint_products() {
    use kira_matrix::{MatrixOperator, TfidfOperator};

    let source = input();
    let csc = source.view().to_layout::<u32, u64>(Layout::Csc).unwrap();
    for view in [source.view(), csc.view()] {
        for profile in [
            TfidfProfile::KiraNative,
            TfidfProfile::Signac1,
            TfidfProfile::Signac2,
            TfidfProfile::Signac3,
            TfidfProfile::Signac4,
        ] {
            let explicit = tfidf(view, 10.0, profile).unwrap();
            let lazy = TfidfOperator::new(view, 10.0, profile).unwrap();
            assert_eq!(
                lazy.workspace_bytes(2).unwrap(),
                (3 + 4 + 4 * 2) * size_of::<f64>()
            );
            for (transpose, input, len) in [
                (false, &[1.0, -3.0, 0.0, 4.0, 2.0, 0.5, -1.0, 5.0][..], 6),
                (true, &[2.0, 0.5, -3.0, 0.0, 1.0, 8.0][..], 8),
            ] {
                let mut actual = vec![f64::NAN; len];
                let mut expected = vec![0.0; len];
                lazy.apply(transpose, 2, input, &mut actual).unwrap();
                explicit
                    .view()
                    .apply(transpose, 2, input, &mut expected)
                    .unwrap();
                assert_eq!(actual, expected);
            }
        }
    }
}

#[cfg(feature = "linalg")]
#[test]
fn lsi_accounts_for_axis_buffers_and_matches_materialized_decomposition() {
    use kira_matrix::{PcaError, SvdOptions, lsi, truncated_svd};

    let source = input();
    let view = source.view();
    let options = SvdOptions::default();
    let explicit = tfidf(view, 10.0, TfidfProfile::Signac1).unwrap();
    let expected = truncated_svd(&explicit.view(), options).unwrap();
    let axis_bytes = (3 + 4) * size_of::<f64>();
    let budget = expected.managed_bytes + axis_bytes;
    let actual = lsi(
        view,
        10.0,
        TfidfProfile::Signac1,
        SvdOptions {
            memory_bytes: budget,
            ..options
        },
    )
    .unwrap();
    assert_eq!(actual.managed_bytes, budget);
    assert_eq!(actual.singular_values, expected.singular_values);
    for memory_bytes in [axis_bytes - 1, budget - 1] {
        assert!(matches!(
            lsi(
                view,
                10.0,
                TfidfProfile::Signac1,
                SvdOptions {
                    memory_bytes,
                    ..options
                }
            ),
            Err(PcaError::Matrix(Error::LimitExceeded(_)))
        ));
    }
}

#[test]
fn fitted_idf_is_reused_across_observations() {
    use kira_matrix::TfidfModel;

    let model = TfidfModel::fit_positional(input().view(), 10.0, TfidfProfile::Signac4).unwrap();
    assert_eq!(model.idf(), &[0.5, 3.0, 0.0, 3.0]);
    let query = SparseMatrix::<u32>::new(
        Shape::new(1, 4),
        Layout::Csr,
        vec![0, 4],
        vec![0, 1, 2, 3],
        vec![3, 4, 5, 6],
    )
    .unwrap();
    let calculated = model.transform(query.view()).unwrap();
    assert_eq!(calculated.view().data(), &[1.5, 12.0, 18.0]);
    assert_eq!(calculated.view().indices(), &[0, 1, 3]);

    let supplied =
        TfidfModel::from_positional_idf(vec![2.0, 3.0, 4.0, 5.0], 1.0, TfidfProfile::Signac2)
            .unwrap()
            .transform(query.view())
            .unwrap();
    for (&actual, expected) in supplied.view().data().iter().zip([6.0, 12.0, 20.0, 30.0]) {
        assert!((actual - expected / 18.0).abs() < 1e-15);
    }
    let invalid = TfidfModel::from_positional_idf(vec![1.0], 1.0, TfidfProfile::Signac4).unwrap();
    assert!(invalid.transform(query.view()).is_err());
    assert!(TfidfModel::from_positional_idf(vec![-1.0], 1.0, TfidfProfile::Signac4).is_err());
}

#[test]
fn signac_method_four_cli_uses_unscaled_counts_and_supplied_idf() {
    use std::process::Command;

    let directory = tempfile::tempdir().unwrap();
    let matrix = directory.path().join("source.mtx");
    let output = directory.path().join("weighted.mtx");
    let weights = directory.path().join("idf.txt");
    std::fs::write(
        &matrix,
        "%%MatrixMarket matrix coordinate integer general\n2 3 3\n1 1 4\n1 2 3\n2 3 2\n",
    )
    .unwrap();
    std::fs::write(&weights, "3\n2\n5\n").unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
        .args([
            "tfidf",
            "--observations",
            "rows",
            "--input-state",
            "counts",
            "--input",
        ])
        .arg(&matrix)
        .arg("--output")
        .arg(&output)
        .args([
            "--positional",
            "--profile",
            "signac-4",
            "--scale",
            "20",
            "--idf",
        ])
        .arg(&weights)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let weighted = std::fs::read_to_string(output).unwrap();
    let values: Vec<f64> = weighted
        .lines()
        .filter(|line| !line.starts_with('%'))
        .skip(1)
        .map(|record| record.split_whitespace().nth(2).unwrap().parse().unwrap())
        .collect();
    assert_eq!(values, [12.0, 6.0, 10.0]);
}

#[test]
fn labelled_idf_rejects_reordered_or_duplicate_features() {
    use kira_matrix::{FeatureAxis, LabelledTfidf};
    let ids: Vec<String> = ["a", "b", "c", "d"].map(String::from).to_vec();
    let model = LabelledTfidf::from_idf(
        FeatureAxis::new(ids.clone()).unwrap(),
        vec![2., 3., 4., 5.],
        1.,
        TfidfProfile::Signac4,
    )
    .unwrap();
    assert!(model.transform(input().view(), &ids).is_ok());
    let mut wrong = ids;
    wrong.swap(0, 1);
    assert!(model.transform(input().view(), &wrong).is_err());
    assert!(FeatureAxis::new(vec!["a".into(), "a".into()]).is_err());
}

#[test]
fn lazy_weighted_operator_preserves_small_signed_panel_contributions() {
    use kira_matrix::{MatrixOperator, TfidfModel};
    let counts = SparseMatrix::<u64, u64>::new(
        Shape::new(1, 3),
        Layout::Csr,
        vec![0u64, 3],
        vec![0u64, 1, 2],
        vec![1, 1, 1],
    )
    .unwrap();
    let model = TfidfModel::from_positional_idf(vec![1.0; 3], 1.0, TfidfProfile::Signac4).unwrap();
    let operator = model.operator(counts.view()).unwrap();
    let mut result = [0.0];
    operator
        .apply(false, 1, &[1e16, 1.0, -1e16], &mut result)
        .unwrap();
    assert_eq!(result, [1.0]);
}

#[test]
fn fitted_labelled_idf_checks_every_application() {
    use kira_matrix::{FeatureAxis, LabelledTfidf, MatrixOperator};
    let ids: Vec<String> = ["peak-A", "peak-B", "peak-C", "peak-D"]
        .into_iter()
        .map(String::from)
        .collect();
    let reference = input();
    let model = LabelledTfidf::fit(
        reference.view(),
        FeatureAxis::new(ids.clone()).unwrap(),
        1.0,
        TfidfProfile::Signac4,
    )
    .unwrap();
    let query = SparseMatrix::<u32>::new(
        Shape::new(1, 4),
        Layout::Csr,
        vec![0, 2],
        vec![0, 1],
        vec![2, 4],
    )
    .unwrap();
    let weighted = model.transform(query.view(), &ids).unwrap();
    assert_eq!(
        weighted.view().entries().collect::<Vec<_>>(),
        [(0, 0, 1.0), (0, 1, 12.0)]
    );
    let mut sum = [0.0];
    model
        .operator(query.view(), &ids)
        .unwrap()
        .apply(false, 1, &[1.0; 4], &mut sum)
        .unwrap();
    assert_eq!(sum, [13.0]);
    let mut reordered = ids.clone();
    reordered.swap(0, 1);
    assert!(model.transform(query.view(), &reordered).is_err());
    assert!(model.operator(query.view(), &reordered).is_err());
    #[cfg(feature = "linalg")]
    {
        let options = kira_matrix::SvdOptions {
            rank: 1,
            ..Default::default()
        };
        assert!(model.decompose(query.view(), &reordered, options).is_err());
        let actual = model.decompose(query.view(), &ids, options).unwrap();
        assert!((actual.singular_values[0] - 145.0_f64.sqrt()).abs() < 1e-12);
    }
}
