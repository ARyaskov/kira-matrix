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
        ] {
            let explicit = tfidf(view, 10.0, profile).unwrap();
            let lazy = TfidfOperator::new(view, 10.0, profile).unwrap();
            assert_eq!(lazy.workspace_bytes(2).unwrap(), (3 + 4) * size_of::<f64>());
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
