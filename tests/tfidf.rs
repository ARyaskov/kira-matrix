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
