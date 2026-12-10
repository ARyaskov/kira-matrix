#![cfg(feature = "linalg")]

use kira_matrix::{
    Centered, CooMatrix, DuplicatePolicy, Error, Layout, MatrixOperator, PcaError, Scaled, Shape,
    SparseMatrix, SvdOptions, ZeroPolicy, pca, truncated_svd,
};

fn matrix(shape: Shape, entries: Vec<(u32, u32, f64)>) -> SparseMatrix<f64> {
    CooMatrix::new(shape, entries)
        .unwrap()
        .compress(Layout::Csr, DuplicatePolicy::Reject, ZeroPolicy::Keep)
        .unwrap()
}

#[test]
fn centered_scaled_operator_matches_dense_forward_and_adjoint() {
    let matrix = matrix(
        Shape::new(2, 3),
        vec![(0, 0, 4.0), (0, 2, 8.0), (1, 1, 10.0)],
    );
    let center = Centered::new(matrix.view(), vec![2.0, 5.0, 4.0]).unwrap();
    let op = Scaled::new(center, vec![0.5, 2.0, 1.0]).unwrap();
    let right = [1.0, 0.0, 3.0, 2.0, -1.0, 1.0];
    let left = [0.0, 2.0, 1.0, -1.0];
    let mut output = [0.0; 4];
    op.apply(false, 2, &right, &mut output).unwrap();
    assert_eq!(output, [-33.0, -16.0, 33.0, 16.0]);
    let mut adjoint = [0.0; 6];
    op.apply(true, 2, &left, &mut adjoint).unwrap();
    assert_eq!(adjoint, [-1.0, 3.0, 10.0, -30.0, -4.0, 12.0]);
    assert!(op.apply(false, 2, &right, &mut adjoint).is_err());
}

#[test]
fn randomized_svd_recovers_known_top_components() {
    let matrix = matrix(
        Shape::new(5, 4),
        vec![(0, 0, 12.0), (1, 1, -6.0), (2, 2, 2.0), (3, 3, 1.0)],
    );
    let options = SvdOptions {
        rank: 2,
        oversampling: 2,
        seed: 17,
        ..SvdOptions::default()
    };
    let result = truncated_svd(&matrix.view(), options).unwrap();
    for (observed, expected) in result.singular_values.iter().zip([12.0, 6.0]) {
        assert!((observed - expected).abs() < 1e-12);
    }
    assert!(result.residual_norms.iter().all(|value| *value < 1e-12));
    assert!(result.orthogonality_error < 1e-12);
    assert!(result.converged);
    assert!(matches!(
        truncated_svd(
            &matrix.view(),
            SvdOptions {
                memory_bytes: 64,
                ..options
            }
        ),
        Err(PcaError::Matrix(Error::LimitExceeded(_)))
    ));
}

#[test]
fn pca_reconstructs_the_centered_rank_one_matrix() {
    let matrix = matrix(
        Shape::new(3, 2),
        vec![
            (0, 0, 2.0),
            (1, 0, 4.0),
            (2, 0, 6.0),
            (0, 1, 3.0),
            (1, 1, 6.0),
            (2, 1, 9.0),
        ],
    );
    let result = pca(
        matrix.view(),
        SvdOptions {
            rank: 1,
            ..SvdOptions::default()
        },
    )
    .unwrap();
    assert_eq!(result.means, [4.0, 6.0]);
    assert!((result.explained_variance[0] - 13.0).abs() < 1e-12);
    assert!(result.decomposition.converged);
    let singular = result.decomposition.singular_values[0];
    let expected = [[-2.0, -3.0], [0.0, 0.0], [2.0, 3.0]];
    for (row, values) in expected.into_iter().enumerate() {
        for (col, expected) in values.into_iter().enumerate() {
            let observed =
                result.decomposition.left[row] * singular * result.decomposition.right[col];
            assert!((observed - expected).abs() < 1e-12);
        }
    }
    let zero = crate::matrix(Shape::new(3, 2), Vec::new());
    let degenerate = truncated_svd(&zero.view(), SvdOptions::default()).unwrap();
    assert_eq!(degenerate.singular_values, [0.0, 0.0]);
    assert!(degenerate.converged);
}

#[test]
fn tfidf_matches_formula_and_ignores_structural_zero() {
    let matrix = matrix(
        Shape::new(3, 2),
        vec![(0, 0, 1.0), (0, 1, 3.0), (1, 0, 2.0), (2, 1, 0.0)],
    );
    let normalized = matrix.view().tfidf(100.0).unwrap();
    let idf_0 = 1.0 + (4.0_f64 / 3.0).ln();
    let idf_1 = 1.0 + 2.0_f64.ln();
    let expected = [25.0 * idf_0, 75.0 * idf_1, 100.0 * idf_0];
    for (&actual, expected) in normalized.view().data().iter().zip(expected) {
        assert!((actual - expected).abs() < 1e-12);
    }
    assert_eq!(normalized.view().indptr(), [0, 2, 3, 3]);
}
