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

#[test]
fn narrow_sketch_recovers_a_repeated_leading_subspace_across_seeds() {
    // Each feature has a unit vector supported on its own pair of rows.
    // Its entries sum to zero so PCA has the same analytic answer as SVD.
    let cols = 32_u32;
    let rows = 2 * cols + 1;
    let expected = [15.0_f64, 15.0, 14.9];
    let entries = (0..cols)
        .flat_map(|col| {
            let singular = expected
                .get(col as usize)
                .copied()
                .unwrap_or_else(|| 12.0 - f64::from(col) / 4.0);
            let value = singular / 2.0_f64.sqrt();
            [(2 * col, col, value), (2 * col + 1, col, -value)]
        })
        .collect();
    let input = matrix(Shape::new(rows.into(), cols.into()), entries);
    let csc = input.view().to_layout::<u32, u64>(Layout::Csc).unwrap();
    let sketch = SvdOptions {
        rank: expected.len(),
        oversampling: 5,
        power_iterations: 38,
        tolerance: 1e-7,
        ..SvdOptions::default()
    };
    for seed in [0, 3, 9, 13, 42, 97, 134] {
        let options = SvdOptions { seed, ..sketch };
        for view in [input.view(), csc.view()] {
            let pca = pca(view, options)
                .unwrap_or_else(|error| panic!("PCA seed {seed}, {:?}: {error}", view.layout()));
            let svd = truncated_svd(&view, options)
                .unwrap_or_else(|error| panic!("SVD seed {seed}, {:?}: {error}", view.layout()));
            for (index, singular) in expected.into_iter().enumerate() {
                assert!(
                    (pca.explained_variance[index] - singular.powi(2) / f64::from(rows - 1)).abs()
                        < 1e-8
                );
            }
            for result in [&pca.decomposition, &svd] {
                assert!(result.converged, "{:?}", result.residual_norms);
                assert!(result.orthogonality_error < 1e-10);
                for (observed, singular) in result.singular_values.iter().zip(expected) {
                    assert!((observed - singular).abs() < 1e-8);
                }

                // The leading projector is unique even when the basis of
                // the repeated leading singular value can rotate.
                let rank = options.rank;
                for (i, left) in result.right.chunks_exact(rank).enumerate() {
                    for (j, right) in result.right.chunks_exact(rank).enumerate() {
                        let observed = left.iter().zip(right).map(|(a, b)| a * b).sum::<f64>();
                        let expected = f64::from(i == j && i < rank);
                        assert!((observed - expected).abs() < 1e-7, "projector ({i}, {j})");
                    }
                }
            }
        }
    }

    let unconverged = truncated_svd(
        &input.view(),
        SvdOptions {
            oversampling: 0,
            power_iterations: 0,
            max_power_iterations: Some(0),
            allow_unconverged: true,
            ..sketch
        },
    )
    .unwrap();
    assert!(!unconverged.converged);
}

#[test]
fn adaptive_cli_retries_and_requires_convergence_by_default() {
    use std::process::Command;

    let scratch = tempfile::tempdir().unwrap();
    let source = scratch.path().join("input.mtx");
    std::fs::write(
        &source,
        "%%MatrixMarket matrix coordinate real general\n5 4 4\n1 1 8\n2 2 6\n3 3 4\n4 4 2\n",
    )
    .unwrap();
    let invoke = |max_iterations: &str, allow: bool| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_kira-matrix"));
        cmd.arg("svd").arg("--input").arg(&source).args([
            "--observations",
            "rows",
            "--rank",
            "1",
            "--oversampling",
            "0",
            "--power-iterations",
            "0",
            "--max-power-iterations",
            max_iterations,
        ]);
        if allow {
            cmd.arg("--allow-unconverged");
        }
        cmd.output().unwrap()
    };
    let report = invoke("0", true);
    assert!(report.status.success());
    assert!(
        String::from_utf8(report.stdout)
            .unwrap()
            .contains("converged\tfalse")
    );
    let rejected = invoke("0", false);
    assert!(!rejected.status.success());
    assert!(rejected.stdout.is_empty());
    assert!(
        String::from_utf8(rejected.stderr)
            .unwrap()
            .contains("residual tolerance")
    );
    let accepted = invoke("48", false);
    assert!(accepted.status.success());
    let report = String::from_utf8(accepted.stdout).unwrap();
    assert!(report.contains("converged\ttrue"));
    let iterations: usize = report
        .lines()
        .find_map(|line| line.strip_prefix("power_iterations\t"))
        .unwrap()
        .parse()
        .unwrap();
    assert!((1..=48).contains(&iterations));
}

#[test]
fn cli_defaults_recover_a_separated_spectrum_without_a_full_sketch() {
    use std::io::Write;
    use std::process::Command;

    let mut input = tempfile::Builder::new().suffix(".mtx").tempfile().unwrap();
    writeln!(input, "%%MatrixMarket matrix coordinate real general").unwrap();
    writeln!(input, "49 24 48").unwrap();
    for col in 0..24 {
        let norm = match col {
            0 => 21.0,
            1 => 15.0,
            _ => 0.15 / f64::from(col),
        };
        let entry = norm / 2.0_f64.sqrt();
        writeln!(input, "{} {} {entry}", 2 * col + 1, col + 1).unwrap();
        writeln!(input, "{} {} {}", 2 * col + 2, col + 1, -entry).unwrap();
    }
    input.flush().unwrap();
    for operation in ["svd", "pca"] {
        let result = Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
            .args([operation, "--observations", "rows", "--input"])
            .arg(input.path())
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let report = String::from_utf8(result.stdout).unwrap();
        assert!(report.contains("converged\ttrue"), "{report}");
        let singular: Vec<f64> = report
            .lines()
            .filter_map(|line| line.strip_prefix("singular_value\t"))
            .map(|line| line.split_once('\t').unwrap().1.parse().unwrap())
            .collect();
        assert_eq!(singular.len(), 2);
        for (actual, expected) in singular.into_iter().zip([21.0, 15.0]) {
            assert!((actual - expected).abs() < 1e-8);
        }
    }
}

#[test]
fn small_singular_component_must_meet_its_own_residual_tolerance() {
    let matrix = matrix(
        Shape::new(5, 4),
        vec![(0, 0, 1.0e7), (1, 1, 2.0), (2, 2, 1.5), (3, 3, 1.0)],
    );
    let options = SvdOptions {
        rank: 2,
        oversampling: 0,
        power_iterations: 0,
        max_power_iterations: Some(0),
        allow_unconverged: true,
        tolerance: 1e-6,
        ..SvdOptions::default()
    };
    let result = truncated_svd(&matrix.view(), options).unwrap();
    assert!(result.orthogonality_tolerance_met);
    assert!(!result.residual_tolerance_met);
    assert!(!result.converged);
    let leading = result.singular_values[0];
    assert!(
        result
            .residual_norms
            .iter()
            .all(|r| r / leading < options.tolerance)
    );
    let small = result.singular_values[1];
    assert!((result.relative_residuals[1] - result.residual_norms[1] / small).abs() < 1e-12);
    assert!(result.relative_residuals[1] > 1e-3);
}

#[test]
fn pca_preserves_subunit_centered_values_at_large_offsets() {
    let base = 2.0_f64.powi(53);
    let reference = matrix(Shape::new(2, 1), vec![(0, 0, 1.0), (1, 0, 0.0)]);
    let shifted = matrix(Shape::new(2, 1), vec![(0, 0, base), (1, 0, base - 1.0)]);
    let options = SvdOptions {
        rank: 1,
        ..SvdOptions::default()
    };
    let expected = pca(reference.view(), options).unwrap();
    for layout in [Layout::Csr, Layout::Csc] {
        let shifted = shifted.view().to_layout::<u32, u64>(layout).unwrap();
        let centered = pca(shifted.view(), options).unwrap();
        assert!((centered.explained_variance[0] - 0.5).abs() < 1e-12);
        assert!((centered.explained_variance[0] - expected.explained_variance[0]).abs() < 1e-12);
        let factor = centered.decomposition;
        assert!(factor.converged);
        for (&left, observed) in factor.left.iter().zip([0.5, -0.5]) {
            let reconstructed = left * factor.singular_values[0] * factor.right[0];
            assert!((reconstructed - observed).abs() < 1e-12);
        }
    }
}

#[test]
fn rank_deficient_sketch_recovers_the_nonzero_projector_and_null_vectors() {
    let matrix = matrix(
        Shape::new(6, 5),
        vec![
            (0, 0, 3.0),
            (0, 1, 4.0),
            (1, 0, -3.0),
            (1, 1, -4.0),
            (2, 2, -2.0),
            (2, 3, 1.0),
            (3, 2, 2.0),
            (3, 3, -1.0),
        ],
    );
    let leading_projector = [
        [0.36, 0.48, 0.0, 0.0, 0.0],
        [0.48, 0.64, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.8, -0.4, 0.0],
        [0.0, 0.0, -0.4, 0.2, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ];
    let rank = 4;
    for seed in [0, 137, u64::MAX] {
        let factor = truncated_svd(
            &matrix.view(),
            SvdOptions {
                rank,
                oversampling: 0,
                seed,
                ..SvdOptions::default()
            },
        )
        .unwrap();
        assert!(factor.converged);
        for (&singular, expected) in
            factor
                .singular_values
                .iter()
                .zip([50.0_f64.sqrt(), 10.0_f64.sqrt(), 0.0, 0.0])
        {
            assert!((singular - expected).abs() < 1e-12);
        }
        for (i, row) in leading_projector.iter().enumerate() {
            for (j, expected) in row.iter().enumerate() {
                let actual: f64 = (0..2)
                    .map(|k| factor.right[i * rank + k] * factor.right[j * rank + k])
                    .sum();
                assert!((actual - expected).abs() < 1e-12, "seed {seed}, ({i}, {j})");
            }
        }
        for k in 2..rank {
            assert!((3.0 * factor.right[k] + 4.0 * factor.right[rank + k]).abs() < 1e-12);
            assert!((-2.0 * factor.right[2 * rank + k] + factor.right[3 * rank + k]).abs() < 1e-12);
        }
    }
}

#[test]
fn operator_compensates_forward_and_adjoint_cancellation_in_both_layouts() {
    use kira_matrix::AccumulationMode;
    let row = matrix(
        Shape::new(1, 3),
        vec![(0, 0, 1e16), (0, 1, 1.0), (0, 2, -1e16)],
    );
    for transpose in [false, true] {
        let source = if transpose {
            row.view().transpose()
        } else {
            row.view()
        };
        for layout in [Layout::Csr, Layout::Csc] {
            let matrix = source.to_layout::<u64, u64>(layout).unwrap();
            let op = matrix.view();
            let mut output = [0.0];
            op.apply(transpose, 1, &[1.0; 3], &mut output).unwrap();
            assert_eq!(output, [1.0]);
            op.apply_with_mode(transpose, 1, &[1.0; 3], &mut output, AccumulationMode::Fast)
                .unwrap();
            assert_eq!(output, [0.0]);
            assert_eq!(op.workspace_bytes(1).unwrap(), 3 * size_of::<f64>());
            assert_eq!(
                op.workspace_bytes_with_mode(1, AccumulationMode::Fast)
                    .unwrap(),
                0
            );
        }
    }
}
