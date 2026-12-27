#![cfg(feature = "linalg")]

use kira_matrix::{
    Layout, MatrixState, ProjectionContext, ProjectionInputTransform, ProjectionModel,
    ProjectionPreprocessing, Shape, SparseMatrix, SvdOptions, TfidfProfile,
    dataset::MeasurementUnit,
};

fn context(input_state: MatrixState) -> ProjectionContext {
    ProjectionContext {
        annotation_release: "GRCh38-GENCODE-49".into(),
        reference_assembly: Some("GRCh38".into()),
        feature_type: "Gene Expression".into(),
        input_state,
        source_unit: MeasurementUnit::Umi,
        upstream: if input_state == MatrixState::Normalized {
            vec![ProjectionInputTransform::NormalizeTotal {
                target_sum: 10_000.0,
            }]
        } else {
            Vec::new()
        },
    }
}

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
    let model = ProjectionModel::fit_pca(
        matrix.view(),
        vec!["TP53".into()],
        context(MatrixState::Normalized),
        options,
    )
    .unwrap();
    let mut saved = Vec::new();
    model.write(&mut saved).unwrap();
    let loaded = ProjectionModel::read(&saved[..], saved.len() as u64).unwrap();
    assert_eq!(model, loaded);
    assert_eq!(model.feature_axis_sha256(), loaded.feature_axis_sha256());
    assert_eq!(loaded.training().options, options);
    assert!(loaded.training().power_iterations >= options.power_iterations);
    assert!(loaded.training().residual_norms[0] < 1e-12);
    let query = SparseMatrix::<f64>::new(
        Shape::new(2, 1),
        Layout::Csc,
        vec![0, 1],
        vec![0],
        vec![17.0],
    )
    .unwrap();
    let scores = loaded
        .transform(query.view(), loaded.features(), loaded.context(), 2)
        .unwrap();
    assert!((scores[0] - 5.0).abs() < 1e-12);
    assert!((scores[1] + 12.0).abs() < 1e-12);
    assert!(
        loaded
            .transform(query.view(), loaded.features(), loaded.context(), 1)
            .is_err()
    );
    assert!(
        loaded
            .transform(query.view(), &["BRCA1".into()], loaded.context(), 2)
            .is_err()
    );
    assert!(ProjectionModel::read(&saved[..], saved.len() as u64 - 1).is_err());
    assert!(ProjectionModel::read(&saved[..saved.len() - 1], saved.len() as u64).is_err());
    let mut foreign_context = loaded.context().clone();
    foreign_context.annotation_release.push_str("-other");
    assert!(
        loaded
            .transform(query.view(), loaded.features(), &foreign_context, 2)
            .is_err()
    );
    let mut mismatched = loaded.context().clone();
    mismatched.upstream = vec![ProjectionInputTransform::NormalizeTotal {
        target_sum: 1_000_000.0,
    }];
    assert!(
        loaded
            .transform(query.view(), loaded.features(), &mismatched, 2)
            .is_err()
    );
    mismatched = loaded.context().clone();
    mismatched.source_unit = MeasurementUnit::Read;
    assert!(
        loaded
            .transform(query.view(), loaded.features(), &mismatched, 2)
            .is_err()
    );
    mismatched = loaded.context().clone();
    mismatched.upstream.clear();
    assert!(
        ProjectionModel::fit_pca(matrix.view(), vec!["TP53".into()], mismatched, options).is_err()
    );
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
        context(MatrixState::Counts),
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
    let scores = loaded
        .transform(query.view(), &features, loaded.context(), 1)
        .unwrap();
    assert!((scores[0] - 1.5).abs() < 1e-12);
    let mut wrong_order = features;
    wrong_order.reverse();
    assert!(
        loaded
            .transform(query.view(), &wrong_order, loaded.context(), 1)
            .is_err()
    );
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
        context(MatrixState::Normalized),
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
    let alone = model
        .transform(single.view(), &features, model.context(), 1)
        .unwrap()[0];
    assert_eq!(alone, -1.0);
    for (layout, ptr, index) in [
        (Layout::Csr, vec![0, 0, 1, 1, 2, 2], vec![0, 0]),
        (Layout::Csc, vec![0, 2], vec![1, 3]),
    ] {
        let batch =
            SparseMatrix::<f64>::new(Shape::new(5, 1), layout, ptr, index, vec![1e16, 1e16 + 2.0])
                .unwrap();
        let scores = model
            .transform(batch.view(), &features, model.context(), 5)
            .unwrap();
        assert_eq!(scores, [-1e16, alone, -1e16, 1.0, -1e16]);
    }
}

#[test]
fn projection_decode_checks_checksum_and_orthonormality_independently() {
    use sha2::{Digest, Sha256};
    let matrix = SparseMatrix::<f64>::new(
        Shape::new(2, 1),
        Layout::Csr,
        vec![0, 1, 2],
        vec![0, 0],
        vec![10.0, 12.0],
    )
    .unwrap();
    let model = ProjectionModel::fit_pca(
        matrix.view(),
        vec!["TP53".into()],
        context(MatrixState::Normalized),
        SvdOptions {
            rank: 1,
            ..SvdOptions::default()
        },
    )
    .unwrap();
    let mut bytes = Vec::new();
    model.write(&mut bytes).unwrap();
    let end = bytes.len() - 32;
    // The last payload value is the loading of the only feature.
    bytes[end - 8..end].copy_from_slice(&0.5_f64.to_le_bytes());
    let decode = |model: &[u8]| {
        ProjectionModel::read(model, model.len() as u64)
            .unwrap_err()
            .to_string()
    };
    assert!(decode(&bytes).contains("checksum mismatch"));
    let checksum = Sha256::digest(&bytes[..end]);
    bytes[end..].copy_from_slice(&checksum);
    assert!(decode(&bytes).contains("orthonormal"));
}

#[test]
fn projection_cli_persists_and_applies_pca_and_lsi_models() {
    use std::process::Command;

    let dir = tempfile::tempdir().unwrap();
    let training = dir.path().join("training.mtx");
    let query = dir.path().join("query.mtx");
    let observations = dir.path().join("observation-ids.txt");
    std::fs::write(&observations, "cell-B\n").unwrap();
    let features = dir.path().join("features.txt");
    let alternate_features = dir.path().join("alternate.txt");
    std::fs::write(&features, "one\ntwo\n").unwrap();
    std::fs::write(&alternate_features, "two\none\n").unwrap();
    std::fs::write(
        &training,
        "%%MatrixMarket matrix coordinate integer general\n3 2 3\n1 1 20\n2 2 2\n3 2 2\n",
    )
    .unwrap();
    std::fs::write(
        &query,
        "%%MatrixMarket matrix coordinate integer general\n1 2 2\n1 1 10\n1 2 1\n",
    )
    .unwrap();
    for (command, state, profile, expected) in [
        ("fit-pca", "normalized", Vec::new(), 3.34995854037363),
        ("fit-lsi", "counts", vec!["--profile", "signac-4"], 1.5),
    ] {
        let model = dir.path().join(format!("{command}.kmp"));
        let execute = |name, source, ids, input_state, annotation, target_sum: &str| {
            let mut cmd = Command::new(env!("CARGO_BIN_EXE_kira-matrix"));
            cmd.arg(name)
                .arg("--input")
                .arg(source)
                .arg("--feature-ids")
                .arg(ids)
                .arg("--model")
                .arg(&model)
                .args([
                    "--observations",
                    "rows",
                    "--annotation-release",
                    annotation,
                    "--model-feature-type",
                    "Gene Expression",
                    "--input-state",
                    input_state,
                ]);
            if input_state == "normalized" {
                cmd.arg("--model-preprocessing")
                    .arg(format!("normalize-total:{target_sum}"));
            }
            if name == "project" {
                cmd.arg("--observation-ids").arg(&observations);
            } else {
                cmd.args(["--rank", "1"]).args(&profile);
            }
            cmd.output().unwrap()
        };
        let fitted = execute(command, &training, &features, state, "GRCh38", "10000");
        assert!(
            fitted.status.success(),
            "{}",
            String::from_utf8_lossy(&fitted.stderr)
        );
        let before = std::fs::read(&model).unwrap();
        assert!(
            !execute(command, &training, &features, state, "GRCh38", "10000")
                .status
                .success()
        );
        assert_eq!(std::fs::read(&model).unwrap(), before);

        for (ids, query_state, annotation) in [
            (&alternate_features, state, "GRCh38"),
            (&features, state, "GRCh37"),
            (&features, "fractional-counts", "GRCh38"),
        ] {
            let bad = execute("project", &query, ids, query_state, annotation, "10000");
            assert!(!bad.status.success());
            assert!(bad.stdout.is_empty());
        }
        if state == "normalized" {
            let incompatible = execute("project", &query, &features, state, "GRCh38", "1000000");
            assert!(!incompatible.status.success());
            assert!(incompatible.stdout.is_empty());
        }
        let projected = execute("project", &query, &features, state, "GRCh38", "10000");
        assert!(
            projected.status.success(),
            "{}",
            String::from_utf8_lossy(&projected.stderr)
        );
        let stdout = String::from_utf8(projected.stdout).unwrap();
        let mut lines = stdout.lines();
        let component = if command == "fit-pca" { "PC1" } else { "LSI1" };
        assert_eq!(
            lines.next().unwrap(),
            format!("observation_id\t{component}")
        );
        let (identifier, score) = lines.next().unwrap().split_once('\t').unwrap();
        assert_eq!(identifier, "cell-B");
        assert!(lines.next().is_none());
        assert!(
            (score.parse::<f64>().unwrap() - expected).abs() < 1e-12,
            "{stdout}"
        );
    }
}

#[cfg(feature = "kira")]
#[test]
fn projection_cli_verifies_modality_and_preserves_mex_observation_order() {
    use std::{fs, process::Command};
    let dir = tempfile::tempdir().unwrap();
    let mex = dir.path().join("mex");
    fs::create_dir(&mex).unwrap();
    fs::write(
        mex.join("matrix.mtx"),
        "%%MatrixMarket matrix coordinate integer general\n2 3 3\n1 1 20\n2 2 2\n2 3 2\n",
    )
    .unwrap();
    fs::write(
        mex.join("features.tsv"),
        "feature-A\tA\tAntibody Capture\nfeature-B\tB\tAntibody Capture\n",
    )
    .unwrap();
    fs::write(mex.join("barcodes.tsv"), "cell-Z\ncell-A\ncell-M\n").unwrap();
    let model = dir.path().join("model.kmp");
    let run = |command: &str, modality: &str| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_kira-matrix"));
        cmd.arg(command)
            .arg("--input")
            .arg(&mex)
            .arg("--model")
            .arg(&model)
            .args([
                "--input-state",
                "counts",
                "--annotation-release",
                "test-panel",
                "--model-feature-type",
                modality,
            ]);
        if command == "fit-pca" {
            cmd.args(["--rank", "1"]);
        }
        cmd.output().unwrap()
    };
    let wrong = run("fit-pca", "Gene Expression");
    assert!(!wrong.status.success());
    assert!(String::from_utf8_lossy(&wrong.stderr).contains("stored feature types"));
    assert!(!model.exists());
    let fitted = run("fit-pca", "Antibody Capture");
    assert!(
        fitted.status.success(),
        "{}",
        String::from_utf8_lossy(&fitted.stderr)
    );
    let projected = run("project", "Antibody Capture");
    assert!(
        projected.status.success(),
        "{}",
        String::from_utf8_lossy(&projected.stderr)
    );
    let result = String::from_utf8(projected.stdout).unwrap();
    assert_eq!(
        result
            .lines()
            .map(|line| line.split_once('\t').unwrap().0)
            .collect::<Vec<_>>(),
        ["observation_id", "cell-Z", "cell-A", "cell-M"]
    );
}
