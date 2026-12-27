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

#[test]
fn provenance_captures_axis_order_parameters_and_input_identity() {
    use std::{fs, process::Command};
    let d = tempfile::tempdir().unwrap();
    let input = d.path().join("source.mtx");
    fs::write(
        &input,
        "%%MatrixMarket matrix coordinate integer general\n1 2 1\n1 1 7\n",
    )
    .unwrap();
    let output = d.path().join("selected.mtx");
    let record = d.path().join("recipe.json");
    let run = || {
        Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
            .args(["select", "--rows", "0", "--cols", "1,0", "--input"])
            .arg(&input)
            .arg("--output")
            .arg(&output)
            .arg("--provenance")
            .arg(&record)
            .output()
            .unwrap()
    };
    let result = run();
    assert!(result.status.success(), "{result:?}");
    let parsed: serde_json::Value = serde_json::from_slice(&fs::read(&record).unwrap()).unwrap();
    assert_eq!(parsed["schema"], 1);
    assert_eq!(parsed["build"]["lock_sha256"].as_str().unwrap().len(), 64);
    assert!(parsed["build"]["locked_dependencies"]["sha2"].is_array());
    assert_eq!(
        parsed["output_sha256"][output.to_str().unwrap()]
            .as_str()
            .unwrap()
            .len(),
        64
    );
    let plan = &parsed["plan"];
    assert!(plan["observations"].is_null());
    assert_eq!(plan["precision"], "source");
    assert_eq!(plan["missing"]["joined_as_zero"], false);
    assert!(plan["measurement"]["state"].is_null());
    assert_eq!(plan["resources"]["threads"], 1);
    assert_eq!(plan["output"]["extension"], "mtx");
    assert_eq!(
        parsed["sha256"][input.to_str().unwrap()]
            .as_str()
            .unwrap()
            .len(),
        64
    );
    assert!(
        parsed["arguments"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "1,0")
    );
    assert!(!run().status.success());
}

#[cfg(feature = "linalg")]
#[test]
fn provenance_records_real_solver_outcome() {
    let dir = tempfile::tempdir().unwrap();
    let m = dir.path().join("m.mtx");
    let r = dir.path().join("r.json");
    std::fs::write(
        &m,
        "%%MatrixMarket matrix coordinate real general\n2 2 2\n1 1 5\n2 2 3\n",
    )
    .unwrap();
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
        .args(["svd", "--rank", "1", "--observations", "rows", "--input"])
        .arg(m)
        .arg("--provenance")
        .arg(&r)
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let record: serde_json::Value = serde_json::from_slice(&std::fs::read(r).unwrap()).unwrap();
    let actual = &record["decomposition"]["actual"];
    assert_eq!(actual["converged"], true);
    assert!(actual["managed_bytes"].as_u64().unwrap() > 0);
    assert!(actual["max_relative_residual"].as_f64().unwrap() < 1e-8);
}

#[cfg(feature = "kira")]
#[test]
fn manifest_tracks_only_selected_mex_files_and_committed_stdout() {
    use sha2::{Digest, Sha256};
    use std::{fs, process::Command};
    let root = tempfile::tempdir().unwrap();
    let source = root.path().join("mex");
    fs::create_dir(&source).unwrap();
    fs::write(
        source.join("matrix.mtx"),
        "%%MatrixMarket matrix coordinate integer general\n1 1 1\n1 1 7\n",
    )
    .unwrap();
    fs::write(source.join("features.tsv"), "g\tG\tGene Expression\n").unwrap();
    fs::write(source.join("barcodes.tsv"), "c\n").unwrap();
    fs::write(source.join("unrelated.txt"), "ignored").unwrap();
    let manifest = root.path().join("run.json");
    let run = || {
        Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
            .args(["sum", "--input"])
            .arg(&source)
            .arg("--provenance")
            .arg(&manifest)
            .output()
            .unwrap()
    };
    let result = run();
    assert!(result.status.success(), "{result:?}");
    let data: serde_json::Value = serde_json::from_slice(&fs::read(&manifest).unwrap()).unwrap();
    assert_eq!(data["status"], "complete");
    assert_eq!(data["sha256"].as_object().unwrap().len(), 3);
    assert_eq!(
        data["stdout_sha256"],
        Sha256::digest(b"7\n")
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    );
    assert!(
        data["build"]["features"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "kira")
    );
    assert!(
        data["build"]["compiler"]
            .as_str()
            .unwrap()
            .starts_with("rustc ")
    );
    assert!(data["build"]["target"].as_str().unwrap().contains('-'));
    assert_eq!(
        data["build"]["locked_sources"]["kira-scio"][0]["checksum"]
            .as_str()
            .unwrap()
            .len(),
        64
    );
    fs::remove_file(&manifest).unwrap();
    fs::write(source.join("matrix.mtx"), "invalid").unwrap();
    assert!(!run().status.success());
    assert!(!manifest.exists());
}
