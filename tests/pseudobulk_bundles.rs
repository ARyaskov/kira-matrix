#![cfg(feature = "kira")]
use kira_matrix::{
    integration::{AssignmentUnit, CountBundle},
    market::MarketMatrix,
};
use std::{fs, io::Read, process::Command};

#[test]
fn labelled_bundles_preserve_group_identity_coverage_units_and_exact_values() {
    let d = tempfile::tempdir().unwrap();
    let path = |name: &str| d.path().join(name);
    fs::write(
        path("features.tsv"),
        "g2\tS\tGene Expression\ng1\tS\tGene Expression\ng3\tZ\tGene Expression\n",
    )
    .unwrap();
    fs::write(path("barcodes.tsv"), "b\na\nc\n").unwrap();
    fs::write(path("meta.tsv"),"barcode\tsample_id\tdonor_id\tcondition\na\ts1\td1\tcase\nc\ts2\td2\tcontrol\nb\ts1\td1\tcase\n").unwrap();
    let run = |format: &str, state: &str, target: &str| {
        Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
            .args(["pseudobulk", "--input"])
            .arg(path("matrix.mtx"))
            .args(["--bundle", format, "--input-state", state, "--metadata"])
            .arg(path("meta.tsv"))
            .arg("--output")
            .arg(path(target))
            .output()
            .unwrap()
    };
    fs::write(path("matrix.mtx"),"%%MatrixMarket matrix coordinate integer general\n3 3 4\n1 1 9007199254740993\n1 2 2\n2 1 1\n3 3 7\n").unwrap();
    for format in ["kira-scg", "kira-count"] {
        let result = run(format, "counts", format);
        assert!(result.status.success(), "{result:?}");
        let root = path(format);
        let design = fs::read_to_string(root.join("design.tsv")).unwrap();
        assert!(design.contains("pseudobulk_1\ts1\td1\tcase\t\tfalse\t2\t9007199254740996"));
        let mut coverage = String::new();
        flate2::read::GzDecoder::new(fs::File::open(root.join("coverage.tsv.gz")).unwrap())
            .read_to_string(&mut coverage)
            .unwrap();
        assert!(coverage.contains("pseudobulk_1\t2\t2\npseudobulk_2\t1\t1"));
        let manifest: serde_json::Value =
            serde_json::from_slice(&fs::read(root.join("provenance.json")).unwrap()).unwrap();
        assert_eq!(manifest["status"], "complete");
        assert_eq!(
            manifest["features_sha256"],
            manifest["output_axes"]["features_sha256"]
        );
        assert_ne!(
            manifest["observations_sha256"],
            manifest["output_axes"]["observations_sha256"]
        );
        assert!(manifest["output_axes"]["observations_sha256"].is_string());
        assert!(!run(format, "counts", format).status.success());
        assert_eq!(fs::read_to_string(root.join("design.tsv")).unwrap(), design);
    }
    assert!(
        fs::read_to_string(path("kira-scg/genes.tsv"))
            .unwrap()
            .contains("g2\tS\tGene Expression")
    );
    let bundle = CountBundle::read(&path("kira-count"), 8, 8).unwrap();
    assert_eq!(bundle.features.ids(), ["g2", "g1", "g3"]);
    assert_eq!(bundle.samples.ids(), ["pseudobulk_1", "pseudobulk_2"]);
    let MarketMatrix::Unsigned(m) = bundle.matrix else {
        panic!()
    };
    assert_eq!(m.view().get(0, 0).unwrap(), 9007199254740995);
    assert_eq!(m.view().get(2, 1).unwrap(), 7);
    assert_eq!(m.view().get(2, 0).unwrap(), 0);
    fs::write(
        path("matrix.mtx"),
        "%%MatrixMarket matrix coordinate real general\n3 3 2\n1 1 2.5\n2 3 0.25\n",
    )
    .unwrap();
    assert!(
        !run("kira-scg", "fractional-counts", "invalid")
            .status
            .success()
    );
    assert!(!path("invalid").exists());
    let result = run("kira-count", "fractional-counts", "weighted");
    assert!(result.status.success(), "{result:?}");
    let weighted = CountBundle::read(&path("weighted"), 8, 8).unwrap();
    assert_eq!(weighted.unit, AssignmentUnit::Weighted);
    let MarketMatrix::Real(m) = weighted.matrix else {
        panic!()
    };
    assert_eq!(m.view().get(1, 1).unwrap(), 0.25);
}

#[test]
fn pooling_is_explicit_and_failed_exports_leave_no_partial_files() {
    let root = tempfile::tempdir().unwrap();
    let file = |s: &str| root.path().join(s);
    fs::write(
        file("matrix.mtx"),
        "%%MatrixMarket matrix coordinate integer general\n1 2 2\n1 1 3\n1 2 7\n",
    )
    .unwrap();
    fs::write(file("features.tsv"), "g\tg\n").unwrap();
    fs::write(file("barcodes.tsv"), "a\nb\n").unwrap();
    let run = |flags: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
            .args(["pseudobulk", "--input"])
            .arg(root.path())
            .args([
                "--input-state",
                "counts",
                "--bundle",
                "kira-scg",
                "--group-by",
                "condition",
                "--metadata",
            ])
            .arg(file("meta"))
            .arg("--output")
            .arg(file("bundle"))
            .args(flags)
            .output()
            .unwrap()
    };
    fs::write(
        file("meta"),
        "barcode\tsample_id\tcondition\tdonor\na\tS1\tc\tA\nb\tS1\tc\tB\n",
    )
    .unwrap();
    assert!(!run(&[]).status.success());
    fs::write(
        file("meta"),
        "barcode\tsample_id\tcondition\na\tS1\tc\nb\tS2\tc\n",
    )
    .unwrap();
    assert!(!run(&[]).status.success());
    assert!(!file("bundle").exists());
    assert_eq!(fs::read_dir(root.path()).unwrap().count(), 4);
    let result = run(&["--allow-mixed-samples"]);
    assert!(result.status.success(), "{result:?}");
    assert!(
        fs::read_to_string(file("bundle/design.tsv"))
            .unwrap()
            .contains("\t2\t10\ttrue\tc\n")
    );
}

#[test]
fn pooling_preserves_members_and_rejects_mixed_conditions() {
    let root = tempfile::tempdir().unwrap();
    let file = |s: &str| root.path().join(s);
    fs::write(
        file("matrix.mtx"),
        "%%MatrixMarket matrix coordinate integer general\n1 2 2\n1 1 2\n1 2 5\n",
    )
    .unwrap();
    fs::write(file("features.tsv"), "G\tX\n").unwrap();
    fs::write(file("barcodes.tsv"), "a\nb\n").unwrap();
    let invoke = |extra: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
            .current_dir(root.path())
            .args([
                "pseudobulk",
                "--input",
                "matrix.mtx",
                "--input-state",
                "counts",
                "--bundle",
                "kira-count",
                "--group-by",
                "cluster",
                "--metadata",
                "meta",
                "--output",
                "bulk",
                "--allow-mixed-samples",
            ])
            .args(extra)
            .output()
            .unwrap()
    };
    let meta = |condition: &str| {
        fs::write(file("meta"),format!("barcode\tsample_id\tdonor\tcondition\tcluster\na\tS1\tD1\tcase\tA\nb\tS2\tD2\t{condition}\tA\n")).unwrap()
    };
    meta("control");
    assert!(!invoke(&["--allow-mixed-donors"]).status.success());
    meta("case");
    assert!(!invoke(&[]).status.success());
    let cmd = invoke(&["--allow-mixed-donors"]);
    assert!(cmd.status.success(), "{cmd:?}");
    let data: serde_json::Value =
        serde_json::from_slice(&fs::read(file("bulk/membership.json")).unwrap()).unwrap();
    assert_eq!(data[0]["n_donors"], 2);
    assert_eq!(data[0]["members"][1]["donor_id"], "D2");
    assert_eq!(data[0]["exclude_from_independent_replicates"], true);
    fs::write(file("regroup"), "barcode\tsample_id\npseudobulk_1\tpool\n").unwrap();
    let cmd = Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
        .current_dir(root.path())
        .args([
            "pseudobulk",
            "--input",
            "bulk",
            "--input-state",
            "counts",
            "--bundle",
            "kira-count",
            "--metadata",
            "regroup",
            "--output",
            "again",
        ])
        .output()
        .unwrap();
    assert!(cmd.status.success(), "{cmd:?}");
    assert!(
        fs::read_to_string(file("again/design.tsv"))
            .unwrap()
            .contains("\tn_samples\t")
    );
    assert!(
        !fs::read_to_string(file("again/design.tsv"))
            .unwrap()
            .contains("n_cells")
    );
}

#[test]
fn source_units_round_trip_and_mixed_assays_do_not_collapse() {
    use kira_matrix::dataset::MeasurementUnit;
    let d = tempfile::tempdir().unwrap();
    let p = d.path();
    fs::write(
        p.join("matrix.mtx"),
        "%%MatrixMarket matrix coordinate integer general\n2 1 2\n1 1 5\n2 1 3\n",
    )
    .unwrap();
    fs::write(p.join("barcodes.tsv"), "x\n").unwrap();
    fs::write(p.join("meta"), "barcode\tsample_id\nx\tS\n").unwrap();
    let run = |kind: &str| {
        fs::write(
            p.join("features.tsv"),
            format!("g1\tX\tGene Expression\ng2\tX\t{kind}\n"),
        )
        .unwrap();
        Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
            .current_dir(p)
            .args([
                "pseudobulk",
                "--input",
                "matrix.mtx",
                "--bundle",
                "kira-count",
                "--input-state",
                "counts",
                "--measurement-unit",
                "umi",
                "--feature-type",
                "all",
                "--metadata",
                "meta",
                "--output",
                "bundle",
            ])
            .output()
            .unwrap()
    };
    assert!(!run("Antibody Capture").status.success());
    assert!(!p.join("bundle").exists());
    let cmd = run("Gene Expression");
    assert!(cmd.status.success(), "{cmd:?}");
    let bundle = CountBundle::read(&p.join("bundle"), 8, 8).unwrap();
    assert_eq!(bundle.source_unit, MeasurementUnit::Umi);
    assert_eq!(bundle.feature_type.as_deref(), Some("Gene Expression"));
    for unit in ["umi", "read"] {
        let cmd = Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
            .current_dir(p)
            .args([
                "sum",
                "--input",
                "bundle",
                "--input-state",
                "counts",
                "--measurement-unit",
                unit,
            ])
            .output()
            .unwrap();
        assert_eq!(cmd.status.success(), unit == "umi", "{cmd:?}");
    }
    fs::write(p.join("wrong.txt"), "g2\ng1\n").unwrap();
    let mismatch = Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
        .current_dir(p)
        .args(["var", "--input", "bundle", "--feature-ids", "wrong.txt"])
        .output()
        .unwrap();
    assert!(!mismatch.status.success());
    assert!(mismatch.stdout.is_empty());
    let path = p.join("bundle/metadata.json");
    let mut meta: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    meta["coverage"] = "missing".into();
    fs::write(path, serde_json::to_vec(&meta).unwrap()).unwrap();
    assert!(CountBundle::read(&p.join("bundle"), 8, 8).is_err());
}
