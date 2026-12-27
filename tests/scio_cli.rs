#![cfg(feature = "kira")]
use std::{
    fs,
    path::Path,
    process::{Command, Output},
};
fn run(input: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
        .arg(args[0])
        .arg("--input")
        .arg(input)
        .args(&args[1..])
        .output()
        .unwrap()
}
#[test]
fn shared_mex_labels_require_consent_and_keep_provenance() {
    use kira_matrix::integration::kira_scio::Reader;
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("A_matrix.mtx");
    fs::write(
        &p,
        "%%MatrixMarket matrix coordinate integer general\n1 1 1\n1 1 9\n",
    )
    .unwrap();
    let f = d.path().join("features.tsv");
    let b = d.path().join("A_barcodes.tsv");
    fs::write(&f, "g1\tMYC\tGene Expression\n").unwrap();
    fs::write(&b, "c1\n").unwrap();
    assert!(
        !run(&p, &["sum", "--input-format", "scio-f32"])
            .status
            .success()
    );
    let ok = run(
        &p,
        &["sum", "--input-format", "scio-f32", "--shared-labels"],
    );
    assert_eq!(ok.stdout, b"9\n");
    let m = Reader::new(&p)
        .with_shared_labels(true)
        .read_typed::<u64>()
        .unwrap()
        .metadata;
    assert_eq!(m.provenance.feature_path, Some(f));
    assert_eq!(m.provenance.barcode_path, Some(b));
}
