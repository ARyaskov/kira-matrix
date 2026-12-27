use std::{fs, process::Command};

#[test]
fn streaming_is_independent_of_eager_matrix_capacity() {
    let d = tempfile::tempdir().unwrap();
    let path = d.path().join("matrix.mtx");
    fs::write(
        &path,
        "%%MatrixMarket matrix coordinate integer general\n2 2 3\n1 1 1\n1 2 5\n2 2 2\n",
    )
    .unwrap();
    let run = |extra: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
            .args(["sum", "--max-entries", "1", "--input"])
            .arg(&path)
            .args(extra)
            .output()
            .unwrap()
    };
    assert!(!run(&[]).status.success());
    assert_eq!(run(&["--stream-order", "csr"]).stdout, b"8\n");
    assert!(
        !run(&["--stream-order", "csr", "--max-input-entries", "2"])
            .status
            .success()
    );
}
