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

#[test]
fn binary_results_share_one_entry_limit_and_allow_cancellation() {
    let d = tempfile::tempdir().unwrap();
    let left = d.path().join("a.mtx");
    let right = d.path().join("b.mtx");
    let out = d.path().join("result.mtx");
    let header = "%%MatrixMarket matrix coordinate integer general\n1 2 1\n";
    std::fs::write(&left, format!("{header}1 1 7\n")).unwrap();
    std::fs::write(&right, format!("{header}1 2 9\n")).unwrap();
    let run = |command: &str| {
        std::process::Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
            .args([command, "--positional", "--input"])
            .arg(&left)
            .arg("--right")
            .arg(&right)
            .args(["--max-entries", "1", "--output"])
            .arg(&out)
            .output()
            .unwrap()
    };
    for op in ["add", "vstack", "hstack"] {
        let r = run(op);
        assert!(!r.status.success(), "{r:?}");
        assert!(!out.exists());
    }
    assert!(run("multiply").status.success());
    std::fs::write(&right, format!("{header}1 1 7\n")).unwrap();
    assert!(run("subtract").status.success());
}
