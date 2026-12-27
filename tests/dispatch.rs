//! Exercise the command parser and the same numerical path across feature sets.
use std::process::Command;

#[test]
fn automatic_and_explicit_readers_share_execution_and_error_handling() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("table.mtx");
    std::fs::write(
        &path,
        "%%MatrixMarket matrix coordinate integer general\n3 2 3\n1 1 1\n2 1 2\n2 2 4\n",
    )
    .unwrap();
    let run = |format: &str, threads: &str| {
        Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
            .args([
                "sum",
                "--axis",
                "rows",
                "--threads",
                threads,
                "--input-format",
                format,
                "--input",
            ])
            .arg(&path)
            .output()
            .unwrap()
    };
    for (format, threads) in [("auto", "1"), ("matrix-market", "4")] {
        let result = run(format, threads);
        assert!(result.status.success(), "{:?}", result.stderr);
        assert_eq!(result.stdout, b"1\n6\n0\n");
    }
    let invalid = run("matrix-market", "0");
    assert!(!invalid.status.success());
    assert!(invalid.stdout.is_empty());
}
