use std::process::Command;

#[test]
fn wide_cli_reductions_preserve_integer_range_and_signed_products() {
    let directory = tempfile::tempdir().unwrap();
    let matrix = directory.path().join("input.mtx");
    let vector = directory.path().join("vector.txt");
    std::fs::write(
        &matrix,
        "%%MatrixMarket matrix coordinate integer general\n1 2 2\n1 1 18446744073709551615\n1 2 1\n",
    )
    .unwrap();
    std::fs::write(&vector, "-1\n2\n").unwrap();
    for args in [
        vec![],
        vec!["--axis", "rows"],
        vec!["--stream-order", "csr"],
    ] {
        let result = Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
            .args(["sum", "--input"])
            .arg(&matrix)
            .args(args)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert_eq!(result.stdout, b"18446744073709551616\n");
    }
    let matvec = || {
        Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
            .args(["matvec", "--input"])
            .arg(&matrix)
            .arg("--vector")
            .arg(&vector)
            .output()
            .unwrap()
    };
    let result = matvec();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(result.stdout, b"-18446744073709551613\n");

    std::fs::write(&vector, format!("{}\n2\n", i128::MAX)).unwrap();
    let overflow = matvec();
    assert!(!overflow.status.success());
    assert!(String::from_utf8_lossy(&overflow.stderr).contains("integer multiplication"));
}
