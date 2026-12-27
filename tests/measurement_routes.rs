use std::{fs, process::Command};

#[test]
fn count_validation_precedes_streamed_and_external_output() {
    let d = tempfile::tempdir().unwrap();
    let file = d.path().join("a.mtx");
    let output = d.path().join("out.mtx");
    for (value, valid) in [("1.5", false), ("-1", false), ("2", true)] {
        fs::write(
            &file,
            format!("%%MatrixMarket matrix coordinate real general\n1 1 1\n1 1 {value}\n"),
        )
        .unwrap();
        for args in [
            vec!["sum", "--stream-order", "csr"],
            vec![
                "canonicalize",
                "--external",
                "--output",
                output.to_str().unwrap(),
            ],
        ] {
            let run = Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
                .args(args)
                .arg("--input")
                .arg(&file)
                .args(["--input-state", "counts"])
                .output()
                .unwrap();
            assert_eq!(run.status.success(), valid, "{run:?}");
            if !valid {
                assert!(run.stdout.is_empty() && !output.exists());
            }
        }
    }
}

#[cfg(feature = "kira")]
#[test]
fn declared_counts_in_dense_cache_must_be_integral() {
    let d = tempfile::tempdir().unwrap();
    let file = d.path().join("expr.bin");
    kira_matrix::integration::kira_shared_sc_cache::write_expr_bin(&file, 1, 2, &[2.0, 0.5])
        .unwrap();
    for state in ["counts", "fractional-counts"] {
        let result = Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
            .args(["sum", "--input-state", state, "--input"])
            .arg(&file)
            .output()
            .unwrap();
        assert_eq!(
            result.status.success(),
            state == "fractional-counts",
            "{result:?}"
        );
    }
}

#[test]
fn both_stacked_matrices_must_satisfy_paired_declarations() {
    let d = tempfile::tempdir().unwrap();
    let a = d.path().join("a.mtx");
    let b = d.path().join("b.mtx");
    let out = d.path().join("out.mtx");
    for (x, y) in [(-1, 2), (2, -1), (2, 3)] {
        for (path, v) in [(&a, x), (&b, y)] {
            fs::write(
                path,
                format!("%%MatrixMarket matrix coordinate integer general\n1 1 1\n1 1 {v}\n"),
            )
            .unwrap();
        }
        let run = Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
            .args(["vstack", "--input"])
            .arg(&a)
            .arg("--right")
            .arg(&b)
            .arg("--output")
            .arg(&out)
            .args(["--left-state", "counts", "--right-state", "counts"])
            .output()
            .unwrap();
        assert_eq!(run.status.success(), x > 0 && y > 0, "{run:?}");
    }
}
