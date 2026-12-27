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

#[test]
fn byte_budget_charges_operands_scratch_and_axis_buffers_before_publication() {
    let d = tempfile::tempdir().unwrap();
    let file = d.path().join("source.mtx");
    std::fs::write(
        &file,
        "%%MatrixMarket matrix coordinate integer general\n2 2 4\n1 1 1\n1 2 2\n2 1 3\n2 2 4\n",
    )
    .unwrap();
    let out = d.path().join("out.mtx");
    let run = |bytes: &str, cmd: &str, extra: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
            .arg(cmd)
            .arg("--input")
            .arg(&file)
            .args(["--max-memory-bytes", bytes])
            .args(extra)
            .output()
            .unwrap()
    };
    assert_eq!(run("6200", "sum", &[]).stdout, b"10\n");
    let args = [
        "--positional",
        "--output",
        out.to_str().unwrap(),
        "--right",
        file.to_str().unwrap(),
    ];
    assert!(!run("6200", "add", &args).status.success());
    assert!(!out.exists());
    let ok = run("100000", "add", &args);
    assert!(ok.status.success(), "{ok:?}");
    let error = run(
        "10000",
        "spmm",
        &["--right", "never-open", "--right-columns", "1000"],
    );
    assert!(String::from_utf8_lossy(&error.stderr).contains("worker scratch"));
}

#[test]
fn normalized_count_transforms_are_nonnegative_but_standardized_values_can_be_signed() {
    let folder = tempfile::tempdir().unwrap();
    let input = folder.path().join("values.mtx");
    for (value, nonnegative) in [("-0.5", false), ("2.5", true)] {
        fs::write(
            &input,
            format!("%%MatrixMarket matrix coordinate real general\n1 1 1\n1 1 {value}\n"),
        )
        .unwrap();
        for (state, accepted) in [
            ("normalized", nonnegative),
            ("log-transformed", nonnegative),
            ("standardized", true),
        ] {
            for flags in [Vec::new(), vec!["--stream-order", "csr"]] {
                let run = Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
                    .args(["sum", "--input-state", state, "--input"])
                    .arg(&input)
                    .args(flags)
                    .output()
                    .unwrap();
                assert_eq!(run.status.success(), accepted, "{run:?}");
            }
        }
    }
}
