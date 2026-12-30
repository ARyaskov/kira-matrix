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
    let report = d.path().join("provenance.json");
    assert!(
        run(
            &p,
            &[
                "sum",
                "--input-format",
                "scio-f32",
                "--shared-labels",
                "--provenance",
                report.to_str().unwrap()
            ]
        )
        .status
        .success()
    );
    let record: serde_json::Value = serde_json::from_slice(&fs::read(report).unwrap()).unwrap();
    for path in [&f, &b] {
        assert_eq!(
            record["sha256"][path.to_str().unwrap()]
                .as_str()
                .unwrap()
                .len(),
            64
        );
    }
    assert_eq!(
        record["axes"]["features_sha256"].as_str().unwrap().len(),
        64
    );
    assert_eq!(record["precision_losses"], 0);
    assert_eq!(m.provenance.feature_path, Some(f));
    assert_eq!(m.provenance.barcode_path, Some(b));
}
#[test]
fn preserve_missing_separately_from_measured_zeros() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("table.tsv");
    let text = "gene\tA\tB\nG1\t0\t2\nG2\t6\n";
    fs::write(&file, text).unwrap();
    assert!(
        !run(&file, &["sum", "--input-format", "scio-f32"])
            .status
            .success()
    );
    assert_eq!(
        run(
            &file,
            &["sum", "--input-format", "scio-f32", "--missing-as-zero"]
        )
        .stdout,
        b"8\n"
    );
    let data = kira_matrix::integration::masked_table(text, '\t', 4).unwrap();
    let mask = data.missing().unwrap().view();
    assert!(mask.get(1, 1).unwrap());
    assert!(!mask.get(0, 0).unwrap());
    assert_eq!(data.primary().matrix().view().get(1, 0).unwrap(), 2.0);
}
#[test]
fn exact_counts_do_not_pass_through_float() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("matrix.mtx");
    fs::write(
        &file,
        "%%MatrixMarket matrix coordinate integer general\n1 1 1\n1 1 9007199254740993\n",
    )
    .unwrap();
    assert_eq!(
        run(&file, &["sum", "--input-format", "scio-u64"]).stdout,
        b"9007199254740993\n"
    );
    assert!(
        !run(&file, &["sum", "--input-format", "scio-f32"])
            .status
            .success()
    );
    fs::write(
        &file,
        "%%MatrixMarket matrix coordinate real general\n1 1 1\n1 1 2.25\n",
    )
    .unwrap();
    assert_eq!(
        run(&file, &["sum", "--input-format", "scio-f64"]).stdout,
        b"2.25\n"
    );
    assert!(
        !run(&file, &["sum", "--input-format", "scio-u64"])
            .status
            .success()
    );
}
#[test]
fn strict_duplicate_policy_precedes_output() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("matrix.mtx");
    let out = d.path().join("output.mtx");
    fs::write(
        &p,
        "%%MatrixMarket matrix coordinate integer general\n1 1 2\n1 1 3\n1 1 7\n",
    )
    .unwrap();
    for format in ["scio-f32", "scio-u64", "scio-f64", "matrix-market"] {
        assert_eq!(run(&p, &["sum", "--input-format", format]).stdout, b"10\n");
        for result in [
            run(&p, &["validate", "--input-format", format]),
            run(
                &p,
                &[
                    "convert",
                    "--input-format",
                    format,
                    "--reject-duplicates",
                    "--output",
                    out.to_str().unwrap(),
                ],
            ),
        ] {
            assert!(!result.status.success());
            assert!(
                String::from_utf8_lossy(&result.stderr).contains("duplicate"),
                "{result:?}"
            );
            assert!(!out.exists());
        }
    }
}
#[test]
fn repeated_symbols_do_not_replace_versioned_ids() {
    let d = tempfile::tempdir().unwrap();
    fs::write(
        d.path().join("matrix.mtx"),
        "%%MatrixMarket matrix coordinate integer general\n2 1 1\n2 1 7\n",
    )
    .unwrap();
    fs::write(
        d.path().join("features.tsv"),
        "ENSG000001.5\tA\nENSG000002.3\tA\n",
    )
    .unwrap();
    assert_eq!(
        run(d.path(), &["var", "--input-format", "scio-u64"]).stdout,
        b"\"ENSG000001.5\"\n\"ENSG000002.3\"\n"
    );
    assert_eq!(
        run(
            d.path(),
            &["var", "--input-format", "scio-u64", "--symbols"]
        )
        .stdout,
        b"\"A\"\n\"A\"\n"
    );
}
#[test]
fn observation_axis_is_explicit_only_on_bare_matrices() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("matrix.mtx");
    let out = d.path().join("out.mtx");
    fs::write(
        &p,
        "%%MatrixMarket matrix coordinate integer general\n2 2 4\n1 1 1\n1 2 9\n2 1 3\n2 2 1\n",
    )
    .unwrap();
    for (format, axis, expected) in [
        ("scio-u64", None, "25\n75\n"),
        ("matrix-market", Some("columns"), "25\n75\n"),
        ("matrix-market", Some("rows"), "10\n75\n"),
    ] {
        let mut args = vec![
            "normalize",
            "--input-state",
            "counts",
            "--input-format",
            format,
            "--target-sum",
            "100",
            "--output",
            out.to_str().unwrap(),
        ];
        if let Some(dir) = axis {
            args.extend(["--observations", dir]);
        }
        let result = run(&p, &args);
        assert!(result.status.success(), "{result:?}");
        let input = fs::read_to_string(&out).unwrap();
        let col: String = input
            .lines()
            .skip(2)
            .filter(|l| l.split_whitespace().nth(1) == Some("1"))
            .map(|l| format!("{}\n", l.split_whitespace().last().unwrap()))
            .collect();
        assert_eq!(col, expected);
    }
}

#[test]
fn mixed_modalities_require_scope_and_have_independent_totals() {
    let d = tempfile::tempdir().unwrap();
    fs::write(
        d.path().join("matrix.mtx"),
        "%%MatrixMarket matrix coordinate integer general\n3 1 3\n1 1 1\n2 1 90\n3 1 9\n",
    )
    .unwrap();
    fs::write(
        d.path().join("features.tsv"),
        "a\tA\tGene Expression\nb\tB\tAntibody Capture\nc\tC\tGene Expression\n",
    )
    .unwrap();
    fs::write(d.path().join("barcodes.tsv"), "c1\n").unwrap();
    let out = d.path().join("normalized.mtx");
    let mut args = vec![
        "normalize",
        "--input-state",
        "counts",
        "--input-format",
        "scio-u64",
        "--target-sum",
        "100",
        "--output",
        out.to_str().unwrap(),
    ];
    assert!(String::from_utf8_lossy(&run(d.path(), &args).stderr).contains("mixed modalities"));
    args.push("--feature-type");
    for (scope, expected) in [
        ("Gene Expression", "100\n"),
        ("separate", "200\n"),
        ("all", "100\n"),
    ] {
        args.push(scope);
        let result = run(d.path(), &args);
        assert!(result.status.success(), "{result:?}");
        assert_eq!(run(&out, &["sum"]).stdout, expected.as_bytes());
        args.pop();
    }
}

#[test]
fn automatic_mex_orientation_needs_both_sidecars() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("matrix.mtx");
    fs::write(
        &p,
        "%%MatrixMarket matrix coordinate integer general\n2 1 2\n1 1 1\n2 1 3\n",
    )
    .unwrap();
    let out = d.path().join("values.mtx");
    let args = [
        "normalize",
        "--input-state",
        "counts",
        "--target-sum",
        "100",
        "--output",
        out.to_str().unwrap(),
    ];
    assert!(String::from_utf8_lossy(&run(&p, &args).stderr).contains("--observations"));
    fs::write(d.path().join("features.tsv"), "a\tA\nb\tB\n").unwrap();
    fs::write(d.path().join("barcodes.tsv"), "cell\n").unwrap();
    for input in [p.as_path(), d.path()] {
        let result = run(input, &args);
        assert!(result.status.success(), "{result:?}");
        assert_eq!(run(&out, &["sum"]).stdout, b"100\n");
        assert!(
            String::from_utf8_lossy(&run(input, &["inspect"]).stdout)
                .contains("observations\tcolumns")
        );
    }
}

#[test]
fn pseudobulk_requires_compatible_counts_while_aggregate_is_generic() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("input.mtx");
    fs::write(
        &p,
        "%%MatrixMarket matrix coordinate real general\n1 1 1\n1 1 0.5\n",
    )
    .unwrap();
    let groups = d.path().join("groups");
    fs::write(&groups, "0\n").unwrap();
    let out = d.path().join("out.mtx");
    let mut args = vec![
        "aggregate",
        "--observations",
        "rows",
        "--output",
        out.to_str().unwrap(),
        "--groups",
        groups.to_str().unwrap(),
        "--group-count",
        "1",
    ];
    assert!(run(&p, &args).status.success());
    let cells = d.path().join("cells.tsv");
    fs::write(&cells, "cell1\n").unwrap();
    fs::write(&groups, "barcode\tsample_id\ncell1\tA\n").unwrap();
    args[0] = "pseudobulk";
    args[5] = "--metadata";
    args[7] = "--cell-ids";
    args[8] = cells.to_str().unwrap();
    assert!(!run(&p, &args).status.success());
    args.push("--input-state");
    for state in [
        "normalized",
        "log-transformed",
        "counts",
        "fractional-counts",
    ] {
        args.push(state);
        let r = run(&p, &args);
        assert_eq!(r.status.success(), state == "fractional-counts", "{r:?}");
        args.pop();
    }
    args.extend(["fractional-counts", "--measurement-unit", "umi"]);
    assert!(!run(&p, &args).status.success());
}

#[test]
fn pseudobulk_aligns_distinct_donors_and_cell_types_by_barcode() {
    let d = tempfile::tempdir().unwrap();
    fs::write(
        d.path().join("matrix.mtx"),
        "%%MatrixMarket matrix coordinate integer general\n1 3 3\n1 1 3\n1 2 100\n1 3 4\n",
    )
    .unwrap();
    fs::write(d.path().join("features.tsv"), "g\tG\n").unwrap();
    fs::write(d.path().join("barcodes.tsv"), "B\nA\nC\n").unwrap();
    let m = d.path().join("cells.tsv");
    let out = d.path().join("out.mtx");
    let args = [
        "pseudobulk",
        "--input-state",
        "counts",
        "--metadata",
        m.to_str().unwrap(),
        "--group-by",
        "sample_id,type",
        "--output",
        out.to_str().unwrap(),
    ];
    let header = "barcode\tsample_id\ttype\n";
    fs::write(&m, format!("{header}C\td1\tT\nA\td2\tB\nB\td1\tT\n")).unwrap();
    let result = run(d.path(), &args);
    assert!(result.status.success(), "{result:?}");
    assert_eq!(
        result.stdout,
        b"group_id\tsample_id\ttype\tn_cells\n0\td1\tT\t2\n1\td2\tB\t1\n"
    );
    assert_eq!(run(&out, &["sum", "--axis", "columns"]).stdout, b"7\n100\n");
    for invalid in ["A", "D"] {
        fs::write(
            &m,
            format!("{header}C\td1\tT\nA\td2\tB\n{invalid}\td1\tT\n"),
        )
        .unwrap();
        assert!(!run(d.path(), &args).status.success());
    }
}

#[test]
fn declared_count_aggregation_is_exact_for_float_inputs() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("in.mtx");
    let g = d.path().join("ids");
    let o = d.path().join("out.mtx");
    fs::write(
        &p,
        "%%MatrixMarket matrix coordinate real general\n2 1 2\n1 1 9007199254740992\n2 1 1\n",
    )
    .unwrap();
    fs::write(&g, "0\n0\n").unwrap();
    let result = run(
        &p,
        &[
            "aggregate",
            "--observations",
            "rows",
            "--input-state",
            "counts",
            "--groups",
            g.to_str().unwrap(),
            "--group-count",
            "1",
            "--output",
            o.to_str().unwrap(),
        ],
    );
    assert!(result.status.success(), "{result:?}");
    assert_eq!(run(&o, &["sum"]).stdout, b"9007199254740993\n");
}

#[test]
fn strict_validation_sees_duplicates_hidden_by_zero_elision() {
    use std::io::Write;
    let dir = tempfile::tempdir().unwrap();
    for name in ["matrix.mtx", "matrix.mtx.gz"] {
        let p = dir.path().join(name);
        for (row, valid) in [(1, false), (2, true)] {
            let matrix = format!(
                "%%MatrixMarket matrix coordinate integer general\n2 1 2\n1 1 0\n{row} 1 5\n"
            );
            if name.ends_with(".gz") {
                let mut gzip = flate2::write::GzEncoder::new(
                    fs::File::create(&p).unwrap(),
                    flate2::Compression::fast(),
                );
                gzip.write_all(matrix.as_bytes()).unwrap();
                gzip.finish().unwrap();
            } else {
                fs::write(&p, matrix).unwrap();
            }
            let report = run(&p, &["inspect", "--input-format", "scio-u64"]);
            assert!(
                String::from_utf8_lossy(&report.stdout)
                    .contains(&format!("merged_duplicates\t{}\n", usize::from(!valid)))
            );
            let check = run(&p, &["validate", "--input-format", "scio-u64"]);
            assert_eq!(check.status.success(), valid, "{check:?}");
            if !valid {
                assert!(String::from_utf8_lossy(&check.stderr).contains("duplicate"));
            }
        }
    }
}

#[test]
fn fractional_mex_uses_verified_composite_observation_keys() {
    let d = tempfile::tempdir().unwrap();
    let dir = d.path();
    fs::write(
        dir.join("matrix.mtx"),
        "%%MatrixMarket matrix coordinate real general\n1 2 2\n1 1 1.25\n1 2 0.5\n",
    )
    .unwrap();
    fs::write(dir.join("features.tsv"), "g\tG\n").unwrap();
    fs::write(dir.join("barcodes.tsv"), "B\nA\n").unwrap();
    let design = dir.join("design.tsv");
    let keys = dir.join("ids.tsv");
    let out = dir.join("out.mtx");
    fs::write(&design, "barcode\tsample_id\nA\td1\nB\td2\n").unwrap();
    let args = [
        "pseudobulk",
        "--metadata",
        design.to_str().unwrap(),
        "--input-state",
        "fractional-counts",
        "--sample-key",
        "--cell-ids",
        keys.to_str().unwrap(),
        "--output",
        out.to_str().unwrap(),
    ];
    fs::write(&keys, "d2\tB\nd1\tA\n").unwrap();
    let result = run(dir, &args);
    assert!(result.status.success(), "{result:?}");
    assert_eq!(
        run(&out, &["sum", "--axis", "columns"]).stdout,
        b"0.5\n1.25\n"
    );
    for invalid in ["d1\tA\nd2\tB\n", "d2\tB\nd1\tC\n", "\tB\nd1\tA\n"] {
        fs::write(&keys, invalid).unwrap();
        assert!(!run(dir, &args).status.success());
    }
}
#[test]
fn fused_operations_share_logarithm_state_checks() {
    let d = tempfile::tempdir().unwrap();
    let input = d.path().join("in.mtx");
    let output = d.path().join("out.mtx");
    fs::write(
        &input,
        "%%MatrixMarket matrix coordinate integer general\n1 1 1\n1 1 2\n",
    )
    .unwrap();
    for command in ["run", "explain"] {
        let invoke = |state: &str, ops: &str| {
            let mut args = vec![command, "--operations", ops, "--input-state", state];
            if command == "run" {
                args.extend(["--output", output.to_str().unwrap()]);
            }
            run(&input, &args)
        };
        assert!(!invoke("log-transformed", "log1p").status.success());
        assert!(!invoke("counts", "log1p,scale:2,log1p").status.success());
        let result = invoke("counts", "scale:2,log1p");
        assert!(result.status.success(), "{result:?}");
    }
}

#[test]
fn shared_cache_uses_embedded_keys_for_metadata_and_pseudobulk() {
    use kira_matrix::integration::kira_shared_sc_cache::{
        SharedCacheWriteInput, write_shared_cache,
    };
    let d = tempfile::tempdir().unwrap();
    let cache = d.path().join("rna.kira-organelle.bin");
    write_shared_cache(
        &cache,
        &SharedCacheWriteInput {
            genes: &["shared".into(), "shared".into()],
            feature_ids: Some(&["g2".into(), "g1".into()]),
            barcodes: &["B".into(), "A".into()],
            col_ptr: &[0, 1, 2],
            row_idx: &[1, 0],
            values_u32: &[7, 3],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(run(&cache, &["obs"]).stdout, b"\"B\"\n\"A\"\n");
    assert_eq!(run(&cache, &["var"]).stdout, b"\"g2\"\n\"g1\"\n");
    assert_eq!(
        run(&cache, &["var", "--symbols"]).stdout,
        b"\"shared\"\n\"shared\"\n"
    );
    let wrong = d.path().join("wrong-ids");
    fs::write(&wrong, "A\nB\n").unwrap();
    assert!(
        !run(
            &cache,
            &["obs", "--observation-ids", wrong.to_str().unwrap()]
        )
        .status
        .success()
    );
    let meta = d.path().join("design.tsv");
    fs::write(&meta, "sample_id\tbarcode\nx\tA\ny\tB\n").unwrap();
    let out = d.path().join("out.mtx");
    let pairs = d.path().join("keys");
    let mut args = vec![
        "pseudobulk",
        "--input-state",
        "counts",
        "--metadata",
        meta.to_str().unwrap(),
        "--output",
        out.to_str().unwrap(),
    ];
    let result = run(&cache, &args);
    assert!(result.status.success(), "{:?}", result.stderr);
    let expected = fs::read_to_string(&out).unwrap();
    assert!(expected.contains("1 1 3\n") && expected.contains("2 2 7\n"));
    args.extend(["--cell-ids", pairs.to_str().unwrap(), "--sample-key"]);
    fs::write(&pairs, "x\tA\ny\tB\n").unwrap();
    assert!(!run(&cache, &args).status.success());
    fs::write(&pairs, "y\tB\nx\tA\n").unwrap();
    assert!(run(&cache, &args).status.success());
    assert_eq!(fs::read_to_string(out).unwrap(), expected);
}

#[test]
fn raw_measurements_cannot_be_hidden_by_reduction_or_rounding() {
    let d = tempfile::tempdir().unwrap();
    let path = d.path().join("matrix.mtx");
    for (a, b) in [
        ("0.5", "0.5"),
        ("-1", "3"),
        ("1.00000001", "0"),
        ("18446744073709551616", "0"),
        ("2", "3"),
    ] {
        fs::write(
            &path,
            format!("%%MatrixMarket matrix coordinate real general\n1 1 2\n1 1 {a}\n1 1 {b}\n"),
        )
        .unwrap();
        for fmt in ["matrix-market", "scio-f32", "scio-f64"] {
            let result = run(
                &path,
                &["sum", "--input-format", fmt, "--input-state", "counts"],
            );
            assert_eq!(result.status.success(), a == "2", "{fmt} {a}: {result:?}");
        }
    }
    for token in [
        "1.000000000000000001",
        "9007199254740993.0",
        "1e-999",
        "1.25e2",
    ] {
        fs::write(
            &path,
            format!("%%MatrixMarket matrix coordinate real general\n1 1 1\n1 1 {token}\n"),
        )
        .unwrap();
        assert_eq!(
            run(&path, &["sum", "--input-state", "counts"])
                .status
                .success(),
            token == "1.25e2"
        );
    }
}

#[test]
fn biological_axes_cannot_be_relabelled_by_shape() {
    for columns in [2, 3] {
        let d = tempfile::tempdir().unwrap();
        let p = d.path();
        fs::write(p.join("matrix.mtx"), format!("%%MatrixMarket matrix coordinate integer general\n2 {columns} 3\n1 1 10\n1 2 3\n2 2 2\n")).unwrap();
        fs::write(p.join("features.tsv"), "id1\tA\nid2\tB\n").unwrap();
        fs::write(
            p.join("barcodes.tsv"),
            ["x\n", "y\n", "z\n"][..columns].concat(),
        )
        .unwrap();
        let output = p.join("out.mtx");
        for axis in ["rows", "columns"] {
            let cmd = run(
                p,
                &[
                    "normalize",
                    "--observations",
                    axis,
                    "--input-state",
                    "counts",
                    "--target-sum",
                    "100",
                    "--output",
                    output.to_str().unwrap(),
                ],
            );
            assert_eq!(cmd.status.success(), axis == "columns", "{cmd:?}");
            if axis == "rows" {
                assert!(!output.exists());
                assert!(String::from_utf8_lossy(&cmd.stderr).contains("orientation"));
            }
        }
        let data = fs::read_to_string(output).unwrap();
        assert!(data.lines().any(|l| l == "1 2 60"));
        assert!(data.lines().any(|l| l == "2 2 40"));
    }
}

#[test]
fn checked_real_counts_reject_rounded_tokens_and_duplicate_totals() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("matrix.mtx");
    let out = d.path().join("canonical.mtx");
    for (values, ok) in [
        ("1.000000000000000001 0", false),
        ("9007199254740993.0 0", false),
        ("9007199254740992 1", false),
        ("1.25e2 1", true),
    ] {
        let (a, b) = values.split_once(' ').unwrap();
        fs::write(
            &p,
            format!("%%MatrixMarket matrix coordinate real general\n1 1 2\n1 1 {a}\n1 1 {b}\n"),
        )
        .unwrap();
        for fmt in ["matrix-market", "scio-f64"] {
            let result = run(
                &p,
                &["sum", "--input-state", "counts", "--input-format", fmt],
            );
            assert_eq!(result.status.success(), ok, "{fmt} {values} {result:?}");
            if ok {
                assert_eq!(result.stdout, b"126\n");
            }
        }
        let result = run(
            &p,
            &[
                "canonicalize",
                "--external",
                "--run-entries",
                "1",
                "--output",
                out.to_str().unwrap(),
                "--input-state",
                "counts",
            ],
        );
        assert_eq!(result.status.success(), ok, "{values} {result:?}");
        assert_eq!(out.exists(), ok);
    }
}

#[test]
fn provenance_cannot_authorize_positional_operands() {
    let dir = tempfile::tempdir().unwrap();
    let file = |s: &str| dir.path().join(s);
    fs::write(
        file("matrix.mtx"),
        "%%MatrixMarket matrix coordinate integer general\n1 1 1\n1 1 2\n",
    )
    .unwrap();
    for report in [false, true] {
        let mut args = Command::new(env!("CARGO_BIN_EXE_kira-matrix"));
        args.current_dir(dir.path()).args([
            "add",
            "--input",
            "matrix.mtx",
            "--input-format",
            "scio-u64",
            "--right",
            "matrix.mtx",
            "--output",
            "sum.mtx",
        ]);
        if report {
            args.args(["--provenance", "run.json"]);
        }
        assert!(!args.output().unwrap().status.success());
        assert!(!file("sum.mtx").exists());
    }
}
