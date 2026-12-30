use std::{fs, io::Cursor, process::Command};

use kira_matrix::{
    CooMatrix, DuplicatePolicy, Layout, Shape, ZeroPolicy,
    market::{MarketMatrix, MarketOptions, read_matrix_market, write_matrix_market},
};

#[test]
fn matrix_market_preserves_large_unsigned_values_and_symmetry() {
    let text = b"%%MatrixMarket matrix coordinate integer symmetric\n% test\n3 3 3\n3 1 18446744073709551615\n2 2 9007199254740993\n3 2 0\n";
    let options = MarketOptions {
        layout: Layout::Csc,
        ..MarketOptions::default()
    };
    let MarketMatrix::Unsigned(matrix) = read_matrix_market(Cursor::new(text), options).unwrap()
    else {
        panic!("integer input should preserve unsigned precision");
    };
    let view = matrix.view();
    assert_eq!(view.get(0, 2).unwrap(), u64::MAX);
    assert_eq!(view.get(2, 0).unwrap(), u64::MAX);
    assert_eq!(view.get(1, 1).unwrap(), (1 << 53) + 1);
    assert_eq!((view.nnz(), view.count_nonzero()), (5, 3));
    let mut encoded = Vec::new();
    write_matrix_market(&mut encoded, view).unwrap();
    let MarketMatrix::Unsigned(decoded) =
        read_matrix_market(Cursor::new(encoded), options).unwrap()
    else {
        panic!("unsigned output should preserve integer input");
    };
    assert_eq!(
        decoded.view().entries().collect::<Vec<_>>(),
        view.entries().collect::<Vec<_>>()
    );
}

#[test]
fn matrix_market_checks_counts_ranges_width_and_duplicate_policy() {
    let header = "%%MatrixMarket matrix coordinate integer general\n";
    for data in [
        "2 3 1\n",
        "2 3 0\n1 1 1\n",
        "2 3 1\n0 1 5\n",
        "2 3 1\n2 4 5\n",
        "2 3 1\n1 1 18446744073709551616\n",
        "2 3 2\n1 1 -1\n2 1 18446744073709551615\n",
    ] {
        assert!(
            read_matrix_market(
                Cursor::new(format!("{header}{data}")),
                MarketOptions::default()
            )
            .is_err(),
            "{data}"
        );
    }
    let repeated = format!("{header}2 3 2\n1 1 2\n1 1 3\n");
    assert!(
        read_matrix_market(
            Cursor::new(&repeated),
            MarketOptions {
                duplicates: DuplicatePolicy::Reject,
                ..MarketOptions::default()
            }
        )
        .is_err()
    );
    assert!(
        read_matrix_market(
            Cursor::new(&repeated),
            MarketOptions {
                max_entries: 1,
                ..MarketOptions::default()
            }
        )
        .is_err()
    );
}

#[test]
fn writing_f32_values_preserves_the_exact_stored_value_when_read_as_f64() {
    let matrix = CooMatrix::new(Shape::new(1, 1), vec![(0_u32, 0, 0.1_f32)])
        .unwrap()
        .compress(Layout::Csr, DuplicatePolicy::Reject, ZeroPolicy::Keep)
        .unwrap();
    let mut encoded = Vec::new();
    write_matrix_market(&mut encoded, matrix.view()).unwrap();
    let MarketMatrix::Real(decoded) =
        read_matrix_market(Cursor::new(encoded), MarketOptions::default()).unwrap()
    else {
        panic!("expected real output");
    };
    assert_eq!(decoded.view().data(), [f64::from(0.1_f32)]);
}

#[test]
fn cli_keeps_integer_output_exact_and_does_not_replace_output_after_failure() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("input.mtx");
    let output = dir.path().join("output.mtx");
    fs::write(&input, "%%MatrixMarket matrix coordinate integer general\n2 3 3\n2 1 9007199254740993\n2 1 2\n1 3 0\n").unwrap();
    let invoke = |command| {
        let mut program = Command::new(env!("CARGO_BIN_EXE_kira-matrix"));
        program.arg(command).arg("--input").arg(&input);
        program
    };
    let sum = invoke("sum").args(["--axis", "rows"]).output().unwrap();
    assert!(
        sum.status.success(),
        "{}",
        String::from_utf8_lossy(&sum.stderr)
    );
    assert_eq!(sum.stdout, b"0\n9007199254740995\n");

    let success = invoke("transpose")
        .arg("--output")
        .arg(&output)
        .output()
        .unwrap();
    assert!(
        success.status.success(),
        "{}",
        String::from_utf8_lossy(&success.stderr)
    );
    let expected = fs::read(&output).unwrap();
    let actual = String::from_utf8_lossy(&expected);
    assert!(actual.contains("3 2 2\n"));
    assert!(actual.contains("1 2 9007199254740995\n"));

    let fail = invoke("log1p")
        .args(["--input-state", "counts"])
        .arg("--output")
        .arg(&output)
        .output()
        .unwrap();
    assert!(!fail.status.success());
    assert!(String::from_utf8_lossy(&fail.stderr).contains("not exactly representable in f64"));
    assert_eq!(fs::read(output).unwrap(), expected);
    assert!(!invoke("validate").output().unwrap().status.success());
}

#[cfg(feature = "kira")]
#[test]
fn upstream_kira_buffers_are_borrowed_and_cache_cli_is_exact() {
    use kira_matrix::integration::{
        kira_scio::SoaCscMatrix,
        kira_shared_sc_cache::{
            SharedCacheWriteInput, read_shared_cache_snapshot, write_shared_cache,
        },
        scio, shared_cache,
    };
    let f32_csc =
        SoaCscMatrix::<f32>::try_from_csc(2, 3, vec![0, 1, 2], vec![1, 0], vec![1.5, 2.5]).unwrap();
    let view = scio(&f32_csc).unwrap();
    assert_eq!(view.shape(), Shape::new(3, 2));
    assert!(std::ptr::eq(view.data(), f32_csc.values()));
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("kira-organelle.bin");
    write_shared_cache(
        &file,
        &SharedCacheWriteInput {
            genes: &[
                "gene-A".to_owned(),
                "gene-B".to_owned(),
                "gene-C".to_owned(),
            ],
            barcodes: &["cell-A".to_owned(), "cell-B".to_owned()],
            col_ptr: &[0, 1, 3],
            row_idx: &[1, 0, 1],
            values_u32: &[u32::MAX, 7, 4],
            ..Default::default()
        },
    )
    .unwrap();
    let mapping = read_shared_cache_snapshot(&file).unwrap();
    let view = shared_cache(&mapping).unwrap();
    assert!(std::ptr::eq(view.data(), mapping.values_u32()));
    assert!(std::ptr::eq(view.indices(), mapping.row_idx()));
    let result = Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
        .args(["sum", "--input"])
        .arg(file)
        .args(["--axis", "rows"])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(result.stdout, b"7\n4294967299\n0\n");
}

#[test]
fn streaming_sum_handles_huge_shape_and_validates_late_records() {
    use kira_matrix::market::{StreamSum, stream_matrix_market_sum};
    let text = "%%MatrixMarket matrix coordinate integer general\n5000000000 5 3\n1 1 18446744073709551615\n5000000000 2 9007199254740993\n5000000000 5 8\n";
    let actual = stream_matrix_market_sum(Cursor::new(text), Layout::Csr, 3).unwrap();
    assert_eq!(
        actual,
        StreamSum::Integer(i128::from(u64::MAX) + (1_i128 << 53) + 9)
    );
    for malformed in [
        text.replace("5000000000 5 8", "5000000000 1 8"),
        text.replace("5000000000 5 8", "5000000000 2 8"),
        text.replace("5000000000 5 8", "5000000000 6 8"),
        text.replace("5000000000 5 8", ""),
    ] {
        assert!(stream_matrix_market_sum(Cursor::new(malformed), Layout::Csr, 3).is_err());
    }
}

#[cfg(feature = "npz")]
#[test]
fn zip_and_array_limits_and_dtype_are_enforced() {
    use kira_matrix::npz::{NpzLimits, NpzMatrix, NpzStorage, read_npz, write_npz};
    let matrix = CooMatrix::new(Shape::new(2, 3), vec![(0_u32, 1, u64::MAX), (1, 0, 0)])
        .unwrap()
        .compress(Layout::Csr, DuplicatePolicy::Reject, ZeroPolicy::Keep)
        .unwrap();
    let encoded = write_npz(Cursor::new(Vec::new()), matrix.view(), NpzStorage::Coo)
        .unwrap()
        .into_inner();
    let read = |bytes, limits| {
        read_npz(
            Cursor::new(bytes),
            limits,
            DuplicatePolicy::Reject,
            ZeroPolicy::Keep,
        )
    };
    let NpzMatrix::U64(decoded) = read(&encoded[..], NpzLimits::default()).unwrap() else {
        panic!("expected exact u64");
    };
    assert_eq!(decoded.view().data(), [u64::MAX, 0]);
    assert!(
        read(
            &encoded[..],
            NpzLimits {
                archive_bytes: 30,
                ..NpzLimits::default()
            }
        )
        .is_err()
    );
    assert!(
        read(
            &encoded[..],
            NpzLimits {
                uncompressed_bytes: 30,
                ..NpzLimits::default()
            }
        )
        .is_err()
    );
    assert!(read(&encoded[..encoded.len() - 4], NpzLimits::default()).is_err());
}

#[test]
fn cli_multiplication_and_fusion_use_the_numerical_core() {
    let directory = tempfile::tempdir().unwrap();
    let input = directory.path().join("matrix.mtx");
    let output = directory.path().join("output.mtx");
    fs::write(
        &input,
        "%%MatrixMarket matrix coordinate integer general\n2 2 3\n1 1 2\n1 2 1\n2 2 3\n",
    )
    .unwrap();
    let invoke = |command| {
        let mut program = Command::new(env!("CARGO_BIN_EXE_kira-matrix"));
        program
            .arg(command)
            .arg("--input")
            .arg(&input)
            .arg("--output")
            .arg(&output);
        program
    };
    let product = invoke("spgemm")
        .arg("--positional")
        .arg("--right")
        .arg(&input)
        .output()
        .unwrap();
    assert!(
        product.status.success(),
        "{}",
        String::from_utf8_lossy(&product.stderr)
    );
    let encoded = fs::read_to_string(&output).unwrap();
    assert!(encoded.contains("1 1 4\n1 2 5\n2 2 9\n"));
    let fused = invoke("run")
        .args(["--operations", "scale:4,sqrt,clip:0:2"])
        .output()
        .unwrap();
    assert!(
        fused.status.success(),
        "{}",
        String::from_utf8_lossy(&fused.stderr)
    );
    let encoded = fs::read_to_string(&output).unwrap();
    assert!(encoded.contains("1 1 2\n1 2 2\n2 2 2\n"));
}

#[cfg(feature = "kira")]
#[test]
fn expression_cache_public_sum_uses_dense_row_major_mapping() {
    use kira_matrix::integration::kira_shared_sc_cache::write_expr_bin;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("expr.bin");
    write_expr_bin(&path, 2, 3, &[0.5, 1.0, 2.0, 4.0, 8.0, 16.0]).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
        .args(["sum", "--axis", "columns", "--input"])
        .arg(path)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(result.stdout, b"4.5\n9\n18\n");
}

#[test]
fn external_merge_preserves_order_counts_and_atomic_output() {
    let dir = tempfile::tempdir().unwrap();
    let scratch = dir.path().join("scratch");
    fs::create_dir(&scratch).unwrap();
    let input = dir.path().join("unsorted.mtx");
    let output = dir.path().join("ordered.mtx");
    fs::write(&input,
        "%%MatrixMarket matrix coordinate integer general\n5000000000 4 9\n4 2 6\n2 4 19\n1 3 9007199254740993\n5 4 0\n1 1 5\n4 2 2\n5000000000 4 23\n1 3 3\n1 3 4\n",
    ).unwrap();
    let invoke = || {
        let mut program = Command::new(env!("CARGO_BIN_EXE_kira-matrix"));
        program
            .args([
                "canonicalize",
                "--external",
                "--run-entries",
                "1",
                "--merge-fan-in",
                "2",
            ])
            .arg("--temp-dir")
            .arg(&scratch)
            .arg("--input")
            .arg(&input)
            .arg("--output")
            .arg(&output);
        program
    };
    let result = invoke().output().unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let expected = "%%MatrixMarket matrix coordinate integer general\n5000000000 4 6\n1 1 5\n1 3 9007199254741000\n2 4 19\n4 2 8\n5 4 0\n5000000000 4 23\n";
    assert_eq!(fs::read_to_string(&output).unwrap(), expected);
    let reject = invoke().arg("--reject-duplicates").output().unwrap();
    assert!(!reject.status.success());
    assert!(String::from_utf8_lossy(&reject.stderr).contains("duplicate coordinate"));
    let no_space = invoke().args(["--max-temp-bytes", "300"]).output().unwrap();
    assert!(!no_space.status.success());
    assert_eq!(fs::read_to_string(&output).unwrap(), expected);
    assert_eq!(fs::read_dir(&scratch).unwrap().count(), 0);
}

#[test]
fn external_float_merge_retains_duplicate_traversal_order() {
    use kira_matrix::market::{ExternalOptions, canonicalize_external};
    let data = "%%MatrixMarket matrix coordinate real general\n2 2 5\n1 1 10000000000000000\n2 2 7\n1 1 -10000000000000000\n2 1 9\n1 1 3\n";
    let mut out = Vec::new();
    canonicalize_external(
        Cursor::new(data),
        &mut out,
        None,
        ExternalOptions {
            layout: Layout::Csc,
            duplicates: DuplicatePolicy::Sum,
            zeros: ZeroPolicy::Keep,
            run_entries: std::num::NonZeroUsize::new(1).unwrap(),
            merge_fan_in: 2,
            max_records: 5,
            max_temp_bytes: 16384,
        },
    )
    .unwrap();
    let MarketMatrix::Real(matrix) =
        read_matrix_market(Cursor::new(out), MarketOptions::default()).unwrap()
    else {
        panic!("expected real output");
    };
    assert_eq!(matrix.view().data(), [3.0, 9.0, 7.0]);
}

#[cfg(feature = "npz")]
#[test]
fn npz_byte_limits_are_independent_of_sparse_entry_limits() {
    use kira_matrix::npz::{NpzStorage, write_npz};

    let directory = tempfile::tempdir().unwrap();
    let npz = directory.path().join("counts.npz");
    let output = directory.path().join("out.mtx");
    let matrix = CooMatrix::new(Shape::new(2, 3), vec![(0_u64, 2, 7_u64), (1, 1, 13)])
        .unwrap()
        .compress(Layout::Csr, DuplicatePolicy::Reject, ZeroPolicy::Keep)
        .unwrap();
    write_npz(
        fs::File::create(&npz).unwrap(),
        matrix.view(),
        NpzStorage::Csr,
    )
    .unwrap();
    let archive_bytes = fs::metadata(&npz).unwrap().len();
    let run = |limit: &str, value: u64| {
        Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
            .arg("convert")
            .arg("--input")
            .arg(&npz)
            .arg("--output")
            .arg(&output)
            .args(["--max-entries", "2", limit, &value.to_string()])
            .output()
            .unwrap()
    };
    for (limit, value, expected_error) in [
        (
            "--max-npz-archive-bytes",
            archive_bytes - 1,
            "NPZ archive bytes",
        ),
        ("--max-npz-uncompressed-bytes", 1, "NPZ uncompressed bytes"),
    ] {
        let rejected = run(limit, value);
        assert!(!rejected.status.success());
        assert!(
            String::from_utf8_lossy(&rejected.stderr).contains(expected_error),
            "{rejected:?}"
        );
        assert!(!output.exists());
    }
    for (limit, value) in [
        ("--max-npz-archive-bytes", archive_bytes),
        ("--max-npz-uncompressed-bytes", archive_bytes),
        ("--max-npz-expansion-ratio", 1),
    ] {
        let accepted = run(limit, value);
        assert!(accepted.status.success(), "{accepted:?}");
        let MarketMatrix::Unsigned(decoded) = read_matrix_market(
            fs::read(&output).unwrap().as_slice(),
            MarketOptions::default(),
        )
        .unwrap() else {
            panic!("expected exact integer counts");
        };
        assert_eq!(decoded.view().shape(), matrix.view().shape());
        assert_eq!(decoded.view().get(0, 2).unwrap(), 7);
        assert_eq!(decoded.view().get(1, 1).unwrap(), 13);
    }
}

#[cfg(feature = "kira")]
#[test]
fn expression_cache_preserves_ids_display_symbols_and_transform() {
    use kira_matrix::integration::kira_shared_sc_cache::{
        ExprBinWriteInput, ExprCacheMode, ExprTransform, expr_bin::write_expr_bin_with_ids,
    };

    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("expr.bin");
    write_expr_bin_with_ids(
        &file,
        &ExprBinWriteInput {
            genes: 2,
            samples: 3,
            values: &[0.5, 1.0, 2.0, 4.0, 8.0, 9.0],
            mode: ExprCacheMode::Cell,
            transform: ExprTransform::LOG1P_CP10K,
            gene_names: Some(&["DUP".into(), "DUP".into()]),
            sample_names: Some(&["S3".into(), "S1".into(), "S2".into()]),
        },
        Some(&["002".into(), "001".into()]),
    )
    .unwrap();

    let cli = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
            .args(args)
            .arg("--input")
            .arg(&file)
            .output()
            .unwrap()
    };
    for (args, expected) in [
        (&["obs"][..], b"\"S3\"\n\"S1\"\n\"S2\"\n".as_slice()),
        (&["var"][..], b"\"002\"\n\"001\"\n".as_slice()),
        (&["var", "--symbols"][..], b"\"DUP\"\n\"DUP\"\n".as_slice()),
    ] {
        let result = cli(args);
        assert!(result.status.success(), "{result:?}");
        assert_eq!(result.stdout, expected);
    }
    let result = cli(&["inspect"]);
    assert!(result.status.success(), "{result:?}");
    let output = String::from_utf8(result.stdout).unwrap();
    for field in [
        "dtype\tF32",
        "mode\tCell",
        "transform_kind\tLogNormalized",
        "scale_factor\t10000",
        "log_base\tNatural",
        "pseudocount\t1",
    ] {
        assert!(
            output.lines().any(|line| line == field),
            "{field}: {output}"
        );
    }

    let ids = dir.path().join("ids.txt");
    for (contents, valid) in [("002\n001\n", true), ("001\n002\n", false)] {
        fs::write(&ids, contents).unwrap();
        let result = cli(&["shape", "--feature-ids", ids.to_str().unwrap()]);
        assert_eq!(result.status.success(), valid, "{result:?}");
    }
}

#[cfg(feature = "kira")]
#[test]
fn exact_expression_cache_dispatch_and_checked_sums() {
    use kira_matrix::integration::kira_shared_sc_cache::{
        ExprCacheMode,
        expr_bin::counts::{ExprCountsWriteInput, write_expr_counts_with_ids},
    };

    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("expr.bin");
    let write = |values| {
        write_expr_counts_with_ids(
            &file,
            &ExprCountsWriteInput {
                genes: 2,
                samples: 3,
                values,
                mode: ExprCacheMode::Sample,
                gene_names: Some(&["DUP".into(), "DUP".into()]),
                sample_names: Some(&["A".into(), "B".into(), "C".into()]),
            },
            Some(&["ID-1".into(), "ID-2".into()]),
        )
        .unwrap();
    };
    let cli = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
            .args(args)
            .arg("--input")
            .arg(&file)
            .output()
            .unwrap()
    };
    write(&[16_777_217, 1, 9_007_199_254_740_993, 4, 5, 6]);
    for (args, expected) in [
        (&["shape"][..], b"2\t3\n".as_slice()),
        (&["var"][..], b"\"ID-1\"\n\"ID-2\"\n".as_slice()),
        (&["obs"][..], b"\"A\"\n\"B\"\n\"C\"\n".as_slice()),
        (&["validate"][..], b"valid\n".as_slice()),
        (&["sum"][..], b"9007199271518226\n".as_slice()),
        (
            &["sum", "--axis", "rows"][..],
            b"9007199271518211\n15\n".as_slice(),
        ),
        (
            &["sum", "--axis", "columns"][..],
            b"16777221\n6\n9007199254740999\n".as_slice(),
        ),
    ] {
        let result = cli(args);
        assert!(result.status.success(), "{result:?}");
        assert_eq!(result.stdout, expected, "{args:?}");
    }
    let result = cli(&["inspect"]);
    assert!(result.status.success(), "{result:?}");
    let output = String::from_utf8(result.stdout).unwrap();
    assert!(output.lines().any(|line| line == "dtype\tU64"), "{output}");
    assert!(
        output
            .lines()
            .any(|line| line == "transform_kind\tRawCounts"),
        "{output}"
    );

    write(&[u64::MAX, 1, 0, 1, 0, 0]);
    for args in [
        &["sum"][..],
        &["sum", "--axis", "rows"],
        &["sum", "--axis", "columns"],
    ] {
        let result = cli(args);
        assert!(!result.status.success(), "{result:?}");
        assert!(
            String::from_utf8_lossy(&result.stderr).contains("integer addition"),
            "{result:?}"
        );
    }
}
