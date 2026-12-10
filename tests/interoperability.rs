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
        kira_shared_sc_cache::{SharedCacheWriteInput, mmap_shared_cache, write_shared_cache},
        scio, shared_cache,
    };
    let f32_csc =
        SoaCscMatrix::try_from_csc(2, 3, vec![0, 1, 2], vec![1, 0], vec![1.5, 2.5]).unwrap();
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
        },
    )
    .unwrap();
    let mapping = mmap_shared_cache(&file).unwrap();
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
