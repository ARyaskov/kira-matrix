use kira_matrix::{
    CooMatrix, DuplicatePolicy, Elementwise, Layout, ProductLimits, Shape, SparseMatrix,
    ZeroPolicy, elementwise, spgemm,
};

#[test]
fn owned_cast_reuses_matching_dtype_and_sparse_structure() {
    let make = || {
        SparseMatrix::new(
            Shape::new(2, 3),
            Layout::Csc,
            vec![0_u32, 1, 1, 2],
            vec![0_u32, 1],
            vec![u32::MAX, 9],
        )
        .unwrap()
    };
    let same = make();
    let original = same.view();
    let offsets = original.indptr().as_ptr();
    let indices = original.indices().as_ptr();
    let data = original.data().as_ptr();
    let result = same.cast_into::<u32>().unwrap();
    assert_eq!(result.view().indptr().as_ptr(), offsets);
    assert_eq!(result.view().indices().as_ptr(), indices);
    assert_eq!(result.view().data().as_ptr(), data);

    let widened = make();
    let offsets = widened.view().indptr().as_ptr();
    let indices = widened.view().indices().as_ptr();
    let result = widened.cast_into::<u64>().unwrap();
    assert_eq!(result.view().indptr().as_ptr(), offsets);
    assert_eq!(result.view().indices().as_ptr(), indices);
    assert_eq!(result.view().data(), [u64::from(u32::MAX), 9]);
    assert!(make().cast_into::<u16>().is_err());
}

#[test]
fn mixed_sparse_storage_widens_during_binary_operations() {
    let left = CooMatrix::new(
        Shape::new(2, 2),
        vec![(0_u32, 0, u32::MAX), (1, 0, 2), (1, 1, 9)],
    )
    .unwrap()
    .compress(Layout::Csr, DuplicatePolicy::Reject, ZeroPolicy::Keep)
    .unwrap();
    let right = CooMatrix::new(
        Shape::new(2, 2),
        vec![(0_u64, 0, 3_u64), (0, 1, 5), (1, 0, 7)],
    )
    .unwrap()
    .compress(Layout::Csc, DuplicatePolicy::Reject, ZeroPolicy::Keep)
    .unwrap();
    let added = elementwise(
        left.view(),
        right.view(),
        Elementwise::Add,
        ZeroPolicy::Drop,
    )
    .unwrap();
    let expected = [u64::from(u32::MAX) + 3, 5, 9, 9];
    for (i, expected) in expected.into_iter().enumerate() {
        assert_eq!(
            added.view().get(i as u64 / 2, i as u64 % 2).unwrap(),
            expected
        );
    }
    let right = right.view().to_layout::<u64, u32>(Layout::Csr).unwrap();
    let limits = ProductLimits {
        output_entries: 4,
        row_candidates: 2,
        products: 5,
    };
    let result = spgemm(left.view(), right.view(), limits).unwrap();
    let expected = [3 * u64::from(u32::MAX), 5 * u64::from(u32::MAX), 69, 10];
    for (i, expected) in expected.into_iter().enumerate() {
        assert_eq!(
            result.view().get(i as u64 / 2, i as u64 % 2).unwrap(),
            expected
        );
    }
}

#[cfg(feature = "kira")]
#[test]
fn cli_binary_operations_preserve_values_with_native_csc_input() {
    use kira_matrix::market::{MarketMatrix, MarketOptions, read_matrix_market};
    use std::{fs, process::Command};

    let temp = tempfile::tempdir().unwrap();
    let mex = temp.path().join("mex");
    fs::create_dir(&mex).unwrap();
    fs::write(
        mex.join("features.tsv"),
        "g1\tg1\tGene Expression\ng2\tg2\tGene Expression\n",
    )
    .unwrap();
    fs::write(mex.join("barcodes.tsv"), "cell1\ncell2\n").unwrap();
    fs::write(
        mex.join("matrix.mtx"),
        "%%MatrixMarket matrix coordinate integer general\n2 2 3\n1 1 9007199254740993\n2 1 2\n2 2 9\n",
    )
    .unwrap();
    let right = temp.path().join("right.mtx");
    fs::write(
        &right,
        "%%MatrixMarket matrix coordinate integer general\n2 2 3\n1 1 3\n1 2 5\n2 1 7\n",
    )
    .unwrap();
    let output = temp.path().join("result.mtx");
    let large = 9_007_199_254_740_993_u64;
    for (command, expected) in [
        ("add", [large + 3, 5, 9, 9]),
        ("multiply", [3 * large, 0, 14, 0]),
        ("spgemm", [3 * large, 5 * large, 69, 10]),
    ] {
        let result = Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
            .args([
                command,
                "--positional",
                "--input-format",
                "scio-u64",
                "--input",
            ])
            .arg(&mex)
            .arg("--right")
            .arg(&right)
            .arg("--output")
            .arg(&output)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{command}: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        let content = fs::read(&output).unwrap();
        let MarketMatrix::Unsigned(matrix) =
            read_matrix_market(&content[..], MarketOptions::default()).unwrap()
        else {
            panic!("{command}: expected unsigned integer output");
        };
        for (i, expected) in expected.into_iter().enumerate() {
            assert_eq!(
                matrix.view().get(i as u64 / 2, i as u64 % 2).unwrap(),
                expected,
                "{command}"
            );
        }
    }
}

#[cfg(feature = "kira")]
#[test]
fn labelled_operands_require_matching_barcodes_and_gene_ids() {
    use std::{fs, process::Command};
    let root = tempfile::tempdir().unwrap();
    let file = |s: &str| root.path().join(s);
    let matrix = "%%MatrixMarket matrix coordinate integer general\n2 2 2\n1 1 3\n2 2 5\n";
    fs::write(file("matrix.mtx"), matrix).unwrap();
    fs::write(file("rhs.mtx"), matrix).unwrap();
    fs::write(file("barcodes.tsv"), "a\nb\n").unwrap();
    fs::write(file("features.tsv"), "g1\tX\ng2\tY\n").unwrap();
    let run = |rows: &str, cols: &str| {
        fs::write(file("rows"), rows).unwrap();
        fs::write(file("cols"), cols).unwrap();
        Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
            .args(["add", "--input"])
            .arg(root.path())
            .arg("--right")
            .arg(file("rhs.mtx"))
            .arg("--right-row-ids")
            .arg(file("rows"))
            .arg("--right-column-ids")
            .arg(file("cols"))
            .arg("--output")
            .arg(file("out.mtx"))
            .output()
            .unwrap()
    };
    assert!(!run("g2\ng1\n", "a\nb\n").status.success());
    assert!(!run("g1\ng2\n", "b\na\n").status.success());
    let ok = run("g1\ng2\n", "a\nb\n");
    assert!(ok.status.success(), "{ok:?}");
    for (id, valid) in [("g2\t2\ng1\t1\n", false), ("g1\t2\ng2\t1\n", true)] {
        fs::write(file("idf"), id).unwrap();
        let run = Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
            .args(["tfidf", "--input"])
            .arg(root.path())
            .args(["--input-state", "counts", "--idf"])
            .arg(file("idf"))
            .arg("--output")
            .arg(file("weights.mtx"))
            .output()
            .unwrap();
        assert_eq!(run.status.success(), valid, "{run:?}");
    }
}

#[test]
fn bare_operands_require_explicit_matching_and_preserve_text_ids() {
    use std::{fs, process::Command};
    let d = tempfile::tempdir().unwrap();
    let file = |s: &str| d.path().join(s);
    fs::write(
        file("a.mtx"),
        "%%MatrixMarket matrix coordinate integer general\n1 1 1\n1 1 5\n",
    )
    .unwrap();
    let run = |extra: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
            .current_dir(d.path())
            .args([
                "add", "--input", "a.mtx", "--right", "a.mtx", "--output", "out.mtx",
            ])
            .args(extra)
            .output()
            .unwrap()
    };
    assert!(!run(&[]).status.success());
    assert!(run(&["--positional"]).status.success());
    let id = format!(" 001{} ", "x".repeat(300));
    fs::write(file("left"), format!("{id}\n")).unwrap();
    let flags = [
        "--feature-ids",
        "left",
        "--observation-ids",
        "left",
        "--right-row-ids",
        "left",
        "--right-column-ids",
        "right",
    ];
    for (label, ok) in [(id.trim(), false), (id.as_str(), true)] {
        fs::write(file("right"), format!("{label}\r\n")).unwrap();
        let cmd = run(&flags);
        assert_eq!(cmd.status.success(), ok, "{cmd:?}");
    }
}
