#![cfg(feature = "kira")]

use kira_matrix::{
    Shape,
    integration::{kira_scio::Reader, scio},
};
use std::{path::Path, process::Command};

const FIXTURE: &str = "tests/fixtures/pbmc_umi";

fn check_pbmc(path: &Path) {
    let data = Reader::new(path).read_typed::<u64>().unwrap();
    assert_eq!(
        data.metadata.gene_ids,
        [
            "ENSG00000167286",
            "ENSG00000111640",
            "ENSG00000256553",
            "ENSG00000198888"
        ]
    );
    assert_eq!(
        data.metadata.gene_symbols,
        ["CD3D", "GAPDH", "TRAV1-2", "MT-ND1"]
    );
    assert_eq!(
        data.metadata.barcodes,
        ["s:l:AAACCCAAGGAGAGTA-1", "s:l:AAAGAACAGACGACTG-1"]
    );
    let matrix = scio(&data.matrix).unwrap();
    assert_eq!(matrix.shape(), Shape::new(4, 2));
    for (row, counts) in [[0, 6], [9, 5], [0, 0], [67, 11]].into_iter().enumerate() {
        for (col, expected) in counts.into_iter().enumerate() {
            assert_eq!(matrix.get(row as u64, col as u64).unwrap(), expected);
        }
    }
    let sums = Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
        .args(["sum", "--axis", "columns", "--input"])
        .arg(path)
        .output()
        .unwrap();
    assert!(
        sums.status.success(),
        "{}",
        String::from_utf8_lossy(&sums.stderr)
    );
    assert_eq!(
        String::from_utf8(sums.stdout)
            .unwrap()
            .lines()
            .collect::<Vec<_>>(),
        ["76", "22"]
    );
}

#[test]
fn published_pbmc_mex_preserves_integer_counts_and_axes() {
    check_pbmc(Path::new(FIXTURE));
}

#[test]
#[ignore = "requires kira-umi 0.1.0 on PATH"]
fn regenerate_pbmc_mex_with_published_umi() {
    let version = Command::new("kira-umi").arg("--version").output().unwrap();
    assert!(version.status.success());
    assert_eq!(
        String::from_utf8(version.stdout).unwrap().trim(),
        "kira-umi 0.1.0"
    );
    let root = tempfile::tempdir().unwrap();
    for gzip in [false, true] {
        let out = root.path().join(if gzip { "compressed" } else { "plain" });
        let mut cmd = Command::new("kira-umi");
        cmd.current_dir(FIXTURE)
            .args([
                "matrix",
                "--stdin",
                "counts.tsv",
                "--feature-map",
                "features.tsv",
                "--output-dir",
            ])
            .arg(&out);
        if gzip {
            cmd.arg("--gzip");
        }
        assert!(cmd.status().unwrap().success());
        assert!(
            out.join(if gzip { "matrix.mtx.gz" } else { "matrix.mtx" })
                .is_file()
        );
        check_pbmc(&out);
    }
}
