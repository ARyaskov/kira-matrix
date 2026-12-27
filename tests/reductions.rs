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

#[test]
fn compensated_reductions_recover_small_terms_in_both_layouts() {
    use kira_matrix::{Axis, Layout, Numeric, Shape, SparseMatrix, WideSum, matvec};

    let input = SparseMatrix::<f64>::new(
        Shape::new(2, 3),
        Layout::Csr,
        vec![0, 3, 4],
        vec![0, 1, 2, 0],
        vec![1e16, 1.0, -1e16, 1.0],
    )
    .unwrap();
    let workers = std::num::NonZeroUsize::new(4).unwrap();
    for layout in [Layout::Csr, Layout::Csc] {
        let converted = input.view().to_layout::<u32, u64>(layout).unwrap();
        let view = converted.view();
        assert_eq!(view.sum().unwrap(), 2.0);
        assert_eq!(view.sums(Axis::Rows).unwrap(), [1.0, 1.0]);
        assert_eq!(view.sums_parallel(Axis::Rows, workers).unwrap(), [1.0, 1.0]);
        assert_eq!(matvec(view, &[1.0; 3]).unwrap(), [1.0, 1.0]);
        assert_eq!(view.sum_wide().unwrap(), WideSum::Real(2.0));
        let expected = [WideSum::Real(1.0); 2];
        assert_eq!(
            view.sums_wide_parallel(Axis::Rows, workers).unwrap(),
            expected
        );
        assert_eq!(
            view.matvec_wide(&[Numeric::Float(1.0); 3]).unwrap(),
            expected
        );
    }
}

#[test]
fn compensated_stream_total_recovers_roundoff_in_either_coordinate_order() {
    let directory = tempfile::tempdir().unwrap();
    let matrix = directory.path().join("input.mtx");
    for (order, coordinates) in [
        ("csr", "1 1 1e16\n1 2 -1e16\n2 1 1\n"),
        ("csc", "1 1 1e16\n2 1 1\n1 2 -1e16\n"),
    ] {
        std::fs::write(
            &matrix,
            format!("%%MatrixMarket matrix coordinate real general\n2 2 3\n{coordinates}"),
        )
        .unwrap();
        let result = Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
            .args(["sum", "--stream-order", order, "--input"])
            .arg(&matrix)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert_eq!(result.stdout, b"1\n");
    }
}
