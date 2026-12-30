#![cfg(feature = "kira")]

use std::fs;

use kira_matrix::integration::{
    kira_scio::{ExpressionScale, Reader},
    kira_shared_sc_cache::{SharedCacheWriteInput, read_shared_cache_snapshot, write_shared_cache},
    masked_table, scio, shared_cache,
};
use kira_matrix::{Axis, Shape};

#[test]
fn mex_and_shared_cache_agree_by_original_feature_and_barcode() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let features = ["gene-03.2", "gene-01.5", "gene-02.1"];
    let cells = ["0002-1", "0001-1"];
    fs::write(
        path.join("features.tsv"),
        "gene-03.2\tShared symbol\tGene Expression\ngene-01.5\tShared symbol\tGene Expression\ngene-02.1\tOther\tGene Expression\n",
    )
    .unwrap();
    fs::write(path.join("barcodes.tsv"), "0002-1\n0001-1\n").unwrap();
    fs::write(
        path.join("matrix.mtx"),
        format!(
            "%%MatrixMarket matrix coordinate integer general\n3 2 4\n3 2 11\n1 1 {}\n2 2 5\n2 1 3\n",
            u32::MAX
        ),
    )
    .unwrap();
    let dataset = Reader::new(path)
        .with_expression_scale(ExpressionScale::RawReadCounts)
        .read_typed::<u64>()
        .unwrap();

    let axis = kira_matrix::integration::scio_features(&dataset.metadata).unwrap();
    assert_eq!(axis.ids(), features);
    assert_eq!(
        axis.fields()["feature_types"],
        kira_matrix::MetadataColumn::Text(vec![Some("Gene Expression".into()); 3])
    );
    assert_eq!(
        axis.fields()["symbol"],
        kira_matrix::MetadataColumn::Text(vec![
            Some("Shared symbol".into()),
            Some("Shared symbol".into()),
            Some("Other".into())
        ])
    );
    let cache = path.join("kira-organelle.bin");
    write_shared_cache(
        &cache,
        &SharedCacheWriteInput {
            genes: &features.map(str::to_owned),
            barcodes: &cells.map(str::to_owned),
            col_ptr: &[0, 2, 4],
            row_idx: &[0, 1, 1, 2],
            values_u32: &[u32::MAX, 3, 5, 11],
            ..Default::default()
        },
    )
    .unwrap();
    let cache = read_shared_cache_snapshot(&cache).unwrap();
    assert_eq!(cache.genes().to_vec(), features);
    assert_eq!(cache.barcodes().to_vec(), cells);
    assert_eq!(dataset.metadata.gene_ids, features);
    assert_eq!(dataset.metadata.barcodes, cells);
    assert_eq!(
        dataset.metadata.gene_symbols,
        ["Shared symbol", "Shared symbol", "Other"]
    );
    let mex = scio(&dataset.matrix).unwrap();
    let cache_view = shared_cache(&cache).unwrap();
    assert_eq!(mex.shape(), Shape::new(3, 2));
    assert_eq!(cache_view.shape(), mex.shape());
    assert!(std::ptr::eq(cache_view.data(), cache.values_u32()));
    for (row, values) in [[u64::from(u32::MAX), 0], [3, 5], [0, 11]]
        .into_iter()
        .enumerate()
    {
        for (col, expected) in values.into_iter().enumerate() {
            let (row, col) = (row as u64, col as u64);
            assert_eq!(mex.get(row, col).unwrap(), expected);
            assert_eq!(u64::from(cache_view.get(row, col).unwrap()), expected);
        }
    }
    assert_eq!(
        cache_view.sums(Axis::Columns).unwrap(),
        [u64::from(u32::MAX) + 3, 16]
    );
}

#[test]
fn two_cell_pseudobulk_keeps_exact_counts_and_controls_for_group_order() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    fs::write(path.join("features.tsv"), "g3\tThree\ng1\tOne\ng2\tTwo\n").unwrap();
    fs::write(path.join("barcodes.tsv"), "cell-z\ncell-a\n").unwrap();
    fs::write(
        path.join("matrix.mtx"),
        "%%MatrixMarket matrix coordinate integer general\n3 2 4\n1 1 9007199254740993\n1 2 2\n2 1 3\n3 2 11\n",
    )
    .unwrap();
    let dataset = Reader::new(path).read_typed::<u64>().unwrap();
    assert_eq!(dataset.metadata.gene_ids, ["g3", "g1", "g2"]);
    assert_eq!(dataset.metadata.barcodes, ["cell-z", "cell-a"]);
    let observations = scio(&dataset.matrix).unwrap().transpose();
    let pooled = observations.group_rows(&[0, 0], 1).unwrap();
    assert_eq!(pooled.view().shape(), Shape::new(1, 3));
    assert_eq!(
        pooled.view().sums(Axis::Columns).unwrap(),
        [9_007_199_254_740_995, 3, 11]
    );
    let split = observations.group_rows(&[1, 0], 2).unwrap();
    for (row, expected) in [[2, 0, 11], [9_007_199_254_740_993, 3, 0]]
        .into_iter()
        .enumerate()
    {
        for (col, expected) in expected.into_iter().enumerate() {
            assert_eq!(split.view().get(row as u64, col as u64).unwrap(), expected);
        }
    }
}

#[test]
fn psi_style_table_keeps_missing_values_distinct_from_zero_by_event_and_cell() {
    let dataset = masked_table(
        "event\tcell-z\tcell-a\nexon-02\t\t0\nexon-01\t0.75\t0.25\n",
        '\t',
        4,
    )
    .unwrap();
    assert_eq!(dataset.obs().ids(), ["cell-z", "cell-a"]);
    assert_eq!(dataset.var().ids(), ["exon-02", "exon-01"]);
    let view = dataset.masked_primary().unwrap();
    assert_eq!(view.get(0, 0).unwrap(), None);
    assert_eq!(view.get(1, 0).unwrap(), Some(0.0));
    assert_eq!(view.get(0, 1).unwrap(), Some(0.75));
    assert_eq!(view.get(1, 1).unwrap(), Some(0.25));
    let moments = view
        .moments_with_policy(
            Axis::Columns,
            1,
            kira_matrix::dataset::CoveragePolicy::KeepPartial,
        )
        .unwrap();
    assert_eq!(
        (moments[0].count, moments[0].mean, moments[0].variance),
        (1, Some(0.0), None)
    );
    assert_eq!(
        (moments[1].count, moments[1].mean, moments[1].variance),
        (2, Some(0.5), Some(0.125))
    );
}

#[test]
fn count_bundle_uses_sample_labels_and_validates_producer_units() {
    use kira_matrix::integration::CountBundle;
    use std::io::Write;
    let d = tempfile::tempdir().unwrap();
    let gzip = |name: &str, text: &str| {
        let mut file = flate2::write::GzEncoder::new(
            fs::File::create(d.path().join(name)).unwrap(),
            flate2::Compression::fast(),
        );
        file.write_all(text.as_bytes()).unwrap();
        file.finish().unwrap();
    };
    gzip("samples.tsv.gz", "s02\ns01\n");
    gzip("features.tsv.gz", "A\nB\nC\n");
    let manifest = d.path().join("metadata.json");
    for (field, unit, value) in [
        ("integer", "integer_assignments", "9007199254740993"),
        ("real", "weighted_assignments", "1.25"),
    ] {
        gzip(
            "matrix.mtx.gz",
            &format!(
                "%%MatrixMarket matrix coordinate {field} general\n3 2 2\n1 1 {value}\n3 2 7\n"
            ),
        );
        let mut metadata = serde_json::json!({"schema_version":1,"tool_version":"0.1.0","shape":[3,2],"rows":"features","columns":"samples","matrix_field":field,"value_units":unit});
        fs::write(&manifest, metadata.to_string()).unwrap();
        let data = CountBundle::read(d.path(), 3, 2).unwrap();
        assert_eq!(data.samples.ids(), ["s02", "s01"]);
        let run = |args: &[&str]| {
            std::process::Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
                .args(args)
                .arg("--input")
                .arg(d.path())
                .output()
                .unwrap()
        };
        assert_eq!(run(&["obs"]).stdout, b"\"s02\"\n\"s01\"\n");
        let sums = run(&["sum", "--axis", "columns"]);
        assert!(sums.status.success(), "{sums:?}");
        assert_eq!(sums.stdout, format!("{value}\n7\n").as_bytes());
        metadata["value_units"] = serde_json::json!("umi");
        fs::write(&manifest, metadata.to_string()).unwrap();
        assert!(CountBundle::read(d.path(), 3, 2).is_err());
    }
}
