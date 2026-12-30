#![cfg(feature = "kira")]

use flate2::{Compression, write::GzEncoder};
use kira_matrix::{
    dataset::MeasurementUnit,
    integration::{CountBundle, CountingUnit},
    market::MarketMatrix,
};
use std::{fs, io::Write, path::Path, process::Command};

fn gzip(dir: &Path, file: &str, content: &str) {
    let mut out = GzEncoder::new(
        fs::File::create(dir.join(file)).unwrap(),
        Compression::fast(),
    );
    out.write_all(content.as_bytes()).unwrap();
    out.finish().unwrap();
}

#[test]
fn count_bundle_units_survive_reader_cli_and_pseudobulk_roundtrip() {
    let root = tempfile::tempdir().unwrap();
    for (source, counting, field, units, state, value) in [
        (
            "fragment",
            "fragment",
            "integer",
            "integer_assignments",
            "counts",
            "3",
        ),
        (
            "alignment",
            "alignment",
            "integer",
            "integer_assignments",
            "counts",
            "3",
        ),
        (
            "weighted-count",
            "read",
            "real",
            "weighted_assignments",
            "fractional-counts",
            "1.5",
        ),
        (
            "weighted-count",
            "fragment",
            "real",
            "weighted_assignments",
            "fractional-counts",
            "1.5",
        ),
        (
            "weighted-count",
            "alignment",
            "real",
            "weighted_assignments",
            "fractional-counts",
            "1.5",
        ),
    ] {
        let dir = root.path().join(format!("{source}-{counting}"));
        fs::create_dir(&dir).unwrap();
        gzip(&dir, "features.tsv.gz", "gene1\ngene2\n");
        gzip(&dir, "samples.tsv.gz", "s1\ns2\n");
        gzip(
            &dir,
            "matrix.mtx.gz",
            &format!(
                "%%MatrixMarket matrix coordinate {field} general\n2 2 2\n1 1 {value}\n2 2 2\n"
            ),
        );
        let metadata = serde_json::json!({"schema_version":1,"tool_version":"0.1.1","shape":[2,2],"rows":"features","columns":"samples","matrix_field":field,"value_units":units,"source_unit":source,"counting_unit":counting});
        fs::write(dir.join("metadata.json"), metadata.to_string()).unwrap();
        let bundle = CountBundle::read(&dir, 10, 10).unwrap();
        let expected_source = match source {
            "fragment" => MeasurementUnit::Fragment,
            "alignment" => MeasurementUnit::Alignment,
            _ => MeasurementUnit::WeightedCount,
        };
        let expected_counting = match counting {
            "read" => CountingUnit::Read,
            "fragment" => CountingUnit::Fragment,
            _ => CountingUnit::Alignment,
        };
        assert_eq!(bundle.source_unit, expected_source);
        assert_eq!(bundle.counting_unit, Some(expected_counting));
        let sum = Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
            .args(["sum", "--axis", "columns", "--input"])
            .arg(&dir)
            .output()
            .unwrap();
        assert!(
            sum.status.success(),
            "{}",
            String::from_utf8_lossy(&sum.stderr)
        );
        assert_eq!(
            String::from_utf8(sum.stdout).unwrap(),
            format!("{value}\n2\n")
        );
        fs::write(
            dir.join("regroup.tsv"),
            "barcode\tsample_id\ns1\tS1\ns2\tS2\n",
        )
        .unwrap();
        let output = root.path().join(format!("output-{source}-{counting}"));
        let cmd = Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
            .args(["pseudobulk", "--input"])
            .arg(&dir)
            .args([
                "--input-state",
                state,
                "--bundle",
                "kira-count",
                "--metadata",
            ])
            .arg(dir.join("regroup.tsv"))
            .arg("--output")
            .arg(&output)
            .output()
            .unwrap();
        assert!(
            cmd.status.success(),
            "{}",
            String::from_utf8_lossy(&cmd.stderr)
        );
        let roundtrip = CountBundle::read(&output, 10, 10).unwrap();
        assert!(!roundtrip.coverage_confirmed);
        let mut observed = String::new();
        std::io::Read::read_to_string(
            &mut flate2::read::GzDecoder::new(
                fs::File::open(output.join("coverage.tsv.gz")).unwrap(),
            ),
            &mut observed,
        )
        .unwrap();
        assert!(observed.lines().skip(1).all(|line| line.ends_with('\t')));
        assert_eq!(roundtrip.source_unit, expected_source);
        assert_eq!(roundtrip.counting_unit, Some(expected_counting));
        assert_eq!(roundtrip.features.ids(), ["gene1", "gene2"]);
        match roundtrip.matrix {
            MarketMatrix::Unsigned(m) => {
                assert_eq!(m.view().get(0, 0).unwrap(), 3);
                assert_eq!(m.view().get(1, 1).unwrap(), 2);
            }
            MarketMatrix::Real(m) => {
                assert_eq!(m.view().get(0, 0).unwrap(), 1.5);
                assert_eq!(m.view().get(1, 1).unwrap(), 2.0);
            }
            _ => panic!("unexpected matrix type"),
        }
        let mut legacy = metadata.clone();
        legacy.as_object_mut().unwrap().remove("counting_unit");
        fs::write(dir.join("metadata.json"), legacy.to_string()).unwrap();
        assert_eq!(CountBundle::read(&dir, 10, 10).unwrap().counting_unit, None);
        if source != "weighted-count" {
            let mut disagreement = metadata.clone();
            disagreement["counting_unit"] = "read".into();
            fs::write(dir.join("metadata.json"), disagreement.to_string()).unwrap();
            assert!(CountBundle::read(&dir, 10, 10).is_err());
        }
        let mut bad = metadata.clone();
        bad["counting_unit"] = "invalid".into();
        fs::write(dir.join("metadata.json"), bad.to_string()).unwrap();
        assert!(CountBundle::read(&dir, 10, 10).is_err());
    }
}

#[test]
fn row_and_annotation_types_survive_sample_reordering_and_pseudobulk() {
    let root = tempfile::tempdir().unwrap();
    for (group, entity, rows) in [
        ("gene_id", "gene", "g1\ng2\ng3\n"),
        ("transcript_id", "transcript", "t1\nt2\nt3\n"),
    ] {
        let dir = root.path().join(entity);
        fs::create_dir(&dir).unwrap();
        gzip(&dir, "features.tsv.gz", rows);
        gzip(&dir, "samples.tsv.gz", "s1\ns2\n");
        gzip(
            &dir,
            "matrix.mtx.gz",
            concat!(
                "%%MatrixMarket matrix coordinate integer general\n3 2 4\n",
                "1 1 2\n2 1 5\n1 2 7\n3 2 11\n",
            ),
        );
        let mut meta = serde_json::json!({
            "schema_version": 1, "tool_version": "0.1.1",
            "shape": [3, 2], "rows": "features", "columns": "samples",
            "matrix_field": "integer", "value_units": "integer_assignments",
            "source_unit": "fragment", "counting_unit": "fragment",
            "feature_type": "exon", "annotation_feature_type": "exon",
            "group_by": group, "row_entity": entity, "coverage": "complete",
        });
        let manifest = dir.join("metadata.json");
        fs::write(&manifest, meta.to_string()).unwrap();
        assert_eq!(
            CountBundle::read_complete(&dir, 10, 10)
                .unwrap()
                .row_feature_type(),
            Some(entity),
        );
        let membership = dir.join("regroup.tsv");
        fs::write(&membership, "barcode\tsample_id\ns2\tA\ns1\tZ\n").unwrap();
        let dest = root.path().join(format!("regrouped-{entity}"));
        let output = Command::new(env!("CARGO_BIN_EXE_kira-matrix"))
            .args(["pseudobulk", "--input"])
            .arg(&dir)
            .args([
                "--input-state",
                "counts",
                "--bundle",
                "kira-count",
                "--metadata",
            ])
            .arg(&membership)
            .arg("--output")
            .arg(&dest)
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        let bundle = CountBundle::read_complete(&dest, 10, 10).unwrap();
        assert_eq!(bundle.annotation_feature_type.as_deref(), Some("exon"));
        assert_eq!(bundle.group_by.as_deref(), Some(group));
        assert_eq!(bundle.feature_type.as_deref(), Some(entity));
        assert_eq!(bundle.row_feature_type(), Some(entity));
        assert_eq!(bundle.counting_unit, Some(CountingUnit::Fragment));
        assert_eq!(bundle.features.ids(), rows.lines().collect::<Vec<_>>());
        assert_eq!(bundle.samples.ids(), ["pseudobulk_1", "pseudobulk_2"]);
        let MarketMatrix::Unsigned(m) = bundle.matrix else {
            panic!("expected integer matrix");
        };
        for (row, values) in [[7, 2], [0, 5], [11, 0]].into_iter().enumerate() {
            for (col, expected) in values.into_iter().enumerate() {
                assert_eq!(m.view().get(row as u64, col as u64).unwrap(), expected);
            }
        }

        meta.as_object_mut().unwrap().remove("coverage");
        fs::write(&manifest, meta.to_string()).unwrap();
        assert!(!CountBundle::read(&dir, 10, 10).unwrap().coverage_confirmed);
        assert!(CountBundle::read_complete(&dir, 10, 10).is_err());
        meta["coverage"] = "unknown".into();
        fs::write(&manifest, meta.to_string()).unwrap();
        assert!(!CountBundle::read(&dir, 10, 10).unwrap().coverage_confirmed);
        assert!(CountBundle::read_complete(&dir, 10, 10).is_err());
        for coverage in ["partial", "invalid"] {
            meta["coverage"] = coverage.into();
            fs::write(&manifest, meta.to_string()).unwrap();
            assert!(CountBundle::read(&dir, 10, 10).is_err());
        }
    }
}
