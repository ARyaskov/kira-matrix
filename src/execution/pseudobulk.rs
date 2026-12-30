//! Emit the native feature-by-sample schemas of kira-count and kira-scg.
use super::*;
use flate2::{Compression, write::GzEncoder};
use serde_json::json;
use std::{collections::BTreeSet, fs};

fn compressed(path: &Path, write: impl FnOnce(&mut dyn Write) -> CliResult) -> CliResult {
    let mut file = GzEncoder::new(BufWriter::new(File::create(path)?), Compression::fast());
    write(&mut file)?;
    file.finish()?.flush()?;
    Ok(())
}
fn field(text: &str) -> Result<&str, Box<dyn Error>> {
    if text.contains(['\n', '\r', '\t', '"']) {
        return Err("unsafe TSV metadata field".into());
    }
    Ok(text)
}

pub(super) fn publish<T: ExactCast + CliValue + Sync, I: kira_matrix::Index + Sync>(
    cli: &Cli,
    design: &grouping::Design,
    kind: PseudobulkBundle,
    matrix: SparseView<'_, T, I>,
    dest: &Path,
    source_bundle: BundleContext<'_>,
) -> CliResult {
    let Command::Pseudobulk {
        group_by,
        metadata,
        allow_mixed_samples,
        allow_mixed_donors,
        ..
    } = &cli.command
    else {
        unreachable!()
    };
    let input = cli.command.input();
    let features = input
        .resolved_features
        .get()
        .ok_or("bundle export requires embedded feature labels or --feature-ids")?;
    if features.len() as u64 != matrix.shape().rows
        || matrix.shape().cols != design.count
        || features
            .iter()
            .any(|id| id.trim().is_empty() || field(id).is_err())
        || features.iter().collect::<BTreeSet<_>>().len() != features.len()
    {
        return Err("invalid pseudobulk feature or sample axis".into());
    }
    let scg = kind == PseudobulkBundle::KiraScg;
    let samples_as_input = input.sample_input.get().is_some();
    let count_label = if samples_as_input {
        "n_samples"
    } else {
        "n_cells"
    };
    if scg
        && source_bundle
            .and_then(|bundle| bundle.row_entity.as_deref())
            .is_some_and(|entity| entity != "gene")
    {
        return Err("kira-scg requires gene rows".into());
    }
    if scg && *allow_mixed_donors {
        return Err("kira-scg requires one donor per group".into());
    }
    let mut membership = Vec::new();
    let weighted = cli.input_state == Some(Scale::FractionalCounts);
    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let stage = tempfile::Builder::new()
        .prefix(".pseudobulk-")
        .tempdir_in(parent)?;
    let path = |name: &str| stage.path().join(name);
    let totals = matrix.sums_wide_parallel(Axis::Columns, cli.threads)?;
    let columns = group_by
        .iter()
        .map(|v| Ok(format!("group_{}", field(v)?)))
        .collect::<Result<Vec<_>, Box<dyn Error>>>()?
        .join("\t");
    let mut design_tsv = format!(
        "pseudobulk_id\tsample_id\tdonor_id\tcondition\tbatch\tmixed_or_missing_batch\t{count_label}\tlibrary_size\tpooled\t{columns}\n"
    );
    let mut samples_tsv =
        format!("pseudobulk_id\tn_cells\tlibrary_size\tsample_ids\tdonor\tcondition\t{columns}\n");
    let mut sample_ids = Vec::new();
    let mut coverage = format!("pseudobulk_id\t{count_label}\tn_observed_per_feature\n");
    for (i, row) in design.table.lines().skip(1).enumerate() {
        let (_, tail) = row.split_once('\t').ok_or("missing group ID")?;
        let (key, n) = tail.rsplit_once('\t').ok_or("missing membership count")?;
        for name in key.split('\t') {
            field(name)?;
        }
        let attrs = &design.annotations[key];
        let one = |name: &str| {
            attrs
                .get(name)
                .filter(|v| v.len() == 1)
                .and_then(|v| v.first())
                .map_or("", String::as_str)
        };
        let empty = BTreeSet::new();
        let samples = attrs.get("sample_id").unwrap_or(&empty);
        if samples.is_empty() || samples.contains("") {
            return Err("bundle export requires sample_id for every cell".into());
        }
        let donors = attrs.get("donor_id").or_else(|| attrs.get("donor"));
        if donors.is_some_and(|s| {
            s.iter().any(|v| v.trim().is_empty()) || (s.len() != 1 && !allow_mixed_donors)
        }) {
            return Err("missing or conflicting donors in pseudobulk group".into());
        }
        if attrs
            .get("condition")
            .is_some_and(|s| s.len() != 1 || s.iter().any(|v| v.trim().is_empty()))
        {
            return Err("missing or conflicting conditions in pseudobulk group".into());
        }
        let sample = field(one("sample_id"))?;
        let donor = field(if attrs.contains_key("donor_id") {
            one("donor_id")
        } else {
            one("donor")
        })?;
        let condition = field(one("condition"))?;
        let batch = field(one("batch"))?;
        let mixed = attrs.contains_key("batch") && batch.is_empty();
        let pooled = samples.len() > 1;
        if pooled && !allow_mixed_samples {
            return Err("group combines biological samples; use --allow-mixed-samples only for intentional pooling".into());
        }
        if scg && !matches!(totals[i],kira_matrix::WideSum::Integer(n) if u64::try_from(n).is_ok())
        {
            return Err("kira-scg library size exceeds u64".into());
        }
        let id = format!("pseudobulk_{}", i + 1);
        let members = samples
            .iter()
            .map(|s| {
                let (donor, condition) = &design.identities[s];
                json!({"sample_id":s,"donor_id":donor,"condition":condition})
            })
            .collect::<Vec<_>>();
        membership.push(json!({"id":id,"members":members,"n_samples":samples.len(),
            "n_donors":donors.map(BTreeSet::len),"n_cells":if samples_as_input {None}else{Some(n.parse::<u64>()?)},
            "pooled":pooled,"exclude_from_independent_replicates":pooled}));
        let lib = totals[i];
        design_tsv.push_str(&format!(
            "{id}\t{sample}\t{donor}\t{condition}\t{batch}\t{mixed}\t{n}\t{lib}\t{pooled}\t{key}\n"
        ));
        let csv = format!(
            "\"{}\"",
            serde_json::to_string(samples)?.replace('"', "\"\"")
        );
        samples_tsv.push_str(&format!(
            "{id}\t{n}\t{lib}\t{csv}\t{donor}\t{condition}\t{key}\n"
        ));
        // Leave observations unknown for legacy input without coverage evidence.
        let observed = if source_bundle.is_some_and(|b| !b.coverage_confirmed) {
            ""
        } else {
            n
        };
        coverage.push_str(&format!("{id}\t{n}\t{observed}\n"));
        sample_ids.push(id);
    }
    fs::write(
        path("membership.json"),
        serde_json::to_vec_pretty(&membership)?,
    )?;
    fs::write(path("design.tsv"), design_tsv)?;
    compressed(&path("coverage.tsv.gz"), |w| {
        Ok(w.write_all(coverage.as_bytes())?)
    })?;
    if scg {
        let mut out = BufWriter::new(File::create(path("counts.mtx"))?);
        write_matrix_market(&mut out, matrix)?;
        out.flush()?;
        let mut genes = BufWriter::new(File::create(path("genes.tsv"))?);
        writeln!(genes, "gene_id\tgene_name\tfeature_type")?;
        for (i, id) in features.iter().enumerate() {
            let (name, ty) = input
                .feature_annotations
                .get()
                .and_then(|a| a.get(i))
                .map_or((id.as_str(), ""), |(name, ty)| (name.as_str(), ty.as_str()));
            writeln!(genes, "{id}\t{}\t{}", field(name)?, field(ty)?)?;
        }
        genes.flush()?;
        fs::write(path("samples.tsv"), samples_tsv)?;
        fs::write(
            path("summary.json"),
            serde_json::to_vec_pretty(
                &json!({"n_genes":features.len(),"n_samples":design.count,"nnz":matrix.nnz(),"unassigned_cells":0,"excluded_small_groups":0}),
            )?,
        )?;
    } else {
        compressed(&path("matrix.mtx.gz"), |w| {
            if weighted && T::FIELD != "real" {
                write_matrix_market(w, matrix.cast::<f64>()?.view())?;
            } else {
                write_matrix_market(w, matrix)?;
            }
            Ok(())
        })?;
        for (file, ids) in [
            ("samples.tsv.gz", &sample_ids),
            ("features.tsv.gz", features),
        ] {
            compressed(&path(file), |w| {
                for id in ids {
                    writeln!(w, "{id}")?;
                }
                Ok(())
            })?;
        }
    }
    let types: BTreeSet<_> = input
        .feature_annotations
        .get()
        .into_iter()
        .flatten()
        .map(|(_, ty)| ty.as_str())
        .collect();
    if !scg && types.len() > 1 {
        return Err("kira-count requires a single feature type".into());
    }
    let source_unit = cli
        .measurement_unit
        .or(input.source_unit.get().copied())
        .map(|unit| match unit {
            Unit::Umi => "umi",
            Unit::Read => "read",
            Unit::Fragment => "fragment",
            Unit::Alignment => "alignment",
            Unit::Molecule => "molecule",
            Unit::WeightedCount => "weighted-count",
            Unit::Indicator => "indicator",
        });
    let mut meta = json!({
        "schema_version":1,"producer":"kira-matrix","tool_version":env!("CARGO_PKG_VERSION"),
        "rows":"features","columns":"samples","shape":[features.len(),sample_ids.len()],
        "matrix_field":if weighted{"real"}else{"integer"},
        "value_units":if weighted{"weighted_assignments"}else{"integer_assignments"},
        "source_unit":source_unit,"counting_unit":input.counting_unit.get(),"feature_type":types.first().filter(|t|types.len()==1&&!t.is_empty()),
        "coverage":"complete","consumer":if scg{"kira-scg"}else{"kira-count"}
    });
    if let Some(bundle) = source_bundle {
        meta["annotation_feature_type"] = json!(bundle.annotation_feature_type);
        meta["group_by"] = json!(bundle.group_by);
        meta["row_entity"] = json!(bundle.row_entity);
        if !bundle.coverage_confirmed {
            // Preserve legacy coverage uncertainty across regrouping.
            meta.as_object_mut()
                .expect("bundle metadata object")
                .remove("coverage");
        }
    }
    fs::write(path("metadata.json"), serde_json::to_vec_pretty(&meta)?)?;
    let mut record = json!({"stage":"pseudobulk","tool_version":env!("CARGO_PKG_VERSION"),"group_by":group_by,"input":input.input,"source_layer":input.layer,"input_state":cli.input_state.map(Scale::label),"metadata_sha256":provenance::source_hash(metadata)?,"input_observations":design.groups.len(),"observation_unit":if samples_as_input {"sample"}else{"cell"},"schema":meta});
    let _ = input.sample_axis_hash.set(provenance::ordered(&sample_ids));
    provenance::bundle_record(cli, stage.path(), &mut record)?;
    fs::write(path("provenance.json"), serde_json::to_vec_pretty(&record)?)?;
    if scg {
        fs::write(
            path("pipeline_step.json"),
            serde_json::to_vec_pretty(&record)?,
        )?;
    }
    if dest.try_exists()? {
        return Err("bundle already exists".into());
    }
    fs::rename(stage.path(), dest)?;
    Ok(())
}
