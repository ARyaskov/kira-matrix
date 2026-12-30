//! Join metadata before reducing counts. Group IDs follow lexicographic key order.
use super::*;
use std::collections::{BTreeMap, HashMap, HashSet};

pub(super) struct Design {
    pub groups: Vec<u64>,
    pub count: u64,
    pub table: String,
    #[cfg(feature = "kira")]
    pub identities: BTreeMap<String, (Option<String>, Option<String>)>,
    #[cfg(feature = "kira")]
    pub annotations: BTreeMap<String, BTreeMap<String, std::collections::BTreeSet<String>>>,
}
impl Design {
    pub fn write(&self, writer: &mut impl Write) -> CliResult {
        Ok(writer.write_all(self.table.as_bytes())?)
    }
}
pub(super) fn resolve(cli: &Cli, n: u64) -> Result<Design, Box<dyn Error>> {
    let Command::Pseudobulk {
        metadata,
        group_by,
        cell_ids,
        sample_key,
        labels,
        ..
    } = &cli.command
    else {
        let Command::Aggregate {
            groups,
            group_count,
            ..
        } = &cli.command
        else {
            return Err("expected a grouping command".into());
        };
        if *group_count > cli.max_segments as u64 {
            return Err("group count exceeds --max-segments".into());
        }
        return Ok(Design {
            groups: read_lines(groups, n)?,
            count: *group_count,
            table: String::new(),
            #[cfg(feature = "kira")]
            identities: BTreeMap::new(),
            #[cfg(feature = "kira")]
            annotations: BTreeMap::new(),
        });
    };
    let input = cli.command.input();
    let ordered;
    let ids = match (labels.get().or(input.resolved_observations.get()), cell_ids) {
        (Some(ids), None) if !sample_key => ids,
        (Some(ids), Some(path)) if *sample_key => {
            ordered = identity::read_ids(path, n)?;
            if ordered.len() != ids.len()
                || ordered.iter().zip(ids).any(|(pair, barcode)| {
                    !pair.split_once('\t').is_some_and(|(sample, id)| {
                        !sample.trim().is_empty() && id == barcode && !id.contains('\t')
                    })
                })
            {
                return Err("sample keys must match matrix barcodes in order".into());
            }
            &ordered
        }
        (_, None) if *sample_key => {
            return Err(
                "--sample-key requires ordered sample and barcode pairs in --cell-ids".into(),
            );
        }
        (None, Some(path)) => {
            ordered = identity::read_ids(path, n)?;
            &ordered
        }
        _ => return Err("supply --cell-ids only for an unlabelled matrix".into()),
    };
    if ids.len() as u64 != n || ids.iter().any(|id| id.trim().is_empty()) {
        return Err("invalid observation axis".into());
    }
    let _ = input.group_axis_hash.set(provenance::ordered(ids));
    let mut lines = BufReader::new(File::open(metadata)?).lines();
    let header = lines.next().ok_or("empty metadata")??;
    let names: Vec<_> = header.split('\t').collect();
    if names.iter().collect::<HashSet<_>>().len() != names.len()
        || group_by.is_empty()
        || group_by.iter().collect::<HashSet<_>>().len() != group_by.len()
    {
        return Err("ambiguous metadata columns".into());
    }
    let index = |key: &str| {
        names
            .iter()
            .position(|&s| s == key)
            .ok_or_else(|| format!("missing metadata column {key}"))
    };
    let barcode = index("barcode")?;
    let sample = sample_key.then(|| index("sample_id")).transpose()?;
    let columns = group_by
        .iter()
        .map(|name| index(name))
        .collect::<Result<Vec<_>, _>>()?;
    #[cfg(feature = "kira")]
    let mut annotations =
        BTreeMap::<String, BTreeMap<String, std::collections::BTreeSet<String>>>::new();
    #[cfg(feature = "kira")]
    let mut identities = BTreeMap::new();
    let mut by_id = HashMap::new();
    let mut counts = BTreeMap::new();
    for line in lines {
        let line = line?;
        let row: Vec<_> = line.split('\t').collect();
        if row.len() != names.len()
            || row[barcode].trim().is_empty()
            || sample.is_some_and(|i| row[i].trim().is_empty())
            || columns.iter().any(|&i| row[i].trim().is_empty())
        {
            return Err("invalid metadata row".into());
        }
        let id = match sample {
            Some(i) => format!("{}\t{}", row[i], row[barcode]),
            None => row[barcode].to_owned(),
        };
        let key = columns
            .iter()
            .map(|&i| row[i])
            .collect::<Vec<_>>()
            .join("\t");
        #[cfg(feature = "kira")]
        if matches!(
            cli.command,
            Command::Pseudobulk {
                bundle: Some(_),
                ..
            }
        ) {
            let value = |name: &str| {
                names
                    .iter()
                    .position(|s| *s == name)
                    .map(|i| row[i].to_owned())
            };
            if let (Some(donor), Some(id)) = (value("donor"), value("donor_id"))
                && donor != id
            {
                return Err("donor and donor_id disagree".into());
            }
            if let Some(sample) = value("sample_id") {
                let identity = (
                    value("donor_id").or_else(|| value("donor")),
                    value("condition"),
                );
                if identities
                    .insert(sample, identity.clone())
                    .is_some_and(|old| old != identity)
                {
                    return Err("inconsistent donor or condition for a biological sample".into());
                }
            }
            let attrs = annotations.entry(key.clone()).or_default();
            for (name, v) in names.iter().zip(&row) {
                if matches!(
                    *name,
                    "sample_id" | "donor_id" | "donor" | "condition" | "batch"
                ) {
                    attrs
                        .entry(name.to_string())
                        .or_default()
                        .insert(v.to_string());
                }
            }
        }
        *counts.entry(key.clone()).or_insert(0usize) += 1;
        if by_id.insert(id, key).is_some() || by_id.len() as u64 > n {
            return Err("duplicate or extra metadata key".into());
        }
    }
    let count_label = if input.sample_input.get().is_some() {
        "n_samples"
    } else {
        "n_cells"
    };
    let mut table = format!("group_id\t{}\t{count_label}\n", group_by.join("\t"));
    let mut lookup = HashMap::new();
    for (i, (key, count)) in counts.into_iter().enumerate() {
        table.push_str(&format!("{i}\t{key}\t{count}\n"));
        lookup.insert(key, i as u64);
    }
    let groups = ids
        .iter()
        .map(|id| {
            by_id
                .remove(id)
                .map(|key| lookup[&key])
                .ok_or_else(|| format!("missing or repeated observation {id}"))
        })
        .collect::<Result<_, _>>()?;
    Ok(Design {
        groups,
        count: lookup.len() as u64,
        table,
        #[cfg(feature = "kira")]
        identities,
        #[cfg(feature = "kira")]
        annotations,
    })
}

pub(super) fn save_result<T: CliValue + ExactCast + Sync, I: kira_matrix::Index + Sync>(
    cli: &Cli,
    _design: &Design,
    output: &Output,
    matrix: SparseView<'_, T, I>,
    _axis: Direction,
    _bundle: BundleContext<'_>,
) -> CliResult {
    if matrix.nnz() > cli.max_entries {
        return Err("grouped output exceeds --max-entries".into());
    }
    #[cfg(feature = "kira")]
    if let Command::Pseudobulk {
        bundle: Some(bundle),
        ..
    } = &cli.command
    {
        let matrix = kira_matrix::observations_as_rows(matrix, _axis.into()).transpose();
        return pseudobulk::publish(cli, _design, *bundle, matrix, &output.output, _bundle);
    }
    save(output, matrix, cli.max_segments)
}
