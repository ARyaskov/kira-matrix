//! Validate typed single-cell imports and resolve their observation keys.
use super::*;
use kira_matrix::integration::{
    kira_scio::{CanonicalData, Scalar},
    scio,
};
pub(super) fn execute_import<T>(
    cli: &Cli,
    data: CanonicalData<T>,
    stdout: &mut impl Write,
) -> CliResult
where
    T: Scalar + ExactCast + CliValue + Sync,
    T::Sum:
        Arithmetic + ExactCast + CliValue + Value<Sum = T::Sum> + std::str::FromStr + Send + Sync,
{
    let input = cli.command.input();
    let selection = input.feature_type.as_deref();
    if matches!(
        cli.command,
        Command::Pseudobulk {
            bundle: Some(_),
            ..
        }
    ) {
        let _ = input.feature_annotations.set(
            data.metadata
                .gene_symbols
                .iter()
                .enumerate()
                .map(|(i, name)| {
                    (
                        name.clone(),
                        data.metadata
                            .feature_types
                            .as_ref()
                            .map(|k| k[i].clone())
                            .unwrap_or_default(),
                    )
                })
                .collect(),
        );
    }
    if identity::needed(cli) {
        if data.metadata.report.synthesized_gene_ids > 0
            && !input.positional
            && input.feature_ids.is_none()
            && identity::requires_labels(cli)
            && !matches!(cli.command, Command::Pseudobulk { bundle: None, .. })
        {
            return Err("supply --feature-ids for an unlabelled feature axis".into());
        }
        if data.metadata.report.synthesized_gene_ids == 0 {
            input
                .resolved_features
                .set(data.metadata.gene_ids.clone())
                .map_err(|_| "feature axis already assigned")?;
        }
        if data.metadata.report.synthesized_barcodes == 0 {
            input
                .resolved_observations
                .set(data.metadata.barcodes.clone())
                .map_err(|_| "observation axis already assigned")?;
        }
    }
    identity::resolve(
        cli,
        scio(&data.matrix)?.shape(),
        plan::observations(cli, Orientation::GenesByCells),
    )?;
    if cli.command.reject_duplicates() && data.metadata.report.merged_duplicates != 0 {
        return Err("duplicate coordinates in single-cell input".into());
    }
    let report = &data.metadata.report;
    let provenance = &data.metadata.provenance;
    if matches!(cli.input_state, Some(Scale::Counts | Scale::Binary))
        && (provenance.dialect.starts_with("mtx") || provenance.dialect == "alevin-fry")
        && !T::INTEGER
    {
        let mut source = BufReader::new(File::open(&provenance.source_path)?);
        let reader: Box<dyn BufRead> = if source.fill_buf()?.starts_with(&[0x1f, 0x8b]) {
            Box::new(BufReader::new(flate2::read::MultiGzDecoder::new(source)))
        } else {
            Box::new(source)
        };
        kira_matrix::market::validate_mex_tokens(
            reader,
            cli.max_entries,
            plan::validator(cli.input_state),
        )?;
    }
    let _ = input.precision_losses.set(report.precision_loss_count);
    let _ = input.import_paths.set(
        [
            Some(&provenance.source_path),
            provenance.feature_path.as_ref(),
            provenance.barcode_path.as_ref(),
        ]
        .into_iter()
        .flatten()
        .cloned()
        .collect(),
    );
    if cli.provenance.is_some() {
        provenance::capture_import(input)?;
    }
    // Generic counts do not imply either UMI or read units.
    if cli.input_state == Some(Scale::Counts)
        && (report.negative_inputs != 0
            || report.fractional_inputs != 0
            || !report.values_preserved())
    {
        return Err("raw input conflicts with declared measurement state".into());
    }
    if cli.command.reject_duplicates()
        && (!report.duplicate_gene_ids.is_empty() || !report.duplicate_barcodes.is_empty())
    {
        return Err("duplicate feature ID or barcode in single-cell input".into());
    }
    if matches!(cli.command, Command::Inspect(_)) {
        for (label, n) in [
            ("duplicate_gene_ids", report.duplicate_gene_ids.len()),
            ("duplicate_barcodes", report.duplicate_barcodes.len()),
            ("merged_duplicates", report.merged_duplicates),
            ("missing_values", report.missing_values),
            ("precision_losses", report.precision_loss_count),
            ("explicit_zeros", report.explicit_zeros),
        ] {
            writeln!(stdout, "{label}\t{n}")?;
        }
    }
    let types = data.metadata.feature_types.as_deref();
    if selection.is_some() && (types.is_none() || data.matrix.n_genes() == 0) {
        return Err("missing or unmatched feature type".into());
    }
    if let Some(types) = types {
        operators::validate_projection_modalities(cli, types)?;
        let unique = types.iter().collect::<std::collections::BTreeSet<_>>();
        if matches!(cli.command, Command::Inspect(_)) {
            for name in &unique {
                writeln!(stdout, "feature_type\t{name:?}")?;
            }
        }
        if cli.command.needs_observations() && unique.len() > 1 && selection.is_none() {
            return Err(
                "mixed modalities require --feature-type NAME, all or separate (normalize only)"
                    .into(),
            );
        }
        if selection == Some("separate")
            && let Command::Normalize { output, target_sum } = &cli.command
        {
            validate_values(cli, data.matrix.values())?;
            let values = kira_matrix::integration::normalize_modalities(
                scio(&data.matrix)?,
                types,
                *target_sum,
            )?;
            return save(output, values.view(), cli.max_segments);
        }
    }
    if let Command::Pseudobulk { labels, .. } = &cli.command {
        if matches!(cli.observations, Some(Direction::Rows))
            || data.metadata.report.synthesized_barcodes != 0
        {
            return Err("pseudobulk requires real cell barcodes on columns".into());
        }
        labels
            .set(data.metadata.barcodes.clone())
            .map_err(|_| "duplicate axis assignment")?;
    }
    let labels = match cli.command {
        Command::Var(_) if input.symbols => Some(&data.metadata.gene_symbols),
        Command::Var(_) => Some(&data.metadata.gene_ids),
        Command::Obs(_) => Some(&data.metadata.barcodes),
        _ => None,
    };
    if let Some(labels) = labels {
        for label in labels {
            writeln!(stdout, "{label:?}")?;
        }
        return Ok(());
    }
    execute(cli, scio(&data.matrix)?, Orientation::GenesByCells, stdout)
}
