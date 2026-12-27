//! Resolve the format, axis and read window before choosing an execution backend.
use super::*;
use std::num::NonZeroUsize;

pub(super) struct ExecutionPlan {
    pub format: InputFormat,
    #[cfg(feature = "kira")]
    pub custom_columns: bool,
    pub block: Option<NonZeroUsize>,
    pub observations: Direction,
    orientation: Orientation,
    explicit_axis: bool,
}

impl ExecutionPlan {
    pub fn resolve(cli: &Cli) -> Result<Self, Box<dyn Error>> {
        validate_declaration(cli)?;
        let input = cli.command.input();
        let format = match input.input_format {
            InputFormat::Auto
                if input.input.join("samples.tsv.gz").is_file()
                    && input.input.join("metadata.json").is_file() =>
            {
                InputFormat::KiraCount
            }
            #[cfg(feature = "kira")]
            InputFormat::Auto if mex_bundle(&input.input) => {
                if cli.input_state == Some(Scale::FractionalCounts)
                    || matches!(
                        cli.command,
                        Command::Normalize { .. }
                            | Command::Tfidf { .. }
                            | Command::Pca(_)
                            | Command::Lsi { .. }
                    )
                {
                    InputFormat::ScioF64
                } else {
                    InputFormat::ScioU64
                }
            }
            InputFormat::Auto if input.input.extension().is_some_and(|ext| ext == "mtx") => {
                InputFormat::MatrixMarket
            }
            InputFormat::Auto if input.input.extension().is_some_and(|ext| ext == "npz") => {
                InputFormat::ScipyNpz
            }
            InputFormat::Auto if input.input.extension().is_some_and(|ext| ext == "h5ad") => {
                InputFormat::H5ad
            }
            InputFormat::Auto if input.input.extension().is_some_and(|ext| ext == "zarr") => {
                InputFormat::Zarr
            }
            InputFormat::Auto
                if input
                    .input
                    .file_name()
                    .is_some_and(|name| name == "kira-organelle.bin") =>
            {
                InputFormat::KiraCache
            }
            InputFormat::Auto
                if input
                    .input
                    .file_name()
                    .is_some_and(|name| name == "expr.bin") =>
            {
                InputFormat::ExprBin
            }
            InputFormat::Auto => {
                return Err(
                    "unrecognized input path; specify --input-format for a supported format".into(),
                );
            }
            requested => requested,
        };

        #[cfg(any(feature = "hdf5", feature = "zarr"))]
        {
            annotated::check_missing_coverage(cli, format)?;
            modalities::validate(cli, format)?;
        }

        if cli.command.needs_observations()
            && cli.observations.is_none()
            && matches!(format, InputFormat::MatrixMarket | InputFormat::ScipyNpz)
        {
            return Err(
                "ambiguous observation axis: specify --observations rows or columns".into(),
            );
        }
        if let Command::Vstack(stack) | Command::Hstack(stack) = &cli.command {
            if stack.left_state != stack.right_state {
                return Err("incompatible measurement states".into());
            }
            let annotated_inputs = matches!(format, InputFormat::H5ad | InputFormat::Zarr);
            let has_keys = stack.join_key.is_some() || stack.left_join_key.is_some();
            if stack.fill_policy.is_some()
                && (!annotated_inputs || stack.join != Some(JoinMode::Outer))
            {
                return Err("--fill-policy requires an outer AnnData join".into());
            }
            if has_keys && (!annotated_inputs || stack.join == Some(JoinMode::Positional)) {
                return Err("join keys require a label-aligned AnnData join".into());
            }
            for (left, right, label) in [
                (&stack.left_reference, &stack.right_reference, "references"),
                (&stack.left_unit, &stack.right_unit, "measurement units"),
                (
                    &stack.left_feature_type,
                    &stack.right_feature_type,
                    "feature types",
                ),
            ] {
                if left != right || left.as_deref().is_some_and(|value| value.trim().is_empty()) {
                    return Err(format!("incompatible {label}").into());
                }
            }
            if annotated_inputs {
                if stack
                    .right_layer
                    .as_deref()
                    .is_some_and(|name| name != input.layer.as_deref().unwrap_or("X"))
                    && stack.left_state.is_none()
                {
                    return Err(
                        "different slots require matching --left-state and --right-state".into(),
                    );
                }
            } else if stack.right_layer.is_some()
                || stack.join.is_some_and(|j| j != JoinMode::Positional)
            {
                return Err("label joins and right layer selection require AnnData".into());
            }
        }
        if input.symbols && !matches!(cli.command, Command::Var(_)) {
            return Err("--symbols requires var".into());
        }
        let custom_columns = input.gene_id_column.is_some() || input.gene_symbol_column.is_some();
        if (input.hdf5_buffer_bytes.is_some()
            || (input.feature_type.is_some()
                && !matches!(format, InputFormat::H5ad | InputFormat::Zarr))
            || input.shared_labels
            || input.missing_as_zero
            || input.symbols
            || custom_columns)
            && !matches!(
                format,
                InputFormat::ScioF32 | InputFormat::ScioU64 | InputFormat::ScioF64
            )
        {
            return Err("single-cell options require a single-cell reader".into());
        }
        if cli.block_entries.is_some()
            && (!matches!(format, InputFormat::H5ad | InputFormat::Zarr)
                || !matches!(
                    cli.command,
                    Command::Sum(_)
                        | Command::Slice { .. }
                        | Command::Select { .. }
                        | Command::Aggregate { .. }
                        | Command::Pseudobulk { .. }
                        | Command::Vstack(_)
                        | Command::Hstack(_)
                        | Command::Spmm { .. }
                        | Command::Stats { .. }
                        | Command::Convert(_)
                        | Command::Transpose(_)
                        | Command::Matvec { .. }
                        | Command::Normalize { .. }
                ))
        {
            return Err("--block-entries requires sum, stats, slice, select, aggregate, vstack, hstack, convert, transpose, matvec, spmm or normalize with H5AD or Zarr input".into());
        }

        let orientation = match format {
            InputFormat::H5ad | InputFormat::Zarr => Orientation::ObservationsByVariables,
            InputFormat::KiraCount | InputFormat::ExprBin => Orientation::GenesBySamples,
            InputFormat::ScioF32
            | InputFormat::ScioF64
            | InputFormat::ScioU64
            | InputFormat::KiraCache => Orientation::GenesByCells,
            _ => Orientation::Unspecified,
        };
        let block = cli.block_entries.or_else(|| {
            (matches!(format, InputFormat::H5ad | InputFormat::Zarr)
                && matches!(cli.command, Command::Vstack(_) | Command::Hstack(_)))
            .then(|| NonZeroUsize::new(65536).unwrap())
        });
        Ok(Self {
            format,
            #[cfg(feature = "kira")]
            custom_columns,
            block,
            observations: observations(cli, orientation),
            orientation,
            explicit_axis: cli.observations.is_some(),
        })
    }

    pub fn describe(&self) -> serde_json::Value {
        let axis = (self.explicit_axis || self.orientation.observations().is_some())
            .then(|| operators::observation_axis_name(self.observations));
        serde_json::json!({"input_format":format!("{:?}",self.format),"orientation":self.orientation.to_string(),"observations":axis,"block_entries":self.block.map(NonZeroUsize::get)})
    }
}
pub(super) fn observations(cli: &Cli, orientation: Orientation) -> Direction {
    cli.observations
        .unwrap_or_else(|| match orientation.observations() {
            Some(Axis::Columns) => Direction::Columns,
            _ => Direction::Rows,
        })
}
fn validate_declaration(cli: &Cli) -> CliResult {
    let state = cli.input_state;
    if matches!(
        cli.command,
        Command::Normalize { .. }
            | Command::Pseudobulk { .. }
            | Command::Tfidf { .. }
            | Command::Lsi { .. }
    ) && !matches!(state, Some(Scale::Counts | Scale::FractionalCounts))
    {
        return Err("requires --input-state counts or fractional-counts".into());
    }
    let logs = match &cli.command {
        Command::Log1p(_) => 1,
        Command::Run { operations, .. } | Command::Explain { operations, .. } => operations
            .iter()
            .filter(|op| matches!(op, kira_matrix::Transform::Log1p))
            .count(),
        _ => 0,
    };
    if logs > 1 {
        return Err("log1p cannot be applied twice in one pipeline".into());
    }
    if logs == 1
        && !matches!(
            state,
            Some(Scale::Counts | Scale::FractionalCounts | Scale::Normalized)
        )
    {
        return Err("log1p requires --input-state counts, fractional-counts or normalized".into());
    }
    if let Some(unit) = cli.measurement_unit {
        let expected = match unit {
            Unit::Indicator => Scale::Binary,
            Unit::WeightedCount => Scale::FractionalCounts,
            _ => Scale::Counts,
        };
        if state != Some(expected) {
            return Err("measurement unit conflicts with input state".into());
        }
    }
    Ok(())
}
pub(super) fn validate_values<T: ExactCast>(cli: &Cli, values: &[T]) -> CliResult {
    if let Some(scale @ (Scale::Counts | Scale::FractionalCounts | Scale::Binary)) = cli.input_state
    {
        for &value in values {
            value
                .numeric()
                .validate_count(scale == Scale::FractionalCounts, scale == Scale::Binary)?;
        }
    }
    Ok(())
}
