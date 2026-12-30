//! Resolve the format, axis and read window before choosing an execution backend.
use super::*;
use std::num::NonZeroUsize;

pub(super) struct SourceDescriptor {
    pub layer: Option<String>,
    pub format: InputFormat,
    pub market_bundle: Option<super::market_bundle::MarketBundle>,
    #[cfg(feature = "kira")]
    pub custom_columns: bool,
}

pub(super) struct AxisContract {
    pub observations: Direction,
    orientation: Orientation,
    explicit_axis: bool,
}

pub(super) struct MeasurementSchema {
    pub state: Option<Scale>,
    pub unit: Option<Unit>,
}
pub(super) struct ResourceBudget {
    pub bytes: Option<NonZeroUsize>,
    pub eager: usize,
    pub streamed: usize,
    pub output_entries: Option<usize>,
    pub segments: usize,
    pub block: Option<NonZeroUsize>,
    pub workers: NonZeroUsize,
}
pub(super) struct MissingPolicy {
    pub dense_zero: bool,
    joined_zero: bool,
}
pub(super) struct OutputPlan {
    pub extension: Option<String>,
    pub reject_duplicates: bool,
    pub layer: Option<String>,
}
pub(super) struct ExecutionPlan {
    pub source: SourceDescriptor,
    pub axes: AxisContract,
    pub measurement: MeasurementSchema,
    pub resources: ResourceBudget,
    pub output: OutputPlan,
    pub missing: MissingPolicy,
    precision: &'static str,
}

/// Partition a managed numeric working set before a reader reserves its arrays.
/// Metadata strings, allocator and native codec overhead are outside this contract.
impl ResourceBudget {
    pub fn apply(cli: &mut Cli) -> CliResult {
        let Some(total) = cli.max_memory_bytes.map(NonZeroUsize::get) else {
            return Ok(());
        };
        if uses_streamed_sparse_output(cli) && cli.max_output_entries.is_none() {
            cli.max_output_entries = Some(cli.max_entries);
        }
        let fixed = fixed_bytes(cli)?;
        let available = total
            .checked_sub(fixed)
            .filter(|&n| n >= 1024)
            .ok_or("--max-memory-bytes is too small for fixed buffers and worker scratch")?;
        if matches!(cli.command, Command::Sum(_) | Command::Spmm { .. }) {
            // Every worker needs at least one entry in its read window.
            cli.threads = cli
                .threads
                .min(NonZeroUsize::new(available / 1024).unwrap());
        }
        // Half for input, conversion, intermediate and output entries. Include
        // triplets, sorted copies, both compressed operands and hash table slack.
        let per_entry = match cli.command {
            Command::Spgemm(_)
            | Command::Crossprod(_)
            | Command::Tcrossprod(_)
            | Command::Aggregate { .. }
            | Command::Pseudobulk { .. } => 384,
            Command::Add(_)
            | Command::Subtract(_)
            | Command::Multiply(_)
            | Command::Vstack(_)
            | Command::Hstack(_) => 320,
            _ => 192,
        };
        cli.max_entries = cli.max_entries.min(available / 2 / per_entry);
        // Independent offset, dense accumulator and reorder vectors.
        cli.max_segments = cli.max_segments.min(available / 4 / 128);
        cli.block_entries = cli.block_entries.map(|b| window(cli, b));
        let workspace = available / 8;
        match &mut cli.command {
            Command::Canonicalize {
                run_entries,
                external: true,
                ..
            } => *run_entries = (*run_entries).min(NonZeroUsize::new(workspace / 64).unwrap()),
            Command::Svd(d)
            | Command::Pca(d)
            | Command::Lsi {
                decomposition: d, ..
            }
            | Command::FitLsi {
                fit: FitProjection {
                    decomposition: d, ..
                },
                ..
            }
            | Command::FitPca {
                fit: FitProjection {
                    decomposition: d, ..
                },
            } => d.memory_bytes = d.memory_bytes.min(workspace),
            Command::Project(p) => {
                p.max_model_bytes = p.max_model_bytes.min((workspace / 2) as u64);
                p.max_score_values = p.max_score_values.min(workspace / 16);
            }
            Command::Crossprod(p)
            | Command::Tcrossprod(p)
            | Command::Spgemm(BinaryProduct { product: p, .. }) => {
                p.max_row_candidates = p.max_row_candidates.min(workspace / 128)
            }
            Command::Vstack(s) | Command::Hstack(s)
                if s.missing_export == Some(MissingExport::MaskLayer) =>
            {
                let cap = NonZeroUsize::new(workspace).unwrap();
                s.missing_mask_bytes = Some(s.missing_mask_bytes.map_or(cap, |v| v.min(cap)));
            }
            _ => {}
        }
        Ok(())
    }
}
fn uses_streamed_sparse_output(cli: &Cli) -> bool {
    matches!(
        cli.command,
        Command::Vstack(_) | Command::Hstack(_) | Command::Slice { .. } | Command::Select { .. }
    ) && cli.command.output().is_some_and(|output| {
        output
            .output
            .extension()
            .is_some_and(|ext| ext == "h5ad" || ext == "zarr")
    })
}

fn fixed_bytes(cli: &Cli) -> Result<usize, Box<dyn Error>> {
    let workers = cli
        .threads
        .get()
        .min(std::thread::available_parallelism().map_or(1, NonZeroUsize::get));
    let mut fixed = 4096usize;
    #[cfg(any(feature = "hdf5", feature = "zarr"))]
    if uses_streamed_sparse_output(cli) {
        fixed += kira_matrix::anndata::SPARSE_SPOOL_BUFFER_BYTES;
    }
    if let Command::Spmm { right_columns, .. } = &cli.command {
        fixed = fixed
            .checked_add(
                workers
                    .checked_mul(*right_columns)
                    .and_then(|n| n.checked_mul(8))
                    .ok_or("worker buffer overflow")?,
            )
            .ok_or("worker scratch overflow")?;
    }
    if let Command::Canonicalize {
        external: true,
        merge_fan_in,
        ..
    } = &cli.command
    {
        fixed = fixed
            .checked_add(
                merge_fan_in
                    .checked_add(3)
                    .and_then(|x| x.checked_mul(8192 + 64))
                    .ok_or("external buffer overflow")?,
            )
            .ok_or("external memory overflow")?;
    }
    Ok(fixed)
}

pub(super) fn window(cli: &Cli, requested: NonZeroUsize) -> NonZeroUsize {
    cli.max_memory_bytes.map_or(requested, |n| {
        let free = n
            .get()
            .saturating_sub(fixed_bytes(cli).unwrap_or(usize::MAX));
        let workers = match cli.command {
            Command::Sum(_) | Command::Spmm { .. } => cli
                .threads
                .get()
                .min(std::thread::available_parallelism().map_or(1, NonZeroUsize::get)),
            _ => 1,
        };
        requested.min(NonZeroUsize::new((free / 8 / 128 / workers).max(1)).unwrap())
    })
}

impl ExecutionPlan {
    pub fn resolve(cli: &Cli) -> Result<Self, Box<dyn Error>> {
        validate_declaration(cli)?;
        let writes_ann_data = uses_streamed_sparse_output(cli);
        let external_sort = matches!(cli.command, Command::Canonicalize { external: true, .. });
        if (cli.max_temp_bytes.is_some() || cli.temp_dir.is_some())
            && !writes_ann_data
            && !external_sort
        {
            return Err("--max-temp-bytes and --temp-dir require external sorting or a backed AnnData join or selection with AnnData output".into());
        }
        if cli.max_metadata_bytes.is_some()
            && !(writes_ann_data && matches!(cli.command, Command::Vstack(_) | Command::Hstack(_)))
        {
            return Err(
                "--max-metadata-bytes requires a backed AnnData join with AnnData output".into(),
            );
        }
        let input = cli.command.input();
        let market_bundle =
            super::market_bundle::MarketBundle::discover(&input.input, cli.max_segments)?;
        let format = match input.input_format {
            InputFormat::Auto if market_bundle.is_some() => InputFormat::MatrixMarket,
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
                            | Command::FitPca { .. }
                            | Command::FitLsi { .. }
                            | Command::Project(_)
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
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| {
                        name == "kira-organelle.bin"
                            || name
                                .strip_suffix(".kira-organelle.bin")
                                .is_some_and(|prefix| !prefix.is_empty())
                    }) =>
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

        if (input.max_npz_archive_bytes.is_some()
            || input.max_npz_uncompressed_bytes.is_some()
            || input.max_npz_expansion_ratio.is_some())
            && !matches!(format, InputFormat::ScipyNpz)
        {
            return Err("NPZ limits require a SciPy NPZ input".into());
        }

        #[cfg(any(feature = "hdf5", feature = "zarr"))]
        {
            annotated::check_missing_coverage(cli, format)?;
            modalities::validate(cli, format)?;
        }

        if let Some(bundle) = &market_bundle {
            if !matches!(format, InputFormat::MatrixMarket) {
                return Err("Matrix Market bundles require the Matrix Market input format".into());
            }
            if matches!(cli.observations, Some(Direction::Columns)) {
                return Err("Matrix Market bundle observations are on rows".into());
            }
            if bundle.missing
                && !input.treat_unmeasured_as_zero
                && !matches!(
                    cli.command,
                    Command::Inspect(_)
                        | Command::Shape(_)
                        | Command::Validate(_)
                        | Command::Obs(_)
                        | Command::Var(_)
                )
            {
                return Err("bundle contains unavailable measurements; use --treat-unmeasured-as-zero only when zero fill is appropriate".into());
            }
            if matches!(cli.command, Command::Vstack(_) | Command::Hstack(_)) {
                return Err(
                    "convert Matrix Market bundles to a mask-aware format before joining".into(),
                );
            }
        }

        if cli.command.needs_observations()
            && market_bundle.is_none()
            && cli.observations.is_none()
            && matches!(format, InputFormat::MatrixMarket | InputFormat::ScipyNpz)
        {
            return Err(
                "ambiguous observation axis: specify --observations rows or columns".into(),
            );
        }
        if let Command::Vstack(stack) | Command::Hstack(stack) = &cli.command {
            if stack.left_state != stack.right_state
                || matches!((stack.left_state,cli.input_state),(Some(a),Some(b)) if a!=b)
            {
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
            if let Some(unit) = stack.left_unit.as_deref() {
                let expected = match unit {
                    "umi" => Unit::Umi,
                    "read" | "reads" => Unit::Read,
                    "fragment" => Unit::Fragment,
                    "alignment" => Unit::Alignment,
                    "molecule" => Unit::Molecule,
                    "weighted-count" => Unit::WeightedCount,
                    "indicator" => Unit::Indicator,
                    _ => return Err("unsupported measurement unit".into()),
                };
                let scale = match expected {
                    Unit::WeightedCount => Scale::FractionalCounts,
                    Unit::Indicator => Scale::Binary,
                    _ => Scale::Counts,
                };
                if cli.measurement_unit.is_some_and(|v| v != expected)
                    || effective_state(cli) != Some(scale)
                {
                    return Err("join unit conflicts with measurement declaration".into());
                }
            }
            if !annotated_inputs
                && !stack.allow_unverified_metadata
                && (stack.left_unit.is_some()
                    || stack.left_reference.is_some()
                    || stack.left_feature_type.is_some())
            {
                return Err("bare join metadata requires --allow-unverified-metadata".into());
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
            || (input.symbols && !matches!(format, InputFormat::ExprBin | InputFormat::KiraCache))
            || (custom_columns && !matches!(format, InputFormat::H5ad | InputFormat::Zarr)))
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

        if matches!(format, InputFormat::KiraCount) {
            input
                .sample_input
                .set(true)
                .map_err(|_| "sample axis already resolved")?;
            if matches!(
                cli.command,
                Command::Pseudobulk {
                    bundle: Some(PseudobulkBundle::KiraScg),
                    ..
                }
            ) {
                return Err(
                    "kira-scg requires cell observations, not pre-aggregated samples".into(),
                );
            }
        }
        let orientation = match format {
            InputFormat::MatrixMarket if market_bundle.is_some() => {
                Orientation::ObservationsByVariables
            }
            InputFormat::H5ad | InputFormat::Zarr => Orientation::ObservationsByVariables,
            InputFormat::KiraCount | InputFormat::ExprBin => Orientation::GenesBySamples,
            InputFormat::ScioF32
            | InputFormat::ScioF64
            | InputFormat::ScioU64
            | InputFormat::KiraCache => Orientation::GenesByCells,
            _ => Orientation::Unspecified,
        };
        if let (Some(expected), Some(selected)) = (orientation.observations(), cli.observations)
            && Axis::from(selected) != expected
            && (cli.command.needs_observations() || identity::requires_labels(cli))
        {
            return Err(format!(
                "--observations conflicts with the {orientation} input orientation"
            )
            .into());
        }
        let block = cli.block_entries.or_else(|| {
            (matches!(format, InputFormat::H5ad | InputFormat::Zarr)
                && matches!(cli.command, Command::Vstack(_) | Command::Hstack(_)))
            .then(|| window(cli, NonZeroUsize::new(65536).unwrap()))
        });
        if let Command::Pseudobulk {
            bundle: Some(bundle),
            output,
            ..
        } = &cli.command
        {
            if !cfg!(feature = "kira") {
                return Err("pseudobulk bundles require the kira build feature".into());
            }
            if input.missing_as_zero || input.treat_unmeasured_as_zero {
                return Err("pseudobulk bundles require complete measurement coverage".into());
            }
            if *bundle == PseudobulkBundle::KiraScg && cli.input_state != Some(Scale::Counts) {
                return Err("kira-scg requires integer counts".into());
            }
            if output.output.exists()
                || output.storage.is_some()
                || output.output_layer.is_some()
                || output
                    .output
                    .extension()
                    .is_some_and(|ext| ext == "h5ad" || ext == "zarr")
            {
                return Err(
                    "choose a new bundle directory without storage or layer overrides".into(),
                );
            }
        }
        let output = cli.command.output();
        let extension = output
            .and_then(|o| o.output.extension()?.to_str())
            .map(String::from);
        let layer = output.and_then(|o| o.output_layer.clone());
        if output.is_some_and(|o| o.uns_policy.is_some())
            && (!matches!(extension.as_deref(), Some("h5ad" | "zarr"))
                || !matches!(cli.command, Command::Slice { .. } | Command::Select { .. }))
        {
            return Err("--uns-policy requires slice or select with AnnData output".into());
        }
        if !matches!(extension.as_deref(), Some("h5ad" | "zarr")) {
            if layer.is_some() {
                return Err("--output-layer requires AnnData H5AD or Zarr output".into());
            }
            if output.is_some_and(|o| o.overwrite_slot) {
                return Err("--overwrite-slot requires AnnData H5AD or Zarr output".into());
            }
        }
        Ok(Self {
            source: SourceDescriptor {
                format,
                market_bundle,
                layer: input.layer.clone(),
                #[cfg(feature = "kira")]
                custom_columns,
            },
            axes: AxisContract {
                observations: observations(cli, orientation),
                orientation,
                explicit_axis: cli.observations.is_some(),
            },
            measurement: MeasurementSchema {
                state: effective_state(cli),
                unit: cli.measurement_unit,
            },
            resources: ResourceBudget {
                bytes: cli.max_memory_bytes,
                eager: cli.max_entries,
                streamed: cli.max_input_entries,
                output_entries: cli.max_output_entries,
                segments: cli.max_segments,
                block,
                workers: cli.threads,
            },
            missing: MissingPolicy {
                dense_zero: input.missing_as_zero,
                joined_zero: input.treat_unmeasured_as_zero,
            },
            precision: match format {
                InputFormat::ScioF32 => "f32",
                InputFormat::ScioF64 => "f64",
                InputFormat::ScioU64 => "u64",
                _ => "source",
            },
            output: OutputPlan {
                extension,
                layer,
                reject_duplicates: cli.command.reject_duplicates(),
            },
        })
    }

    pub fn describe(&self) -> serde_json::Value {
        use serde_json::json;
        let axes = &self.axes;
        let axis = (axes.explicit_axis || axes.orientation.observations().is_some())
            .then(|| operators::observation_axis_name(axes.observations));
        let r = &self.resources;
        json!({
            "input_format":format!("{:?}",self.source.format),"layer":self.source.layer,
            "orientation":axes.orientation.to_string(),"observations":axis,"block_entries":r.block,
            "measurement":{"state":self.measurement.state.map(|s|format!("{s:?}")),"unit":self.measurement.unit.map(|u|format!("{u:?}"))},
            "missing":{"dense_as_zero":self.missing.dense_zero,"joined_as_zero":self.missing.joined_zero},
            "precision":self.precision,
            "resources":{"max_memory_bytes":r.bytes,"max_entries":r.eager,"max_input_entries":r.streamed,"max_output_entries":r.output_entries,"max_segments":r.segments,"threads":r.workers},
            "output":{"extension":self.output.extension,"layer":self.output.layer,"reject_duplicates":self.output.reject_duplicates}
        })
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
pub(super) fn unit_name(unit: Unit) -> &'static str {
    match unit {
        Unit::Umi => "umi",
        Unit::Read => "read",
        Unit::Fragment => "fragment",
        Unit::Alignment => "alignment",
        Unit::Molecule => "molecule",
        Unit::WeightedCount => "weighted-count",
        Unit::Indicator => "indicator",
    }
}

pub(super) fn effective_state(cli: &Cli) -> Option<Scale> {
    match &cli.command {
        Command::Vstack(s) | Command::Hstack(s) => s.left_state.or(cli.input_state),
        _ => cli.input_state,
    }
}

pub(super) fn validator(state: Option<Scale>) -> kira_matrix::MeasurementValidator {
    use kira_matrix::MeasurementValidator as V;
    match state {
        Some(Scale::Counts) => V::Counts,
        Some(Scale::FractionalCounts | Scale::Normalized | Scale::LogTransformed) => V::Fractional,
        Some(Scale::Binary) => V::Binary,
        _ => V::Finite,
    }
}
pub(super) fn validate_values<T: ExactCast>(cli: &Cli, values: &[T]) -> CliResult {
    if let Some(state) = effective_state(cli) {
        validator(Some(state)).check_slice(values)?;
    }
    Ok(())
}
