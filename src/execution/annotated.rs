//! One numerical dispatch path for sparse H5AD and Zarr.
use super::*;

#[derive(Clone, Copy)]
pub(super) enum Backend {
    #[cfg(feature = "hdf5")]
    H5ad,
    #[cfg(feature = "zarr")]
    Zarr,
}

pub(super) fn check_missing_coverage(cli: &Cli, format: InputFormat) -> CliResult {
    fn has_missing(format: InputFormat, path: &Path) -> Result<bool, kira_matrix::BackedError> {
        match format {
            #[cfg(feature = "hdf5")]
            InputFormat::H5ad => Ok(kira_matrix::h5ad::has_missing_coverage(path)?),
            #[cfg(feature = "zarr")]
            InputFormat::Zarr => kira_matrix::zarr::has_missing_coverage(path),
            _ => Ok(false),
        }
    }
    let input = cli.command.input();
    let annotated_output = cli.command.output().is_some_and(|output| {
        output
            .output
            .extension()
            .is_some_and(|ext| ext == "h5ad" || ext == "zarr")
    });
    let selects_axes = matches!(cli.command, Command::Slice { .. } | Command::Select { .. });
    if matches!(
        cli.command,
        Command::Inspect(_)
            | Command::Validate(_)
            | Command::Shape(_)
            | Command::Layers(_)
            | Command::Obs(_)
            | Command::Var(_)
    ) || (annotated_output
        && (matches!(cli.command, Command::Convert(_))
            || (selects_axes && matches!(format, InputFormat::H5ad | InputFormat::Zarr))))
    {
        return Ok(());
    }

    // The chosen numeric reader does not change what the container records.
    #[cfg(feature = "hdf5")]
    let format = if matches!(
        format,
        InputFormat::ScioU64 | InputFormat::ScioF32 | InputFormat::ScioF64
    ) {
        use kira_matrix::integration::kira_scio::{DetectedFormat, Reader};
        match Reader::new(&input.input).detected_format()? {
            DetectedFormat::H5ad => InputFormat::H5ad,
            _ => format,
        }
    } else {
        format
    };
    if matches!(cli.command, Command::Vstack(_) | Command::Hstack(_))
        && matches!(format, InputFormat::H5ad | InputFormat::Zarr)
    {
        // Validate represented coordinates after aligning the retained keys.
        return Ok(());
    }
    let missing = has_missing(format, &input.input).map_err(backed_error)?;
    if missing && !input.treat_unmeasured_as_zero {
        return Err("joined input contains unavailable measurements; use --treat-unmeasured-as-zero only when zero fill is appropriate".into());
    }
    Ok(())
}

/// Resolve recorded slot metadata before a user assertion can authorize a
/// domain-sensitive operation. Legacy var metadata belongs to X or raw/X.
pub(super) fn validate_measurement_metadata(
    cli: &Cli,
    source: &Path,
    layer: Option<&str>,
    format: InputFormat,
) -> CliResult {
    use kira_matrix::anndata::{AnnDataFormat, slot_measurement};
    let state = plan::effective_state(cli).map(Scale::label);
    let unit = cli.measurement_unit.map(plan::unit_name);
    let (state, unit) = (state.as_deref(), unit);
    let input = cli.command.input();
    let remember = |key: &str, value: &str| -> CliResult {
        if key == "measurement_state" {
            let _ = input.slot_state.set(value.to_owned());
        } else {
            let origin = match value {
                "umi" => Unit::Umi,
                "read" | "reads" => Unit::Read,
                "fragment" => Unit::Fragment,
                "alignment" => Unit::Alignment,
                "molecule" => Unit::Molecule,
                "weighted-count" => Unit::WeightedCount,
                "indicator" => Unit::Indicator,
                _ => return Ok(()),
            };
            let _ = input.source_unit.set(origin);
        }
        Ok(())
    };
    let storage = match format {
        InputFormat::H5ad => AnnDataFormat::H5ad,
        InputFormat::Zarr => AnnDataFormat::Zarr,
        _ => return Ok(()),
    };
    let slot = anndata_slot(layer);
    if let Some(recorded) = slot_measurement(source, storage, slot).map_err(backed_error)? {
        if let Some(v) = recorded.state.as_deref() {
            remember("measurement_state", v)?;
        }
        if let Some(v) = recorded.unit.as_deref() {
            remember("measurement_unit", v)?;
        }
        if state
            .zip(recorded.state.as_deref())
            .is_some_and(|(wanted, stored)| wanted != stored)
        {
            return Err("declared state differs from the selected AnnData slot".into());
        }
        if unit
            .zip(recorded.unit.as_deref())
            .is_some_and(|(wanted, stored)| wanted != stored)
        {
            return Err("declared unit differs from the selected AnnData slot".into());
        }
        return Ok(());
    }
    if matches!(slot, kira_matrix::MatrixSlot::Layer(_)) {
        return Ok(());
    }
    for (key, declaration) in [("measurement_state", state), ("measurement_unit", unit)] {
        let values = match format {
            #[cfg(feature = "hdf5")]
            InputFormat::H5ad => {
                kira_matrix::h5ad::variable_field(source, slot, cli.max_segments, &[key])
                    .map_err(Box::new)?
            }
            #[cfg(feature = "zarr")]
            InputFormat::Zarr => {
                kira_matrix::zarr::variable_field(source, slot, cli.max_segments, &[key])
                    .map_err(zarr_error)?
            }
            _ => return Ok(()),
        };
        if let Some(values) = &values
            && let Some(first) = values.first()
        {
            if values.iter().all(|v| v == first) {
                remember(key, first)?;
            } else if matches!(
                cli.command,
                Command::Pseudobulk {
                    bundle: Some(_),
                    ..
                } | Command::FitPca { .. }
                    | Command::FitLsi { .. }
                    | Command::Project(_)
            ) {
                return Err(format!("inconsistent {key} across features").into());
            }
        }
        let Some(declaration) = declaration else {
            continue;
        };
        if values.is_some_and(|values| {
            values.iter().any(|value| {
                value != declaration
                    && !(key == "measurement_unit" && value == "reads" && declaration == "read")
            })
        }) {
            return Err(format!("declared {key} differs from the selected AnnData slot").into());
        }
    }
    Ok(())
}

/// Check the selected slot even when the output is a direct container copy.
pub(super) fn validate_slot(
    plan: &ExecutionPlan,
    path: &Path,
    layer: Option<&str>,
    state: Scale,
) -> CliResult {
    let r = &plan.resources;
    let limits = kira_matrix::SparseLimits {
        max_entries: r.streamed,
        max_segments: r.segments,
    };
    let block = r.block.unwrap_or_else(|| {
        std::num::NonZeroUsize::new(r.bytes.map_or(65536, |v| {
            (v.get().saturating_sub(4096) / 1024).clamp(1, 65536)
        }))
        .unwrap()
    });
    let domain = plan::validator(Some(state));
    let slot = anndata_slot(layer);
    match plan.source.format {
        #[cfg(feature = "hdf5")]
        InputFormat::H5ad => {
            kira_matrix::h5ad::validate_measurements_backed(path, slot, limits, block, domain)
        }
        #[cfg(feature = "zarr")]
        InputFormat::Zarr => {
            kira_matrix::zarr::validate_measurements_backed(path, slot, limits, block, domain)
        }
        _ => return Err("expected an AnnData source".into()),
    }
    .map_err(backed_error)
}

macro_rules! access_backend {
        ($backend:expr,$method:ident, $($arg:expr),* $(,)?) => {{
            match $backend {
                #[cfg(feature="hdf5")]
                Backend::H5ad => kira_matrix::h5ad::$method($($arg),*).map_err(kira_matrix::BackedError::from),
                #[cfg(feature="zarr")]
                Backend::Zarr => kira_matrix::zarr::$method($($arg),*),
            }
        }};
    }
pub(super) fn check_sample_keys(cli: &Cli, backend: Backend) -> CliResult {
    let Command::Pseudobulk {
        sample_key: true,
        cell_ids: Some(path),
        ..
    } = &cli.command
    else {
        return Ok(());
    };
    let Some(samples) = access_backend!(
        backend,
        observation_samples,
        &cli.command.input().input,
        cli.max_segments
    )
    .map_err(backed_error)?
    else {
        return Ok(());
    };
    let labels = identity::read_ids(path, samples.len() as u64)?;
    if labels
        .iter()
        .zip(samples)
        .any(|(pair, id)| pair.split_once('\t').map(|p| p.0) != Some(id.as_str()))
    {
        return Err("ordered sample IDs differ from AnnData obs/sample_id".into());
    }
    Ok(())
}

type OutputAxes = (Vec<String>, Vec<String>);
pub(super) fn output_axes(path: &Path, cli: &Cli) -> Result<Option<OutputAxes>, Box<dyn Error>> {
    let backend = match path.extension().and_then(|v| v.to_str()) {
        #[cfg(feature = "hdf5")]
        Some("h5ad") => Backend::H5ad,
        #[cfg(feature = "zarr")]
        Some("zarr") => Backend::Zarr,
        _ => return Ok(None),
    };
    let input = cli.command.input();
    let (slot, column) = if matches!(cli.command, Command::Vstack(_) | Command::Hstack(_)) {
        (kira_matrix::MatrixSlot::X, None)
    } else {
        (
            anndata_slot(input.layer.as_deref()),
            input.gene_id_column.as_deref(),
        )
    };
    let labels = |axis, key| {
        access_backend!(backend, axis_keys, path, slot, axis, key, cli.max_segments)
            .map_err(backed_error)
    };
    Ok(Some((
        labels(Axis::Columns, column)?,
        labels(Axis::Rows, None)?,
    )))
}

pub(super) fn resolve_axes(cli: &Cli, backend: Backend, plan: &ExecutionPlan) -> CliResult {
    check_sample_keys(cli, backend)?;
    let input = cli.command.input();
    let limits = kira_matrix::SparseLimits {
        max_entries: cli.max_input_entries,
        max_segments: cli.max_segments,
    };
    let slot = anndata_slot(input.layer.as_deref());
    if identity::needed(cli) {
        let feature_column = input.gene_id_column.as_deref();
        let features = access_backend!(
            backend,
            axis_keys,
            &input.input,
            slot,
            Axis::Columns,
            feature_column,
            cli.max_segments
        )
        .map_err(backed_error)?;
        let obs = access_backend!(
            backend,
            axis_labels,
            &input.input,
            slot,
            Axis::Rows,
            cli.max_segments
        )
        .map_err(backed_error)?;
        identity::bind(cli, &features, &obs)?;
        if !identity::requires_labels(cli) {
            // Dense container transfers expose axis tables without a sparse shape.
            return Ok(());
        }
        let shape = access_backend!(backend, sparse_shape, &input.input, slot, limits)
            .map_err(backed_error)?;
        identity::resolve(cli, shape, plan.axes.observations)?;
        if matches!(
            cli.command,
            Command::Pseudobulk {
                bundle: Some(_),
                ..
            }
        ) {
            let types =
                access_backend!(backend, feature_types, &input.input, slot, cli.max_segments)
                    .map_err(backed_error)?;
            let names = if let Some(symbol) = input.gene_symbol_column.as_deref() {
                Some(
                    access_backend!(
                        backend,
                        axis_keys,
                        &input.input,
                        slot,
                        Axis::Columns,
                        Some(symbol),
                        cli.max_segments
                    )
                    .map_err(backed_error)?,
                )
            } else {
                let symbols = access_backend!(
                    backend,
                    variable_field,
                    &input.input,
                    slot,
                    cli.max_segments,
                    &["gene_symbols", "gene_name"]
                )
                .map_err(backed_error)?;
                if symbols.is_none() && feature_column.is_some() {
                    Some(
                        access_backend!(
                            backend,
                            axis_labels,
                            &input.input,
                            slot,
                            Axis::Columns,
                            cli.max_segments
                        )
                        .map_err(backed_error)?,
                    )
                } else {
                    symbols
                }
            };
            if names.as_ref().is_some_and(|n| n.len() != features.len()) {
                return Err("invalid variable symbol column".into());
            }
            let _ = input.feature_annotations.set(
                features
                    .iter()
                    .enumerate()
                    .map(|(i, id)| {
                        (
                            names.as_ref().map_or(id, |n| &n[i]).clone(),
                            types.as_ref().map(|v| v[i].clone()).unwrap_or_default(),
                        )
                    })
                    .collect(),
            );
        }
    }
    Ok(())
}

pub(super) fn read(
    cli: &Cli,
    backend: Backend,
    plan: &ExecutionPlan,
    stdout: &mut impl Write,
) -> CliResult {
    let input = cli.command.input();
    let limits = kira_matrix::SparseLimits {
        max_entries: if plan.resources.block.is_some() {
            cli.max_input_entries
        } else {
            cli.max_entries
        },
        max_segments: cli.max_segments,
    };
    if matches!(cli.command, Command::Layers(_)) {
        for name in access_backend!(backend, layers, &input.input).map_err(backed_error)? {
            writeln!(stdout, "{name}")?;
        }
        return Ok(());
    }
    let slot = anndata_slot(input.layer.as_deref());
    if matches!(cli.command, Command::Obs(_) | Command::Var(_)) {
        let axis = if matches!(cli.command, Command::Obs(_)) {
            Axis::Rows
        } else {
            Axis::Columns
        };
        let key = if axis == Axis::Columns {
            input.gene_id_column.as_deref()
        } else {
            None
        };
        for label in access_backend!(
            backend,
            axis_keys,
            &input.input,
            slot,
            axis,
            key,
            cli.max_segments
        )
        .map_err(backed_error)?
        {
            writeln!(stdout, "{label:?}")?;
        }
        return Ok(());
    }
    if matches!(cli.command, Command::Shape(_)) {
        let shape = access_backend!(backend, sparse_shape, &input.input, slot, limits)
            .map_err(backed_error)?;
        writeln!(stdout, "{}\t{}", shape.rows, shape.cols)?;
        return Ok(());
    }
    if let Some(block) = plan.resources.block {
        let execution = kira_matrix::BackedExecution {
            block_entries: block,
            domain: plan::validator(plan.measurement.state),
            parallelism: kira_matrix::Parallelism {
                max_workers: cli.threads,
                min_work_per_worker: cli.parallel_min_work,
            },
        };
        if let Command::Vstack(binary) | Command::Hstack(binary) = &cli.command {
            let right_slot = anndata_slot(binary.right_layer.as_deref().or(input.layer.as_deref()));
            if let Some(state) = plan.measurement.state {
                validate_slot(
                    plan,
                    &binary.right,
                    binary.right_layer.as_deref().or(input.layer.as_deref()),
                    state,
                )?;
            }
            return concatenate_backed(
                cli,
                binary,
                block,
                backend,
                |writer, options| {
                    access_backend!(
                        backend,
                        concatenate_backed,
                        (&input.input, slot),
                        (binary.right.as_path(), right_slot),
                        limits,
                        writer,
                        options,
                    )
                },
                limits,
            );
        }
        if let Command::Select { output, rows, cols } = &cli.command {
            let options = selection_options(cli, rows, cols, block)?;
            let result =
                access_backend!(backend, select_backed, &input.input, slot, limits, options)
                    .map_err(backed_error)?;
            return save_backed_result(output, result, cli.max_segments);
        }
        if let Command::Pseudobulk { output, .. } | Command::Aggregate { output, .. } = &cli.command
        {
            let shape = access_backend!(backend, sparse_shape, &input.input, slot, limits)
                .map_err(backed_error)?;
            let observations = plan.axes.observations;
            check_axis_length(shape, observations, cli.max_segments)?;
            let design = grouping::resolve(
                cli,
                Axis::from(observations).order(shape.rows, shape.cols).0,
            )?;
            let groups = &design.groups;
            let group_count = design.count;
            macro_rules! grouped {
                ($method:ident) => {
                    access_backend!(
                        backend,
                        $method,
                        &input.input,
                        slot,
                        limits,
                        observations.into(),
                        groups,
                        group_count,
                        kira_matrix::ComputeLimits {
                            block_entries: block,
                            max_output_entries: cli.max_entries,
                        },
                    )
                };
            }
            let result = if matches!(cli.input_state, Some(Scale::Counts)) {
                grouped!(group_counts_backed)
            } else {
                grouped!(group_backed)
            }
            .map_err(backed_error)?;
            with_matrix!(result,m=>grouping::save_result(cli,&design,output,m.view(),observations,None))?;
            return design.write(stdout);
        }
        if let Command::Spmm {
            right,
            right_columns,
            ..
        } = &cli.command
        {
            let shape = access_backend!(backend, sparse_shape, &input.input, slot, limits)
                .map_err(backed_error)?;
            let right = read_dense_panel(right, shape, *right_columns, cli.max_entries)?;
            let (product, workers) = access_backend!(
                backend,
                spmm_backed_with_options,
                &input.input,
                slot,
                limits,
                &right,
                *right_columns,
                cli.max_entries,
                execution,
            )
            .map_err(backed_error)?;
            let _ = input.backed_workers.set(workers);
            return write_dense_panel(stdout, &product, *right_columns);
        }
        if let Command::Matvec { vector, .. } = &cli.command {
            let shape = access_backend!(backend, sparse_shape, &input.input, slot, limits)
                .map_err(backed_error)?;
            let vector = read_reduction_vector(vector, shape, cli.max_segments)?;
            let result = access_backend!(
                backend,
                matvec_backed_with_options,
                &input.input,
                slot,
                limits,
                &vector,
                execution,
            )
            .map_err(backed_error)?;
            for value in result {
                writeln!(stdout, "{value}")?;
            }
            return Ok(());
        }
        if let Command::Normalize { output, target_sum } = &cli.command {
            return normalize_backed(output, |writer, layout| {
                access_backend!(
                    backend,
                    normalize_backed_with_options,
                    &input.input,
                    slot,
                    limits,
                    writer,
                    (plan.axes.observations.into(), *target_sum,),
                    execution,
                    layout,
                )
            });
        }
        return execute_backed(
            cli,
            block,
            stdout,
            |axis, _| {
                let (result, workers) = access_backend!(
                    backend,
                    sum_backed_with_options,
                    &input.input,
                    slot,
                    limits,
                    axis,
                    execution
                )?;
                let _ = input.backed_workers.set(workers);
                Ok(result)
            },
            |options| access_backend!(backend, slice_backed, &input.input, slot, limits, options),
            |axis, ddof, _| {
                access_backend!(
                    backend,
                    moments_backed_with_options,
                    &input.input,
                    slot,
                    limits,
                    axis,
                    ddof,
                    execution,
                )
            },
            |writer, options| {
                access_backend!(
                    backend,
                    write_market_backed,
                    &input.input,
                    slot,
                    limits,
                    writer,
                    options,
                )
            },
        );
    }
    let matrix =
        access_backend!(backend, read_sparse, &input.input, slot, limits).map_err(backed_error)?;
    execute_typed(cli, matrix, Orientation::ObservationsByVariables, stdout)
}

pub(super) fn transfer_anndata(
    cli: &Cli,
    input: &Input,
    format: InputFormat,
    output: &Output,
    h5ad: bool,
) -> CliResult {
    use kira_matrix::anndata::{
        self, AnnDataFormat, AxisSelection, SelectionLimits, UnsPolicy as AnnDataUnsPolicy,
        WriteOptions,
    };

    if input.layer.is_some()
        || output.output_layer.is_some()
        || output.overwrite_slot
        || output.storage.is_some()
        || output.reject_duplicates
    {
        return Err("whole-dataset AnnData transfer requires input and output without slot or storage options".into());
    }
    let source = match format {
        InputFormat::H5ad => AnnDataFormat::H5ad,
        InputFormat::Zarr => AnnDataFormat::Zarr,
        _ => return Err("expected an AnnData source".into()),
    };
    let destination = if h5ad {
        AnnDataFormat::H5ad
    } else {
        AnnDataFormat::Zarr
    };
    let options = WriteOptions {
        block_entries: cli
            .block_entries
            .unwrap_or_else(|| plan::window(cli, WriteOptions::default().block_entries)),
        anndata_compatible: output.anndata_compatible,
    };
    let (rows, cols) = match &cli.command {
        Command::Convert(_) => {
            return anndata::transcode_with_options(
                &input.input,
                source,
                &output.output,
                destination,
                options,
            )
            .map_err(backed_error);
        }
        Command::Slice { rows, cols, .. } => (
            rows.clone()
                .map_or(AxisSelection::All, AxisSelection::Range),
            cols.clone()
                .map_or(AxisSelection::All, AxisSelection::Range),
        ),
        Command::Select { rows, cols, .. } => {
            (AxisSelection::Indices(rows), AxisSelection::Indices(cols))
        }
        _ => return Err("cross-format AnnData output supports convert, slice and select".into()),
    };
    let limits = SelectionLimits {
        scratch: scratch_options(cli),
        max_entries: cli.max_output_entries.unwrap_or(cli.max_entries),
        max_segments: cli.max_segments,
        uns_policy: match output.uns_policy.unwrap_or_default() {
            UnsPolicy::Preserve => AnnDataUnsPolicy::Preserve,
            UnsPolicy::Mark => AnnDataUnsPolicy::Mark,
            UnsPolicy::DropKnown => AnnDataUnsPolicy::DropKnown,
        },
    };
    anndata::select_axes_with_options(
        &input.input,
        source,
        &output.output,
        destination,
        (rows, cols),
        limits,
        options,
    )
    .map_err(backed_error)
}

fn scratch_options(cli: &Cli) -> kira_matrix::anndata::ScratchOptions<'_> {
    kira_matrix::anndata::ScratchOptions {
        max_bytes: Some(cli.max_temp_bytes.unwrap_or(64_u64 << 30)),
        directory: cli.temp_dir.as_deref(),
    }
}

pub(super) fn backed_error(error: kira_matrix::BackedError) -> Box<dyn Error> {
    error
}

fn selection_options<'a>(
    cli: &Cli,
    rows: &'a [u64],
    cols: &'a [u64],
    block: std::num::NonZeroUsize,
) -> Result<kira_matrix::SelectionOptions<'a>, Box<dyn Error>> {
    if rows.len() > cli.max_segments || cols.len() > cli.max_segments {
        return Err("selection axis length exceeds --max-segments".into());
    }
    Ok(kira_matrix::SelectionOptions {
        rows,
        cols,
        block_entries: block,
        max_output_entries: cli.max_entries,
    })
}

fn save_backed_result(
    output: &Output,
    result: kira_matrix::TypedSparseMatrix,
    max_segments: usize,
) -> CliResult {
    with_matrix!(result, matrix => save(output, matrix.view(), max_segments))
}

fn concatenate_backed(
    cli: &Cli,
    binary: &Stack,
    block: std::num::NonZeroUsize,
    backend: Backend,
    write: impl FnOnce(
        &mut dyn Write,
        kira_matrix::ConcatenateOptions<'_>,
    ) -> Result<kira_matrix::ConcatenationAxes, kira_matrix::BackedError>,
    limits: kira_matrix::SparseLimits,
) -> CliResult {
    use kira_matrix::anndata::MissingExport as AnnDataMissingExport;
    use kira_matrix::anndata::{
        self, AnnDataFormat, JoinedWriteOptions, MetadataMergePolicy, WriteOptions,
    };
    use kira_matrix_cli::MetadataMergePolicy as CliMetadataPolicy;
    let output = &binary.output;
    if output.output_layer.is_some() || output.overwrite_slot {
        return Err("concatenation writes the joined matrix to X in a standalone dataset".into());
    }
    let extension = output.output.extension().and_then(|ext| ext.to_str());
    let source_format = match backend {
        #[cfg(feature = "hdf5")]
        Backend::H5ad => AnnDataFormat::H5ad,
        #[cfg(feature = "zarr")]
        Backend::Zarr => AnnDataFormat::Zarr,
    };
    for source in [&output.source.input, &binary.right] {
        let source = source.canonicalize()?;
        let destination_parent = output
            .output
            .parent()
            .filter(|part| !part.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
            .canonicalize()?;
        if output
            .output
            .canonicalize()
            .is_ok_and(|path| path == source)
            || (source_format == AnnDataFormat::Zarr && destination_parent.starts_with(source))
        {
            return Err("joined output must be outside the input datasets".into());
        }
    }
    let axis = if matches!(cli.command, Command::Vstack(_)) {
        Axis::Rows
    } else {
        Axis::Columns
    };
    let unit = cli.measurement_unit.map(plan::unit_name);
    let state = plan::effective_state(cli).map(Scale::label);
    let options = kira_matrix::ConcatenateOptions {
        measurement: kira_matrix::JoinMeasurement {
            unit: binary.left_unit.as_deref().or(unit),
            require_stored_unit: binary.left_unit.is_some(),
            reference: binary.left_reference.as_deref(),
            feature_type: binary.left_feature_type.as_deref(),
            state: state.as_deref(),
            allow_unverified: binary.allow_unverified_metadata,
        },
        keys: kira_matrix::JoinKeys {
            left: binary
                .join_key
                .as_deref()
                .or(binary.left_join_key.as_deref()),
            right: binary
                .join_key
                .as_deref()
                .or(binary.right_join_key.as_deref()),
        },
        join: match binary.join.unwrap_or(JoinMode::Exact) {
            JoinMode::Exact => kira_matrix::Join::Exact,
            JoinMode::Inner => kira_matrix::Join::Inner,
            JoinMode::Outer => kira_matrix::Join::Outer,
            JoinMode::Positional => kira_matrix::Join::Positional,
        },
        fill: match binary.fill_policy.unwrap_or(FillPolicy::Reject) {
            FillPolicy::Reject => kira_matrix::FillPolicy::Reject,
            FillPolicy::Zero => kira_matrix::FillPolicy::Zero,
            FillPolicy::Missing => kira_matrix::FillPolicy::Missing,
        },
        treat_unmeasured_as_zero: output.source.treat_unmeasured_as_zero,
        axis,
        block_entries: block,
        layout: output.storage.and_then(Storage::layout),
    };
    if binary.metadata_merge.is_some() && !matches!(extension, Some("h5ad" | "zarr")) {
        return Err("--metadata-merge requires AnnData output".into());
    }
    if binary.missing_export.is_some() && !matches!(extension, Some("h5ad" | "zarr")) {
        return Err("--missing-export requires AnnData output".into());
    }
    let missing_export = match binary.missing_export {
        None if options.fill == kira_matrix::FillPolicy::Missing
            && matches!(extension, Some("h5ad" | "zarr")) =>
        {
            return Err(
                "missing-fill AnnData output requires --missing-export compact or mask-layer"
                    .into(),
            );
        }
        None => AnnDataMissingExport::Reject,
        Some(_) if options.fill != kira_matrix::FillPolicy::Missing => {
            return Err("--missing-export requires --fill-policy missing".into());
        }
        Some(MissingExport::Compact) if binary.missing_mask_bytes.is_some() => {
            return Err("--missing-mask-bytes requires --missing-export mask-layer".into());
        }
        Some(MissingExport::Compact) => AnnDataMissingExport::Compact,
        Some(MissingExport::MaskLayer) => AnnDataMissingExport::MaskLayer {
            max_bytes: binary
                .missing_mask_bytes
                .map_or(64 * 1024 * 1024, |size| size.get()),
        },
    };
    match extension {
        Some("mtx") => {
            if options.fill == kira_matrix::FillPolicy::Missing {
                return Err("missing fill requires .mtxbundle, .h5ad or .zarr output".into());
            }
            atomic_output(&output.output, |writer| {
                let axes = write(writer, options).map_err(backed_error)?;
                if axes.zero_imputed_inputs().contains(&true) && cli.provenance.is_none() {
                    return Err(
                        "provide --provenance or an annotated output to record zero imputation"
                            .into(),
                    );
                }
                Ok(())
            })
        }
        Some("mtxbundle") => {
            let destination = &output.output;
            let parent = destination
                .parent()
                .filter(|path| !path.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            if destination.symlink_metadata().is_ok() {
                return Err("Matrix Market bundle destination already exists".into());
            }
            let temporary = tempfile::tempdir_in(parent)?;
            let bundle = temporary.path().join("bundle");
            std::fs::create_dir(&bundle)?;
            let mut matrix = BufWriter::new(File::create(bundle.join("matrix.mtx"))?);
            let axes = write(&mut matrix, options).map_err(backed_error)?;
            matrix.flush()?;
            matrix.get_ref().sync_all()?;
            drop(matrix);
            write_bundle_axes(&bundle, &axes)?;
            if destination.symlink_metadata().is_ok() {
                return Err("Matrix Market bundle destination already exists".into());
            }
            std::fs::rename(bundle, destination)?;
            Ok(())
        }
        Some("h5ad" | "zarr") => {
            let output_format = if extension == Some("h5ad") {
                AnnDataFormat::H5ad
            } else {
                AnnDataFormat::Zarr
            };
            anndata::write_backed_join(
                source_format,
                [
                    (
                        &output.source.input,
                        anndata_slot(output.source.layer.as_deref()),
                    ),
                    (
                        &binary.right,
                        anndata_slot(
                            binary
                                .right_layer
                                .as_deref()
                                .or(output.source.layer.as_deref()),
                        ),
                    ),
                ],
                (&output.output, output_format),
                limits,
                options,
                cli.max_output_entries.unwrap_or(cli.max_entries),
                JoinedWriteOptions {
                    scratch: scratch_options(cli),
                    max_metadata_bytes: cli.max_metadata_bytes,
                    writer: WriteOptions {
                        block_entries: block,
                        anndata_compatible: output.anndata_compatible,
                    },
                    metadata_merge: match binary.metadata_merge.unwrap_or_default() {
                        CliMetadataPolicy::RequireEqual => MetadataMergePolicy::RequireEqual,
                        CliMetadataPolicy::PreserveCompatible => {
                            MetadataMergePolicy::PreserveCompatible
                        }
                        CliMetadataPolicy::AllowMissing => MetadataMergePolicy::AllowMissing,
                        CliMetadataPolicy::DropExplicitly => MetadataMergePolicy::DropExplicitly,
                    },
                    missing_export,
                },
            )
            .map_err(backed_error)?;
            if options.fill == kira_matrix::FillPolicy::Missing {
                eprintln!(
                    "warning: joined X contains implicit zero placeholders for unavailable measurements; apply the observed mask before analysis"
                );
            }
            Ok(())
        }
        _ => Err("backed concatenation requires .mtx, .mtxbundle, .h5ad or .zarr output".into()),
    }
}

fn write_bundle_axes(bundle: &Path, axes: &kira_matrix::ConcatenationAxes) -> CliResult {
    fn write_field(sink: &mut impl Write, field: &str) -> std::io::Result<()> {
        if field.contains(['\t', '\n', '\r', '"']) {
            write!(sink, "\"{}\"", field.replace('"', "\"\""))
        } else {
            sink.write_all(field.as_bytes())
        }
    }
    for (axis, name) in [(Axis::Rows, "obs.tsv"), (Axis::Columns, "var.tsv")] {
        atomic_output(&bundle.join(name), |writer| {
            if axis == axes.axis {
                writeln!(writer, "id\tsource\toriginal_id")?;
            } else {
                writeln!(writer, "id")?;
            }
            for (index, value) in axes.labels(axis).iter().enumerate() {
                write_field(writer, value)?;
                if axis == axes.axis {
                    write!(writer, "\t{}\t", axes.source(index))?;
                    write_field(writer, &axes.original_ids[index])?;
                }
                writeln!(writer)?;
            }
            Ok(())
        })?;
    }
    atomic_output(&bundle.join("coverage.tsv"), |writer| {
        writeln!(writer, "id\tleft_observed\tright_observed")?;
        for (index, key) in axes.shared.iter().enumerate() {
            write_field(writer, key)?;
            writeln!(
                writer,
                "\t{}\t{}",
                axes.coverage[0][index], axes.coverage[1][index]
            )?;
        }
        Ok(())
    })?;
    atomic_output(&bundle.join("join.tsv"), |writer| {
        let [left, right] = axes.zero_imputed_inputs();
        if left || right {
            writeln!(
                writer,
                "stacked_axis\tfill_policy\tleft_zero_imputed\tright_zero_imputed"
            )?;
            writeln!(
                writer,
                "{}\t{}\t{left}\t{right}",
                stacked_axis_name(axes.axis),
                fill_policy_name(axes.fill)
            )?;
        } else {
            writeln!(writer, "stacked_axis\tfill_policy")?;
            writeln!(
                writer,
                "{}\t{}",
                stacked_axis_name(axes.axis),
                fill_policy_name(axes.fill)
            )?;
        }
        Ok(())
    })
}

fn stacked_axis_name(axis: Axis) -> &'static str {
    match axis {
        Axis::Rows => "obs",
        Axis::Columns => "var",
    }
}

fn fill_policy_name(policy: kira_matrix::FillPolicy) -> &'static str {
    match policy {
        kira_matrix::FillPolicy::Reject => "reject",
        kira_matrix::FillPolicy::Zero => "zero",
        kira_matrix::FillPolicy::Missing => "missing",
    }
}

fn normalize_backed(
    output: &Output,
    write: impl FnOnce(&mut dyn Write, Option<Layout>) -> Result<(), kira_matrix::BackedError>,
) -> CliResult {
    if output.output.extension().is_none_or(|ext| ext != "mtx") {
        return Err("backed normalization requires .mtx output".into());
    }
    atomic_output(&output.output, |writer| {
        write(writer, output.storage.and_then(Storage::layout)).map_err(backed_error)
    })
}

fn execute_backed(
    cli: &Cli,
    block: std::num::NonZeroUsize,
    stdout: &mut impl Write,
    sum: impl FnOnce(
        Option<Axis>,
        std::num::NonZeroUsize,
    ) -> Result<kira_matrix::BackedSums, kira_matrix::BackedError>,
    slice: impl FnOnce(
        kira_matrix::SliceOptions,
    ) -> Result<kira_matrix::TypedSparseMatrix, kira_matrix::BackedError>,
    stats: impl FnOnce(
        Axis,
        u64,
        std::num::NonZeroUsize,
    ) -> Result<Vec<kira_matrix::Moments>, kira_matrix::BackedError>,
    export: impl FnOnce(
        &mut dyn Write,
        kira_matrix::MarketExport,
    ) -> Result<(), kira_matrix::BackedError>,
) -> CliResult {
    match &cli.command {
        Command::Sum(reduction) => {
            match sum(reduction.axis.map(Axis::from), block).map_err(backed_error)? {
                kira_matrix::BackedSums::Total(total) => writeln!(stdout, "{total}")?,
                kira_matrix::BackedSums::Axis(values) => {
                    for value in values {
                        writeln!(stdout, "{value}")?;
                    }
                }
            }
        }
        Command::Slice { output, rows, cols } => {
            let matrix = slice(kira_matrix::SliceOptions {
                rows: rows.clone(),
                cols: cols.clone(),
                block_entries: block,
                max_output_entries: cli.max_entries,
            })
            .map_err(backed_error)?;
            with_matrix!(matrix, matrix => save(output, matrix.view(), cli.max_segments))?;
        }
        Command::Stats { axis, ddof, .. } => operators::write_stats(
            stdout,
            stats((*axis).into(), *ddof, block).map_err(backed_error)?,
        )?,
        Command::Convert(output) | Command::Transpose(output) => {
            if output.output.extension().is_none_or(|ext| ext != "mtx") {
                return Err("backed conversion and transpose currently require .mtx output".into());
            }
            let options = kira_matrix::MarketExport {
                block_entries: block,
                transpose: matches!(cli.command, Command::Transpose(_)),
                layout: output.storage.and_then(Storage::layout),
            };
            atomic_output(&output.output, |writer| {
                export(writer, options).map_err(backed_error)
            })?;
        }
        _ => return Err("unsupported backed execution command".into()),
    }
    Ok(())
}

/// These operations validate dense measurement domains in the same scan as computation.
pub(super) fn validates_during_scan(cli: &Cli) -> bool {
    match &cli.command {
        Command::Sum(_) | Command::Stats { .. } | Command::Spmm { .. } | Command::Matvec { .. } => {
            true
        }
        Command::Normalize { output, .. } => {
            output.output.extension().is_some_and(|ext| ext == "mtx")
        }
        _ => false,
    }
}
