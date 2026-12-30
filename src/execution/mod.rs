use std::{
    error::Error,
    fs::File,
    io::{self, BufRead, BufReader, BufWriter, Write},
    path::Path,
};

use kira_matrix::{
    Arithmetic, Axis, DuplicatePolicy, ExactCast, Layout, Orientation, SparseView, Value,
    ZeroPolicy,
    market::{MarketMatrix, MarketOptions, MarketValue, write_matrix_market},
};
use kira_matrix_cli::*;

type CliResult = Result<(), Box<dyn Error>>;
#[cfg(feature = "npz")]
trait NpzCliValue: kira_matrix::npz::NpyValue {}
#[cfg(feature = "npz")]
impl<T: kira_matrix::npz::NpyValue> NpzCliValue for T {}
#[cfg(not(feature = "npz"))]
trait NpzCliValue {}
#[cfg(not(feature = "npz"))]
impl<T> NpzCliValue for T {}

#[cfg(feature = "hdf5")]
trait H5adCliValue: kira_matrix::h5ad::H5adValue {}
#[cfg(feature = "hdf5")]
impl<T: kira_matrix::h5ad::H5adValue> H5adCliValue for T {}
#[cfg(not(feature = "hdf5"))]
trait H5adCliValue {}
#[cfg(not(feature = "hdf5"))]
impl<T> H5adCliValue for T {}

#[cfg(feature = "zarr")]
trait ZarrCliValue: kira_matrix::zarr::ZarrValue {}
#[cfg(feature = "zarr")]
impl<T: kira_matrix::zarr::ZarrValue> ZarrCliValue for T {}
#[cfg(not(feature = "zarr"))]
trait ZarrCliValue {}
#[cfg(not(feature = "zarr"))]
impl<T> ZarrCliValue for T {}

trait CliValue: MarketValue + NpzCliValue + H5adCliValue + ZarrCliValue {}
impl<T: MarketValue + NpzCliValue + H5adCliValue + ZarrCliValue> CliValue for T {}

#[cfg(feature = "linalg")]
fn svd_options(args: &Decompose) -> kira_matrix::SvdOptions {
    kira_matrix::SvdOptions {
        rank: args.rank,
        oversampling: args.oversampling,
        power_iterations: args.power_iterations,
        max_power_iterations: args.max_power_iterations,
        allow_unconverged: args.allow_unconverged,
        projected_iterations: args.projected_iterations,
        seed: args.seed,
        tolerance: args.tolerance,
        memory_bytes: args.memory_bytes,
    }
}

fn product_limits(args: &Product, max_entries: usize) -> kira_matrix::ProductLimits {
    kira_matrix::ProductLimits {
        output_entries: max_entries,
        row_candidates: args.max_row_candidates,
        products: args.max_products,
    }
}

#[cfg(any(feature = "npz", feature = "hdf5", feature = "zarr"))]
macro_rules! with_matrix {
    ($value:expr, $matrix:ident => $call:expr) => {
        match $value {
            kira_matrix::TypedSparseMatrix::Bool($matrix) => $call,
            kira_matrix::TypedSparseMatrix::U8($matrix) => $call,
            kira_matrix::TypedSparseMatrix::U16($matrix) => $call,
            kira_matrix::TypedSparseMatrix::U32($matrix) => $call,
            kira_matrix::TypedSparseMatrix::U64($matrix) => $call,
            kira_matrix::TypedSparseMatrix::I32($matrix) => $call,
            kira_matrix::TypedSparseMatrix::I64($matrix) => $call,
            kira_matrix::TypedSparseMatrix::F32($matrix) => $call,
            kira_matrix::TypedSparseMatrix::F64($matrix) => $call,
        }
    };
}

#[cfg(any(feature = "hdf5", feature = "zarr"))]
mod annotated;
#[cfg(any(feature = "hdf5", feature = "zarr"))]
use annotated::transfer_anndata;
mod grouping;
mod identity;
mod market_bundle;
#[cfg(any(feature = "hdf5", feature = "zarr"))]
mod modalities;
mod plan;
#[cfg(feature = "kira")]
mod pseudobulk;
#[cfg(feature = "kira")]
mod single_cell;
use plan::{ExecutionPlan, validate_values};
mod operators;
use operators::execute;
#[cfg(feature = "kira")]
type BundleContext<'a> = Option<&'a kira_matrix::integration::CountBundle>;
#[cfg(not(feature = "kira"))]
type BundleContext<'a> = Option<&'a ()>;
mod output;
mod provenance;
use output::*;

pub(super) fn run(mut args: Cli, stdout: &mut impl Write) -> CliResult {
    plan::ResourceBudget::apply(&mut args)?;
    let cli = &args;
    kira_matrix::check_hardware()?;
    let plan = ExecutionPlan::resolve(cli)?;
    let Some(path) = &cli.provenance else {
        return dispatch(cli, &plan, stdout);
    };
    let mut record = provenance::capture(cli, &plan, path)?;
    record["plan"] = plan.describe();
    let mut result = provenance::OutputDigest::new(stdout);
    dispatch(cli, &plan, &mut result)?;
    result.flush()?;
    record["stdout_sha256"] = serde_json::json!(result.finish());
    provenance::complete(cli, &plan, &mut record)?;
    provenance::publish(path, &record)
}
fn dispatch(cli: &Cli, plan: &ExecutionPlan, stdout: &mut impl Write) -> CliResult {
    let input = cli.command.input();
    let format = plan.source.format;
    #[cfg(any(feature = "hdf5", feature = "zarr"))]
    if identity::needed(cli) {
        match format {
            #[cfg(feature = "hdf5")]
            InputFormat::H5ad => annotated::resolve_axes(cli, annotated::Backend::H5ad, plan)?,
            #[cfg(feature = "zarr")]
            InputFormat::Zarr => annotated::resolve_axes(cli, annotated::Backend::Zarr, plan)?,
            _ => {}
        }
    }
    #[cfg(any(feature = "hdf5", feature = "zarr"))]
    if matches!(format, InputFormat::H5ad | InputFormat::Zarr)
        && (plan.measurement.state.is_some()
            || cli
                .command
                .output()
                .is_some_and(|o| o.output_layer.is_some()))
    {
        annotated::validate_measurement_metadata(
            cli,
            &input.input,
            input.layer.as_deref(),
            format,
        )?;
        if let Some(state) = plan.measurement.state
            && (plan.resources.block.is_none() || !annotated::validates_during_scan(cli))
        {
            annotated::validate_slot(plan, &input.input, input.layer.as_deref(), state)?;
        }
    }
    #[cfg(feature = "kira")]
    let custom_columns = plan.source.custom_columns;
    if let Some(output) = cli.command.output() {
        let extension = plan.output.extension.as_deref();
        let h5ad = extension == Some("h5ad");
        let zarr = extension == Some("zarr");
        if output.anndata_compatible
            && (!h5ad
                || !matches!(
                    cli.command,
                    Command::Convert(_) | Command::Slice { .. } | Command::Select { .. }
                ))
        {
            return Err(
                "--anndata-compatible requires convert, slice or select with H5AD output".into(),
            );
        }
        if h5ad || zarr {
            if h5ad && !cfg!(feature = "hdf5") {
                return Err("AnnData H5AD output requires the hdf5 build feature".into());
            }
            if zarr && !cfg!(feature = "zarr") {
                return Err("AnnData Zarr output requires the zarr build feature".into());
            }
            let source_is_anndata = matches!(format, InputFormat::H5ad | InputFormat::Zarr);
            if !source_is_anndata {
                return Err("annotated output requires AnnData H5AD or Zarr input".into());
            }
            let concatenates = matches!(cli.command, Command::Vstack(_) | Command::Hstack(_));
            let changes_container = h5ad != matches!(format, InputFormat::H5ad);
            let selects_axes =
                matches!(cli.command, Command::Slice { .. } | Command::Select { .. });
            if !concatenates && (changes_container || selects_axes || output.anndata_compatible) {
                #[cfg(any(feature = "hdf5", feature = "zarr"))]
                return transfer_anndata(cli, input, format, output, h5ad);
                #[cfg(not(any(feature = "hdf5", feature = "zarr")))]
                return Err("AnnData transfer requires the corresponding build features".into());
            }
            if !matches!(
                cli.command,
                Command::Convert(_)
                    | Command::Canonicalize { .. }
                    | Command::SelectLayer(_)
                    | Command::Cast { .. }
                    | Command::Scale { .. }
                    | Command::Clip { .. }
                    | Command::Run { .. }
                    | Command::EliminateZeros(_)
                    | Command::Binarize(_)
                    | Command::Normalize { .. }
                    | Command::Tfidf { .. }
                    | Command::Log1p(_)
                    | Command::Sqrt(_)
                    | Command::Add(_)
                    | Command::Subtract(_)
                    | Command::Multiply(_)
                    | Command::Vstack(_)
                    | Command::Hstack(_)
            ) {
                return Err("this operation changes the axes of the dataset; export to a matrix-only format".into());
            }
            if matches!(output.storage, Some(Storage::Coo)) {
                return Err("sparse AnnData supports CSR and CSC storage".into());
            }
            if matches!(cli.command, Command::Convert(_))
                && output.storage.is_none()
                && !output.reject_duplicates
                && input.layer.is_none()
                && output.output_layer.is_none()
            {
                #[cfg(feature = "hdf5")]
                if h5ad {
                    return Ok(kira_matrix::h5ad::copy_h5ad(&input.input, &output.output)?);
                }
                #[cfg(feature = "zarr")]
                if zarr {
                    return kira_matrix::zarr::copy_zarr(&input.input, &output.output)
                        .map_err(zarr_error);
                }
            }
        }
    }
    if input.layer.is_some()
        && !matches!(
            format,
            InputFormat::H5ad
                | InputFormat::Zarr
                | InputFormat::ScioF32
                | InputFormat::ScioU64
                | InputFormat::ScioF64
        )
    {
        return Err("layer selection requires an AnnData input".into());
    }
    if matches!(cli.command, Command::SelectLayer(_)) && input.layer.is_none() {
        return Err("select-layer requires --layer".into());
    }
    if matches!(
        cli.command,
        Command::Layers(_) | Command::Obs(_) | Command::Var(_)
    ) && !matches!(format, InputFormat::H5ad | InputFormat::Zarr)
        && !((plan.source.market_bundle.is_some()
            || matches!(
                format,
                InputFormat::ScioF32
                    | InputFormat::ScioF64
                    | InputFormat::ScioU64
                    | InputFormat::KiraCount
                    | InputFormat::KiraCache
                    | InputFormat::ExprBin
            ))
            && matches!(cli.command, Command::Obs(_) | Command::Var(_)))
    {
        return Err("this metadata command requires AnnData H5AD or Zarr input".into());
    }
    if matches!(format, InputFormat::MatrixMarket)
        && (input.feature_ids.is_some() || input.observation_ids.is_some())
        && matches!(
            cli.command,
            Command::Sum(Reduction {
                stream_order: Some(_),
                ..
            }) | Command::Canonicalize { external: true, .. }
        )
    {
        if !input.input.is_file() {
            return Err("streaming with axis labels requires a seekable Matrix Market file".into());
        }
        let shape = kira_matrix::market::coordinate_shape(
            open_coordinate(&input.input)?,
            plan.resources.streamed,
        )?;
        identity::resolve(cli, shape, plan.axes.observations)?;
    }
    if let Command::Sum(Reduction {
        stream_order: Some(order),
        ..
    }) = &cli.command
    {
        if !matches!(format, InputFormat::MatrixMarket) || plan.source.market_bundle.is_some() {
            return Err("--stream-order requires a bare Matrix Market input".into());
        }
        let input = open_coordinate(&input.input)?;
        let result = kira_matrix::market::stream_matrix_market_sum_checked(
            input,
            order.layout().ok_or("--stream-order requires csr or csc")?,
            plan.resources.streamed,
            plan::validator(plan.measurement.state),
        )?;
        writeln!(stdout, "{result}")?;
        return Ok(());
    }

    let options = MarketOptions {
        duplicates: if plan.output.reject_duplicates {
            DuplicatePolicy::Reject
        } else {
            DuplicatePolicy::Sum
        },
        max_entries: plan.resources.eager,
        max_major_dimension: plan.resources.segments,
        ..MarketOptions::default()
    };
    if let Command::Canonicalize {
        output,
        external: true,
        run_entries,
        merge_fan_in,
    } = &cli.command
    {
        if !matches!(format, InputFormat::MatrixMarket)
            || plan.source.market_bundle.is_some()
            || output.output.extension().is_none_or(|ext| ext != "mtx")
        {
            return Err("--external requires Matrix Market input and .mtx output".into());
        }
        let source = open_coordinate(&input.input)?;
        let layout = output
            .storage
            .and_then(Storage::layout)
            .unwrap_or(Layout::Csr);
        return atomic_output(&output.output, |writer| {
            kira_matrix::market::canonicalize_external_checked(
                source,
                writer,
                cli.temp_dir.as_deref(),
                kira_matrix::market::ExternalOptions {
                    layout,
                    duplicates: options.duplicates,
                    zeros: options.zeros,
                    run_entries: *run_entries,
                    merge_fan_in: *merge_fan_in,
                    max_records: plan.resources.streamed,
                    max_temp_bytes: cli.max_temp_bytes.unwrap_or(64_u64 << 30),
                },
                plan::validator(plan.measurement.state),
            )?;
            Ok(())
        });
    }
    match format {
        #[cfg(not(feature = "kira"))]
        InputFormat::KiraCount => Err("count bundle support requires the kira feature".into()),
        #[cfg(feature = "kira")]
        InputFormat::KiraCount => {
            use kira_matrix::integration::{AssignmentUnit, CountBundle};
            let data =
                CountBundle::read(&input.input, plan.resources.segments, plan.resources.eager)?;
            let state = match data.unit {
                AssignmentUnit::Integer => Scale::Counts,
                AssignmentUnit::Weighted => Scale::FractionalCounts,
            };
            use kira_matrix::dataset::MeasurementUnit as Origin;
            let source = match data.source_unit {
                Origin::Umi => Some(Unit::Umi),
                Origin::Read => Some(Unit::Read),
                Origin::Fragment => Some(Unit::Fragment),
                Origin::Alignment => Some(Unit::Alignment),
                Origin::Molecule => Some(Unit::Molecule),
                Origin::WeightedCount => Some(Unit::WeightedCount),
                Origin::Unknown if state == Scale::FractionalCounts => Some(Unit::WeightedCount),
                _ => None,
            };
            if cli.input_state.is_some_and(|s| s != state)
                || cli
                    .measurement_unit
                    .is_some_and(|unit| Some(unit) != source)
            {
                return Err("input declaration conflicts with count bundle assignments".into());
            }
            if let Some(unit) = source {
                input
                    .source_unit
                    .set(unit)
                    .map_err(|_| "source unit already resolved")?;
            }
            if let Some(unit) = data.counting_unit.as_ref() {
                input
                    .counting_unit
                    .set(unit.as_str().to_owned())
                    .map_err(|_| "counting unit already resolved")?;
            }
            if let Some(ty) = data.row_feature_type()
                && matches!(
                    cli.command,
                    Command::Pseudobulk {
                        bundle: Some(_),
                        ..
                    }
                )
            {
                input
                    .feature_annotations
                    .set(
                        data.features
                            .ids()
                            .iter()
                            .map(|id| (id.clone(), ty.to_owned()))
                            .collect(),
                    )
                    .map_err(|_| "feature annotations already resolved")?;
            }
            identity::bind(cli, data.features.ids(), data.samples.ids())?;
            identity::resolve(
                cli,
                kira_matrix::Shape::new(
                    data.features.ids().len() as u64,
                    data.samples.ids().len() as u64,
                ),
                Direction::Columns,
            )?;
            if matches!(cli.command, Command::Inspect(_)) {
                writeln!(
                    stdout,
                    "assignment_unit\t{:?}\nproducer_version\t{}\nsource_unit\t{:?}",
                    data.unit, data.producer_version, data.source_unit
                )?;
            }
            if matches!(cli.command, Command::Obs(_) | Command::Var(_)) {
                let labels = if matches!(cli.command, Command::Obs(_)) {
                    &data.samples
                } else {
                    &data.features
                };
                for id in labels.ids() {
                    writeln!(stdout, "{id:?}")?;
                }
                return Ok(());
            }
            if let Command::Pseudobulk { labels, .. } = &cli.command {
                if matches!(cli.observations, Some(Direction::Rows)) {
                    return Err("samples are columns in count bundles".into());
                }
                labels
                    .set(data.samples.ids().to_vec())
                    .map_err(|_| "duplicate sample assignment")?;
            }

            let axis = data.orientation();
            match &data.matrix {
                MarketMatrix::Unsigned(m) => {
                    operators::execute_with_bundle(cli, m.view(), axis, stdout, Some(&data))
                }
                MarketMatrix::Real(m) => {
                    operators::execute_with_bundle(cli, m.view(), axis, stdout, Some(&data))
                }
                _ => Err("unsupported assignment representation".into()),
            }
        }
        InputFormat::MatrixMarket => {
            let bundle = plan.source.market_bundle.as_ref();
            let path = bundle.map_or(input.input.as_path(), |bundle| bundle.matrix.as_path());
            let input = open_coordinate(path)?;
            macro_rules! run_market {
                ($matrix:ident) => {{
                    let orientation = if let Some(bundle) = bundle {
                        bundle.bind(cli, $matrix.view().shape())?;
                        identity::resolve(cli, $matrix.view().shape(), Direction::Rows)?;
                        let axis = match cli.command {
                            Command::Obs(_) => Some(&bundle.obs),
                            Command::Var(_) => Some(&bundle.var),
                            _ => None,
                        };
                        if let Some(labels) = axis {
                            for label in labels {
                                writeln!(stdout, "{label:?}")?;
                            }
                            return Ok(());
                        }
                        Orientation::ObservationsByVariables
                    } else {
                        Orientation::Unspecified
                    };
                    execute(cli, $matrix.view(), orientation, stdout)
                }};
            }
            match kira_matrix::market::read_matrix_market_checked(
                input,
                options,
                plan::validator(plan.measurement.state),
            )? {
                MarketMatrix::Integer(matrix) => {
                    run_market!(matrix)
                }
                MarketMatrix::Unsigned(matrix) => {
                    run_market!(matrix)
                }
                MarketMatrix::Real(matrix) => {
                    run_market!(matrix)
                }
                MarketMatrix::Pattern(matrix) => {
                    run_market!(matrix)
                }
            }
        }
        #[cfg(feature = "npz")]
        InputFormat::ScipyNpz => {
            use kira_matrix::npz::{NpzLimits, read_npz_checked};
            let defaults = NpzLimits::default();
            let limits = NpzLimits {
                max_entries: plan.resources.eager,
                max_segments: plan.resources.segments,
                archive_bytes: input
                    .max_npz_archive_bytes
                    .map_or(defaults.archive_bytes, |bytes| bytes.get()),
                uncompressed_bytes: input
                    .max_npz_uncompressed_bytes
                    .map_or(defaults.uncompressed_bytes, |bytes| bytes.get()),
                max_ratio: input
                    .max_npz_expansion_ratio
                    .map_or(defaults.max_ratio, |ratio| ratio.get()),
            };
            let matrix = read_npz_checked(
                File::open(&input.input)?,
                limits,
                options.duplicates,
                options.zeros,
                plan::validator(plan.measurement.state),
            )?;
            execute_typed(cli, matrix, Orientation::Unspecified, stdout)
        }
        #[cfg(feature = "hdf5")]
        InputFormat::H5ad => annotated::read(cli, annotated::Backend::H5ad, plan, stdout),
        #[cfg(feature = "zarr")]
        InputFormat::Zarr => annotated::read(cli, annotated::Backend::Zarr, plan, stdout),
        #[cfg(not(feature = "zarr"))]
        InputFormat::Zarr => Err("AnnData Zarr input requires the zarr build feature".into()),
        #[cfg(not(feature = "hdf5"))]
        InputFormat::H5ad => Err("AnnData H5AD input requires the hdf5 build feature".into()),
        #[cfg(not(feature = "npz"))]
        InputFormat::ScipyNpz => Err("SciPy NPZ input requires the npz build feature".into()),
        #[cfg(feature = "kira")]
        InputFormat::KiraCache => {
            use kira_matrix::integration::{
                kira_shared_sc_cache::read_shared_cache_snapshot, shared_cache,
            };
            let mapping = read_shared_cache_snapshot(&input.input)?;
            let features = mapping.feature_ids().unwrap_or_else(|| mapping.genes());
            let barcodes = mapping.barcodes();
            identity::bind_cache(cli, Some(features), Some(barcodes))?;
            let matrix = shared_cache(&mapping)?;
            identity::resolve(cli, matrix.shape(), Direction::Columns)?;
            if matches!(cli.command, Command::Obs(_) | Command::Var(_)) {
                let axis = if matches!(cli.command, Command::Obs(_)) {
                    barcodes
                } else if input.symbols {
                    mapping.genes()
                } else {
                    features
                };
                for id in axis.iter() {
                    writeln!(stdout, "{id:?}")?;
                }
                return Ok(());
            }
            if let Command::Pseudobulk { labels, .. } = &cli.command {
                if matches!(cli.observations, Some(Direction::Rows)) {
                    return Err("cache barcodes are on columns".into());
                }
                labels
                    .set(barcodes.to_vec())
                    .map_err(|_| "duplicate barcode assignment")?;
            }
            execute(cli, matrix, Orientation::GenesByCells, stdout)
        }
        #[cfg(feature = "kira")]
        InputFormat::ScioF32 | InputFormat::ScioU64 | InputFormat::ScioF64 => {
            use kira_matrix::integration::kira_scio::{
                H5adSource, ReadLimits, Reader, ReaderOptions,
            };
            let limits = ReadLimits {
                max_hdf5_dataset_bytes: input
                    .hdf5_buffer_bytes
                    .map_or(ReadLimits::default().max_hdf5_dataset_bytes, |n| n.get())
                    .min(
                        plan.resources
                            .bytes
                            .map_or(usize::MAX, |n| n.get().saturating_sub(4096) / 8),
                    ),
                max_axis_len: plan.resources.segments,
                max_entries: plan.resources.eager,
                ..ReadLimits::default()
            };
            let h5ad_source = match input.layer.as_deref() {
                None | Some("X") => H5adSource::X,
                Some("raw/X") => H5adSource::RawX,
                Some(name) => H5adSource::Layer(name.to_owned()),
            };
            if input.layer.is_some()
                && !input
                    .input
                    .extension()
                    .is_some_and(|extension| extension == "h5ad" || extension == "loom")
            {
                return Err("layer selection requires an H5AD or Loom path".into());
            }
            use kira_matrix::integration::kira_scio::FeatureTypeFilter;
            let selection = input.feature_type.as_deref();
            if selection == Some("separate")
                && (!matches!(cli.command, Command::Normalize { .. })
                    || matches!(cli.observations, Some(Direction::Rows)))
            {
                return Err("separate requires normalization of cells on columns".into());
            }
            let options = ReaderOptions {
                feature_types: match selection {
                    None | Some("all" | "separate") => FeatureTypeFilter::All,
                    Some(name) => FeatureTypeFilter::Only(vec![name.to_owned()]),
                },
                h5ad_source,
                strict: true,
                strip_ensembl_versions: false,
                ..ReaderOptions::default()
            };
            let reader = Reader::with_options(&input.input, options)
                .with_gene_columns(kira_matrix::integration::kira_scio::GeneColumns {
                    id: input.gene_id_column.clone(),
                    symbol: input.gene_symbol_column.clone(),
                })
                .with_qc(kira_matrix::integration::kira_scio::QcOptions::sums_only())
                .with_shared_labels(input.shared_labels)
                .with_limits(limits);
            if custom_columns
                && !matches!(
                    reader.detected_format()?,
                    kira_matrix::integration::kira_scio::DetectedFormat::H5ad
                )
            {
                return Err("custom gene columns require H5AD".into());
            }
            let reader = if plan.missing.dense_zero {
                use kira_matrix::integration::kira_scio::{
                    DenseOptions, DetectedFormat, MissingValuePolicy,
                };
                if !matches!(
                    reader.detected_format()?,
                    DetectedFormat::DenseTsvCsv | DetectedFormat::BdRhapsodyWta
                ) {
                    return Err("--missing-as-zero requires dense text".into());
                }
                reader.with_dense_options(DenseOptions {
                    missing_values: MissingValuePolicy::TreatAsZero,
                    ..Default::default()
                })
            } else {
                reader
            };
            #[cfg(feature = "hdf5")]
            if reader.detected_format()?
                == kira_matrix::integration::kira_scio::DetectedFormat::H5ad
            {
                annotated::check_sample_keys(cli, annotated::Backend::H5ad)?;
                annotated::validate_measurement_metadata(
                    cli,
                    &input.input,
                    input.layer.as_deref(),
                    InputFormat::H5ad,
                )?;
            }
            use kira_matrix::integration::kira_scio::ExpressionScale as S;
            let reader = match (plan.measurement.state, plan.measurement.unit) {
                (Some(Scale::Counts), Some(Unit::Umi)) => reader.with_expression_scale(S::RawUmi),
                (Some(Scale::Counts), Some(Unit::Read)) => {
                    reader.with_expression_scale(S::RawReadCounts)
                }
                (Some(Scale::Binary), _) => reader.with_expression_scale(S::Binary),
                (Some(Scale::FractionalCounts), _) => {
                    reader.with_expression_scale(S::WeightedCounts)
                }
                _ => reader,
            };
            use single_cell::execute_import;
            match format {
                InputFormat::ScioU64 => execute_import(cli, reader.read_typed::<u64>()?, stdout),
                InputFormat::ScioF64 => execute_import(cli, reader.read_typed::<f64>()?, stdout),
                _ => execute_import(cli, reader.read_typed::<f32>()?, stdout),
            }
        }
        #[cfg(feature = "kira")]
        InputFormat::ExprBin => {
            use kira_matrix::integration::kira_shared_sc_cache::expr_bin::{
                TypedExprMmap, read_typed_expr_snapshot,
            };
            use kira_matrix::integration::{expression, expression_counts};
            match read_typed_expr_snapshot(&input.input)? {
                TypedExprMmap::F32(mapping) => {
                    execute_expression(cli, expression(&mapping), stdout)
                }
                TypedExprMmap::U64(mapping) => {
                    execute_expression(cli, expression_counts(&mapping), stdout)
                }
            }
        }
        #[cfg(not(feature = "kira"))]
        InputFormat::KiraCache
        | InputFormat::ScioF32
        | InputFormat::ScioU64
        | InputFormat::ScioF64
        | InputFormat::ExprBin => Err("KIRA input requires the kira build feature".into()),
        InputFormat::Auto => unreachable!("format inference is complete"),
    }
}

fn open_coordinate(path: &Path) -> Result<Box<dyn BufRead>, Box<dyn Error>> {
    if path.as_os_str() == "-" {
        return Ok(Box::new(io::stdin().lock()));
    }
    Ok(Box::new(BufReader::new(File::open(path)?)))
}

#[cfg(any(feature = "npz", feature = "hdf5", feature = "zarr"))]
fn execute_typed(
    cli: &Cli,
    matrix: kira_matrix::TypedSparseMatrix,
    orientation: Orientation,
    stdout: &mut impl Write,
) -> CliResult {
    with_matrix!(matrix, matrix => execute(cli, matrix.view(), orientation, stdout))
}

fn read_dense_panel(
    path: &Path,
    shape: kira_matrix::Shape,
    columns: usize,
    max_entries: usize,
) -> Result<Vec<f64>, Box<dyn Error>> {
    let entries = shape
        .cols
        .checked_mul(columns as u64)
        .ok_or("dense input extent overflow")?;
    if entries > max_entries as u64 {
        return Err("dense input exceeds --max-entries".into());
    }
    read_lines::<f64>(path, entries)
}

fn write_dense_panel(stdout: &mut impl Write, product: &[f64], columns: usize) -> CliResult {
    if columns != 0 {
        for row in product.chunks_exact(columns) {
            for (column, value) in row.iter().enumerate() {
                if column != 0 {
                    write!(stdout, "\t")?;
                }
                write!(stdout, "{value}")?;
            }
            writeln!(stdout)?;
        }
    }
    Ok(())
}

fn as_csr<T: CliValue, I: kira_matrix::Index>(
    matrix: SparseView<'_, T, I>,
    max_segments: usize,
) -> Result<kira_matrix::SparseMatrix<T, u64>, Box<dyn Error>> {
    check_axis_length(matrix.shape(), Direction::Rows, max_segments)?;
    Ok(matrix.to_layout(Layout::Csr)?)
}

fn read_rhs<T: ExactCast>(
    cli: &Cli,
    path: &Path,
    layout: Layout,
) -> Result<kira_matrix::SparseMatrix<T, u64>, Box<dyn Error>> {
    let bundle = market_bundle::MarketBundle::discover(path, cli.max_segments)?;
    if let Some(bundle) = &bundle {
        let input = cli.command.input();
        if bundle.missing && !input.treat_unmeasured_as_zero {
            return Err("right operand bundle contains unavailable measurements".into());
        }
        if !input.positional {
            return Err("a right operand bundle requires explicit positional matching".into());
        }
    }
    let path = bundle
        .as_ref()
        .map_or(path, |bundle| bundle.matrix.as_path());
    let options = MarketOptions {
        layout,
        duplicates: if cli.command.reject_duplicates() {
            DuplicatePolicy::Reject
        } else {
            DuplicatePolicy::Sum
        },
        max_entries: cli.max_entries,
        max_major_dimension: cli.max_segments,
        zeros: ZeroPolicy::Keep,
    };
    let domain = plan::validator(plan::effective_state(cli));
    let right = match kira_matrix::market::read_matrix_market_checked(
        BufReader::new(File::open(path)?),
        options,
        domain,
    )? {
        MarketMatrix::Integer(matrix) => matrix.cast_into::<T>()?,
        MarketMatrix::Unsigned(matrix) => matrix.cast_into::<T>()?,
        MarketMatrix::Real(matrix) => matrix.cast_into::<T>()?,
        MarketMatrix::Pattern(matrix) => matrix.cast_into::<T>()?,
    };
    domain.check_slice(right.view().data())?;
    if let Some(bundle) = bundle {
        let shape = right.view().shape();
        if (shape.rows, shape.cols) != (bundle.obs.len() as u64, bundle.var.len() as u64) {
            return Err("right operand bundle labels differ from matrix shape".into());
        }
    }
    Ok(right)
}

fn check_axis_length(shape: kira_matrix::Shape, axis: Direction, limit: usize) -> CliResult {
    let len = match axis {
        Direction::Rows => shape.rows,
        Direction::Columns => shape.cols,
    };
    if len > limit as u64 {
        return Err("axis length exceeds --max-segments".into());
    }
    Ok(())
}

fn read_reduction_vector(
    path: &Path,
    shape: kira_matrix::Shape,
    max_segments: usize,
) -> Result<Vec<kira_matrix::Numeric>, Box<dyn Error>> {
    struct VectorValue(kira_matrix::Numeric);
    impl std::str::FromStr for VectorValue {
        type Err = std::num::ParseFloatError;
        fn from_str(text: &str) -> Result<Self, Self::Err> {
            if let Ok(value) = text.parse::<i128>() {
                Ok(Self(kira_matrix::Numeric::Integer(value)))
            } else {
                Ok(Self(kira_matrix::Numeric::Float(text.parse()?)))
            }
        }
    }
    check_axis_length(shape, Direction::Rows, max_segments)?;
    check_axis_length(shape, Direction::Columns, max_segments)?;
    Ok(read_lines::<VectorValue>(path, shape.cols)?
        .into_iter()
        .map(|value| value.0)
        .collect())
}

fn read_lines<T: std::str::FromStr>(path: &Path, expected: u64) -> Result<Vec<T>, Box<dyn Error>> {
    use std::io::Read;
    let mut input = BufReader::new(File::open(path)?);
    let mut line = String::new();
    let mut values = Vec::new();
    loop {
        line.clear();
        let bytes = input.by_ref().take(257).read_line(&mut line)?;
        if bytes == 0 {
            break;
        }
        if bytes > 256 {
            return Err("vector entries must fit in 256 bytes per line".into());
        }
        if values.len() as u64 == expected {
            return Err("vector contains more lines than the matrix axis".into());
        }
        let value = line
            .trim()
            .parse()
            .map_err(|_| format!("invalid vector value on line {}", values.len() + 1))?;
        values.try_reserve(1)?;
        values.push(value);
    }
    if values.len() as u64 != expected {
        return Err("vector contains fewer lines than the matrix axis".into());
    }
    Ok(values)
}

#[cfg(feature = "kira")]
fn execute_expression<T>(
    cli: &Cli,
    matrix: kira_matrix::integration::ExpressionView<'_, T>,
    stdout: &mut impl Write,
) -> CliResult
where
    T: Value + ExactCast,
    T::Sum: std::fmt::Display,
{
    validate_values(cli, matrix.data)?;
    let shape = matrix.shape;
    let input = cli.command.input();
    let features = matrix.feature_ids.or(matrix.gene_names);
    identity::bind_cache(cli, features, matrix.sample_names)?;
    identity::resolve(cli, shape, Direction::Columns)?;
    match &cli.command {
        Command::Obs(_) | Command::Var(_) => {
            let ids = if matches!(cli.command, Command::Obs(_)) {
                matrix.sample_names
            } else if input.symbols {
                matrix.gene_names
            } else {
                features
            };
            let ids = ids.ok_or("expression cache has no names for the requested axis")?;
            for id in ids {
                writeln!(stdout, "{id:?}")?;
            }
        }
        Command::Shape(_) => writeln!(stdout, "{}\t{}", shape.rows, shape.cols)?,
        Command::Inspect(_) => {
            writeln!(stdout, "rows\t{}", shape.rows)?;
            writeln!(stdout, "columns\t{}", shape.cols)?;
            writeln!(stdout, "orientation\t{}", Orientation::GenesBySamples)?;
            writeln!(stdout, "layout\tdense-row-major")?;
            writeln!(stdout, "dtype\t{:?}", T::DTYPE)?;
            writeln!(stdout, "mode\t{:?}", matrix.mode)?;
            writeln!(stdout, "transform_kind\t{:?}", matrix.transform.kind)?;
            writeln!(stdout, "log_base\t{:?}", matrix.transform.log_base)?;
            writeln!(stdout, "scale_factor\t{}", matrix.transform.scale_factor)?;
            writeln!(stdout, "pseudocount\t{}", matrix.transform.pseudocount)?;
        }
        Command::Validate(_) => writeln!(stdout, "valid")?,
        Command::Sum(query) => {
            let zero = T::Sum::default();
            let sum = |total: T::Sum, value: &T| total.add(value.widen());
            match query.axis {
                None => writeln!(stdout, "{}", matrix.data.iter().try_fold(zero, sum)?)?,
                Some(Direction::Rows) => {
                    check_axis_length(shape, Direction::Rows, cli.max_segments)?;
                    let cols = usize::try_from(shape.cols)?;
                    if cols == 0 {
                        for _ in 0..shape.rows {
                            writeln!(stdout, "{zero}")?;
                        }
                    } else {
                        for row in matrix.data.chunks_exact(cols) {
                            writeln!(stdout, "{}", row.iter().try_fold(zero, sum)?)?;
                        }
                    }
                }
                Some(Direction::Columns) => {
                    check_axis_length(shape, Direction::Columns, cli.max_segments)?;
                    let cols = usize::try_from(shape.cols)?;
                    if cols != 0 {
                        let mut sums = Vec::new();
                        sums.try_reserve_exact(cols)?;
                        sums.resize(cols, zero);
                        for row in matrix.data.chunks_exact(cols) {
                            for (total, value) in sums.iter_mut().zip(row) {
                                *total = sum(*total, value)?;
                            }
                        }
                        for total in sums {
                            writeln!(stdout, "{total}")?;
                        }
                    }
                }
            }
        }
        _ => return Err("expr.bin supports inspect, shape, validate, sum, obs and var".into()),
    }
    Ok(())
}

#[cfg(feature = "kira")]
fn mex_bundle(path: &Path) -> bool {
    let (dir, prefix) = if path.is_dir() {
        if !["matrix.mtx", "matrix.mtx.gz"]
            .iter()
            .any(|f| path.join(f).is_file())
        {
            return false;
        }
        (path, "")
    } else {
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            return false;
        };
        let Some(prefix) = name.trim_end_matches(".gz").strip_suffix("matrix.mtx") else {
            return false;
        };
        (path.parent().unwrap_or(Path::new(".")), prefix)
    };
    let has = |stem: &str| {
        ["", ".gz"]
            .iter()
            .any(|suffix| dir.join(format!("{prefix}{stem}.tsv{suffix}")).is_file())
    };
    has("barcodes") && (has("features") || has("genes"))
}
