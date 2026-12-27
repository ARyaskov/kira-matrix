use std::{
    error::Error,
    fs::File,
    io::{self, BufRead, BufReader, BufWriter, Write},
    path::Path,
};

use kira_matrix::{
    Arithmetic, Axis, DuplicatePolicy, ExactCast, Layout, Orientation, SparseView, Value,
    ZeroPolicy,
    market::{MarketMatrix, MarketOptions, MarketValue, read_matrix_market, write_matrix_market},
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
mod operators;
use operators::execute;
mod output;
mod provenance;
use output::*;

pub(super) fn run(cli: &Cli, stdout: &mut impl Write) -> CliResult {
    kira_matrix::check_hardware()?;
    validate_declaration(cli)?;
    let Some(path) = &cli.provenance else {
        return dispatch(cli, stdout);
    };
    let record = provenance::capture(cli, path)?;
    dispatch(cli, stdout)?;
    provenance::publish(path, &record)
}
fn dispatch(cli: &Cli, stdout: &mut impl Write) -> CliResult {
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
            if matches!(
                cli.command,
                Command::Normalize { .. }
                    | Command::Tfidf { .. }
                    | Command::Pca(_)
                    | Command::Lsi { .. }
            ) {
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
    annotated::check_missing_coverage(cli, format)?;

    if cli.command.needs_observations()
        && cli.observations.is_none()
        && matches!(format, InputFormat::MatrixMarket | InputFormat::ScipyNpz)
    {
        return Err("ambiguous observation axis: specify --observations rows or columns".into());
    }
    if let Command::Vstack(stack) | Command::Hstack(stack) = &cli.command {
        if stack.left_state != stack.right_state {
            return Err("incompatible measurement states".into());
        }
        let annotated_inputs = matches!(format, InputFormat::H5ad | InputFormat::Zarr);
        let has_keys = stack.join_key.is_some() || stack.left_join_key.is_some();
        if stack.fill_policy.is_some() && (!annotated_inputs || stack.join != Some(JoinMode::Outer))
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
        || input.feature_type.is_some()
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
    if let Some(output) = cli.command.output() {
        let extension = output.output.extension().and_then(|ext| ext.to_str());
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
        if !h5ad && !zarr && output.overwrite_slot {
            return Err("--overwrite-slot requires AnnData H5AD or Zarr output".into());
        }
        if !h5ad && !zarr && output.output_layer.is_some() {
            return Err("--output-layer requires AnnData H5AD or Zarr output".into());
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
        && !(matches!(
            format,
            InputFormat::ScioF32
                | InputFormat::ScioF64
                | InputFormat::ScioU64
                | InputFormat::KiraCount
        ) && matches!(cli.command, Command::Obs(_) | Command::Var(_)))
    {
        return Err("this metadata command requires AnnData H5AD or Zarr input".into());
    }
    if let Command::Sum(Reduction {
        stream_order: Some(order),
        ..
    }) = &cli.command
    {
        if !matches!(format, InputFormat::MatrixMarket) {
            return Err("--stream-order requires Matrix Market input".into());
        }
        let input = open_coordinate(&input.input)?;
        let result = kira_matrix::market::stream_matrix_market_sum(
            input,
            order.layout().ok_or("--stream-order requires csr or csc")?,
            cli.max_input_entries,
        )?;
        writeln!(stdout, "{result}")?;
        return Ok(());
    }

    let options = MarketOptions {
        duplicates: if cli.command.reject_duplicates() {
            DuplicatePolicy::Reject
        } else {
            DuplicatePolicy::Sum
        },
        max_entries: cli.max_entries,
        max_major_dimension: cli.max_segments,
        ..MarketOptions::default()
    };
    if let Command::Canonicalize {
        output,
        external: true,
        run_entries,
        merge_fan_in,
        max_temp_bytes,
        temp_dir,
    } = &cli.command
    {
        if !matches!(format, InputFormat::MatrixMarket)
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
            kira_matrix::market::canonicalize_external(
                source,
                writer,
                temp_dir.as_deref(),
                kira_matrix::market::ExternalOptions {
                    layout,
                    duplicates: options.duplicates,
                    zeros: options.zeros,
                    run_entries: *run_entries,
                    merge_fan_in: *merge_fan_in,
                    max_records: cli.max_input_entries,
                    max_temp_bytes: *max_temp_bytes,
                },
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
            let data = CountBundle::read(&input.input, cli.max_segments, cli.max_entries)?;
            let state = match data.unit {
                AssignmentUnit::Integer => Scale::Counts,
                AssignmentUnit::Weighted => Scale::FractionalCounts,
            };
            if cli.input_state.is_some_and(|s| s != state)
                || cli.measurement_unit.is_some_and(|unit| {
                    unit != Unit::WeightedCount || state != Scale::FractionalCounts
                })
            {
                return Err("input declaration conflicts with count bundle assignments".into());
            }
            if matches!(cli.command, Command::Inspect(_)) {
                writeln!(
                    stdout,
                    "assignment_unit\t{:?}\nproducer_version\t{}",
                    data.unit, data.producer_version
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
            match data.matrix {
                MarketMatrix::Unsigned(m) => execute(cli, m.view(), axis, stdout),
                MarketMatrix::Real(m) => execute(cli, m.view(), axis, stdout),
                _ => Err("unsupported assignment representation".into()),
            }
        }
        InputFormat::MatrixMarket => {
            let input = open_coordinate(&input.input)?;
            match read_matrix_market(input, options)? {
                MarketMatrix::Integer(matrix) => {
                    execute(cli, matrix.view(), Orientation::Unspecified, stdout)
                }
                MarketMatrix::Unsigned(matrix) => {
                    execute(cli, matrix.view(), Orientation::Unspecified, stdout)
                }
                MarketMatrix::Real(matrix) => {
                    execute(cli, matrix.view(), Orientation::Unspecified, stdout)
                }
                MarketMatrix::Pattern(matrix) => {
                    execute(cli, matrix.view(), Orientation::Unspecified, stdout)
                }
            }
        }
        #[cfg(feature = "npz")]
        InputFormat::ScipyNpz => {
            use kira_matrix::npz::{NpzLimits, read_npz};
            let limits = NpzLimits {
                max_entries: cli.max_entries,
                max_segments: cli.max_segments,
                ..NpzLimits::default()
            };
            let matrix = read_npz(
                File::open(&input.input)?,
                limits,
                options.duplicates,
                options.zeros,
            )?;
            execute_typed(cli, matrix, Orientation::Unspecified, stdout)
        }
        #[cfg(feature = "hdf5")]
        InputFormat::H5ad => annotated::read(cli, annotated::Backend::H5ad, stdout),
        #[cfg(feature = "zarr")]
        InputFormat::Zarr => annotated::read(cli, annotated::Backend::Zarr, stdout),
        #[cfg(not(feature = "zarr"))]
        InputFormat::Zarr => Err("AnnData Zarr input requires the zarr build feature".into()),
        #[cfg(not(feature = "hdf5"))]
        InputFormat::H5ad => Err("AnnData H5AD input requires the hdf5 build feature".into()),
        #[cfg(not(feature = "npz"))]
        InputFormat::ScipyNpz => Err("SciPy NPZ input requires the npz build feature".into()),
        #[cfg(feature = "kira")]
        InputFormat::KiraCache => {
            use kira_matrix::integration::{kira_shared_sc_cache::mmap_shared_cache, shared_cache};
            let mapping = mmap_shared_cache(&input.input)?;
            execute(
                cli,
                shared_cache(&mapping)?,
                Orientation::GenesByCells,
                stdout,
            )
        }
        #[cfg(feature = "kira")]
        InputFormat::ScioF32 | InputFormat::ScioU64 | InputFormat::ScioF64 => {
            use kira_matrix::integration::{
                kira_scio::{H5adSource, ReadLimits, Reader, ReaderOptions},
                scio,
            };
            let limits = ReadLimits {
                max_hdf5_dataset_bytes: input
                    .hdf5_buffer_bytes
                    .map_or(ReadLimits::default().max_hdf5_dataset_bytes, |n| n.get()),
                max_axis_len: cli.max_segments,
                max_entries: cli.max_entries,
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
            let reader = if input.missing_as_zero {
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
            macro_rules! read {
                ($ty:ty) => {{
                    let data = reader.read_typed::<$ty>()?;
                    if cli.command.reject_duplicates()
                        && data.metadata.report.merged_duplicates != 0
                    {
                        return Err("duplicate coordinates in single-cell input".into());
                    }
                    let report=&data.metadata.report;
                    if cli.command.reject_duplicates() {
                        if !report.duplicate_gene_ids.is_empty() || !report.duplicate_barcodes.is_empty(){
                            return Err("duplicate feature ID or barcode in single-cell input".into());
                        }
                        if data.metadata.format=="mtx10x" && report.explicit_zeros>0{
                            check_raw_coordinates(&data.metadata.provenance.source_path,cli.max_entries)?;
                        }
                    }
                    if matches!(cli.command, Command::Inspect(_)){
                        for (label,n) in [
                          ("duplicate_gene_ids",report.duplicate_gene_ids.len()),
                          ("duplicate_barcodes",report.duplicate_barcodes.len()),
                          ("merged_duplicates",report.merged_duplicates),
                          ("missing_values",report.missing_values),
                          ("precision_losses",report.precision_loss_count),
                          ("explicit_zeros",report.explicit_zeros)]{writeln!(stdout,"{label}\t{n}")?;}
                    }
                    let types = data.metadata.feature_types.as_deref();
                    if selection.is_some() && (types.is_none() || data.matrix.n_genes()==0) {
                        return Err("missing or unmatched feature type".into());
                    }
                    if let Some(types) = types {
                        let unique = types.iter().collect::<std::collections::BTreeSet<_>>();
                        if matches!(cli.command,Command::Inspect(_)) {
                            for name in &unique {writeln!(stdout,"feature_type\t{name:?}")?;}
                        }
                        if cli.command.needs_observations() && unique.len()>1 && selection.is_none() {
                            return Err("mixed modalities require --feature-type NAME, all or separate (normalize only)".into());
                        }
                        if selection==Some("separate") && let Command::Normalize{output,target_sum}=&cli.command {
                            validate_values(cli,data.matrix.values())?; let values = kira_matrix::integration::normalize_modalities(scio(&data.matrix)?,types,*target_sum)?;
                            return save(output,values.view(),cli.max_segments);
                        }
                    }
                    if let Command::Pseudobulk{labels,..}=&cli.command {
                        if matches!(cli.observations,Some(Direction::Rows)) || data.metadata.report.synthesized_barcodes!=0 {
                            return Err("pseudobulk requires real cell barcodes on columns".into());
                        }
                        labels.set(data.metadata.barcodes.clone()).map_err(|_|"duplicate axis assignment")?;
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
                }};
            }
            match format {
                InputFormat::ScioU64 => read!(u64),
                InputFormat::ScioF64 => read!(f64),
                _ => read!(f32),
            }
        }
        #[cfg(feature = "kira")]
        InputFormat::ExprBin => {
            use kira_matrix::integration::{expression, kira_shared_sc_cache::mmap_expr_bin};
            let mapping = mmap_expr_bin(&input.input)?;
            execute_expression(cli, expression(&mapping), stdout)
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
    let right = match read_matrix_market(BufReader::new(File::open(path)?), options)? {
        MarketMatrix::Integer(matrix) => matrix.cast_into::<T>()?,
        MarketMatrix::Unsigned(matrix) => matrix.cast_into::<T>()?,
        MarketMatrix::Real(matrix) => matrix.cast_into::<T>()?,
        MarketMatrix::Pattern(matrix) => matrix.cast_into::<T>()?,
    };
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
fn execute_expression(
    cli: &Cli,
    matrix: kira_matrix::integration::ExpressionView<'_>,
    stdout: &mut impl Write,
) -> CliResult {
    let shape = matrix.shape;
    match &cli.command {
        Command::Shape(_) => writeln!(stdout, "{}\t{}", shape.rows, shape.cols)?,
        Command::Inspect(_) => {
            writeln!(stdout, "rows\t{}", shape.rows)?;
            writeln!(stdout, "columns\t{}", shape.cols)?;
            writeln!(stdout, "orientation\t{}", Orientation::GenesBySamples)?;
            writeln!(stdout, "layout\tdense-row-major")?;
            writeln!(stdout, "dtype\tF32")?;
            writeln!(stdout, "mode\t{:?}", matrix.mode)?;
        }
        Command::Validate(_) => {
            if matrix.data.iter().any(|value| !value.is_finite()) {
                return Err("expression matrix contains nonfinite values".into());
            }
            writeln!(stdout, "valid")?;
        }
        Command::Sum(query) => {
            let zeros = f64::from(0.0_f32);
            let sum = |sum: f64, &value: &f32| {
                if !value.is_finite() {
                    return Err(kira_matrix::Error::InvalidValue(
                        "nonfinite expression value",
                    ));
                }
                sum.add(f64::from(value))
            };
            match query.axis {
                None => writeln!(stdout, "{}", matrix.data.iter().try_fold(zeros, sum)?)?,
                Some(Direction::Rows) => {
                    check_axis_length(shape, Direction::Rows, cli.max_segments)?;
                    let cols = usize::try_from(shape.cols)?;
                    if cols == 0 {
                        for _ in 0..shape.rows {
                            writeln!(stdout, "0")?;
                        }
                    } else {
                        for row in matrix.data.chunks_exact(cols) {
                            writeln!(stdout, "{}", row.iter().try_fold(zeros, sum)?)?;
                        }
                    }
                }
                Some(Direction::Columns) => {
                    check_axis_length(shape, Direction::Columns, cli.max_segments)?;
                    let cols = usize::try_from(shape.cols)?;
                    if cols != 0 {
                        let mut sums = Vec::new();
                        sums.try_reserve_exact(cols)?;
                        sums.resize(cols, zeros);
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
        _ => return Err("expr.bin supports inspect, shape, validate and sum".into()),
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
    if matches!(cli.command, Command::Log1p(_))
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
fn validate_values<T: ExactCast>(cli: &Cli, values: &[T]) -> CliResult {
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

/// scio removes explicit zeros before duplicate consolidation. Only rescan
/// strict MEX inputs where that step can hide a repeated coordinate.
#[cfg(feature = "kira")]
fn check_raw_coordinates(path: &Path, limit: usize) -> CliResult {
    let mut reader = BufReader::new(File::open(path)?);
    let text: Box<dyn BufRead> = if reader.fill_buf()?.starts_with(&[0x1f, 0x8b]) {
        Box::new(BufReader::new(flate2::bufread::MultiGzDecoder::new(reader)))
    } else {
        Box::new(reader)
    };
    let mut dimensions = true;
    let mut coordinates = std::collections::HashSet::new();
    for line in text.lines() {
        let line = line?;
        let data = line.trim_start_matches('\u{feff}').trim();
        if data.is_empty() || data.starts_with('%') {
            continue;
        }
        if dimensions {
            dimensions = false;
            continue;
        }
        if coordinates.len() >= limit {
            return Err("raw coordinate limit exceeded".into());
        }
        let mut fields = data.split_whitespace();
        let mut index = || -> Result<u64, Box<dyn Error>> {
            Ok(fields.next().ok_or("missing coordinate")?.parse()?)
        };
        coordinates.try_reserve(1)?;
        if !coordinates.insert((index()?, index()?)) {
            return Err("duplicate raw Matrix Market coordinate".into());
        }
    }
    Ok(())
}
