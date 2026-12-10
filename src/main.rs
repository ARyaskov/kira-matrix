use std::{
    error::Error,
    fs::File,
    io::{self, BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    process::ExitCode,
};

use clap::{Args, Parser, Subcommand, ValueEnum};
use kira_matrix::{
    Arithmetic, Axis, DuplicatePolicy, ExactCast, Layout, SparseView, Value, ZeroPolicy,
    market::{MarketMatrix, MarketOptions, MarketValue, read_matrix_market, write_matrix_market},
};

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

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[arg(long, global = true, default_value_t = 10_000_000)]
    max_entries: usize,
    #[arg(long, global = true, default_value_t = 10_000_000)]
    max_segments: usize,
    /// Maximum records per read for backed H5AD and Zarr operations.
    #[arg(long, global = true)]
    block_entries: Option<std::num::NonZeroUsize>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Report shape, physical layout, dtype and stored/nonzero counts.
    Inspect(Input),
    /// Print mathematical row and column counts.
    Shape(Input),
    /// Validate the specified input.
    Validate(Input),
    /// List named AnnData layers without reading their matrix arrays.
    Layers(Input),
    /// Print AnnData observation index labels.
    Obs(Input),
    /// Print AnnData feature index labels.
    Var(Input),
    /// Export a selected AnnData matrix layer.
    SelectLayer(Output),
    /// Convert to Matrix Market or SciPy sparse NPZ.
    #[command(visible_alias = "export")]
    Convert(Output),
    /// Sort coordinates and apply the selected duplicate policy.
    Canonicalize {
        #[command(flatten)]
        output: Output,
        /// Use external merge sorting for general Matrix Market coordinates.
        #[arg(long)]
        external: bool,
        #[arg(long, default_value = "1000000", requires = "external")]
        run_entries: std::num::NonZeroUsize,
        #[arg(long, default_value_t = 32, requires = "external")]
        merge_fan_in: usize,
        #[arg(long, default_value_t = 64_u64 << 30, requires = "external")]
        max_temp_bytes: u64,
        #[arg(long, requires = "external")]
        temp_dir: Option<PathBuf>,
    },
    /// Convert values exactly to a specified dtype.
    Cast {
        #[command(flatten)]
        output: Output,
        #[arg(long, value_enum)]
        dtype: TargetDtype,
    },
    /// Multiply stored values by an f64 factor.
    Scale {
        #[command(flatten)]
        output: Output,
        #[arg(long, allow_hyphen_values = true)]
        factor: f64,
    },
    /// Clip values to a finite interval containing zero.
    Clip {
        #[command(flatten)]
        output: Output,
        #[arg(long, allow_hyphen_values = true)]
        min: f64,
        #[arg(long, allow_hyphen_values = true)]
        max: f64,
    },
    /// Execute a fused sequence of sparse value transforms.
    Run {
        #[command(flatten)]
        output: Output,
        /// Comma-separated scale:FACTOR, clip:MIN:MAX, log1p, sqrt or binarize.
        #[arg(long, required = true, value_delimiter = ',', value_parser = parse_transform)]
        operations: Vec<kira_matrix::Transform>,
    },
    /// Describe the fused value plan for an input.
    Explain {
        #[command(flatten)]
        input: Input,
        #[arg(long, required = true, value_delimiter = ',', value_parser = parse_transform)]
        operations: Vec<kira_matrix::Transform>,
    },
    /// Swap the mathematical axes.
    Transpose(Output),
    /// Write a contiguous, zero-based half-open matrix slice.
    Slice {
        #[command(flatten)]
        output: Output,
        #[arg(long, value_parser = parse_range)]
        rows: Option<std::ops::Range<u64>>,
        #[arg(long, value_parser = parse_range)]
        cols: Option<std::ops::Range<u64>>,
    },
    /// Choose source rows and columns in the specified order.
    #[command(visible_aliases = ["subset", "reorder", "reindex"])]
    Select {
        #[command(flatten)]
        output: Output,
        #[arg(long, value_delimiter = ',', required = true)]
        rows: Vec<u64>,
        #[arg(long, value_delimiter = ',', required = true)]
        cols: Vec<u64>,
    },
    /// Drop explicitly stored zeros.
    EliminateZeros(Output),
    /// Write a sparsity pattern for nonzero entries.
    Binarize(Output),
    /// Report global, per-row or per-column sums.
    Sum(Reduction),
    /// Report structural entry counts.
    Nnz(Input),
    /// Report mathematical nonzero counts.
    CountNonzero(Input),
    /// Print per-axis count, mean, variance and range.
    Stats {
        #[command(flatten)]
        input: Input,
        #[arg(long, value_enum, default_value_t = Direction::Rows)]
        axis: Direction,
        #[arg(long, default_value_t = 0)]
        ddof: u64,
    },
    /// Compute one mean per axis label.
    Mean(MomentQuery),
    /// Compute one variance per axis label.
    Variance(MomentQuery),
    /// Compute one standard deviation per axis label.
    Std(MomentQuery),
    /// Find a minimum for each axis label, including implicit zeros.
    Min(MomentQuery),
    /// Find a maximum for each axis label, including implicit zeros.
    Max(MomentQuery),
    /// Compute a linearly interpolated quantile for each axis label.
    Quantile {
        #[command(flatten)]
        query: MomentQuery,
        #[arg(long)]
        q: f64,
    },
    /// Compute the median for each axis label.
    Median(MomentQuery),
    /// Scale each nonnegative row to the requested total.
    Normalize {
        #[command(flatten)]
        output: Output,
        #[arg(long)]
        target_sum: f64,
    },
    /// Apply log(1 + x) to stored values.
    Log1p(Output),
    /// Apply native KIRA TF-IDF with observations on rows.
    Tfidf {
        #[command(flatten)]
        output: Output,
        #[arg(long, default_value_t = 10_000.0)]
        scale: f64,
    },
    /// Compute PCA with implicit centering and observations on rows.
    #[cfg(feature = "linalg")]
    Pca(Decompose),
    /// Compute a truncated sparse SVD.
    #[cfg(feature = "linalg")]
    Svd(Decompose),
    /// Apply native KIRA TF-IDF and compute a truncated SVD.
    #[cfg(feature = "linalg")]
    Lsi {
        #[command(flatten)]
        decomposition: Decompose,
        #[arg(long, default_value_t = 10_000.0)]
        scale: f64,
    },
    /// Apply square root to stored values.
    Sqrt(Output),
    /// Sum rows by zero-based group ID.
    #[command(visible_aliases = ["groupby", "pseudobulk"])]
    Aggregate {
        #[command(flatten)]
        output: Output,
        #[arg(long)]
        groups: PathBuf,
        #[arg(long)]
        group_count: u64,
    },
    /// Multiply a sparse matrix by a text vector.
    Matvec {
        #[command(flatten)]
        input: Input,
        #[arg(long)]
        vector: PathBuf,
    },
    /// Add two sparse matrices.
    Add(Binary),
    /// Subtract the right sparse matrix from the left.
    Subtract(Binary),
    /// Multiply two sparse matrices element by element.
    Multiply(Binary),
    /// Multiply two sparse matrices with explicit fill and work limits.
    #[command(visible_alias = "matmul")]
    Spgemm(BinaryProduct),
    /// Compute A transposed times A.
    Crossprod(Product),
    /// Compute A times A transposed.
    Tcrossprod(Product),
    /// Concatenate two matrices along rows.
    #[command(visible_alias = "rbind")]
    Vstack(Binary),
    /// Concatenate two matrices along columns.
    #[command(visible_alias = "cbind")]
    Hstack(Binary),
    /// Multiply sparse CSR by a dense f64 panel, one value per input line.
    Spmm {
        #[command(flatten)]
        input: Input,
        #[arg(long)]
        right: PathBuf,
        #[arg(long)]
        right_columns: usize,
    },
}

#[cfg(feature = "linalg")]
#[derive(Args)]
struct Decompose {
    #[command(flatten)]
    input: Input,
    #[arg(long, default_value_t = 2)]
    rank: usize,
    #[arg(long, default_value_t = 8)]
    oversampling: usize,
    #[arg(long, default_value_t = 2)]
    power_iterations: usize,
    #[arg(long, default_value_t = 4096)]
    projected_iterations: usize,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    #[arg(long, default_value_t = 1e-8)]
    tolerance: f64,
    #[arg(long, default_value_t = 1 << 30)]
    memory_bytes: usize,
    #[arg(long, value_enum, default_value_t = Direction::Rows)]
    observations: Direction,
    /// Include the left and right vector panels in the report.
    #[arg(long)]
    vectors: bool,
}

#[cfg(feature = "linalg")]
impl Decompose {
    fn options(&self) -> kira_matrix::SvdOptions {
        kira_matrix::SvdOptions {
            rank: self.rank,
            oversampling: self.oversampling,
            power_iterations: self.power_iterations,
            projected_iterations: self.projected_iterations,
            seed: self.seed,
            tolerance: self.tolerance,
            memory_bytes: self.memory_bytes,
        }
    }
}

#[derive(Args)]
struct Binary {
    #[command(flatten)]
    output: Output,
    /// Right Matrix Market input, or an AnnData source of the same format for backed concatenation.
    #[arg(long)]
    right: PathBuf,
}

#[derive(Args)]
struct Product {
    #[command(flatten)]
    output: Output,
    #[arg(long, default_value_t = 1_000_000)]
    max_row_candidates: usize,
    #[arg(long, default_value_t = 100_000_000)]
    max_products: u64,
}

#[derive(Args)]
struct BinaryProduct {
    #[command(flatten)]
    product: Product,
    /// Right matrix in Matrix Market coordinate format.
    #[arg(long)]
    right: PathBuf,
}

impl Product {
    fn limits(&self, max_entries: usize) -> kira_matrix::ProductLimits {
        kira_matrix::ProductLimits {
            output_entries: max_entries,
            row_candidates: self.max_row_candidates,
            products: self.max_products,
        }
    }
}

#[derive(Clone, Args)]
struct Input {
    #[arg(long)]
    input: PathBuf,
    #[arg(long, value_enum, default_value_t = InputFormat::Auto)]
    input_format: InputFormat,
    /// AnnData matrix selection. Use X, raw/X or a named layer.
    #[arg(long)]
    layer: Option<String>,
}

#[derive(Clone, Args)]
struct Output {
    #[command(flatten)]
    source: Input,
    #[arg(long)]
    output: PathBuf,
    /// Physical layout, or output traversal order for Matrix Market.
    #[arg(long, value_enum)]
    storage: Option<Storage>,
    /// Write the result to a named AnnData layer while retaining the input layers.
    #[arg(long)]
    output_layer: Option<String>,
    /// Write fixed-width UTF-8 compound fields as AnnData-readable HDF5 strings.
    #[arg(long)]
    anndata_compatible: bool,
    #[arg(long)]
    reject_duplicates: bool,
}

#[derive(Args)]
struct MomentQuery {
    #[command(flatten)]
    input: Input,
    #[arg(long, value_enum, default_value_t = Direction::Rows)]
    axis: Direction,
    #[arg(long, default_value_t = 0)]
    ddof: u64,
}

#[derive(Clone, Args)]
struct Reduction {
    #[command(flatten)]
    input: Input,
    #[arg(long, value_enum)]
    axis: Option<Direction>,
    /// Read strictly ordered general Matrix Market records without materializing the matrix.
    #[arg(long, value_enum, conflicts_with = "axis")]
    stream_order: Option<Storage>,
}

#[derive(Clone, Copy, ValueEnum)]
enum InputFormat {
    Auto,
    MatrixMarket,
    ScipyNpz,
    H5ad,
    Zarr,
    KiraCache,
    ExprBin,
    ScioF32,
}

#[derive(Clone, Copy, ValueEnum)]
enum TargetDtype {
    Bool,
    U8,
    U16,
    U32,
    U64,
    I32,
    I64,
    F32,
    F64,
}

#[derive(Clone, Copy, ValueEnum)]
enum Storage {
    Csr,
    Csc,
    Coo,
}

impl Storage {
    fn layout(self) -> Option<Layout> {
        match self {
            Self::Csr => Some(Layout::Csr),
            Self::Csc => Some(Layout::Csc),
            Self::Coo => None,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum Direction {
    Rows,
    Columns,
}

impl From<Direction> for Axis {
    fn from(direction: Direction) -> Self {
        match direction {
            Direction::Rows => Self::Rows,
            Direction::Columns => Self::Columns,
        }
    }
}

impl Command {
    fn input(&self) -> &Input {
        match self {
            Self::Inspect(input)
            | Self::Shape(input)
            | Self::Validate(input)
            | Self::Layers(input)
            | Self::Obs(input)
            | Self::Var(input)
            | Self::Nnz(input)
            | Self::CountNonzero(input)
            | Self::Stats { input, .. }
            | Self::Matvec { input, .. }
            | Self::Spmm { input, .. }
            | Self::Explain { input, .. }
            | Self::Sum(Reduction { input, .. }) => input,
            Self::Mean(query)
            | Self::Variance(query)
            | Self::Std(query)
            | Self::Min(query)
            | Self::Max(query)
            | Self::Median(query)
            | Self::Quantile { query, .. } => &query.input,
            Self::Convert(output)
            | Self::Canonicalize { output, .. }
            | Self::SelectLayer(output)
            | Self::Run { output, .. }
            | Self::Cast { output, .. }
            | Self::Scale { output, .. }
            | Self::Clip { output, .. }
            | Self::Transpose(output)
            | Self::Slice { output, .. }
            | Self::Select { output, .. }
            | Self::EliminateZeros(output)
            | Self::Binarize(output)
            | Self::Normalize { output, .. }
            | Self::Tfidf { output, .. }
            | Self::Log1p(output)
            | Self::Sqrt(output)
            | Self::Aggregate { output, .. }
            | Self::Add(Binary { output, .. })
            | Self::Subtract(Binary { output, .. })
            | Self::Multiply(Binary { output, .. })
            | Self::Vstack(Binary { output, .. })
            | Self::Hstack(Binary { output, .. })
            | Self::Spgemm(BinaryProduct {
                product: Product { output, .. },
                ..
            })
            | Self::Crossprod(Product { output, .. })
            | Self::Tcrossprod(Product { output, .. }) => &output.source,
            #[cfg(feature = "linalg")]
            Self::Pca(decomposition)
            | Self::Svd(decomposition)
            | Self::Lsi { decomposition, .. } => &decomposition.input,
        }
    }

    fn reject_duplicates(&self) -> bool {
        matches!(self, Self::Validate(_))
            || self.output().is_some_and(|output| output.reject_duplicates)
    }

    fn output(&self) -> Option<&Output> {
        match self {
            Self::Convert(output)
            | Self::Canonicalize { output, .. }
            | Self::SelectLayer(output)
            | Self::Run { output, .. }
            | Self::Cast { output, .. }
            | Self::Scale { output, .. }
            | Self::Clip { output, .. }
            | Self::Transpose(output)
            | Self::Slice { output, .. }
            | Self::Select { output, .. }
            | Self::EliminateZeros(output)
            | Self::Binarize(output)
            | Self::Normalize { output, .. }
            | Self::Tfidf { output, .. }
            | Self::Log1p(output)
            | Self::Sqrt(output)
            | Self::Aggregate { output, .. }
            | Self::Add(Binary { output, .. })
            | Self::Subtract(Binary { output, .. })
            | Self::Multiply(Binary { output, .. })
            | Self::Vstack(Binary { output, .. })
            | Self::Hstack(Binary { output, .. })
            | Self::Spgemm(BinaryProduct {
                product: Product { output, .. },
                ..
            })
            | Self::Crossprod(Product { output, .. })
            | Self::Tcrossprod(Product { output, .. }) => Some(output),
            _ => None,
        }
    }
}

fn parse_range(text: &str) -> Result<std::ops::Range<u64>, String> {
    let (start, end) = text.split_once(':').ok_or("expected START:END")?;
    let start = start.parse().map_err(|_| "invalid range start")?;
    let end = end.parse().map_err(|_| "invalid range end")?;
    if start > end {
        return Err("range start must be at most the end".to_owned());
    }
    Ok(start..end)
}

fn parse_transform(text: &str) -> Result<kira_matrix::Transform, String> {
    use kira_matrix::Transform;
    let fields: Vec<_> = text.split(':').collect();
    let number = |value: &str| {
        value
            .parse()
            .map_err(|_| format!("invalid transform parameter {value}"))
    };
    match fields.as_slice() {
        ["scale", factor] => Ok(Transform::Scale(number(factor)?)),
        ["clip", min, max] => Ok(Transform::Clip {
            min: number(min)?,
            max: number(max)?,
        }),
        ["log1p"] => Ok(Transform::Log1p),
        ["sqrt"] => Ok(Transform::Sqrt),
        ["binarize"] => Ok(Transform::Binarize),
        _ => Err(format!("unknown transform {text}")),
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let mut stdout = BufWriter::new(io::stdout().lock());
    match run(&cli, &mut stdout).and_then(|()| Ok(stdout.flush()?)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("kira-matrix: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: &Cli, stdout: &mut impl Write) -> CliResult {
    kira_matrix::check_hardware()?;
    let input = cli.command.input();
    let format = match input.input_format {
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

    if cli.block_entries.is_some()
        && (!matches!(format, InputFormat::H5ad | InputFormat::Zarr)
            || !matches!(
                cli.command,
                Command::Sum(_)
                    | Command::Slice { .. }
                    | Command::Select { .. }
                    | Command::Aggregate { .. }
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
            let changes_container = h5ad != matches!(format, InputFormat::H5ad);
            let selects_axes =
                matches!(cli.command, Command::Slice { .. } | Command::Select { .. });
            if changes_container || selects_axes || output.anndata_compatible {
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
            InputFormat::H5ad | InputFormat::Zarr | InputFormat::ScioF32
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
            cli.max_entries,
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
                    max_records: cli.max_entries,
                    max_temp_bytes: *max_temp_bytes,
                },
            )?;
            Ok(())
        });
    }
    match format {
        InputFormat::MatrixMarket => {
            let input = open_coordinate(&input.input)?;
            match read_matrix_market(input, options)? {
                MarketMatrix::Integer(matrix) => {
                    execute(cli, matrix.view(), "rows-by-columns", stdout)
                }
                MarketMatrix::Unsigned(matrix) => {
                    execute(cli, matrix.view(), "rows-by-columns", stdout)
                }
                MarketMatrix::Real(matrix) => {
                    execute(cli, matrix.view(), "rows-by-columns", stdout)
                }
                MarketMatrix::Pattern(matrix) => {
                    execute(cli, matrix.view(), "rows-by-columns", stdout)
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
            execute_typed(cli, matrix, "rows-by-columns", stdout)
        }
        #[cfg(feature = "hdf5")]
        InputFormat::H5ad => {
            use kira_matrix::h5ad::{H5adLimits, axis_labels, inspect_sparse, layers, read_sparse};
            let limits = H5adLimits {
                max_entries: cli.max_entries,
                max_segments: cli.max_segments,
            };
            if matches!(cli.command, Command::Layers(_)) {
                for name in layers(&input.input)? {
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
                for label in axis_labels(&input.input, slot, axis, cli.max_segments)? {
                    writeln!(stdout, "{label:?}")?;
                }
                return Ok(());
            }
            if matches!(cli.command, Command::Shape(_)) {
                let shape = inspect_sparse(&input.input, slot, limits)?.shape;
                writeln!(stdout, "{}\t{}", shape.rows, shape.cols)?;
                return Ok(());
            }
            if let Some(block) = cli.block_entries {
                if let Command::Vstack(binary) | Command::Hstack(binary) = &cli.command {
                    return concatenate_backed(cli, binary, block, |writer, options| {
                        kira_matrix::h5ad::concatenate_backed(
                            (&input.input, slot),
                            (&binary.right, kira_matrix::MatrixSlot::X),
                            limits,
                            writer,
                            options,
                        )
                    });
                }
                if let Command::Select { output, rows, cols } = &cli.command {
                    let options = selection_options(cli, rows, cols, block)?;
                    let result =
                        kira_matrix::h5ad::select_backed(&input.input, slot, limits, options)
                            .map_err(backed_error)?;
                    return save_backed_result(output, result, cli.max_segments);
                }
                if let Command::Aggregate {
                    output,
                    groups,
                    group_count,
                } = &cli.command
                {
                    let shape = inspect_sparse(&input.input, slot, limits)?.shape;
                    check_axis_length(shape, Direction::Rows, cli.max_segments)?;
                    if *group_count > cli.max_segments as u64 {
                        return Err("group count exceeds --max-segments".into());
                    }
                    let groups = read_lines::<u64>(groups, shape.rows)?;
                    let result = kira_matrix::h5ad::group_rows_backed(
                        &input.input,
                        slot,
                        limits,
                        &groups,
                        *group_count,
                        block,
                    )
                    .map_err(backed_error)?;
                    return save_backed_result(output, result, cli.max_segments);
                }
                if let Command::Spmm {
                    right,
                    right_columns,
                    ..
                } = &cli.command
                {
                    let shape = inspect_sparse(&input.input, slot, limits)?.shape;
                    let right = read_dense_panel(right, shape, *right_columns, cli.max_entries)?;
                    let product = kira_matrix::h5ad::spmm_backed(
                        &input.input,
                        slot,
                        limits,
                        &right,
                        *right_columns,
                        block,
                    )
                    .map_err(backed_error)?;
                    return write_dense_panel(stdout, &product, *right_columns);
                }
                if let Command::Matvec { vector, .. } = &cli.command {
                    let shape = inspect_sparse(&input.input, slot, limits)?.shape;
                    let vector = read_backed_vector(vector, shape, cli.max_segments)?;
                    let result = kira_matrix::h5ad::matvec_backed(
                        &input.input,
                        slot,
                        limits,
                        &vector,
                        block,
                    )
                    .map_err(backed_error)?;
                    for value in result {
                        writeln!(stdout, "{value}")?;
                    }
                    return Ok(());
                }
                if let Command::Normalize { output, target_sum } = &cli.command {
                    return normalize_backed(output, |writer, layout| {
                        kira_matrix::h5ad::normalize_backed(
                            &input.input,
                            slot,
                            limits,
                            writer,
                            *target_sum,
                            block,
                            layout,
                        )
                    });
                }
                return execute_backed(
                    cli,
                    block,
                    stdout,
                    |axis, entries| {
                        kira_matrix::h5ad::sum_backed(&input.input, slot, limits, axis, entries)
                    },
                    |options| kira_matrix::h5ad::slice_backed(&input.input, slot, limits, options),
                    |axis, ddof, entries| {
                        kira_matrix::h5ad::moments_backed(
                            &input.input,
                            slot,
                            limits,
                            axis,
                            ddof,
                            entries,
                        )
                    },
                    |writer, options| {
                        kira_matrix::h5ad::write_market_backed(
                            &input.input,
                            slot,
                            limits,
                            writer,
                            options,
                        )
                    },
                );
            }
            let matrix = read_sparse(&input.input, slot, limits)?;
            execute_typed(cli, matrix, "observations-by-variables", stdout)
        }
        #[cfg(feature = "zarr")]
        InputFormat::Zarr => {
            use kira_matrix::zarr::{ZarrLimits, axis_labels, layers, read_sparse, sparse_shape};
            let limits = ZarrLimits {
                max_entries: cli.max_entries,
                max_segments: cli.max_segments,
            };
            if matches!(cli.command, Command::Layers(_)) {
                for name in layers(&input.input).map_err(zarr_error)? {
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
                for label in
                    axis_labels(&input.input, slot, axis, cli.max_segments).map_err(zarr_error)?
                {
                    writeln!(stdout, "{label:?}")?;
                }
                return Ok(());
            }
            if matches!(cli.command, Command::Shape(_)) {
                let shape = sparse_shape(&input.input, slot, limits).map_err(zarr_error)?;
                writeln!(stdout, "{}\t{}", shape.rows, shape.cols)?;
                return Ok(());
            }
            if let Some(block) = cli.block_entries {
                if let Command::Vstack(binary) | Command::Hstack(binary) = &cli.command {
                    return concatenate_backed(cli, binary, block, |writer, options| {
                        kira_matrix::zarr::concatenate_backed(
                            (&input.input, slot),
                            (&binary.right, kira_matrix::MatrixSlot::X),
                            limits,
                            writer,
                            options,
                        )
                    });
                }
                if let Command::Select { output, rows, cols } = &cli.command {
                    let options = selection_options(cli, rows, cols, block)?;
                    let result =
                        kira_matrix::zarr::select_backed(&input.input, slot, limits, options)
                            .map_err(backed_error)?;
                    return save_backed_result(output, result, cli.max_segments);
                }
                if let Command::Aggregate {
                    output,
                    groups,
                    group_count,
                } = &cli.command
                {
                    let shape = sparse_shape(&input.input, slot, limits).map_err(zarr_error)?;
                    check_axis_length(shape, Direction::Rows, cli.max_segments)?;
                    if *group_count > cli.max_segments as u64 {
                        return Err("group count exceeds --max-segments".into());
                    }
                    let groups = read_lines::<u64>(groups, shape.rows)?;
                    let result = kira_matrix::zarr::group_rows_backed(
                        &input.input,
                        slot,
                        limits,
                        &groups,
                        *group_count,
                        block,
                    )
                    .map_err(backed_error)?;
                    return save_backed_result(output, result, cli.max_segments);
                }
                if let Command::Spmm {
                    right,
                    right_columns,
                    ..
                } = &cli.command
                {
                    let shape = sparse_shape(&input.input, slot, limits).map_err(zarr_error)?;
                    let right = read_dense_panel(right, shape, *right_columns, cli.max_entries)?;
                    let product = kira_matrix::zarr::spmm_backed(
                        &input.input,
                        slot,
                        limits,
                        &right,
                        *right_columns,
                        block,
                    )
                    .map_err(backed_error)?;
                    return write_dense_panel(stdout, &product, *right_columns);
                }
                if let Command::Matvec { vector, .. } = &cli.command {
                    let shape = sparse_shape(&input.input, slot, limits).map_err(zarr_error)?;
                    let vector = read_backed_vector(vector, shape, cli.max_segments)?;
                    let result = kira_matrix::zarr::matvec_backed(
                        &input.input,
                        slot,
                        limits,
                        &vector,
                        block,
                    )
                    .map_err(backed_error)?;
                    for value in result {
                        writeln!(stdout, "{value}")?;
                    }
                    return Ok(());
                }
                if let Command::Normalize { output, target_sum } = &cli.command {
                    return normalize_backed(output, |writer, layout| {
                        kira_matrix::zarr::normalize_backed(
                            &input.input,
                            slot,
                            limits,
                            writer,
                            *target_sum,
                            block,
                            layout,
                        )
                    });
                }
                return execute_backed(
                    cli,
                    block,
                    stdout,
                    |axis, entries| {
                        kira_matrix::zarr::sum_backed(&input.input, slot, limits, axis, entries)
                    },
                    |options| kira_matrix::zarr::slice_backed(&input.input, slot, limits, options),
                    |axis, ddof, entries| {
                        kira_matrix::zarr::moments_backed(
                            &input.input,
                            slot,
                            limits,
                            axis,
                            ddof,
                            entries,
                        )
                    },
                    |writer, options| {
                        kira_matrix::zarr::write_market_backed(
                            &input.input,
                            slot,
                            limits,
                            writer,
                            options,
                        )
                    },
                );
            }
            let matrix = read_sparse(&input.input, slot, limits).map_err(zarr_error)?;
            execute_typed(cli, matrix, "observations-by-variables", stdout)
        }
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
            execute(cli, shared_cache(&mapping)?, "genes-by-cells", stdout)
        }
        #[cfg(feature = "kira")]
        InputFormat::ScioF32 => {
            use kira_matrix::integration::{
                kira_scio::{H5adSource, ReadLimits, Reader, ReaderOptions},
                scio,
            };
            let limits = ReadLimits {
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
                    .is_some_and(|extension| extension == "h5ad")
            {
                return Err("layer selection requires an AnnData H5AD path".into());
            }
            let options = ReaderOptions {
                h5ad_source,
                strict: true,
                strip_ensembl_versions: false,
                ..ReaderOptions::default()
            };
            let reader = Reader::with_options(&input.input, options).with_limits(limits);
            execute(cli, scio(&reader.read_matrix()?)?, "genes-by-cells", stdout)
        }
        #[cfg(feature = "kira")]
        InputFormat::ExprBin => {
            use kira_matrix::integration::{expression, kira_shared_sc_cache::mmap_expr_bin};
            let mapping = mmap_expr_bin(&input.input)?;
            execute_expression(cli, expression(&mapping), stdout)
        }
        #[cfg(not(feature = "kira"))]
        InputFormat::KiraCache | InputFormat::ScioF32 | InputFormat::ExprBin => {
            Err("KIRA input requires the kira build feature".into())
        }
        InputFormat::Auto => unreachable!("format inference is complete"),
    }
}

#[cfg(any(feature = "hdf5", feature = "zarr"))]
fn transfer_anndata(
    cli: &Cli,
    input: &Input,
    format: InputFormat,
    output: &Output,
    h5ad: bool,
) -> CliResult {
    use kira_matrix::anndata::{self, AnnDataFormat, AxisSelection, SelectionLimits, WriteOptions};

    if input.layer.is_some()
        || output.output_layer.is_some()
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
            .unwrap_or(WriteOptions::default().block_entries),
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
        max_entries: cli.max_entries,
        max_segments: cli.max_segments,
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

fn open_coordinate(path: &Path) -> Result<Box<dyn BufRead>, Box<dyn Error>> {
    if path.as_os_str() == "-" {
        return Ok(Box::new(io::stdin().lock()));
    }
    Ok(Box::new(BufReader::new(File::open(path)?)))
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

#[cfg(any(feature = "npz", feature = "hdf5", feature = "zarr"))]
fn execute_typed(
    cli: &Cli,
    matrix: kira_matrix::TypedSparseMatrix,
    orientation: &str,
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

#[cfg(any(feature = "hdf5", feature = "zarr"))]
fn read_backed_vector(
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

#[cfg(any(feature = "hdf5", feature = "zarr"))]
fn backed_error(error: kira_matrix::BackedError) -> Box<dyn Error> {
    error
}

#[cfg(any(feature = "hdf5", feature = "zarr"))]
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

#[cfg(any(feature = "hdf5", feature = "zarr"))]
fn save_backed_result(
    output: &Output,
    result: kira_matrix::TypedSparseMatrix,
    max_segments: usize,
) -> CliResult {
    with_matrix!(result, matrix => save(output, matrix.view(), max_segments))
}

#[cfg(any(feature = "hdf5", feature = "zarr"))]
fn concatenate_backed(
    cli: &Cli,
    binary: &Binary,
    block: std::num::NonZeroUsize,
    write: impl FnOnce(
        &mut dyn Write,
        kira_matrix::ConcatenateOptions,
    ) -> Result<(), kira_matrix::BackedError>,
) -> CliResult {
    let output = &binary.output;
    if output.output.extension().is_none_or(|ext| ext != "mtx") {
        return Err("backed concatenation requires .mtx output".into());
    }
    let axis = if matches!(cli.command, Command::Vstack(_)) {
        Axis::Rows
    } else {
        Axis::Columns
    };
    let options = kira_matrix::ConcatenateOptions {
        axis,
        block_entries: block,
        layout: output.storage.and_then(Storage::layout),
    };
    atomic_output(&output.output, |writer| {
        write(writer, options).map_err(backed_error)
    })
}

#[cfg(any(feature = "hdf5", feature = "zarr"))]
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

#[cfg(any(feature = "hdf5", feature = "zarr"))]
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
        Command::Stats { axis, ddof, .. } => write_stats(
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

fn execute<T, I>(
    cli: &Cli,
    matrix: SparseView<'_, T, I>,
    orientation: &str,
    stdout: &mut impl Write,
) -> CliResult
where
    T: ExactCast + CliValue,
    T::Sum: Arithmetic + ExactCast + CliValue + Value<Sum = T::Sum> + std::str::FromStr,
    I: kira_matrix::Index,
{
    let shape = matrix.shape();
    match &cli.command {
        Command::Inspect(_) => {
            let mathematical = matrix.count_nonzero();
            let cells = (shape.rows as u128) * (shape.cols as u128);
            let density = if cells == 0 {
                0.0
            } else {
                mathematical as f64 / cells as f64
            };
            let bytes = matrix.data().len() as u128 * std::mem::size_of::<T>() as u128
                + matrix.indices().len() as u128 * std::mem::size_of::<I>() as u128
                + matrix.indptr().len() as u128 * std::mem::size_of::<u64>() as u128;
            writeln!(stdout, "rows\t{}", shape.rows)?;
            writeln!(stdout, "columns\t{}", shape.cols)?;
            writeln!(stdout, "orientation\t{orientation}")?;
            writeln!(stdout, "layout\t{:?}", matrix.layout())?;
            writeln!(stdout, "dtype\t{:?}", T::DTYPE)?;
            writeln!(stdout, "index_bits\t{}", std::mem::size_of::<I>() * 8)?;
            writeln!(stdout, "offset_bits\t64")?;
            writeln!(stdout, "nnz\t{}", matrix.nnz())?;
            writeln!(stdout, "count_nonzero\t{mathematical}")?;
            writeln!(stdout, "density\t{density}")?;
            writeln!(stdout, "buffer_bytes\t{bytes}")?;
        }
        Command::Shape(_) => writeln!(stdout, "{}\t{}", shape.rows, shape.cols)?,
        Command::Validate(_) => writeln!(stdout, "valid")?,
        Command::Layers(_) | Command::Obs(_) | Command::Var(_) => {
            return Err("layers requires AnnData H5AD input".into());
        }
        Command::Convert(output)
        | Command::Canonicalize { output, .. }
        | Command::SelectLayer(output) => save(output, matrix, cli.max_segments)?,
        Command::Cast { output, dtype } => {
            macro_rules! cast {
                ($kind:ty) => {
                    save(output, matrix.cast::<$kind>()?.view(), cli.max_segments)?
                };
            }
            match dtype {
                TargetDtype::Bool => cast!(bool),
                TargetDtype::U8 => cast!(u8),
                TargetDtype::U16 => cast!(u16),
                TargetDtype::U32 => cast!(u32),
                TargetDtype::U64 => cast!(u64),
                TargetDtype::I32 => cast!(i32),
                TargetDtype::I64 => cast!(i64),
                TargetDtype::F32 => cast!(f32),
                TargetDtype::F64 => cast!(f64),
            }
        }
        Command::Scale { output, factor } => {
            save(output, matrix.scale(*factor)?.view(), cli.max_segments)?
        }
        Command::Clip { output, min, max } => {
            save(output, matrix.clip(*min, *max)?.view(), cli.max_segments)?
        }
        Command::Run { output, operations } => {
            let plan = kira_matrix::TransformPlan::new(operations.clone())?;
            save(output, plan.execute(matrix)?.view(), cli.max_segments)?;
        }
        Command::Explain { operations, .. } => {
            let plan = kira_matrix::TransformPlan::new(operations.clone())?;
            writeln!(stdout, "value_passes\t1")?;
            writeln!(stdout, "output_dtype\tf64")?;
            writeln!(stdout, "stored_entries\t{}", matrix.nnz())?;
            for operation in plan.operations() {
                writeln!(stdout, "transform\t{operation:?}")?;
            }
        }
        Command::Transpose(output) => save(output, matrix.transpose(), cli.max_segments)?,
        Command::Slice { output, rows, cols } => {
            let slice = matrix.slice(
                rows.clone().unwrap_or(0..shape.rows),
                cols.clone().unwrap_or(0..shape.cols),
            )?;
            save(output, slice.view(), cli.max_segments)?;
        }
        Command::Select { output, rows, cols } => save(
            output,
            matrix.select(rows, cols, cli.max_entries)?.view(),
            cli.max_segments,
        )?,
        Command::EliminateZeros(output) => {
            save(output, matrix.eliminate_zeros()?.view(), cli.max_segments)?
        }
        Command::Binarize(output) => save(
            output,
            matrix
                .map_zero_preserving(|v| Ok(!v.is_zero()))?
                .view()
                .eliminate_zeros()?
                .view(),
            cli.max_segments,
        )?,
        Command::Sum(reduction) => {
            if let Some(axis) = reduction.axis {
                check_axis_length(shape, axis, cli.max_segments)?;
                for sum in matrix.sums(axis.into())? {
                    writeln!(stdout, "{sum}")?;
                }
            } else {
                writeln!(stdout, "{}", matrix.sum()?)?;
            }
        }
        Command::Nnz(_) => writeln!(stdout, "{}", matrix.nnz())?,
        Command::CountNonzero(_) => writeln!(stdout, "{}", matrix.count_nonzero())?,
        Command::Stats { axis, ddof, .. } => {
            check_axis_length(shape, *axis, cli.max_segments)?;
            write_stats(stdout, matrix.moments((*axis).into(), *ddof)?)?;
        }

        Command::Mean(query)
        | Command::Variance(query)
        | Command::Std(query)
        | Command::Min(query)
        | Command::Max(query) => {
            check_axis_length(shape, query.axis, cli.max_segments)?;
            for item in matrix.moments(query.axis.into(), query.ddof)? {
                let value = match cli.command {
                    Command::Mean(_) => item.mean,
                    Command::Variance(_) => item.variance,
                    Command::Std(_) => item.variance.map(f64::sqrt),
                    Command::Min(_) => item.min,
                    _ => item.max,
                };
                write_optional_value(stdout, value)?;
            }
        }
        Command::Median(query) | Command::Quantile { query, .. } => {
            let q = match cli.command {
                Command::Quantile { q, .. } => q,
                _ => 0.5,
            };
            check_axis_length(shape, query.axis, cli.max_segments)?;
            for value in matrix.quantile(query.axis.into(), q)? {
                write_optional_value(stdout, value)?;
            }
        }
        Command::Normalize { output, target_sum } => {
            check_axis_length(shape, Direction::Rows, cli.max_segments)?;
            save(
                output,
                matrix.normalize_rows(*target_sum)?.view(),
                cli.max_segments,
            )?;
        }
        Command::Tfidf { output, scale } => {
            check_axis_length(shape, Direction::Rows, cli.max_segments)?;
            check_axis_length(shape, Direction::Columns, cli.max_segments)?;
            save(output, matrix.tfidf(*scale)?.view(), cli.max_segments)?;
        }
        #[cfg(feature = "linalg")]
        Command::Pca(decomposition) => {
            let matrix = oriented(matrix, decomposition.observations);
            let result = kira_matrix::pca(matrix, decomposition.options())?;
            write_decomposition(
                stdout,
                &result.decomposition,
                Some(&result.explained_variance),
                decomposition.vectors,
            )?;
        }
        #[cfg(feature = "linalg")]
        Command::Svd(decomposition) => {
            let matrix = oriented(matrix, decomposition.observations);
            let result = kira_matrix::truncated_svd(&matrix, decomposition.options())?;
            write_decomposition(stdout, &result, None, decomposition.vectors)?;
        }
        #[cfg(feature = "linalg")]
        Command::Lsi {
            decomposition,
            scale,
        } => {
            check_axis_length(shape, Direction::Rows, cli.max_segments)?;
            check_axis_length(shape, Direction::Columns, cli.max_segments)?;
            let matrix = oriented(matrix, decomposition.observations);
            let mut options = decomposition.options();
            // Entries and a second triplet or output population can coexist
            // during construction. Charge a conservative sparse payload.
            let matrix_bytes = matrix
                .nnz()
                .checked_mul(160)
                .and_then(|entries| {
                    matrix
                        .indptr()
                        .len()
                        .checked_mul(24)
                        .and_then(|bytes| entries.checked_add(bytes))
                })
                .and_then(|bytes| {
                    let shape = matrix.shape();
                    let axes = usize::try_from(shape.rows.checked_add(shape.cols)?)
                        .ok()?
                        .checked_mul(8)?;
                    bytes.checked_add(axes)
                })
                .ok_or("LSI intermediate size overflow")?;
            options.memory_bytes = options
                .memory_bytes
                .checked_sub(matrix_bytes)
                .ok_or("TF-IDF workspace exceeds --memory-bytes")?;
            let tfidf = matrix.tfidf(*scale)?;
            let mut result = kira_matrix::truncated_svd(&tfidf.view(), options)?;
            result.managed_bytes += matrix_bytes;
            write_decomposition(stdout, &result, None, decomposition.vectors)?;
        }
        Command::Log1p(output) => save(output, matrix.log1p()?.view(), cli.max_segments)?,
        Command::Sqrt(output) => save(output, matrix.sqrt()?.view(), cli.max_segments)?,
        Command::Aggregate {
            output,
            groups,
            group_count,
        } => {
            check_axis_length(shape, Direction::Rows, cli.max_segments)?;
            if *group_count > cli.max_segments as u64 {
                return Err("group count exceeds --max-segments".into());
            }
            let groups = read_lines::<u64>(groups, shape.rows)?;
            save(
                output,
                matrix.group_rows(&groups, *group_count)?.view(),
                cli.max_segments,
            )?;
        }
        Command::Add(binary) | Command::Subtract(binary) | Command::Multiply(binary) => {
            let op = match cli.command {
                Command::Add(_) => kira_matrix::Elementwise::Add,
                Command::Subtract(_) => kira_matrix::Elementwise::Subtract,
                _ => kira_matrix::Elementwise::Multiply,
            };
            let left = as_csr(matrix.cast::<T::Sum>()?.view(), cli.max_segments)?;
            let right = read_rhs::<T::Sum>(cli, &binary.right)?;
            let result = kira_matrix::elementwise(left.view(), right.view(), op, ZeroPolicy::Drop)?;
            save(&binary.output, result.view(), cli.max_segments)?;
        }
        Command::Vstack(binary) | Command::Hstack(binary) => {
            let axis = if matches!(cli.command, Command::Vstack(_)) {
                Axis::Rows
            } else {
                Axis::Columns
            };
            let left = as_csr(matrix, cli.max_segments)?;
            let right = read_rhs::<T>(cli, &binary.right)?;
            let joined = kira_matrix::concatenate(&[left.view(), right.view()], axis, Layout::Csr)?;
            save(&binary.output, joined.view(), cli.max_segments)?;
        }
        Command::Spgemm(binary) => {
            let left = as_csr(matrix.cast::<T::Sum>()?.view(), cli.max_segments)?;
            let right = read_rhs::<T::Sum>(cli, &binary.right)?;
            let result = kira_matrix::spgemm(
                left.view(),
                right.view(),
                binary.product.limits(cli.max_entries),
            )?;
            save(&binary.product.output, result.view(), cli.max_segments)?;
        }
        Command::Crossprod(product) | Command::Tcrossprod(product) => {
            let forward = as_csr(matrix, cli.max_segments)?;
            let transpose = as_csr(matrix.transpose(), cli.max_segments)?;
            let pair = if matches!(cli.command, Command::Crossprod(_)) {
                (transpose.view(), forward.view())
            } else {
                (forward.view(), transpose.view())
            };
            let result = kira_matrix::spgemm(pair.0, pair.1, product.limits(cli.max_entries))?;
            save(&product.output, result.view(), cli.max_segments)?;
        }
        Command::Spmm {
            right,
            right_columns,
            ..
        } => {
            let left = as_csr(matrix, cli.max_segments)?;
            let dense = read_dense_panel(right, shape, *right_columns, cli.max_entries)?;
            let product = kira_matrix::spmm(left.view(), &dense, *right_columns, cli.max_entries)?;
            write_dense_panel(stdout, &product, *right_columns)?;
        }
        Command::Matvec { vector, .. } => {
            check_axis_length(shape, Direction::Rows, cli.max_segments)?;
            check_axis_length(shape, Direction::Columns, cli.max_segments)?;
            let values = read_lines::<T::Sum>(vector, shape.cols)?;
            for result in kira_matrix::matvec(matrix, &values)? {
                writeln!(stdout, "{result}")?;
            }
        }
    }
    Ok(())
}

fn write_stats(output: &mut impl Write, items: Vec<kira_matrix::Moments>) -> io::Result<()> {
    writeln!(
        output,
        "index\tcount\tstored\tnonzero\tmean\tvariance\tmin\tmax"
    )?;
    for (index, item) in items.into_iter().enumerate() {
        let nullable =
            |value: Option<f64>| value.map_or_else(|| "NA".to_owned(), |value| value.to_string());
        writeln!(
            output,
            "{index}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            item.count,
            item.stored,
            item.nonzero,
            nullable(item.mean),
            nullable(item.variance),
            nullable(item.min),
            nullable(item.max)
        )?;
    }
    Ok(())
}

fn write_optional_value(output: &mut impl Write, value: Option<f64>) -> io::Result<()> {
    match value {
        Some(observed) => writeln!(output, "{observed}"),
        None => writeln!(output, "NA"),
    }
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
) -> Result<kira_matrix::SparseMatrix<T, u64>, Box<dyn Error>> {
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
    let right = match read_matrix_market(BufReader::new(File::open(path)?), options)? {
        MarketMatrix::Integer(matrix) => matrix.view().cast::<T>()?,
        MarketMatrix::Unsigned(matrix) => matrix.view().cast::<T>()?,
        MarketMatrix::Real(matrix) => matrix.view().cast::<T>()?,
        MarketMatrix::Pattern(matrix) => matrix.view().cast::<T>()?,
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

fn save<T: CliValue, I: kira_matrix::Index>(
    output: &Output,
    matrix: SparseView<'_, T, I>,
    max_segments: usize,
) -> CliResult {
    let extension = output.output.extension().and_then(|ext| ext.to_str());
    #[cfg(feature = "hdf5")]
    if extension == Some("h5ad") {
        return save_h5ad(output, matrix, max_segments);
    }
    #[cfg(feature = "zarr")]
    if extension == Some("zarr") {
        return save_zarr(output, matrix, max_segments);
    }
    let npz = match extension {
        Some("mtx") => false,
        Some("npz") if cfg!(feature = "npz") => true,
        Some("npz") => return Err("SciPy NPZ output requires the npz build feature".into()),
        _ => return Err("output path must have a supported .mtx or .npz extension".into()),
    };
    let layout = output
        .storage
        .and_then(Storage::layout)
        .unwrap_or(matrix.layout());
    atomic_output(&output.output, |writer| {
        if layout == matrix.layout() {
            write_sparse(writer, matrix, npz, output.storage)?;
        } else {
            check_axis_length(
                matrix.shape(),
                if layout == Layout::Csr {
                    Direction::Rows
                } else {
                    Direction::Columns
                },
                max_segments,
            )?;
            write_sparse(
                writer,
                matrix.to_layout::<u64, u64>(layout)?.view(),
                npz,
                output.storage,
            )?;
        }
        Ok(())
    })
}

#[cfg(any(feature = "hdf5", feature = "zarr"))]
fn anndata_slot(name: Option<&str>) -> kira_matrix::MatrixSlot<'_> {
    use kira_matrix::MatrixSlot;
    match name {
        None | Some("X") => MatrixSlot::X,
        Some("raw/X") => MatrixSlot::RawX,
        Some(layer) => MatrixSlot::Layer(layer),
    }
}

#[cfg(feature = "hdf5")]
fn save_h5ad<T: CliValue, I: kira_matrix::Index>(
    output: &Output,
    matrix: SparseView<'_, T, I>,
    max_segments: usize,
) -> CliResult {
    use kira_matrix::h5ad::{H5adLimits, MatrixSlot, write_sparse_copy};
    let source = anndata_slot(output.source.layer.as_deref());
    let target = output
        .output_layer
        .as_deref()
        .map_or(source, MatrixSlot::Layer);
    let layout = output
        .storage
        .and_then(Storage::layout)
        .unwrap_or(matrix.layout());
    let limits = H5adLimits {
        max_entries: usize::MAX,
        max_segments,
    };
    if layout == matrix.layout() {
        write_sparse_copy(
            &output.source.input,
            &output.output,
            source,
            target,
            matrix,
            limits,
        )?;
    } else {
        let axis = if layout == Layout::Csr {
            Direction::Rows
        } else {
            Direction::Columns
        };
        check_axis_length(matrix.shape(), axis, max_segments)?;
        let converted = matrix.to_layout::<u64, u64>(layout)?;
        write_sparse_copy(
            &output.source.input,
            &output.output,
            source,
            target,
            converted.view(),
            limits,
        )?;
    }
    Ok(())
}

#[cfg(feature = "zarr")]
fn save_zarr<T: CliValue, I: kira_matrix::Index>(
    output: &Output,
    matrix: SparseView<'_, T, I>,
    max_segments: usize,
) -> CliResult {
    use kira_matrix::{
        MatrixSlot,
        zarr::{ZarrLimits, write_sparse_copy},
    };
    let source = anndata_slot(output.source.layer.as_deref());
    let target = output
        .output_layer
        .as_deref()
        .map_or(source, MatrixSlot::Layer);
    let layout = output
        .storage
        .and_then(Storage::layout)
        .unwrap_or(matrix.layout());
    let limits = ZarrLimits {
        max_entries: usize::MAX,
        max_segments,
    };
    if layout == matrix.layout() {
        write_sparse_copy(
            &output.source.input,
            &output.output,
            source,
            target,
            matrix,
            limits,
        )
        .map_err(zarr_error)?;
    } else {
        let axis = if layout == Layout::Csr {
            Direction::Rows
        } else {
            Direction::Columns
        };
        check_axis_length(matrix.shape(), axis, max_segments)?;
        let converted = matrix.to_layout::<u64, u64>(layout)?;
        write_sparse_copy(
            &output.source.input,
            &output.output,
            source,
            target,
            converted.view(),
            limits,
        )
        .map_err(zarr_error)?;
    }
    Ok(())
}

#[cfg(feature = "zarr")]
fn zarr_error(error: kira_matrix::zarr::ZarrError) -> Box<dyn Error> {
    error
}

fn atomic_output(
    path: &Path,
    write_output: impl FnOnce(&mut BufWriter<&mut File>) -> CliResult,
) -> CliResult {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut file = tempfile::NamedTempFile::new_in(parent)?;
    {
        let mut writer = BufWriter::new(file.as_file_mut());
        write_output(&mut writer)?;
        writer.flush()?;
    }
    file.as_file().sync_all()?;
    file.persist(path)?;
    Ok(())
}

#[cfg(feature = "linalg")]
fn oriented<T: ExactCast, I: kira_matrix::Index>(
    matrix: SparseView<'_, T, I>,
    observations: Direction,
) -> SparseView<'_, T, I> {
    match observations {
        Direction::Rows => matrix,
        Direction::Columns => matrix.transpose(),
    }
}

#[cfg(feature = "linalg")]
fn write_decomposition(
    output: &mut impl Write,
    result: &kira_matrix::TruncatedSvd,
    explained_variance: Option<&[f64]>,
    vectors: bool,
) -> CliResult {
    writeln!(output, "converged\t{}", result.converged)?;
    writeln!(
        output,
        "orthogonality_error\t{}",
        result.orthogonality_error
    )?;
    writeln!(output, "power_iterations\t{}", result.power_iterations)?;
    writeln!(output, "managed_bytes\t{}", result.managed_bytes)?;
    for (component, &value) in result.singular_values.iter().enumerate() {
        writeln!(output, "singular_value\t{component}\t{value}")?;
        writeln!(
            output,
            "residual_norm\t{component}\t{}",
            result.residual_norms[component]
        )?;
        if let Some(variance) = explained_variance {
            writeln!(
                output,
                "explained_variance\t{component}\t{}",
                variance[component]
            )?;
        }
    }
    if vectors {
        for (name, panel) in [("left", &result.left), ("right", &result.right)] {
            for (row, values) in panel.chunks_exact(result.singular_values.len()).enumerate() {
                write!(output, "{name}\t{row}")?;
                for value in values {
                    write!(output, "\t{value}")?;
                }
                writeln!(output)?;
            }
        }
    }
    Ok(())
}

fn write_sparse<T: CliValue, I: kira_matrix::Index>(
    writer: &mut (impl Write + io::Seek),
    matrix: SparseView<'_, T, I>,
    npz: bool,
    storage: Option<Storage>,
) -> CliResult {
    #[cfg(feature = "npz")]
    if npz {
        use kira_matrix::npz::{NpzStorage, write_npz};
        let format = match (storage, matrix.layout()) {
            (Some(Storage::Coo), _) => NpzStorage::Coo,
            (_, Layout::Csr) => NpzStorage::Csr,
            (_, Layout::Csc) => NpzStorage::Csc,
        };
        write_npz(writer, matrix, format)?;
        return Ok(());
    }
    #[cfg(not(feature = "npz"))]
    let _ = (npz, storage);
    write_matrix_market(writer, matrix)?;
    Ok(())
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
            writeln!(stdout, "orientation\tgenes-by-samples")?;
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
