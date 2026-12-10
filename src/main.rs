use std::{
    error::Error,
    fs::File,
    io::{self, BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    process::ExitCode,
};

use clap::{Args, Parser, Subcommand, ValueEnum};
use kira_matrix::{
    Arithmetic, Axis, DuplicatePolicy, ExactFloat, Layout, SparseView,
    market::{MarketMatrix, MarketOptions, MarketValue, read_matrix_market, write_matrix_market},
};

type CliResult = Result<(), Box<dyn Error>>;

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[arg(long, global = true, default_value_t = 10_000_000)]
    max_entries: usize,
    #[arg(long, global = true, default_value_t = 10_000_000)]
    max_segments: usize,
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
    /// Write a Matrix Market coordinate file.
    #[command(visible_alias = "export")]
    Convert(Output),
    /// Sort coordinates and apply the selected duplicate policy.
    Canonicalize(Output),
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
    /// Scale each nonnegative row to the requested total.
    Normalize {
        #[command(flatten)]
        output: Output,
        #[arg(long)]
        target_sum: f64,
    },
    /// Apply log(1 + x) to stored values.
    Log1p(Output),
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
}

#[derive(Clone, Args)]
struct Input {
    #[arg(long)]
    input: PathBuf,
    #[arg(long, value_enum, default_value_t = InputFormat::Auto)]
    input_format: InputFormat,
}

#[derive(Clone, Args)]
struct Output {
    #[command(flatten)]
    source: Input,
    #[arg(long)]
    output: PathBuf,
    /// Traversal order in the Matrix Market output.
    #[arg(long, value_enum)]
    storage: Option<Storage>,
    #[arg(long)]
    reject_duplicates: bool,
}

#[derive(Clone, Args)]
struct Reduction {
    #[command(flatten)]
    input: Input,
    #[arg(long, value_enum)]
    axis: Option<Direction>,
}

#[derive(Clone, Copy, ValueEnum)]
enum InputFormat {
    Auto,
    MatrixMarket,
    KiraCache,
    ScioF32,
}

#[derive(Clone, Copy, ValueEnum)]
enum Storage {
    Csr,
    Csc,
}

impl From<Storage> for Layout {
    fn from(storage: Storage) -> Self {
        match storage {
            Storage::Csr => Self::Csr,
            Storage::Csc => Self::Csc,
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
            | Self::Nnz(input)
            | Self::CountNonzero(input)
            | Self::Stats { input, .. }
            | Self::Matvec { input, .. }
            | Self::Sum(Reduction { input, .. }) => input,
            Self::Convert(output)
            | Self::Canonicalize(output)
            | Self::Transpose(output)
            | Self::Slice { output, .. }
            | Self::Select { output, .. }
            | Self::EliminateZeros(output)
            | Self::Binarize(output)
            | Self::Normalize { output, .. }
            | Self::Log1p(output)
            | Self::Sqrt(output)
            | Self::Aggregate { output, .. } => &output.source,
        }
    }

    fn reject_duplicates(&self) -> bool {
        match self {
            Self::Validate(_) => true,
            Self::Convert(output)
            | Self::Canonicalize(output)
            | Self::Transpose(output)
            | Self::Slice { output, .. }
            | Self::Select { output, .. }
            | Self::EliminateZeros(output)
            | Self::Binarize(output)
            | Self::Normalize { output, .. }
            | Self::Log1p(output)
            | Self::Sqrt(output)
            | Self::Aggregate { output, .. } => output.reject_duplicates,
            _ => false,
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
        InputFormat::Auto
            if input
                .input
                .file_name()
                .is_some_and(|name| name == "kira-organelle.bin") =>
        {
            InputFormat::KiraCache
        }
        InputFormat::Auto => {
            return Err(
                "unrecognized input path; specify --input-format for a supported format".into(),
            );
        }
        requested => requested,
    };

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
    match format {
        InputFormat::MatrixMarket => {
            let input = File::open(&input.input)?;
            match read_matrix_market(BufReader::new(input), options)? {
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
        #[cfg(feature = "kira")]
        InputFormat::KiraCache => {
            use kira_matrix::integration::{kira_shared_sc_cache::mmap_shared_cache, shared_cache};
            let mapping = mmap_shared_cache(&input.input)?;
            execute(cli, shared_cache(&mapping)?, "genes-by-cells", stdout)
        }
        #[cfg(feature = "kira")]
        InputFormat::ScioF32 => {
            use kira_matrix::integration::{
                kira_scio::{ReadLimits, Reader},
                scio,
            };
            let limits = ReadLimits {
                max_axis_len: cli.max_segments,
                max_entries: cli.max_entries,
                ..ReadLimits::default()
            };
            let reader = Reader::new(&input.input).with_limits(limits);
            execute(cli, scio(&reader.read_matrix()?)?, "genes-by-cells", stdout)
        }
        #[cfg(not(feature = "kira"))]
        InputFormat::KiraCache | InputFormat::ScioF32 => {
            Err("KIRA input requires the kira build feature".into())
        }
        InputFormat::Auto => unreachable!("format inference is complete"),
    }
}

fn execute<T, I>(
    cli: &Cli,
    matrix: SparseView<'_, T, I>,
    orientation: &str,
    stdout: &mut impl Write,
) -> CliResult
where
    T: ExactFloat + MarketValue,
    T::Sum: Arithmetic + MarketValue + std::str::FromStr,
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
        Command::Convert(output) | Command::Canonicalize(output) => {
            save(output, matrix, cli.max_segments)?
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
            writeln!(
                stdout,
                "index\tcount\tstored\tnonzero\tmean\tvariance\tmin\tmax"
            )?;
            for (index, item) in matrix
                .moments((*axis).into(), *ddof)?
                .into_iter()
                .enumerate()
            {
                let nullable = |value: Option<f64>| {
                    value.map_or_else(|| "NA".to_owned(), |value| value.to_string())
                };
                writeln!(
                    stdout,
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
        }
        Command::Normalize { output, target_sum } => {
            check_axis_length(shape, Direction::Rows, cli.max_segments)?;
            save(
                output,
                matrix.normalize_rows(*target_sum)?.view(),
                cli.max_segments,
            )?;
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

fn save<T: MarketValue, I: kira_matrix::Index>(
    output: &Output,
    matrix: SparseView<'_, T, I>,
    max_segments: usize,
) -> CliResult {
    if output.output.extension().is_none_or(|ext| ext != "mtx") {
        return Err("Matrix Market output requires the .mtx extension".into());
    }
    let layout = output.storage.map_or(matrix.layout(), Layout::from);
    let parent = output
        .output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut file = tempfile::NamedTempFile::new_in(parent)?;
    {
        let mut writer = BufWriter::new(file.as_file_mut());
        if layout == matrix.layout() {
            write_matrix_market(&mut writer, matrix)?;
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
            write_matrix_market(&mut writer, matrix.to_layout::<u64, u64>(layout)?.view())?;
        }
        writer.flush()?;
    }
    file.as_file().sync_all()?;
    file.persist(&output.output)?;
    Ok(())
}
