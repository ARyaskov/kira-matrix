//! Command definitions and parsing shared by the matrix executable and CLI tests.

use clap::{Args, CommandFactory, FromArgMatches, Parser, Subcommand, ValueEnum};
use kira_matrix_core::{Axis, Layout};
use std::path::PathBuf;

/// Use the executable's version even when the parser has an independent release.
pub fn parse(version: &'static str) -> Cli {
    let mut matches = Cli::command().version(version).get_matches();
    Cli::from_arg_matches_mut(&mut matches).unwrap_or_else(|error| error.exit())
}

#[derive(Parser)]
#[command(
    name = "kira-matrix",
    about = "Typed sparse numerical matrix operations for the KIRA ecosystem"
)]
pub struct Cli {
    /// Declare the source measurement scale for scientific operations.
    #[arg(long, global = true, value_enum)]
    pub input_state: Option<Scale>,
    #[arg(long, global = true, value_enum, requires = "input_state")]
    pub measurement_unit: Option<Unit>,
    /// Write a reproducibility record with source checksums and resolved parameters.
    #[arg(long, global = true)]
    pub provenance: Option<PathBuf>,
    /// Maximum workers for compressed-axis sums and CSR panel products, including backed inputs.
    #[arg(long, global = true, default_value = "1")]
    pub threads: std::num::NonZeroUsize,
    /// Override the estimated work that each extra worker must save.
    #[arg(long, global = true)]
    pub parallel_min_work: Option<std::num::NonZeroUsize>,
    /// Observation axis. Required for biological operations on unlabelled matrices.
    #[arg(long, global = true, value_enum)]
    pub observations: Option<Direction>,
    /// Maximum records per streamed numerical input, independent of output size.
    #[arg(long, global = true, default_value_t = usize::MAX)]
    pub max_input_entries: usize,
    /// Maximum records for eager inputs and materialized sparse outputs or dense panels.
    #[arg(long, global = true, default_value_t = 10_000_000)]
    pub max_entries: usize,
    /// Maximum entries per sparse matrix written by backed AnnData joins and selections.
    #[arg(long, global = true)]
    pub max_output_entries: Option<usize>,
    /// Cap temporary sparse files in external sorting and backed AnnData writes.
    #[arg(long, global = true)]
    pub max_temp_bytes: Option<u64>,
    /// Directory for sparse scratch files in external sorting and backed AnnData writes.
    #[arg(long, global = true)]
    pub temp_dir: Option<PathBuf>,
    /// Cap decoded dataframe payload when merging annotations in backed AnnData writes.
    #[arg(long, global = true)]
    pub max_metadata_bytes: Option<usize>,
    /// Cap the planned numerical buffers, including conversion and worker scratch.
    #[arg(long, global = true)]
    pub max_memory_bytes: Option<std::num::NonZeroUsize>,
    #[arg(long, global = true, default_value_t = 10_000_000)]
    pub max_segments: usize,
    /// Maximum records per read for backed H5AD and Zarr operations.
    #[arg(long, global = true)]
    pub block_entries: Option<std::num::NonZeroUsize>,
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Subcommand)]
pub enum Command {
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
        operations: Vec<kira_matrix_core::Transform>,
    },
    /// Describe the fused value plan for an input.
    Explain {
        #[command(flatten)]
        input: Input,
        #[arg(long, required = true, value_delimiter = ',', value_parser = parse_transform)]
        operations: Vec<kira_matrix_core::Transform>,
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
    /// Scale each nonnegative observation to the requested total.
    Normalize {
        #[command(flatten)]
        output: Output,
        #[arg(long)]
        target_sum: f64,
    },
    /// Apply log(1 + x) to stored values.
    Log1p(Output),
    /// Apply the selected TF-IDF profile along the observation axis.
    Tfidf {
        #[command(flatten)]
        output: Output,
        #[arg(long, default_value_t = 10_000.0)]
        scale: f64,
        #[arg(long,value_enum,default_value_t=Profile::KiraNative)]
        profile: Profile,
        /// Precomputed effective IDF weights, one per feature in matrix order.
        #[arg(long)]
        idf: Option<PathBuf>,
    },
    /// Compute PCA with implicit centering and observations on rows.
    #[cfg_attr(not(feature = "linalg"), command(skip))]
    Pca(Decompose),
    /// Compute a truncated sparse SVD.
    #[cfg_attr(not(feature = "linalg"), command(skip))]
    Svd(Decompose),
    /// Apply the selected TF-IDF profile and compute a truncated SVD.
    #[cfg_attr(not(feature = "linalg"), command(skip))]
    Lsi {
        #[command(flatten)]
        decomposition: Decompose,
        #[arg(long, default_value_t = 10_000.0)]
        scale: f64,
        #[arg(long,value_enum,default_value_t=Profile::KiraNative)]
        profile: Profile,
        /// Precomputed effective IDF weights, one per feature in matrix order.
        #[arg(long)]
        idf: Option<PathBuf>,
    },
    /// Fit and save a PCA projection model.
    #[cfg_attr(not(feature = "linalg"), command(skip))]
    FitPca {
        #[command(flatten)]
        fit: FitProjection,
    },
    /// Fit and save an LSI projection model.
    #[cfg_attr(not(feature = "linalg"), command(skip))]
    FitLsi {
        #[command(flatten)]
        fit: FitProjection,
        #[arg(long, default_value_t = 10_000.0)]
        scale: f64,
        #[arg(long, value_enum, default_value_t = Profile::KiraNative)]
        profile: Profile,
    },
    /// Apply a saved PCA or LSI projection to an aligned query.
    #[cfg_attr(not(feature = "linalg"), command(skip))]
    Project(ApplyProjection),
    /// Apply square root to stored values.
    Sqrt(Output),
    /// Sum observations by zero-based group ID.
    #[command(visible_alias = "groupby")]
    Aggregate {
        #[command(flatten)]
        output: Output,
        #[arg(long)]
        groups: PathBuf,
        #[arg(long)]
        group_count: u64,
    },
    /// Sum declared molecular or fractional counts by sample.
    Pseudobulk {
        /// Publish an atomic labelled pseudobulk directory for a named KIRA schema.
        #[arg(long, value_enum)]
        bundle: Option<PseudobulkBundle>,
        /// Permit a pseudobulk bundle group to pool several biological samples.
        #[arg(long, requires = "bundle")]
        allow_mixed_samples: bool,
        /// Preserve multiple donors as a pooled kira-count group within one condition.
        #[arg(long, requires = "allow_mixed_samples")]
        allow_mixed_donors: bool,
        #[command(flatten)]
        output: Output,
        #[arg(long)]
        metadata: PathBuf,
        /// Group columns from the metadata TSV, in output key order.
        #[arg(long, value_delimiter = ',', default_value = "sample_id")]
        group_by: Vec<String>,
        /// Ordered IDs for unlabelled matrices or sample and barcode pairs for --sample-key.
        #[arg(long)]
        cell_ids: Option<PathBuf>,
        /// Use sample_id and barcode as a composite key (two TSV columns in cell IDs).
        #[arg(long)]
        sample_key: bool,
        #[arg(skip)]
        labels: std::cell::OnceCell<Vec<String>>,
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
    Vstack(Stack),
    /// Concatenate two matrices along columns.
    #[command(visible_alias = "cbind")]
    Hstack(Stack),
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum PseudobulkBundle {
    KiraScg,
    KiraCount,
}

#[derive(Args)]
pub struct Decompose {
    #[command(flatten)]
    pub input: Input,
    #[arg(long, default_value_t = 2)]
    pub rank: usize,
    #[arg(long, default_value_t = 8)]
    pub oversampling: usize,
    /// Initial power iterations before checking convergence.
    #[arg(long, default_value_t = 2)]
    pub power_iterations: usize,
    /// Adaptive iteration limit (default: 32 or the initial iteration count if higher).
    #[arg(long)]
    pub max_power_iterations: Option<usize>,
    /// Emit an approximation even when the iteration limit is reached without convergence.
    #[arg(long, conflicts_with = "require_convergence")]
    pub allow_unconverged: bool,
    #[arg(long, default_value_t = 4096)]
    pub projected_iterations: usize,
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
    #[arg(long, default_value_t = 1e-8)]
    pub tolerance: f64,
    #[arg(long, default_value_t = 1 << 30)]
    pub memory_bytes: usize,

    /// Include the left and right vector panels in the report.
    #[arg(long)]
    pub vectors: bool,
    /// Require convergence before writing results (the default).
    #[arg(long)]
    pub require_convergence: bool,
    #[arg(skip)]
    pub diagnostics: std::sync::OnceLock<DecompositionDiagnostics>,
}

#[derive(Clone, Copy, Debug)]
pub struct DecompositionDiagnostics {
    pub converged: bool,
    pub power_iterations: usize,
    pub managed_bytes: usize,
    pub residual_tolerance_met: bool,
    pub orthogonality_tolerance_met: bool,
    pub max_relative_residual: f64,
    pub orthogonality_error: f64,
}

#[derive(Args)]
pub struct ProjectionAnnotation {
    /// Reference annotation release, including the organism and assembly when applicable.
    #[arg(long)]
    pub annotation_release: String,
    /// Feature type of the model input, such as Gene Expression or Peaks.
    #[arg(long)]
    pub model_feature_type: String,
    /// Reference assembly, required if the input declares one.
    #[arg(long)]
    pub model_reference_assembly: Option<String>,
    /// Original unit before the model input's external preprocessing.
    #[arg(long, value_enum)]
    pub model_source_unit: Option<Unit>,
    /// Ordered upstream transforms: normalize-total:TARGET,log:BASE:PSEUDOCOUNT,standardize:SHA256.
    #[arg(long, value_delimiter = ',')]
    pub model_preprocessing: Vec<String>,
}

#[derive(Args)]
pub struct FitProjection {
    #[command(flatten)]
    pub decomposition: Decompose,
    #[command(flatten)]
    pub annotation: ProjectionAnnotation,
    /// Destination for the trained projection model.
    #[arg(long)]
    pub model: PathBuf,
}

#[derive(Args)]
pub struct ApplyProjection {
    #[command(flatten)]
    pub input: Input,
    #[command(flatten)]
    pub annotation: ProjectionAnnotation,
    /// Input projection model trained by fit-pca or fit-lsi.
    #[arg(long)]
    pub model: PathBuf,
    #[arg(long, default_value_t = 1 << 30)]
    pub max_model_bytes: u64,
    #[arg(long, default_value_t = 10_000_000)]
    pub max_score_values: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum JoinMode {
    Exact,
    Inner,
    Outer,
    Positional,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Unit {
    Umi,
    Read,
    Fragment,
    Alignment,
    Molecule,
    WeightedCount,
    Indicator,
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum FillPolicy {
    Reject,
    Zero,
    Missing,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Scale {
    Counts,
    FractionalCounts,
    Normalized,
    LogTransformed,
    Standardized,
    Binary,
}

impl Scale {
    pub fn label(self) -> String {
        self.to_possible_value()
            .expect("all scales have CLI names")
            .get_name()
            .to_owned()
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq, ValueEnum)]
pub enum MetadataMergePolicy {
    RequireEqual,
    #[default]
    PreserveCompatible,
    AllowMissing,
    DropExplicitly,
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum MissingExport {
    Compact,
    MaskLayer,
}

#[derive(Args)]
pub struct Stack {
    #[command(flatten)]
    pub output: Output,
    #[arg(long)]
    pub right: PathBuf,
    /// Compare shared axis labels for AnnData. Bare matrices are positional.
    #[arg(long, value_enum)]
    pub join: Option<JoinMode>,
    /// Treatment of features or observations absent from one input in an outer join.
    #[arg(long, value_enum)]
    pub fill_policy: Option<FillPolicy>,
    /// Resolve obs and var metadata for a joined AnnData output.
    #[arg(long, value_enum)]
    pub metadata_merge: Option<MetadataMergePolicy>,
    /// Explicit treatment of missing-fill AnnData output.
    #[arg(long, value_enum, requires = "fill_policy")]
    pub missing_export: Option<MissingExport>,
    /// Maximum uncompressed bytes in the boolean mask layer.
    #[arg(long, requires = "missing_export")]
    pub missing_mask_bytes: Option<std::num::NonZeroUsize>,
    /// Use a text column on the shared axis from both inputs.
    #[arg(long, conflicts_with_all = ["left_join_key", "right_join_key"])]
    pub join_key: Option<String>,
    /// Use this left-axis text column, with the right axis using its own key.
    #[arg(long, requires = "right_join_key")]
    pub left_join_key: Option<String>,
    /// Use this right-axis text column, with the left axis using its own key.
    #[arg(long, requires = "left_join_key")]
    pub right_join_key: Option<String>,
    /// Declare the left reference and annotation release.
    #[arg(long, requires = "right_reference")]
    pub left_reference: Option<String>,
    /// Declare the right reference and annotation release.
    #[arg(long, requires = "left_reference")]
    pub right_reference: Option<String>,
    /// Declare the left measurement unit, such as umi or reads.
    #[arg(long, requires = "right_unit")]
    pub left_unit: Option<String>,
    /// Declare the right measurement unit, such as umi or reads.
    #[arg(long, requires = "left_unit")]
    pub right_unit: Option<String>,
    /// Declare the left assay modality.
    #[arg(long, requires = "right_feature_type")]
    pub left_feature_type: Option<String>,
    /// Declare the right assay modality.
    #[arg(long, requires = "left_feature_type")]
    pub right_feature_type: Option<String>,
    /// Inherit the left slot unless the right slot is explicit.
    #[arg(long)]
    pub right_layer: Option<String>,
    /// Declare the numerical meaning when combining differently named slots.
    #[arg(long, value_enum, requires = "right_state")]
    pub left_state: Option<Scale>,
    #[arg(long, value_enum, requires = "left_state")]
    pub right_state: Option<Scale>,
    /// Trust paired declarations when the files lack matching metadata fields.
    #[arg(long)]
    pub allow_unverified_metadata: bool,
}

#[derive(Args)]
pub struct Binary {
    /// Ordered row IDs for a Matrix Market right operand.
    #[arg(long)]
    pub right_row_ids: Option<PathBuf>,
    /// Ordered column IDs for a Matrix Market right operand.
    #[arg(long)]
    pub right_column_ids: Option<PathBuf>,
    #[command(flatten)]
    pub output: Output,
    /// Right Matrix Market input, or an AnnData source of the same format for backed concatenation.
    #[arg(long)]
    pub right: PathBuf,
}

#[derive(Args)]
pub struct Product {
    #[command(flatten)]
    pub output: Output,
    #[arg(long, default_value_t = 1_000_000)]
    pub max_row_candidates: usize,
    #[arg(long, default_value_t = 100_000_000)]
    pub max_products: u64,
}

#[derive(Args)]
pub struct BinaryProduct {
    /// Ordered row IDs for a Matrix Market right operand.
    #[arg(long)]
    pub right_row_ids: Option<PathBuf>,
    #[command(flatten)]
    pub product: Product,
    /// Right matrix in Matrix Market coordinate format.
    #[arg(long)]
    pub right: PathBuf,
}

#[derive(Clone, Args)]
pub struct Input {
    /// Maximum size in bytes of an input SciPy NPZ archive.
    #[arg(long)]
    pub max_npz_archive_bytes: Option<std::num::NonZeroU64>,
    /// Maximum aggregate size in bytes of the uncompressed NPY members.
    #[arg(long)]
    pub max_npz_uncompressed_bytes: Option<std::num::NonZeroU64>,
    /// Maximum uncompressed-to-compressed size ratio for any NPZ member.
    #[arg(long)]
    pub max_npz_expansion_ratio: Option<std::num::NonZeroU64>,
    /// Ordered feature IDs. Must match embedded metadata when available.
    #[arg(long)]
    pub feature_ids: Option<PathBuf>,
    /// Observation labels in matrix order, checked against embedded identifiers.
    #[arg(long)]
    pub observation_ids: Option<PathBuf>,
    #[arg(skip)]
    pub slot_state: std::sync::OnceLock<String>,
    #[arg(skip)]
    pub source_unit: std::sync::OnceLock<Unit>,
    #[arg(skip)]
    pub counting_unit: std::sync::OnceLock<String>,
    #[arg(skip)]
    pub sample_input: std::sync::OnceLock<bool>,
    #[arg(skip)]
    pub validated_axes: std::sync::OnceLock<(u64, u64)>,
    #[arg(skip)]
    pub resolved_features: std::sync::OnceLock<Vec<String>>,
    #[arg(skip)]
    pub feature_annotations: std::sync::OnceLock<Vec<(String, String)>>,
    #[arg(skip)]
    pub group_axis_hash: std::sync::OnceLock<String>,
    #[arg(skip)]
    pub sample_axis_hash: std::sync::OnceLock<String>,
    #[arg(skip)]
    pub import_digests: std::sync::OnceLock<std::collections::BTreeMap<String, String>>,
    #[arg(skip)]
    pub import_paths: std::sync::OnceLock<Vec<PathBuf>>,
    #[arg(skip)]
    pub precision_losses: std::sync::OnceLock<usize>,
    #[arg(skip)]
    pub resolved_observations: std::sync::OnceLock<Vec<String>>,
    #[arg(skip)]
    pub backed_workers: std::sync::OnceLock<usize>,
    /// Explicitly accept positional matching of external weights or matrix operands.
    #[arg(long)]
    pub positional: bool,
    #[arg(long)]
    pub input: PathBuf,
    #[arg(long, value_enum, default_value_t = InputFormat::Auto)]
    pub input_format: InputFormat,
    /// Maximum bytes per HDF5 read buffer for scio inputs (not total resident memory).
    #[arg(long)]
    pub hdf5_buffer_bytes: Option<std::num::NonZeroUsize>,
    /// Select one scio feature type (for example "Gene Expression"), or explicitly pool all.
    #[arg(long)]
    pub feature_type: Option<String>,
    /// Allow a prefixed 10x matrix to use verified shared annotations.
    #[arg(long)]
    pub shared_labels: bool,
    /// Accept absent measurements as zero only for a documented dense export.
    #[arg(long)]
    pub missing_as_zero: bool,
    /// Permit numerical operations to interpret unavailable joined measurements as zero.
    #[arg(long)]
    pub treat_unmeasured_as_zero: bool,
    /// AnnData variable column containing stable identifiers.
    #[arg(long)]
    pub gene_id_column: Option<String>,
    /// AnnData variable column containing display symbols.
    #[arg(long)]
    pub gene_symbol_column: Option<String>,
    /// Print symbols instead of stable IDs in single-cell var output.
    #[arg(long)]
    pub symbols: bool,
    /// AnnData matrix selection. Use X, raw/X or a named layer.
    #[arg(long)]
    pub layer: Option<String>,
}

#[derive(Clone, Copy, Default, ValueEnum)]
pub enum UnsPolicy {
    Preserve,
    #[default]
    Mark,
    DropKnown,
}

#[derive(Clone, Args)]
pub struct Output {
    #[command(flatten)]
    pub source: Input,
    #[arg(long)]
    pub output: PathBuf,
    /// Physical layout, or output traversal order for Matrix Market.
    #[arg(long, value_enum)]
    pub storage: Option<Storage>,
    /// Write the result to a named AnnData layer while retaining the input layers.
    #[arg(long)]
    pub output_layer: Option<String>,
    /// Allow a transformed result to replace an existing AnnData slot in the output copy.
    #[arg(long)]
    pub overwrite_slot: bool,
    /// Write fixed-width UTF-8 compound fields as AnnData-readable HDF5 strings.
    #[arg(long)]
    pub anndata_compatible: bool,
    /// Treatment of unstructured analysis metadata during AnnData selection.
    #[arg(long, value_enum)]
    pub uns_policy: Option<UnsPolicy>,
    #[arg(long)]
    pub reject_duplicates: bool,
}

#[derive(Args)]
pub struct MomentQuery {
    #[command(flatten)]
    pub input: Input,
    #[arg(long, value_enum, default_value_t = Direction::Rows)]
    pub axis: Direction,
    #[arg(long, default_value_t = 0)]
    pub ddof: u64,
}

#[derive(Clone, Args)]
pub struct Reduction {
    #[command(flatten)]
    pub input: Input,
    #[arg(long, value_enum)]
    pub axis: Option<Direction>,
    /// Read strictly ordered general Matrix Market records without materializing the matrix.
    #[arg(long, value_enum, conflicts_with = "axis")]
    pub stream_order: Option<Storage>,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum InputFormat {
    Auto,
    MatrixMarket,
    ScipyNpz,
    H5ad,
    Zarr,
    KiraCache,
    KiraCount,
    ExprBin,
    ScioF32,
    ScioF64,
    ScioU64,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum TargetDtype {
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
pub enum Storage {
    Csr,
    Csc,
    Coo,
}

impl Storage {
    pub fn layout(self) -> Option<Layout> {
        match self {
            Self::Csr => Some(Layout::Csr),
            Self::Csc => Some(Layout::Csc),
            Self::Coo => None,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
pub enum Direction {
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
    pub fn needs_observations(&self) -> bool {
        matches!(
            self,
            Self::Normalize { .. }
                | Self::Pca(_)
                | Self::FitPca { .. }
                | Self::FitLsi { .. }
                | Self::Project(_)
                | Self::Tfidf { .. }
                | Self::Lsi { .. }
                | Self::Aggregate { .. }
                | Self::Pseudobulk { .. }
        )
    }

    pub fn input(&self) -> &Input {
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
            | Self::Pseudobulk { output, .. }
            | Self::Add(Binary { output, .. })
            | Self::Subtract(Binary { output, .. })
            | Self::Multiply(Binary { output, .. })
            | Self::Vstack(Stack { output, .. })
            | Self::Hstack(Stack { output, .. })
            | Self::Spgemm(BinaryProduct {
                product: Product { output, .. },
                ..
            })
            | Self::Crossprod(Product { output, .. })
            | Self::Tcrossprod(Product { output, .. }) => &output.source,
            Self::Pca(decomposition)
            | Self::Svd(decomposition)
            | Self::Lsi { decomposition, .. } => &decomposition.input,
            Self::FitPca { fit } | Self::FitLsi { fit, .. } => &fit.decomposition.input,
            Self::Project(project) => &project.input,
        }
    }

    pub fn reject_duplicates(&self) -> bool {
        matches!(self, Self::Validate(_))
            || self.output().is_some_and(|output| output.reject_duplicates)
    }

    pub fn output(&self) -> Option<&Output> {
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
            | Self::Pseudobulk { output, .. }
            | Self::Add(Binary { output, .. })
            | Self::Subtract(Binary { output, .. })
            | Self::Multiply(Binary { output, .. })
            | Self::Vstack(Stack { output, .. })
            | Self::Hstack(Stack { output, .. })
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

fn parse_transform(text: &str) -> Result<kira_matrix_core::Transform, String> {
    use kira_matrix_core::Transform;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decomposition_commands_follow_the_parser_feature() {
        let command = Cli::command();
        command.clone().debug_assert();
        for name in ["pca", "svd", "lsi", "fit-pca", "fit-lsi", "project"] {
            assert_eq!(
                command.find_subcommand(name).is_some(),
                cfg!(feature = "linalg")
            );
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
pub enum Profile {
    KiraNative,
    #[value(name = "signac-1")]
    Signac1,
    #[value(name = "signac-2")]
    Signac2,
    #[value(name = "signac-3")]
    Signac3,
    #[value(name = "signac-4")]
    Signac4,
}
