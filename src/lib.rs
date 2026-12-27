//! Typed sparse matrices with validated compressed storage.
//!
//! Physical storage conversion preserves mathematical axes. A transpose view
//! switches both the mathematical axes and the interpretation of the buffers.
//!
//! ```
//! use kira_matrix::{CooMatrix, DuplicatePolicy, Layout, Shape, ZeroPolicy};
//!
//! let matrix = CooMatrix::new(Shape::new(2, 3), vec![(1_u32, 2, 4_u64)])?
//!     .compress(Layout::Csr, DuplicatePolicy::Sum, ZeroPolicy::Keep)?;
//! assert_eq!(matrix.view().get(1, 2)?, 4);
//! assert_eq!(matrix.view().transpose().get(2, 1)?, 4);
//! # Ok::<(), kira_matrix::Error>(())
//! ```

mod algebra;
mod axes;
pub use axes::{Orientation, observations_as_rows};
#[cfg(feature = "linalg")]
mod centering;
pub mod dataset;
#[cfg(feature = "linalg")]
mod decomposition;
#[cfg(feature = "kira")]
pub mod integration;
mod operator;
#[cfg(feature = "linalg")]
mod projection;

pub use kira_matrix_core::{
    AccumulationMode, Axis, CooMatrix, DType, DuplicatePolicy, Error, ExactCast, ExactFloat, Index,
    Layout, MeasurementValidator, Moments, Numeric, Parallelism, Shape, SparseBlock, SparseBlocks,
    SparseMatrix, SparseView, Transform, TransformPlan, TypedSparseMatrix, Value, WideSum,
    ZeroPolicy, check_hardware, concatenate, spmm, spmm_parallel, spmm_parallel_with_config,
    spmm_parallel_with_mode, spmm_with_mode,
};
use kira_matrix_core::{capacity, filled};
#[cfg(feature = "hdf5")]
pub use kira_matrix_io::h5ad;
#[cfg(feature = "npz")]
pub use kira_matrix_io::npz;
#[cfg(feature = "zarr")]
pub use kira_matrix_io::zarr;
#[cfg(any(feature = "hdf5", feature = "zarr"))]
pub use kira_matrix_io::{
    Alignment, BackedError, BackedExecution, BackedSums, ComputeLimits, ConcatenateOptions,
    ConcatenationAxes, FillPolicy, Join, JoinKeys, JoinMeasurement, MarketExport, SelectionOptions,
    SliceOptions, anndata,
};
pub use kira_matrix_io::{LayerTransform, MatrixSlot, SparseEdit, SparseLimits, market};

pub use algebra::{
    Arithmetic, Elementwise, ProductLimits, elementwise, elementwise_limited, matvec, spgemm,
    spgemm_with_mode,
};
#[cfg(feature = "linalg")]
pub use centering::FeatureCenter;
pub use dataset::{AnnotatedMatrix, AxisMetadata, MatrixLayer, MatrixState, MetadataColumn};
#[cfg(feature = "linalg")]
pub use decomposition::{PcaError, PcaResult, SvdOptions, TruncatedSvd, pca, truncated_svd};
pub use operator::{Centered, MatrixOperator, Scaled};
#[cfg(feature = "linalg")]
pub use projection::{
    ProjectionContext, ProjectionInputTransform, ProjectionModel, ProjectionPreprocessing,
    ProjectionTraining,
};

mod tfidf;
pub use tfidf::{FeatureAxis, LabelledTfidf, TfidfModel, TfidfProfile, tfidf};

pub use tfidf::TfidfOperator;
#[cfg(feature = "linalg")]
pub use tfidf::lsi;
mod csr;
pub use csr::Csr;
