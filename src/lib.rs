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
#[cfg(any(feature = "hdf5", feature = "zarr"))]
pub mod anndata;
#[cfg(any(feature = "hdf5", feature = "zarr"))]
mod backed;
#[cfg(any(feature = "hdf5", feature = "zarr"))]
pub use backed::{
    BackedError, BackedSums, ConcatenateOptions, MarketExport, SelectionOptions, SliceOptions,
};
mod blocks;
mod cast;
mod dataset;
pub use blocks::{SparseBlock, SparseBlocks};
pub use cast::{ExactCast, Numeric};
pub use dataset::{AnnotatedMatrix, AxisMetadata, MatrixLayer, MatrixState, MetadataColumn};
#[cfg(feature = "linalg")]
mod decomposition;
#[cfg(feature = "linalg")]
pub use decomposition::{PcaError, PcaResult, SvdOptions, TruncatedSvd, pca, truncated_svd};
#[cfg(feature = "hdf5")]
pub mod h5ad;
#[cfg(feature = "kira")]
pub mod integration;
pub mod market;
mod matrix;
#[cfg(feature = "npz")]
pub mod npz;
mod number;
mod operations;
mod operator;
mod pipeline;
pub use pipeline::{Transform, TransformPlan};
mod slot;
pub use slot::MatrixSlot;
mod spmm;
mod statistics;
#[cfg(feature = "zarr")]
pub mod zarr;

pub use algebra::{Arithmetic, Elementwise, ProductLimits, elementwise, matvec, spgemm};
pub use matrix::{
    CooMatrix, DuplicatePolicy, Layout, Shape, SparseMatrix, SparseView, TypedSparseMatrix,
    ZeroPolicy,
};
pub use number::{DType, Index, Value};
pub use operations::{Axis, concatenate};
pub use operator::{Centered, MatrixOperator, Scaled};
pub use spmm::spmm;
pub use statistics::{ExactFloat, Moments};

/// Errors returned by matrix constructors and numerical operations.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Error {
    InvalidStructure(&'static str),
    InvalidValue(&'static str),
    Coordinate { row: u64, col: u64, shape: Shape },
    Duplicate { row: u64, col: u64 },
    Overflow(&'static str),
    Allocation,
    UnsupportedHardware(&'static str),
    ShapeMismatch { left: Shape, right: Shape },
    LimitExceeded(&'static str),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidStructure(reason) => write!(f, "invalid sparse structure: {reason}"),
            Self::InvalidValue(reason) => write!(f, "invalid numerical value: {reason}"),
            Self::Coordinate { row, col, shape } => {
                write!(
                    f,
                    "index ({row}, {col}) outside {} by {} matrix",
                    shape.rows, shape.cols
                )
            }
            Self::Duplicate { row, col } => write!(f, "duplicate coordinate ({row}, {col})"),
            Self::Overflow(operation) => write!(f, "arithmetic overflow in {operation}"),
            Self::Allocation => write!(f, "could not reserve matrix storage"),
            Self::UnsupportedHardware(requirement) => write!(f, "CPU requires {requirement}"),
            Self::ShapeMismatch { left, right } => {
                write!(f, "incompatible shapes {left:?} and {right:?}")
            }
            Self::LimitExceeded(resource) => write!(f, "configured limit exceeded: {resource}"),
        }
    }
}

impl std::error::Error for Error {}

pub(crate) fn capacity<T>(length: usize) -> Result<Vec<T>, Error> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(length)
        .map_err(|_| Error::Allocation)?;
    Ok(buffer)
}

pub(crate) fn filled<T: Clone>(length: usize, value: T) -> Result<Vec<T>, Error> {
    let mut buffer = capacity(length)?;
    buffer.resize(length, value);
    Ok(buffer)
}

/// Checks the SIMD capability required by the current target.
pub fn check_hardware() -> Result<(), Error> {
    #[cfg(target_arch = "x86_64")]
    return std::is_x86_feature_detected!("avx2")
        .then_some(())
        .ok_or(Error::UnsupportedHardware("AVX2 with OS AVX state support"));
    #[cfg(target_arch = "aarch64")]
    return std::arch::is_aarch64_feature_detected!("neon")
        .then_some(())
        .ok_or(Error::UnsupportedHardware("NEON / Advanced SIMD"));
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    Err(Error::UnsupportedHardware("64-bit x86 or AArch64"))
}
