//! Validated sparse storage, borrowed views and operations on matrix buffers.

mod blocks;
mod cast;
mod matrix;
mod number;
mod operations;
mod parallel;
mod pipeline;
mod reductions;
mod spmm;
mod statistics;

pub use blocks::{SparseBlock, SparseBlocks};
pub use cast::{ExactCast, MeasurementValidator, Numeric};
pub use matrix::{
    CooMatrix, DuplicatePolicy, Layout, Shape, SparseMatrix, SparseView, TypedSparseMatrix,
    ZeroPolicy,
};
pub use number::{DType, Index, Value};
pub use operations::{Axis, concatenate};
pub use parallel::Parallelism;
pub use pipeline::{Transform, TransformPlan};
pub use reductions::{AccumulationMode, WideSum};
pub use spmm::{
    spmm, spmm_parallel, spmm_parallel_with_config, spmm_parallel_with_mode, spmm_with_mode,
};
pub use statistics::{ExactFloat, Moments};

#[doc(hidden)]
pub mod support {
    pub use crate::{
        operations::selection_positions,
        parallel::{Workload, execute_chunks},
        reductions::{CompensatedSum, ReductionVector, WideAccumulator},
        spmm::RowKernel,
        statistics::Running,
    };
}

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

#[doc(hidden)]
pub fn capacity<T>(length: usize) -> Result<Vec<T>, Error> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(length)
        .map_err(|_| Error::Allocation)?;
    Ok(buffer)
}

#[doc(hidden)]
pub fn filled<T: Clone>(length: usize, value: T) -> Result<Vec<T>, Error> {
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
