//! Matrix file formats and bounded operations on disk-backed arrays.

pub use kira_matrix_core::TypedSparseMatrix;
#[cfg(any(feature = "market", feature = "npz"))]
use kira_matrix_core::*;

mod slot;

/// Matrix Market value fields shared by standalone files and 10x datasets.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MarketField {
    Integer,
    Real,
    Pattern,
}

impl MarketField {
    /// Parses a lower-case field from the coordinate banner.
    pub fn parse(field: &str) -> Option<Self> {
        match field {
            "integer" => Some(Self::Integer),
            "real" => Some(Self::Real),
            "pattern" => Some(Self::Pattern),
            _ => None,
        }
    }
}

/// Maps an AnnData sparse encoding to its physical layout, independent of axis labels.
pub fn anndata_layout(encoding: &str) -> Option<kira_matrix_core::Layout> {
    match encoding {
        "csr_matrix" => Some(kira_matrix_core::Layout::Csr),
        "csc_matrix" => Some(kira_matrix_core::Layout::Csc),
        _ => None,
    }
}

pub use slot::{LayerTransform, MatrixSlot, SparseEdit};
#[cfg(any(feature = "hdf5", feature = "zarr"))]
mod alignment;
#[cfg(any(feature = "hdf5", feature = "zarr"))]
pub mod anndata;
#[cfg(any(feature = "hdf5", feature = "zarr"))]
pub use alignment::{Alignment, ConcatenationAxes, FillPolicy, Join, JoinKeys};
#[cfg(any(feature = "hdf5", feature = "zarr"))]
mod backed;
#[cfg(feature = "hdf5")]
pub mod h5ad;
#[cfg(feature = "market")]
pub mod market;
#[cfg(feature = "npz")]
pub mod npz;
#[cfg(feature = "zarr")]
pub mod zarr;
#[cfg(any(feature = "hdf5", feature = "zarr"))]
pub use backed::{
    BackedError, BackedSums, ComputeLimits, ConcatenateOptions, MarketExport, SelectionOptions,
    SliceOptions,
};

/// Shared sparse array bounds for AnnData backends.
#[derive(Clone, Copy, Debug)]
pub struct SparseLimits {
    pub max_entries: usize,
    pub max_segments: usize,
}

impl Default for SparseLimits {
    fn default() -> Self {
        Self {
            max_entries: 10_000_000,
            max_segments: 10_000_000,
        }
    }
}
