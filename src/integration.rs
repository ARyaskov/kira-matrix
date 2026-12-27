//! Borrowed adapters for the published KIRA readers and memory mappings.

use crate::{Error, Layout, Shape, SparseView};

pub use kira_scio;
pub use kira_shared_sc_cache;

/// Validate and borrow features-by-cells CSC buffers without copying.
pub fn scio<T: kira_scio::Scalar + crate::Value>(
    matrix: &kira_scio::SoaCscMatrix<T>,
) -> Result<SparseView<'_, T>, Error> {
    SparseView::new(
        Shape::new(matrix.n_genes() as u64, matrix.n_cells() as u64),
        Layout::Csc,
        matrix.col_ptr(),
        matrix.row_idx(),
        matrix.values(),
    )
}

/// Borrows exact u32 counts from an existing genes-by-cells cache mapping.
/// Keep the underlying file immutable for the lifetime of the mapping.
pub fn shared_cache(
    cache: &kira_shared_sc_cache::SharedCacheMmap,
) -> Result<SparseView<'_, u32>, Error> {
    SparseView::new(
        Shape::new(cache.n_genes as u64, cache.n_cells as u64),
        Layout::Csc,
        cache.col_ptr(),
        cache.row_idx(),
        cache.values_u32(),
    )
}

pub fn shared_cache_owned(
    cache: &kira_shared_sc_cache::SharedCacheOwned,
) -> Result<SparseView<'_, u32>, Error> {
    SparseView::new(
        Shape::new(cache.n_genes, cache.n_cells),
        Layout::Csc,
        &cache.col_ptr,
        &cache.row_idx,
        &cache.values_u32,
    )
}

/// Borrows the dense expression format, where genes are rows and samples
/// are columns. The values are in row-major order.
pub struct ExpressionView<'a> {
    pub shape: Shape,
    pub data: &'a [f32],
    pub mode: kira_shared_sc_cache::ExprCacheMode,
}

pub fn expression(cache: &kira_shared_sc_cache::ExprBinMmap) -> ExpressionView<'_> {
    ExpressionView {
        shape: Shape::new(cache.genes as u64, cache.samples as u64),
        data: cache.values(),
        mode: cache.mode,
    }
}
