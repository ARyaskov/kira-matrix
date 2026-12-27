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

/// Import an unquoted, feature-major TSV or CSV with a labelled corner.
/// Missing measurements are retained separately, including omitted trailing fields.
/// The returned matrix is observations by features. Use the general reader
/// instead for quoted fields, gzip or BD-specific dialects.
pub fn masked_table(
    text: &str,
    delimiter: char,
    max_entries: usize,
) -> Result<crate::AnnotatedMatrix<f64, u64>, Error> {
    use crate::{
        AnnotatedMatrix, AxisMetadata, CooMatrix, DuplicatePolicy, MatrixLayer, MatrixState,
        ZeroPolicy,
    };
    if !matches!(delimiter, '\t' | ',') || text.contains('"') {
        return Err(Error::InvalidStructure("expected plain TSV or CSV"));
    }
    let mut lines = text.lines();
    let header = lines
        .next()
        .ok_or(Error::InvalidStructure("missing header"))?;
    let cells: Vec<_> = header
        .split(delimiter)
        .skip(1)
        .map(|s| s.trim().to_owned())
        .collect();
    if cells.is_empty() {
        return Err(Error::InvalidStructure("expected observation columns"));
    }
    let mut features = Vec::new();
    let mut values = Vec::new();
    let mut missing = Vec::new();
    for line in lines {
        if features.len() >= max_entries / cells.len() {
            return Err(Error::LimitExceeded("dense measurements"));
        }
        let mut fields = line.split(delimiter);
        let col = features.len() as u64;
        features.push(fields.next().unwrap_or_default().trim().to_owned());
        for row in 0..cells.len() as u64 {
            let field = fields.next().unwrap_or_default().trim();
            if field.is_empty() {
                missing.push((row, col, true));
            } else {
                let value = field
                    .parse::<f64>()
                    .map_err(|_| Error::InvalidValue("invalid dense measurement"))?;
                if value != 0.0 {
                    values.push((row, col, value));
                }
            }
        }
        if fields.next().is_some() {
            return Err(Error::InvalidStructure("too many fields"));
        }
    }
    let shape = Shape::new(cells.len() as u64, features.len() as u64);
    let matrix = CooMatrix::new(shape, values)?.compress(
        Layout::Csr,
        DuplicatePolicy::Reject,
        ZeroPolicy::Drop,
    )?;
    let mask = CooMatrix::new(shape, missing)?.compress(
        Layout::Csr,
        DuplicatePolicy::Reject,
        ZeroPolicy::Drop,
    )?;
    AnnotatedMatrix::new(
        MatrixLayer {
            matrix,
            state: MatrixState::General,
            provenance: None,
        },
        AxisMetadata::new(cells, Default::default())?,
        AxisMetadata::new(features, Default::default())?,
        Some(mask),
    )
}
