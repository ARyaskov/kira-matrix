//! Canonical in-memory representation.
//!
//! `col_ptr: Vec<u64>` and `row_idx: Vec<u32>` match the on-disk
//! `kira-shared-sc-cache` layout. Cast to `usize` for `sprs::CsMat`.
//!
//! Canonical form: within every column the row indices are strictly
//! increasing (sorted, no duplicate coordinates) and stored values are
//! finite and nonzero.

use kira_matrix_core::{CooMatrix, Layout, Shape, SparseMatrix, SparseView, ZeroPolicy};

use crate::error::{ErrorCode, ScioError, ScioResult};

/// Canonical CSC storage with one column per cell and one row per gene.
///
/// The arrays are shared as immutable slices. To import owned arrays, use
/// [`Self::try_from_csc`].
///
/// ```compile_fail,E0594
/// use kira_scio::SoaCscMatrix;
///
/// let matrix = SoaCscMatrix::try_from_csc(1, 1, vec![0, 1], vec![0], vec![2.0]).unwrap();
/// matrix.col_ptr()[0] = 1;
/// ```
#[derive(Debug, Clone)]
pub struct SoaCscMatrix {
    storage: SparseMatrix<f32>,
}

impl SoaCscMatrix {
    /// Imports owned CSC arrays without copying or changing their contents.
    ///
    /// The offsets must start at zero, be nondecreasing, and contain exactly
    /// one entry per cell plus a final offset equal to the number of values.
    /// Row indices must be in range and strictly increasing in each column.
    /// Every row index must have one finite, nonzero value.
    pub fn try_from_csc(
        n_cells: usize,
        n_genes: usize,
        col_ptr: Vec<u64>,
        row_idx: Vec<u32>,
        values: Vec<f32>,
    ) -> ScioResult<Self> {
        Self::check_dims(n_cells, n_genes)?;
        let validation = |message| ScioError::new(ErrorCode::ValidationError, message);
        if col_ptr.len() != n_cells + 1 {
            return Err(validation("col_ptr length must be n_cells + 1"));
        }
        if row_idx.len() != values.len() {
            return Err(validation("row_idx and values length mismatch"));
        }
        if col_ptr.first().copied() != Some(0) {
            return Err(validation("col_ptr must start at 0"));
        }
        if usize::try_from(col_ptr[n_cells]).ok() != Some(row_idx.len()) {
            return Err(validation("col_ptr tail does not match nnz"));
        }
        if values.contains(&0.0) {
            return Err(validation("CSC values must be finite and nonzero"));
        }
        let storage = SparseMatrix::new(
            Shape::new(n_genes as u64, n_cells as u64),
            Layout::Csc,
            col_ptr,
            row_idx,
            values,
        )
        .map_err(|error| match error {
            kira_matrix_core::Error::InvalidValue(_) => {
                validation("CSC values must be finite and nonzero")
            }
            error => ScioError::new(ErrorCode::ValidationError, error.to_string()),
        })?;
        Ok(Self { storage })
    }

    /// Borrows the validated CSC arrays without copying or rescanning them.
    /// Rows are genes and columns are cells.
    pub fn view(&self) -> SparseView<'_, f32> {
        self.storage.view()
    }

    /// Number of cell columns, including empty columns.
    pub fn n_cells(&self) -> usize {
        self.view().shape().cols as usize
    }

    /// Number of gene rows, including empty rows.
    pub fn n_genes(&self) -> usize {
        self.view().shape().rows as usize
    }

    /// Offsets into the row and value arrays, including one final offset.
    pub fn col_ptr(&self) -> &[u64] {
        self.view().indptr()
    }

    /// Zero-based gene indices in CSC storage order.
    pub fn row_idx(&self) -> &[u32] {
        self.view().indices()
    }

    /// Stored values in the same order as the row indices.
    pub fn values(&self) -> &[f32] {
        self.view().data()
    }

    /// Explicitly recheck all storage and single-cell invariants on request.
    pub fn validate(&self) -> ScioResult<()> {
        Self::check_dims(self.n_cells(), self.n_genes())?;
        SparseView::new(
            self.view().shape(),
            Layout::Csc,
            self.col_ptr(),
            self.row_idx(),
            self.values(),
        )?;
        if self.values().contains(&0.0) {
            return Err(ScioError::new(
                ErrorCode::ValidationError,
                "CSC values must be finite and nonzero",
            ));
        }
        Ok(())
    }

    /// Rejects shapes whose indices cannot be represented by the `u32`
    /// triplet/row-index layout.
    pub fn check_dims(n_cells: usize, n_genes: usize) -> ScioResult<()> {
        if n_cells.checked_add(1).is_none()
            || n_cells > u32::MAX as usize
            || n_genes > u32::MAX as usize
        {
            return Err(ScioError::new(
                ErrorCode::ValidationError,
                format!("shape {n_cells}x{n_genes} exceeds the u32 index range"),
            ));
        }
        Ok(())
    }

    /// Returns a copy that keeps only the genes (rows) flagged in `keep`,
    /// renumbering the surviving rows in order. `keep.len()` must equal
    /// `n_genes`. Canonical form is preserved.
    pub fn retain_genes(&self, keep: &[bool]) -> ScioResult<Self> {
        if keep.len() != self.n_genes() {
            return Err(ScioError::new(
                ErrorCode::ValidationError,
                format!(
                    "retain_genes mask has {} entries, expected {}",
                    keep.len(),
                    self.n_genes()
                ),
            ));
        }
        let mut new_index: Vec<u32> = vec![u32::MAX; self.n_genes()];
        let mut next = 0u32;
        for (i, &k) in keep.iter().enumerate() {
            if k {
                new_index[i] = next;
                next += 1;
            }
        }
        let mut col_ptr: Vec<u64> = Vec::with_capacity(self.n_cells() + 1);
        let mut row_idx: Vec<u32> = Vec::with_capacity(self.row_idx().len());
        let mut values: Vec<f32> = Vec::with_capacity(self.values().len());
        col_ptr.push(0);
        for w in self.col_ptr().windows(2) {
            for k in w[0] as usize..w[1] as usize {
                let mapped = new_index[self.row_idx()[k] as usize];
                if mapped != u32::MAX {
                    row_idx.push(mapped);
                    values.push(self.values()[k]);
                }
            }
            col_ptr.push(row_idx.len() as u64);
        }
        Self::try_from_csc(self.n_cells(), next as usize, col_ptr, row_idx, values)
    }

    /// Builds a canonical CSC matrix from `(cell, gene, value)` triplets,
    /// checking every coordinate against the shape first.
    ///
    /// Duplicate coordinates are summed (Matrix Market / SciPy convention)
    /// and entries whose value is exactly zero after merging are dropped.
    /// Returns the matrix and the number of merged duplicate entries.
    pub fn try_from_triplets(
        n_cells: usize,
        n_genes: usize,
        triplets: Vec<(u32, u32, f32)>,
    ) -> ScioResult<(Self, usize)> {
        let mut report = IngestReport::default();
        let matrix = Self::from_triplets(n_cells, n_genes, triplets, true, &mut report)?;
        Ok((matrix, report.merged_duplicates))
    }

    /// Builds a canonical CSC matrix from `(col, row, value)` triplets.
    ///
    /// Duplicate coordinates are summed (Matrix Market / SciPy convention) and
    /// entries whose value is exactly zero after merging are dropped.
    pub(crate) fn from_triplets(
        n_cells: usize,
        n_genes: usize,
        mut triplets: Vec<(u32, u32, f32)>,
        strict: bool,
        report: &mut IngestReport,
    ) -> ScioResult<Self> {
        Self::check_dims(n_cells, n_genes)?;
        // Public triplets use (cell, gene); the numerical core takes (row, column).
        for (cell, gene, _) in &mut triplets {
            std::mem::swap(cell, gene);
        }
        let coo = CooMatrix::new(Shape::new(n_genes as u64, n_cells as u64), triplets)?;
        let storage = coo.compress_with(Layout::Csc, ZeroPolicy::Drop, |group| {
            let (gene, cell, mut sum) = group[0];
            report.merged_duplicates += group.len() - 1;
            for &(_, _, value) in &group[1..] {
                sum += value;
            }
            if sum.is_finite() {
                Ok(sum)
            } else {
                recover_non_finite_sum(
                    group.iter().map(|entry| entry.2),
                    cell as usize,
                    gene,
                    strict,
                    report,
                )
            }
        })?;
        Ok(Self { storage })
    }
}

/// Retry a non-finite coordinate sum in a wider accumulator, preserving
/// input order. Zero signals a cancelled or dropped coordinate.
pub(crate) fn recover_non_finite_sum(
    values: impl Iterator<Item = f32>,
    cell: usize,
    gene: u32,
    strict: bool,
    report: &mut IngestReport,
) -> ScioResult<f32> {
    let value = values.map(f64::from).sum::<f64>() as f32;
    if value.is_finite() {
        return Ok(value);
    }
    if strict {
        return Err(ScioError::new(
            ErrorCode::ValidationError,
            format!("non-finite sum at cell {cell}, gene {gene}"),
        ));
    }
    report.dropped_non_finite_sums += 1;
    Ok(0.0)
}

/// Whole-matrix summary computed over stored (non-zero) entries.
#[derive(Debug, Clone, Default)]
pub struct MatrixStats {
    pub nnz: usize,
    pub total_counts: f64,
    /// Minimum over stored entries; 0 when the matrix is empty.
    pub min_count: f32,
    /// Maximum over stored entries; 0 when the matrix is empty.
    pub max_count: f32,
    /// `1 - nnz / (n_cells * n_genes)`; 1 for an empty shape.
    pub sparsity: f64,
    /// Every stored value is a whole number. Raw UMI/read counts are; a
    /// `false` here means the matrix was normalized, scaled or otherwise
    /// transformed upstream and must not be treated as counts.
    pub is_integer: bool,
    /// At least one stored value is negative (scaled/centered data).
    pub has_negative: bool,
}

impl MatrixStats {
    pub fn from_matrix(matrix: &SoaCscMatrix) -> Self {
        #[cfg(test)]
        qc_calls::STATS.with(|calls| calls.set(calls.get() + 1));
        let nnz = matrix.values().len();
        let mut total = 0f64;
        let mut min = f32::MAX;
        let mut max = f32::MIN;
        let mut is_integer = true;
        for &v in matrix.values() {
            total += f64::from(v);
            min = min.min(v);
            max = max.max(v);
            is_integer &= v.fract() == 0.0;
        }
        let denom = (matrix.n_cells() as u64).saturating_mul(matrix.n_genes() as u64);
        let sparsity = if denom == 0 {
            1.0
        } else {
            1.0 - (nnz as f64 / denom as f64)
        };
        Self {
            nnz,
            total_counts: total,
            min_count: if nnz > 0 { min } else { 0.0 },
            max_count: if nnz > 0 { max } else { 0.0 },
            sparsity,
            is_integer,
            has_negative: nnz > 0 && min < 0.0,
        }
    }
}

/// Number of highest-count features used for [`Marginals::cell_top_fraction`].
pub const TOP_FEATURES: usize = 50;

/// Per-cell and per-gene marginals: the first-pass QC covariates every
/// single-cell workflow derives before any biology-specific step (library
/// size, detected features, concentration in top features; per-gene
/// detection). Computed over stored entries of the canonical matrix.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Marginals {
    /// Sum of stored values per cell (library size / count depth).
    pub cell_total_counts: Vec<f64>,
    /// Number of stored (non-zero) features per cell.
    pub cell_n_features: Vec<u32>,
    /// Fraction of each cell's total held by its [`TOP_FEATURES`] largest
    /// entries; 0 for an empty cell. Only meaningful for non-negative data.
    pub cell_top_fraction: Vec<f32>,
    /// Sum of stored values per gene.
    pub gene_total_counts: Vec<f64>,
    /// Number of cells in which each gene has a stored entry.
    pub gene_n_cells: Vec<u32>,
}

impl Marginals {
    pub fn from_matrix(matrix: &SoaCscMatrix) -> Self {
        #[cfg(test)]
        qc_calls::MARGINALS.with(|calls| calls.set(calls.get() + 1));
        let n_cells = matrix.n_cells();
        let mut cell_total_counts = Vec::with_capacity(n_cells);
        let mut cell_n_features = Vec::with_capacity(n_cells);
        let mut cell_top_fraction = Vec::with_capacity(n_cells);
        let mut gene_total_counts = vec![0f64; matrix.n_genes()];
        let mut gene_n_cells = vec![0u32; matrix.n_genes()];
        let mut scratch: Vec<f32> = Vec::new();

        for w in matrix.col_ptr().windows(2) {
            let (start, end) = (w[0] as usize, w[1] as usize);
            let rows = &matrix.row_idx()[start..end];
            let vals = &matrix.values()[start..end];
            let mut total = 0f64;
            for (&r, &v) in rows.iter().zip(vals) {
                total += f64::from(v);
                gene_total_counts[r as usize] += f64::from(v);
                gene_n_cells[r as usize] += 1;
            }
            cell_total_counts.push(total);
            cell_n_features.push(vals.len() as u32);
            cell_top_fraction.push(top_fraction(vals, total, &mut scratch));
        }

        Self {
            cell_total_counts,
            cell_n_features,
            cell_top_fraction,
            gene_total_counts,
            gene_n_cells,
        }
    }

    /// Fraction of each cell's total held by the genes flagged in `mask`
    /// (for example mitochondrial or ribosomal genes selected by the caller
    /// from the symbols). 0 for an empty cell. `mask.len()` must equal
    /// `n_genes`.
    pub fn fraction_in_gene_set(matrix: &SoaCscMatrix, mask: &[bool]) -> ScioResult<Vec<f32>> {
        if mask.len() != matrix.n_genes() {
            return Err(ScioError::new(
                ErrorCode::ValidationError,
                format!(
                    "gene mask has {} entries, expected {}",
                    mask.len(),
                    matrix.n_genes()
                ),
            ));
        }
        let mut out = Vec::with_capacity(matrix.n_cells());
        for w in matrix.col_ptr().windows(2) {
            let (start, end) = (w[0] as usize, w[1] as usize);
            let mut total = 0f64;
            let mut in_set = 0f64;
            for (&r, &v) in matrix.row_idx()[start..end]
                .iter()
                .zip(&matrix.values()[start..end])
            {
                total += f64::from(v);
                if mask[r as usize] {
                    in_set += f64::from(v);
                }
            }
            out.push(if total == 0.0 {
                0.0
            } else {
                (in_set / total) as f32
            });
        }
        Ok(out)
    }
}

fn top_fraction(vals: &[f32], total: f64, scratch: &mut Vec<f32>) -> f32 {
    if total == 0.0 || vals.is_empty() {
        return 0.0;
    }
    if vals.len() <= TOP_FEATURES {
        return 1.0;
    }
    scratch.clear();
    scratch.extend_from_slice(vals);
    // Partition so the TOP_FEATURES largest values sit at the tail.
    let pivot = scratch.len() - TOP_FEATURES;
    scratch.select_nth_unstable_by(pivot, |a, b| a.total_cmp(b));
    let top: f64 = scratch[pivot..].iter().map(|&v| f64::from(v)).sum();
    (top / total) as f32
}

/// A declared-versus-observed count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CountMismatch {
    pub expected: usize,
    pub found: usize,
}

/// Everything a reader had to drop, merge or synthesize to produce the
/// canonical matrix.
///
/// The rules are the same for every format:
///
/// * **Lossy repairs** (`dropped_*`, `entry_count_mismatch`, `relabeled_*`,
///   `invalid_feature_types`) are errors in strict mode and are recorded in lenient mode.
/// * **Lossless normalizations** (`merged_duplicates`, `explicit_zeros`,
///   `duplicate_*` labels, `bom_stripped`) are recorded in both modes.
/// * Structural corruption (inconsistent index arrays, unreadable headers)
///   is always an error.
///
/// In strict mode every `dropped_*` counter and every mismatch is therefore
/// zero / `None`; the report is still worth persisting alongside the data
/// for provenance.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct IngestReport {
    /// Entries whose coordinate lies outside the declared shape.
    pub dropped_out_of_range: usize,
    /// Entries whose value is NaN or infinite.
    pub dropped_non_finite: usize,
    /// Coordinates dropped after their duplicate sum could not fit in a finite f32.
    pub dropped_non_finite_sums: usize,
    /// Explicitly stored zeros in a sparse input; never stored in the
    /// canonical matrix. Always 0 for dense inputs.
    pub explicit_zeros: usize,
    /// Duplicate coordinates that were summed into one entry.
    pub merged_duplicates: usize,
    /// Gene ids seen more than once; each occurrence keeps its own row.
    pub duplicate_gene_ids: Vec<String>,
    /// Barcodes seen more than once; each occurrence keeps its own column.
    pub duplicate_barcodes: Vec<String>,
    /// Gene label vector length disagreed with the matrix and was resized
    /// with synthesized labels.
    pub relabeled_genes: Option<CountMismatch>,
    /// The gene symbol vector was resized to the matrix's gene axis.
    pub relabeled_gene_symbols: Option<CountMismatch>,
    /// Barcode vector length disagreed with the matrix and was resized with
    /// synthesized labels.
    pub relabeled_barcodes: Option<CountMismatch>,
    /// Matrix Market header entry count disagreed with the entries found.
    pub entry_count_mismatch: Option<CountMismatch>,
    /// A UTF-8 byte order mark was removed from at least one text input.
    pub bom_stripped: bool,
    /// The matrix was stored cells x genes and was transposed to the
    /// canonical genes x cells orientation because the feature and barcode
    /// label counts matched the swapped dimensions.
    pub transposed: bool,
    /// Features removed by the caller's [`crate::FeatureTypeFilter`]. This is
    /// a requested selection, not a repair, so it affects neither
    /// [`Self::is_lossless`] nor [`Self::is_clean`].
    pub excluded_features: usize,
    /// Why a declared feature type column was discarded in lenient mode.
    pub invalid_feature_types: Option<String>,
    /// A feature type filter was requested but no usable column was available.
    /// When set, `invalid_feature_types` is `None` for an undeclared column.
    pub feature_type_filter_skipped: bool,
}

impl IngestReport {
    /// True when nothing was dropped or synthesized; label duplicates,
    /// merged coordinates, explicit zeros and a BOM do not count as loss.
    pub fn is_lossless(&self) -> bool {
        self.dropped_out_of_range == 0
            && self.dropped_non_finite == 0
            && self.dropped_non_finite_sums == 0
            && self.relabeled_genes.is_none()
            && self.relabeled_gene_symbols.is_none()
            && self.relabeled_barcodes.is_none()
            && self.entry_count_mismatch.is_none()
            && self.invalid_feature_types.is_none()
    }

    /// True when the report has nothing to say at all.
    pub fn is_clean(&self) -> bool {
        self.is_lossless()
            && self.explicit_zeros == 0
            && self.merged_duplicates == 0
            && self.duplicate_gene_ids.is_empty()
            && self.duplicate_barcodes.is_empty()
            && !self.bom_stripped
            && !self.transposed
            && !self.feature_type_filter_skipped
    }
}

/// Whether a matrix holds every droplet/bead or only called cells.
///
/// Empty-droplet detection and ambient-RNA correction need the raw matrix;
/// most downstream steps expect the filtered one. Inferred from Cell Ranger
/// and BD Rhapsody naming (`raw_feature_bc_matrix`, `filtered_...`,
/// `_Unfiltered_`), `Unknown` otherwise.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum MatrixKind {
    #[default]
    Unknown,
    /// All barcodes, before cell calling.
    Raw,
    /// Barcodes that passed cell calling.
    Filtered,
}

impl MatrixKind {
    /// Infers the kind from any path component (directory or file name).
    pub fn from_path(path: &std::path::Path) -> Self {
        for comp in path.components().rev() {
            let name = comp.as_os_str().to_string_lossy().to_ascii_lowercase();
            if name.contains("unfiltered")
                || name.contains("raw_feature_bc_matrix")
                || name.contains("raw_gene_bc_matrices")
            {
                return Self::Raw;
            }
            if name.contains("filtered_feature_bc_matrix")
                || name.contains("filtered_gene_bc_matrices")
                || name.contains("filtered")
            {
                return Self::Filtered;
            }
        }
        Self::Unknown
    }
}

/// Where the data came from and which dialect of the format it used;
/// meant to be persisted next to the canonical matrix.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Provenance {
    /// The file the matrix was actually read from (after directory
    /// resolution), e.g. `.../matrix.mtx.gz` or `.../Sample_DBEC_MolsPerCell.csv`.
    pub source_path: std::path::PathBuf,
    /// Format dialect: `mtx-v3` / `mtx-v2` / `mtx`, `bd-molspercell-dbec` /
    /// `bd-molspercell-rsec` / `bd-molspercell` / `bd-raw-counts`,
    /// `dense-gene-major` / `dense-cell-major`, `anndata-<encoding-version>`
    /// / `anndata-legacy`, `cellranger-h5-v3` / `cellranger-h5-v2`.
    pub dialect: String,
    /// Prefix of a prefixed MEX triplet (`<prefix>_matrix.mtx`).
    pub dataset_prefix: Option<String>,
    /// Raw (all droplets) or filtered (called cells), when the naming says.
    pub matrix_kind: MatrixKind,
    /// Matrix read from an AnnData file: `X`, `raw/X` or `layers/<name>`.
    pub matrix_source: Option<String>,
}

#[derive(Debug, Clone)]
pub struct InputMetadata {
    pub format: String,
    pub n_cells: usize,
    pub n_genes: usize,
    pub gene_ids: Vec<String>,
    pub gene_symbols: Vec<String>,
    pub barcodes: Vec<String>,
    pub stats: MatrixStats,
    /// Per-cell and per-gene marginals of the canonical matrix.
    pub marginals: Marginals,
    /// Per-feature modality as declared by the source (10x `features.tsv`
    /// third column, anndata `var/feature_types`), e.g. `Gene Expression`,
    /// `Antibody Capture`. `None` when the source carries no such column.
    pub feature_types: Option<Vec<String>>,
    /// What the reader tolerated or repaired; see [`IngestReport`].
    pub report: IngestReport,
    /// Source file, dialect and raw/filtered kind; see [`Provenance`].
    pub provenance: Provenance,
}

/// Cheap probe of an input's dimensions, read from headers and label files
/// without parsing matrix entries. Feature types are carried so the
/// modality filter can be applied to the gene count.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct ShapeProbe {
    pub n_cells: usize,
    pub n_genes: usize,
    pub feature_types: Option<Vec<String>>,
}

#[derive(Debug, Clone)]
pub struct CanonicalData {
    pub metadata: InputMetadata,
    pub matrix: SoaCscMatrix,
}

#[cfg(test)]
pub(crate) mod qc_calls {
    use std::cell::Cell;

    thread_local! {
        pub(crate) static STATS: Cell<usize> = const { Cell::new(0) };
        pub(crate) static MARGINALS: Cell<usize> = const { Cell::new(0) };
    }

    pub(crate) fn counts() -> (usize, usize) {
        (STATS.with(Cell::get), MARGINALS.with(Cell::get))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix(cells: usize, genes: usize, triplets: Vec<(u32, u32, f32)>) -> (SoaCscMatrix, usize) {
        SoaCscMatrix::try_from_triplets(cells, genes, triplets).unwrap()
    }

    #[test]
    fn from_triplets_sums_duplicates_and_sorts_rows() {
        let (m, merged) = matrix(
            2,
            3,
            vec![(1, 2, 1.0), (0, 1, 2.0), (0, 1, 3.0), (0, 0, 4.0)],
        );
        assert_eq!(merged, 1);
        assert_eq!(m.col_ptr(), [0, 2, 3]);
        assert_eq!(m.row_idx(), [0, 1, 2]);
        assert_eq!(m.values(), [4.0, 5.0, 1.0]);
        m.validate().unwrap();
    }

    #[test]
    fn from_triplets_drops_entries_that_cancel_to_zero() {
        let (m, merged) = matrix(1, 1, vec![(0, 0, 2.0), (0, 0, -2.0)]);
        assert_eq!(merged, 1);
        assert!(m.values().is_empty());
        assert_eq!(m.col_ptr(), [0, 0]);
        m.validate().unwrap();
    }

    #[test]
    fn from_triplets_handles_empty_and_trailing_empty_columns() {
        let (m, _) = matrix(3, 2, vec![(0, 1, 1.0)]);
        assert_eq!(m.col_ptr(), [0, 1, 1, 1]);
        m.validate().unwrap();
        let (e, _) = matrix(0, 0, vec![]);
        assert_eq!(e.col_ptr(), [0]);
        e.validate().unwrap();
    }

    #[test]
    fn retain_genes_renumbers_rows_and_keeps_canonical_form() {
        // 2 cells x 4 genes; keep genes 1 and 3.
        let (m, _) = matrix(
            2,
            4,
            vec![
                (0, 0, 1.0),
                (0, 1, 2.0),
                (0, 3, 3.0),
                (1, 2, 4.0),
                (1, 3, 5.0),
            ],
        );
        let r = m.retain_genes(&[false, true, false, true]).unwrap();
        assert_eq!(r.n_genes(), 2);
        assert_eq!(r.n_cells(), 2);
        assert_eq!(r.col_ptr(), [0, 2, 3]);
        assert_eq!(r.row_idx(), [0, 1, 1]);
        assert_eq!(r.values(), [2.0, 3.0, 5.0]);
        r.validate().unwrap();

        let none = m.retain_genes(&[false; 4]).unwrap();
        assert_eq!(none.n_genes(), 0);
        assert_eq!(none.col_ptr(), [0, 0, 0]);
        none.validate().unwrap();

        assert!(m.retain_genes(&[true; 3]).is_err());
    }

    #[test]
    fn matrix_kind_from_path_components() {
        use std::path::Path;
        assert_eq!(
            MatrixKind::from_path(Path::new("/run/outs/raw_feature_bc_matrix/matrix.mtx.gz")),
            MatrixKind::Raw
        );
        assert_eq!(
            MatrixKind::from_path(Path::new("/run/outs/filtered_feature_bc_matrix.h5")),
            MatrixKind::Filtered
        );
        assert_eq!(
            MatrixKind::from_path(Path::new(
                "/bd/S_RSEC_MolsPerCell_Unfiltered_MEX/matrix.mtx"
            )),
            MatrixKind::Raw
        );
        assert_eq!(
            MatrixKind::from_path(Path::new("/data/sample.h5ad")),
            MatrixKind::Unknown
        );
    }

    #[test]
    fn report_classification() {
        let clean = IngestReport::default();
        assert!(clean.is_clean() && clean.is_lossless());
        let merged = IngestReport {
            merged_duplicates: 2,
            ..Default::default()
        };
        assert!(merged.is_lossless() && !merged.is_clean());
        let lossy = IngestReport {
            dropped_non_finite: 1,
            ..Default::default()
        };
        assert!(!lossy.is_lossless());
    }

    #[test]
    fn try_from_triplets_rejects_out_of_shape_coordinates() {
        assert!(SoaCscMatrix::try_from_triplets(2, 2, vec![(2, 0, 1.0)]).is_err());
        assert!(SoaCscMatrix::try_from_triplets(2, 2, vec![(0, 2, 1.0)]).is_err());
        let (m, merged) =
            SoaCscMatrix::try_from_triplets(2, 2, vec![(1, 1, 1.0), (1, 1, 2.0)]).unwrap();
        assert_eq!(merged, 1);
        assert_eq!(m.values(), [3.0]);
    }

    #[test]
    fn check_dims_rejects_u32_overflow() {
        SoaCscMatrix::check_dims(10, 10).unwrap();
        assert!(SoaCscMatrix::check_dims(usize::MAX, 1).is_err());
    }

    #[test]
    fn stats_from_matrix() {
        let (m, _) = matrix(2, 2, vec![(0, 0, 3.0), (1, 1, 1.0)]);
        let s = MatrixStats::from_matrix(&m);
        assert_eq!(s.nnz, 2);
        assert_eq!(s.total_counts, 4.0);
        assert_eq!(s.min_count, 1.0);
        assert_eq!(s.max_count, 3.0);
        assert_eq!(s.sparsity, 0.5);
        assert!(s.is_integer);
        assert!(!s.has_negative);
        let empty = MatrixStats::from_matrix(&matrix(0, 5, vec![]).0);
        assert_eq!(empty.sparsity, 1.0);
        assert_eq!(empty.min_count, 0.0);
        assert!(empty.is_integer);
        assert!(!empty.has_negative);
    }

    #[test]
    fn stats_flag_non_integer_and_negative_values() {
        let (m, _) = matrix(1, 2, vec![(0, 0, 1.5), (0, 1, 2.0)]);
        let s = MatrixStats::from_matrix(&m);
        assert!(!s.is_integer);
        assert!(!s.has_negative);
        let (m, _) = matrix(1, 2, vec![(0, 0, -1.0), (0, 1, 2.0)]);
        let s = MatrixStats::from_matrix(&m);
        assert!(s.is_integer);
        assert!(s.has_negative);
    }

    #[test]
    fn marginals_on_a_small_matrix() {
        // 3 cells x 3 genes; cell 2 is empty.
        let (m, _) = matrix(
            3,
            3,
            vec![(0, 0, 5.0), (0, 2, 1.0), (1, 1, 3.0), (1, 2, 2.0)],
        );
        let mg = Marginals::from_matrix(&m);
        assert_eq!(mg.cell_total_counts, vec![6.0, 5.0, 0.0]);
        assert_eq!(mg.cell_n_features, vec![2, 2, 0]);
        assert_eq!(mg.cell_top_fraction, vec![1.0, 1.0, 0.0]);
        assert_eq!(mg.gene_total_counts, vec![5.0, 3.0, 3.0]);
        assert_eq!(mg.gene_n_cells, vec![1, 1, 2]);

        let mito = Marginals::fraction_in_gene_set(&m, &[false, false, true]).unwrap();
        assert!((mito[0] - 1.0 / 6.0).abs() < 1e-6);
        assert!((mito[1] - 0.4).abs() < 1e-6);
        assert_eq!(mito[2], 0.0);
        assert!(Marginals::fraction_in_gene_set(&m, &[true; 2]).is_err());
    }

    #[test]
    fn top_fraction_uses_the_largest_entries() {
        // One cell with 60 genes: 59 ones and a single 41 -> top 50 = 41 + 49.
        let mut triplets: Vec<(u32, u32, f32)> = (0..59).map(|g| (0, g, 1.0)).collect();
        triplets.push((0, 59, 41.0));
        let (m, _) = matrix(1, 60, triplets);
        let mg = Marginals::from_matrix(&m);
        assert_eq!(mg.cell_total_counts, vec![100.0]);
        assert_eq!(mg.cell_n_features, vec![60]);
        assert!((mg.cell_top_fraction[0] - 0.90).abs() < 1e-6);
    }
}
