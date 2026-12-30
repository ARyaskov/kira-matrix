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

/// Borrow exact u32 counts from a features-by-cells snapshot or mapping.
pub fn shared_cache(
    cache: &kira_shared_sc_cache::SharedCacheMmap,
) -> Result<SparseView<'_, u32>, Error> {
    SparseView::new(
        Shape::new(cache.n_genes() as u64, cache.n_cells() as u64),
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
pub struct ExpressionView<'a, T = f32> {
    pub shape: Shape,
    pub data: &'a [T],
    pub mode: kira_shared_sc_cache::ExprCacheMode,
    pub transform: kira_shared_sc_cache::ExprTransform,
    pub feature_ids: Option<kira_shared_sc_cache::StringTableView<'a>>,
    pub gene_names: Option<kira_shared_sc_cache::StringTableView<'a>>,
    pub sample_names: Option<kira_shared_sc_cache::StringTableView<'a>>,
}

/// Borrow floating-point expression together with the declared transformation.
pub fn expression(cache: &kira_shared_sc_cache::ExprBinMmap) -> ExpressionView<'_> {
    ExpressionView {
        shape: Shape::new(cache.genes() as u64, cache.samples() as u64),
        data: cache.values(),
        mode: cache.mode(),
        transform: cache.transform(),
        feature_ids: cache.feature_ids(),
        gene_names: cache.gene_names(),
        sample_names: cache.sample_names(),
    }
}

/// Borrow exact integer expression counts without a floating-point conversion.
pub fn expression_counts(
    cache: &kira_shared_sc_cache::expr_bin::counts::ExprCountsMmap,
) -> ExpressionView<'_, u64> {
    ExpressionView {
        shape: Shape::new(cache.genes() as u64, cache.samples() as u64),
        data: cache.values(),
        mode: cache.mode(),
        transform: kira_shared_sc_cache::ExprTransform::RAW_COUNTS,
        feature_ids: cache.feature_ids(),
        gene_names: cache.gene_names(),
        sample_names: cache.sample_names(),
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
    masked_table_typed(text, delimiter, max_entries, crate::MatrixState::General)
}

/// Parses measured tokens directly into the requested dtype.
/// Integer-count text uses checked u64 parsing before conversion.
pub fn masked_table_typed<T: crate::ExactCast + std::str::FromStr>(
    text: &str,
    delimiter: char,
    max_entries: usize,
    state: crate::MatrixState,
) -> Result<crate::AnnotatedMatrix<T, u64>, Error> {
    use crate::{
        AnnotatedMatrix, AxisMetadata, CooMatrix, DuplicatePolicy, MatrixLayer, MatrixState,
        Numeric, ZeroPolicy,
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
                let value = if state == MatrixState::Counts {
                    let count = field
                        .parse::<u64>()
                        .map_err(|_| Error::InvalidValue("invalid integer count token"))?;
                    T::from_numeric(Numeric::Integer(i128::from(count)))?
                } else {
                    field
                        .parse::<T>()
                        .map_err(|_| Error::InvalidValue("invalid dense measurement"))?
                };
                if !value.is_zero() {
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
        MatrixLayer::new(matrix, state, None)?,
        AxisMetadata::new(cells, Default::default())?,
        AxisMetadata::new(features, Default::default())?,
        Some(mask),
    )
}

/// Normalize each modality independently within each cell, preserving feature order.
pub fn normalize_modalities<T: crate::ExactFloat>(
    matrix: SparseView<'_, T>,
    feature_types: &[String],
    target: f64,
) -> Result<crate::SparseMatrix<f64>, Error> {
    if matrix.layout() != Layout::Csc
        || matrix.shape().rows != feature_types.len() as u64
        || !target.is_finite()
        || target <= 0.0
    {
        return Err(Error::InvalidValue(
            "invalid modality normalization request",
        ));
    }
    let mut dictionary = std::collections::HashMap::new();
    let mut groups = crate::capacity(feature_types.len())?;
    for name in feature_types {
        if name.trim().is_empty() {
            return Err(Error::InvalidValue("empty modality"));
        }
        let next = dictionary.len();
        groups.push(*dictionary.entry(name).or_insert(next));
    }
    let mut sums = crate::filled(dictionary.len(), 0.0_f64)?;
    let mut values = crate::capacity(matrix.nnz())?;
    for pair in matrix.indptr().windows(2) {
        let start = pair[0] as usize;
        let end = pair[1] as usize;
        let rows = &matrix.indices()[start..end];
        for (&row, &value) in rows.iter().zip(&matrix.data()[start..end]) {
            let x = value.exact_f64()?;
            if x < 0.0 {
                return Err(Error::InvalidValue("negative counts"));
            }
            let group = groups[row as usize];
            sums[group] = crate::Value::add(sums[group], x)?;
            values.push(x);
        }
        for (&row, x) in rows.iter().zip(&mut values[start..end]) {
            let sum = sums[groups[row as usize]];
            if sum > 0.0 {
                *x = (*x / sum) * target;
            }
        }
        for &row in rows {
            sums[groups[row as usize]] = 0.0;
        }
    }
    crate::SparseMatrix::new(
        matrix.shape(),
        Layout::Csc,
        matrix.indptr().to_vec(),
        matrix.indices().to_vec(),
        values,
    )
}

mod bundle;
pub use bundle::{AssignmentUnit, CountBundle, CountingUnit};

/// Keep stable IDs as keys even when multiple features share the same symbol.
pub fn scio_features(metadata: &kira_scio::InputMetadata) -> Result<crate::AxisMetadata, Error> {
    let text =
        |items: &[String]| crate::MetadataColumn::Text(items.iter().cloned().map(Some).collect());
    let mut fields = std::collections::BTreeMap::new();
    fields.insert("symbol".into(), text(&metadata.gene_symbols));
    if let Some(types) = &metadata.feature_types {
        fields.insert("feature_types".into(), text(types));
    }
    crate::AxisMetadata::new(metadata.gene_ids.clone(), fields)
}
