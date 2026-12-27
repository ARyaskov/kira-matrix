//! Term-frequency and inverse-document-frequency transformations.

use crate::{
    Error, ExactFloat, Index, MatrixOperator, Shape, SparseMatrix, SparseView, Value, capacity,
    filled,
    operator::{panel_shape, validate_output},
};

/// Controls the weighting formula for an observations-by-features matrix.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum TfidfProfile {
    /// Smoothed IDF based on the number of observations detecting a feature.
    #[default]
    KiraNative,
    /// Signac method 1 with inferred IDF.
    Signac1,
    /// Signac method 2 with inferred IDF.
    Signac2,
    /// Signac method 3 with inferred IDF.
    Signac3,
}

struct TfidfWeights {
    row_sums: Vec<f64>,
    idf: Vec<f64>,
    scale: f64,
    profile: TfidfProfile,
}

impl TfidfWeights {
    fn new<T: ExactFloat, I: Index, P: Index>(
        matrix: SparseView<'_, T, I, P>,
        scale: f64,
        profile: TfidfProfile,
    ) -> Result<Self, Error> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(Error::InvalidValue(
                "TF-IDF scale must be finite and positive",
            ));
        }
        let shape = matrix.shape();
        let rows = usize::try_from(shape.rows).map_err(|_| Error::Overflow("TF-IDF rows"))?;
        let cols = usize::try_from(shape.cols).map_err(|_| Error::Overflow("TF-IDF columns"))?;
        let mut row_sums = filled(rows, 0.0_f64)?;
        let mut idf = filled(cols, 0.0_f64)?;
        for (row, col, value) in matrix.entries() {
            let value = value.exact_f64()?;
            if value < 0.0 {
                return Err(Error::InvalidValue("TF-IDF requires nonnegative values"));
            }
            let total = &mut row_sums[row as usize];
            *total = total.add(value)?;
            let feature = &mut idf[col as usize];
            match profile {
                TfidfProfile::KiraNative => *feature += f64::from(value > 0.0),
                _ => *feature = feature.add(value)?,
            }
        }
        let observations = rows as f64;
        for value in &mut idf {
            *value = match profile {
                TfidfProfile::KiraNative => 1.0 + ((1.0 + observations) / (1.0 + *value)).ln(),
                _ if *value == 0.0 => 0.0,
                TfidfProfile::Signac1 => observations / *value,
                TfidfProfile::Signac2 | TfidfProfile::Signac3 => (observations / *value).ln_1p(),
            };
        }
        Ok(Self {
            row_sums,
            idf,
            scale,
            profile,
        })
    }

    fn weight(&self, row: u64, col: u64, value: f64) -> Result<f64, Error> {
        if value == 0.0 {
            return Ok(0.0);
        }
        let tf = value / self.row_sums[row as usize];
        let idf = self.idf[col as usize];
        let weighted = match self.profile {
            TfidfProfile::KiraNative => (tf * idf) * self.scale,
            TfidfProfile::Signac1 => ((tf * idf) * self.scale).ln_1p(),
            TfidfProfile::Signac2 => tf * idf,
            TfidfProfile::Signac3 => (tf * self.scale).ln_1p() * idf,
        };
        if !weighted.is_finite() {
            return Err(Error::Overflow("TF-IDF weight"));
        }
        Ok(weighted)
    }
}

/// Transforms finite, nonnegative input with observations on rows.
/// Empty observations and undetected features remain zero.
pub fn tfidf<T: ExactFloat, I: Index, P: Index>(
    matrix: SparseView<'_, T, I, P>,
    scale: f64,
    profile: TfidfProfile,
) -> Result<SparseMatrix<f64, u64>, Error> {
    let weights = TfidfWeights::new(matrix, scale, profile)?;
    let mut offsets = capacity(matrix.indptr().len())?;
    let mut indices = capacity(matrix.nnz())?;
    let mut transformed = capacity(matrix.nnz())?;
    offsets.push(0_u64);
    for major in 0..matrix.indptr().len() - 1 {
        let (minor, values) = matrix.segment(major).expect("validated compressed segment");
        for (&minor, &value) in minor.iter().zip(values) {
            let minor = minor.to_u64();
            let (row, col) = matrix.layout().order(major as u64, minor);
            let weighted = weights.weight(row, col, value.exact_f64()?)?;
            if weighted != 0.0 {
                indices.push(minor);
                transformed.push(weighted);
            }
        }
        offsets.push(transformed.len() as u64);
    }
    SparseMatrix::new(
        matrix.shape(),
        matrix.layout(),
        offsets,
        indices,
        transformed,
    )
}

/// A borrowed TF-IDF matrix that retains only the axis totals and weights.
/// Forward and adjoint products apply the formula to each stored coordinate.
pub struct TfidfOperator<'a, T, I = u32, P = u64> {
    matrix: SparseView<'a, T, I, P>,
    weights: TfidfWeights,
}

impl<'a, T: ExactFloat, I: Index, P: Index> TfidfOperator<'a, T, I, P> {
    pub fn new(
        matrix: SparseView<'a, T, I, P>,
        scale: f64,
        profile: TfidfProfile,
    ) -> Result<Self, Error> {
        let weights = TfidfWeights::new(matrix, scale, profile)?;
        Ok(Self { matrix, weights })
    }
}

fn axis_bytes(shape: Shape) -> Result<usize, Error> {
    shape
        .rows
        .checked_add(shape.cols)
        .and_then(|axes| usize::try_from(axes).ok())
        .and_then(|count| count.checked_mul(size_of::<f64>()))
        .ok_or(Error::Overflow("TF-IDF axis buffers"))
}

impl<T: ExactFloat, I: Index, P: Index> MatrixOperator for TfidfOperator<'_, T, I, P> {
    fn shape(&self) -> Shape {
        self.matrix.shape()
    }

    fn workspace_bytes(&self, _width: usize) -> Result<usize, Error> {
        axis_bytes(self.matrix.shape())
    }

    fn apply(
        &self,
        transpose: bool,
        width: usize,
        input: &[f64],
        output: &mut [f64],
    ) -> Result<(), Error> {
        panel_shape(self.shape(), transpose, width, input, output)?;
        output.fill(0.0);
        if width == 0 {
            return Ok(());
        }
        let kernel = kira_matrix_core::support::RowKernel::new()?;
        for (row, col, value) in self.matrix.entries() {
            let weight = self.weights.weight(row, col, value.exact_f64()?)?;
            if weight == 0.0 {
                continue;
            }
            let (target, source) = if transpose { (col, row) } else { (row, col) };
            let source = source as usize * width;
            let target = target as usize * width;
            kernel.add_scaled(
                &mut output[target..target + width],
                &input[source..source + width],
                weight,
            );
        }
        validate_output(output)
    }
}

/// Computes uncentered SVD of the weighted matrix without allocating its values.
#[cfg(feature = "linalg")]
pub fn lsi<T: ExactFloat, I: Index, P: Index>(
    matrix: SparseView<'_, T, I, P>,
    scale: f64,
    profile: TfidfProfile,
    options: crate::SvdOptions,
) -> Result<crate::TruncatedSvd, crate::PcaError> {
    if axis_bytes(matrix.shape())? > options.memory_bytes {
        return Err(Error::LimitExceeded("TF-IDF axis buffers").into());
    }
    let operator = TfidfOperator::new(matrix, scale, profile)?;
    crate::truncated_svd(&operator, options)
}
