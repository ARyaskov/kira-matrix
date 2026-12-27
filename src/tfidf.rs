//! Term-frequency and inverse-document-frequency transformations.

use crate::{Error, ExactFloat, Index, SparseMatrix, SparseView, Value, capacity, filled};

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
