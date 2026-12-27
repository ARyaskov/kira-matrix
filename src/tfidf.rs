//! Term-frequency and inverse-document-frequency transformations.

use std::borrow::Cow;

use kira_matrix_core::support::CompensatedSum;

use crate::{
    AccumulationMode, Error, ExactFloat, Index, MatrixOperator, Shape, SparseMatrix, SparseView,
    capacity, filled,
    operator::{PanelSum, compensation_bytes, panel_shape},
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
    /// Signac method 4 multiplies the original counts by IDF.
    Signac4,
}

/// A positional TF-IDF transformation with fixed weights.
/// Use [LabelledTfidf] to require ordered feature IDs on every application.
#[derive(Clone, Debug, PartialEq)]
pub struct TfidfModel {
    idf: Vec<f64>,
    scale: f64,
    profile: TfidfProfile,
}

impl TfidfModel {
    /// Fits an IDF vector for a caller-managed feature order.
    pub fn fit_positional<T: ExactFloat, I: Index, P: Index>(
        matrix: SparseView<'_, T, I, P>,
        scale: f64,
        profile: TfidfProfile,
    ) -> Result<Self, Error> {
        Ok(TfidfWeights::new(matrix, scale, profile)?
            .model
            .into_owned())
    }

    /// Accepts effective weights, including any logarithm for Signac 2 or 3.
    /// Zero weights suppress features, including undetected reference features.
    pub fn from_positional_idf(
        idf: Vec<f64>,
        scale: f64,
        profile: TfidfProfile,
    ) -> Result<Self, Error> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(Error::InvalidValue(
                "TF-IDF scale must be finite and positive",
            ));
        }
        if idf.iter().any(|value| !value.is_finite() || *value < 0.0) {
            return Err(Error::InvalidValue(
                "IDF weights must be finite and nonnegative",
            ));
        }
        Ok(Self {
            idf,
            scale,
            profile,
        })
    }

    pub fn idf(&self) -> &[f64] {
        &self.idf
    }

    pub fn scale(&self) -> f64 {
        self.scale
    }

    pub fn profile(&self) -> TfidfProfile {
        self.profile
    }

    /// Applies the fitted weights to observations with the same feature order.
    pub fn transform<T: ExactFloat, I: Index, P: Index>(
        &self,
        matrix: SparseView<'_, T, I, P>,
    ) -> Result<SparseMatrix<f64, u64>, Error> {
        materialize(matrix, TfidfWeights::from_model(matrix, self)?)
    }

    /// Returns a lazy operator using the fitted weights.
    pub fn operator<'a, T: ExactFloat, I: Index, P: Index>(
        &'a self,
        matrix: SparseView<'a, T, I, P>,
    ) -> Result<TfidfOperator<'a, T, I, P>, Error> {
        Ok(TfidfOperator {
            matrix,
            weights: TfidfWeights::from_model(matrix, self)?,
        })
    }

    /// Computes a truncated SVD of the matrix weighted by this model.
    #[cfg(feature = "linalg")]
    pub fn decompose<T: ExactFloat, I: Index, P: Index>(
        &self,
        matrix: SparseView<'_, T, I, P>,
        options: crate::SvdOptions,
    ) -> Result<crate::TruncatedSvd, crate::PcaError> {
        check_axis_budget(matrix.shape(), options.memory_bytes)?;
        crate::truncated_svd(&self.operator(matrix)?, options)
    }
}

struct TfidfWeights<'a> {
    row_sums: Vec<f64>,
    model: Cow<'a, TfidfModel>,
}

impl<'a> TfidfWeights<'a> {
    fn new<T: ExactFloat, I: Index, P: Index>(
        matrix: SparseView<'_, T, I, P>,
        scale: f64,
        profile: TfidfProfile,
    ) -> Result<Self, Error> {
        let shape = matrix.shape();
        let cols = usize::try_from(shape.cols).map_err(|_| Error::Overflow("TF-IDF columns"))?;
        let mut idf = filled(cols, 0.0_f64)?;
        let row_sums = Self::row_totals(matrix, profile, Some(&mut idf))?;
        let observations = shape.rows as f64;
        for value in &mut idf {
            *value = match profile {
                TfidfProfile::KiraNative => 1.0 + ((1.0 + observations) / (1.0 + *value)).ln(),
                _ if *value == 0.0 => 0.0,
                TfidfProfile::Signac1 | TfidfProfile::Signac4 => observations / *value,
                TfidfProfile::Signac2 | TfidfProfile::Signac3 => (observations / *value).ln_1p(),
            };
        }
        let model = Cow::Owned(TfidfModel::from_positional_idf(idf, scale, profile)?);
        Ok(Self { row_sums, model })
    }

    fn from_model<T: ExactFloat, I: Index, P: Index>(
        matrix: SparseView<'_, T, I, P>,
        model: &'a TfidfModel,
    ) -> Result<Self, Error> {
        if matrix.shape().cols != model.idf.len() as u64 {
            return Err(Error::InvalidStructure(
                "expected one IDF weight per feature",
            ));
        }
        let row_sums = Self::row_totals(matrix, model.profile, None)?;
        Ok(Self {
            row_sums,
            model: Cow::Borrowed(model),
        })
    }

    fn row_totals<T: ExactFloat, I: Index, P: Index>(
        matrix: SparseView<'_, T, I, P>,
        profile: TfidfProfile,
        mut feature_weights: Option<&mut [f64]>,
    ) -> Result<Vec<f64>, Error> {
        let rows =
            usize::try_from(matrix.shape().rows).map_err(|_| Error::Overflow("TF-IDF rows"))?;
        let mut row_sums = filled(rows, CompensatedSum::<f64>::default())?;
        let mut feature_sums = if let Some(weights) = &feature_weights
            && profile != TfidfProfile::KiraNative
        {
            filled(weights.len(), CompensatedSum::<f64>::default())?
        } else {
            Vec::new()
        };
        for (row, col, value) in matrix.entries() {
            let value = value.exact_f64()?;
            if value < 0.0 {
                return Err(Error::InvalidValue("TF-IDF requires nonnegative values"));
            }
            if profile != TfidfProfile::Signac4 {
                let total = &mut row_sums[row as usize];
                total.push(value)?;
            }
            if let Some(idf) = &mut feature_weights {
                let feature = &mut idf[col as usize];
                match profile {
                    TfidfProfile::KiraNative => *feature += f64::from(value > 0.0),
                    _ => feature_sums[col as usize].push(value)?,
                }
            }
        }
        if let Some(idf) = feature_weights {
            for (weight, sum) in idf.iter_mut().zip(feature_sums) {
                *weight = sum.finish()?;
            }
        }
        row_sums.into_iter().map(CompensatedSum::finish).collect()
    }

    fn weight(&self, row: u64, col: u64, value: f64) -> Result<f64, Error> {
        if value == 0.0 {
            return Ok(0.0);
        }
        let tf = if self.model.profile == TfidfProfile::Signac4 {
            value
        } else {
            value / self.row_sums[row as usize]
        };
        let idf = self.model.idf[col as usize];
        let scale = self.model.scale;
        let weighted = match self.model.profile {
            TfidfProfile::KiraNative => (tf * idf) * scale,
            TfidfProfile::Signac1 => ((tf * idf) * scale).ln_1p(),
            TfidfProfile::Signac2 | TfidfProfile::Signac4 => tf * idf,
            TfidfProfile::Signac3 => (tf * scale).ln_1p() * idf,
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
    materialize(matrix, TfidfWeights::new(matrix, scale, profile)?)
}

fn materialize<T: ExactFloat, I: Index, P: Index>(
    matrix: SparseView<'_, T, I, P>,
    weights: TfidfWeights<'_>,
) -> Result<SparseMatrix<f64, u64>, Error> {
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
    weights: TfidfWeights<'a>,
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

#[cfg(feature = "linalg")]
pub(crate) fn check_axis_budget(shape: Shape, memory_bytes: usize) -> Result<(), Error> {
    let fit_bytes = axis_bytes(shape)?
        .checked_mul(3)
        .ok_or(Error::Overflow("TF-IDF fitting buffers"))?;
    if fit_bytes > memory_bytes {
        return Err(Error::LimitExceeded("TF-IDF axis buffers"));
    }
    Ok(())
}

impl<T: ExactFloat, I: Index, P: Index> MatrixOperator for TfidfOperator<'_, T, I, P> {
    fn shape(&self) -> Shape {
        self.matrix.shape()
    }

    fn workspace_bytes_with_mode(
        &self,
        width: usize,
        mode: AccumulationMode,
    ) -> Result<usize, Error> {
        axis_bytes(self.shape())?
            .checked_add(compensation_bytes(self.shape(), width, mode)?)
            .ok_or(Error::Overflow("TF-IDF operator workspace"))
    }

    fn apply_with_mode(
        &self,
        transpose: bool,
        width: usize,
        input: &[f64],
        output: &mut [f64],
        mode: AccumulationMode,
    ) -> Result<(), Error> {
        panel_shape(self.shape(), transpose, width, input, output)?;
        output.fill(0.0);
        if width == 0 {
            return Ok(());
        }
        let mut sum = PanelSum::new(output, mode)?;
        for (row, col, value) in self.matrix.entries() {
            let weight = self.weights.weight(row, col, value.exact_f64()?)?;
            if weight == 0.0 {
                continue;
            }
            let (target, source) = if transpose { (col, row) } else { (row, col) };
            let source = source as usize * width;
            let target = target as usize * width;
            sum.add(target, &input[source..source + width], weight)?;
        }
        sum.finish()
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
    check_axis_budget(matrix.shape(), options.memory_bytes)?;
    let operator = TfidfOperator::new(matrix, scale, profile)?;
    crate::truncated_svd(&operator, options)
}

/// A non-ambiguous ordered feature dictionary. Repeated display symbols are not IDs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FeatureAxis(Vec<String>);
impl FeatureAxis {
    pub fn new(ids: Vec<String>) -> Result<Self, Error> {
        let mut seen = std::collections::HashSet::new();
        if ids
            .iter()
            .any(|id| id.trim().is_empty() || !seen.insert(id))
        {
            return Err(Error::InvalidValue(
                "feature identifiers must be unique and nonempty",
            ));
        }
        Ok(Self(ids))
    }
    pub fn ids(&self) -> &[String] {
        &self.0
    }
}

/// Fitted or external TF-IDF weights with mandatory axis verification.
pub struct LabelledTfidf {
    axis: FeatureAxis,
    model: TfidfModel,
}
impl LabelledTfidf {
    /// Fits effective weights for the reference's ordered feature identifiers.
    pub fn fit<T: ExactFloat, I: Index, P: Index>(
        reference: SparseView<'_, T, I, P>,
        axis: FeatureAxis,
        scale: f64,
        profile: TfidfProfile,
    ) -> Result<Self, Error> {
        if axis.ids().len() as u64 != reference.shape().cols {
            return Err(Error::InvalidStructure(
                "reference feature axis length mismatch",
            ));
        }
        let model = TfidfModel::fit_positional(reference, scale, profile)?;
        Ok(Self { axis, model })
    }

    pub fn from_idf(
        axis: FeatureAxis,
        weights: Vec<f64>,
        scale: f64,
        profile: TfidfProfile,
    ) -> Result<Self, Error> {
        if weights.len() != axis.ids().len() {
            return Err(Error::InvalidStructure("IDF axis length mismatch"));
        }
        Ok(Self {
            axis,
            model: TfidfModel::from_positional_idf(weights, scale, profile)?,
        })
    }
    pub fn verify(&self, query: &[String]) -> Result<(), Error> {
        if query != self.axis.ids() {
            return Err(Error::InvalidStructure("IDF feature order mismatch"));
        }
        Ok(())
    }
    pub fn transform<T: ExactFloat, I: Index, P: Index>(
        &self,
        matrix: SparseView<'_, T, I, P>,
        query: &[String],
    ) -> Result<SparseMatrix<f64, u64>, Error> {
        self.verify(query)?;
        self.model.transform(matrix)
    }
    /// Returns a lazy operator bound to the verified query.
    pub fn operator<'a, T: ExactFloat, I: Index, P: Index>(
        &'a self,
        matrix: SparseView<'a, T, I, P>,
        query: &[String],
    ) -> Result<TfidfOperator<'a, T, I, P>, Error> {
        self.verify(query)?;
        self.model.operator(matrix)
    }

    /// Decomposes a query weighted by the fitted or supplied IDF.
    #[cfg(feature = "linalg")]
    pub fn decompose<T: ExactFloat, I: Index, P: Index>(
        &self,
        matrix: SparseView<'_, T, I, P>,
        query: &[String],
        options: crate::SvdOptions,
    ) -> Result<crate::TruncatedSvd, crate::PcaError> {
        self.verify(query)?;
        self.model.decompose(matrix, options)
    }
}
