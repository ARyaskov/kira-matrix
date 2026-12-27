use std::{
    collections::HashSet,
    io::{self, Read, Write},
};

use crate::{
    Error, ExactFloat, FeatureCenter, Index, MatrixOperator, PcaError, SparseView, SvdOptions,
    TfidfModel, TfidfProfile, TruncatedSvd, centering::SparseCentered, filled, pca,
};

mod encoding;

/// The fitted preprocessing applied before multiplying by the feature loadings.
#[derive(Clone, Debug, PartialEq)]
pub enum ProjectionPreprocessing {
    Pca(Vec<FeatureCenter>),
    Lsi(TfidfModel),
}

/// Versioned PCA or LSI projection with a fixed feature axis and fitted weights.
/// Feature loadings are row-major with one column per component.
#[derive(Debug, PartialEq)]
pub struct ProjectionModel {
    features: Vec<String>,
    preprocessing: ProjectionPreprocessing,
    singular_values: Vec<f64>,
    loadings: Vec<f64>,
}

impl ProjectionModel {
    /// Fits PCA for an observations-by-features reference. Choose options
    /// that meet the solver's residual and orthogonality tolerances.
    pub fn fit_pca<T: ExactFloat, I: Index, P: Index>(
        reference: SparseView<'_, T, I, P>,
        features: Vec<String>,
        options: SvdOptions,
    ) -> Result<Self, PcaError> {
        validate_features(&features, reference.shape().cols)?;
        let result = pca(reference, options)?;
        Self::from_factor(
            features,
            ProjectionPreprocessing::Pca(result.centering),
            result.decomposition,
        )
    }

    /// Fits TF-IDF followed by an uncentered decomposition for LSI.
    pub fn fit_lsi<T: ExactFloat, I: Index, P: Index>(
        reference: SparseView<'_, T, I, P>,
        features: Vec<String>,
        scale: f64,
        profile: TfidfProfile,
        options: SvdOptions,
    ) -> Result<Self, PcaError> {
        validate_features(&features, reference.shape().cols)?;
        crate::tfidf::check_axis_budget(reference.shape(), options.memory_bytes)?;
        let model = TfidfModel::fit(reference, scale, profile)?;
        let factor = model.decompose(reference, options)?;
        Self::from_factor(features, ProjectionPreprocessing::Lsi(model), factor)
    }

    fn from_factor(
        features: Vec<String>,
        preprocessing: ProjectionPreprocessing,
        factor: TruncatedSvd,
    ) -> Result<Self, PcaError> {
        if !factor.converged {
            return Err(
                Error::InvalidValue("projection model requires a converged factorization").into(),
            );
        }
        Ok(Self {
            features,
            preprocessing,
            singular_values: factor.singular_values,
            loadings: factor.right,
        })
    }

    pub fn features(&self) -> &[String] {
        &self.features
    }

    pub fn preprocessing(&self) -> &ProjectionPreprocessing {
        &self.preprocessing
    }

    pub fn singular_values(&self) -> &[f64] {
        &self.singular_values
    }

    pub fn loadings(&self) -> &[f64] {
        &self.loadings
    }

    /// Returns row-major component scores. Align query features to the
    /// model's ordered identifiers before calling this method.
    pub fn transform<T: ExactFloat, I: Index, P: Index>(
        &self,
        query: SparseView<'_, T, I, P>,
        features: &[String],
        max_values: usize,
    ) -> Result<Vec<f64>, Error> {
        if query.shape().cols != self.features.len() as u64 || features != self.features {
            return Err(Error::InvalidValue(
                "query feature IDs and order must match the model",
            ));
        }
        let rank = self.singular_values.len();
        let rows =
            usize::try_from(query.shape().rows).map_err(|_| Error::Overflow("query rows"))?;
        let count = rows
            .checked_mul(rank)
            .ok_or(Error::Overflow("projected scores"))?;
        if count > max_values {
            return Err(Error::LimitExceeded("projected scores"));
        }
        let mut scores = filled(count, 0.0)?;
        match &self.preprocessing {
            ProjectionPreprocessing::Pca(centers) => {
                SparseCentered::new(query, centers)?.apply(
                    false,
                    rank,
                    &self.loadings,
                    &mut scores,
                )?;
            }
            ProjectionPreprocessing::Lsi(model) => {
                model
                    .operator(query)?
                    .apply(false, rank, &self.loadings, &mut scores)?;
            }
        }
        Ok(scores)
    }

    /// Writes the little-endian version 1 projection format.
    pub fn write(&self, output: impl Write) -> io::Result<()> {
        encoding::write(self, output)
    }

    /// Reads a projection model with a bound on decoded input bytes.
    pub fn read(input: impl Read, max_bytes: u64) -> io::Result<Self> {
        encoding::read(input, max_bytes)
    }
}

fn validate_features(features: &[String], count: u64) -> Result<(), Error> {
    if count != features.len() as u64 {
        return Err(Error::InvalidStructure(
            "expected one ID per reference feature",
        ));
    }
    let mut seen = HashSet::new();
    seen.try_reserve(features.len())
        .map_err(|_| Error::Allocation)?;
    for feature in features {
        if feature.trim().is_empty() || !seen.insert(feature.as_str()) {
            return Err(Error::InvalidValue("expected unique nonempty feature IDs"));
        }
    }
    Ok(())
}
