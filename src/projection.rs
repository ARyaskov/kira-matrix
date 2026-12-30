use std::{
    collections::HashSet,
    io::{self, Read, Write},
};

use crate::dataset::MeasurementUnit;

use crate::{
    Error, ExactCast, FeatureCenter, Index, MatrixOperator, MatrixState, PcaError, SparseView,
    SvdOptions, TfidfModel, TfidfProfile, TruncatedSvd, centering::SparseCentered, filled, pca,
};

mod encoding;

/// An upstream transform applied before fitting or projecting.
#[derive(Clone, Debug, PartialEq)]
pub enum ProjectionInputTransform {
    NormalizeTotal {
        target_sum: f64,
    },
    /// Encodes log-base transformation of one plus the value divided by the pseudocount.
    Log {
        base: f64,
        pseudocount: f64,
    },
    /// Digest of the reference location and scale parameters, in feature order.
    Standardize {
        parameters_sha256: [u8; 32],
    },
}

/// Reference annotation and measurement contract expected by a projection.
#[derive(Clone, Debug, PartialEq)]
pub struct ProjectionContext {
    pub annotation_release: String,
    pub reference_assembly: Option<String>,
    pub feature_type: String,
    pub input_state: MatrixState,
    pub source_unit: MeasurementUnit,
    pub upstream: Vec<ProjectionInputTransform>,
}

impl ProjectionContext {
    fn validate(&self) -> Result<(), Error> {
        if [&self.annotation_release, &self.feature_type]
            .into_iter()
            .any(|value| value.trim().is_empty())
        {
            return Err(Error::InvalidValue(
                "projection annotation release and feature type must be nonempty",
            ));
        }
        if self
            .reference_assembly
            .as_ref()
            .is_some_and(|name| name.trim().is_empty())
        {
            return Err(Error::InvalidValue(
                "projection reference assembly must be nonempty",
            ));
        }
        use MatrixState as State;
        use MeasurementUnit as Unit;
        use ProjectionInputTransform as Transform;

        // With no unit declaration, direct inputs use the explicitly declared
        // raw state. An upstream chain with unknown units starts with counts.
        let mut state = match self.source_unit {
            Unit::Unknown if self.upstream.is_empty() => match self.input_state {
                State::Normalized | State::LogTransformed | State::Standardized => State::Counts,
                state => state,
            },
            Unit::Unknown
            | Unit::Umi
            | Unit::Read
            | Unit::Fragment
            | Unit::Alignment
            | Unit::Molecule => State::Counts,
            Unit::WeightedCount => State::FractionalCounts,
            Unit::Indicator => State::Binary,
        };
        for transform in &self.upstream {
            state = match (state, transform) {
                (
                    State::Counts | State::FractionalCounts,
                    Transform::NormalizeTotal { target_sum },
                ) if target_sum.is_finite() && *target_sum > 0.0 => State::Normalized,
                (
                    State::Counts | State::FractionalCounts | State::Normalized,
                    Transform::Log { base, pseudocount },
                ) if base.is_finite()
                    && *base > 1.0
                    && pseudocount.is_finite()
                    && *pseudocount > 0.0 =>
                {
                    State::LogTransformed
                }
                (state, Transform::Standardize { .. }) if state != State::Standardized => {
                    State::Standardized
                }
                _ => {
                    return Err(Error::InvalidValue(
                        "invalid projection preprocessing sequence or parameters",
                    ));
                }
            };
        }
        if state != self.input_state {
            return Err(Error::InvalidValue(
                "projection preprocessing and source unit do not produce the input state",
            ));
        }
        Ok(())
    }

    fn validate_values<T: ExactCast>(&self, data: &[T]) -> Result<(), Error> {
        if data
            .iter()
            .any(|value| !crate::dataset::valid_in_state(value.numeric(), self.input_state))
        {
            return Err(Error::InvalidValue(
                "matrix values do not match the declared projection input state",
            ));
        }
        Ok(())
    }
}

/// Parameters and convergence diagnostics recorded when the reference was fitted.
#[derive(Clone, Debug, PartialEq)]
pub struct ProjectionTraining {
    pub options: SvdOptions,
    pub observations: u64,
    pub power_iterations: usize,
    pub managed_bytes: usize,
    pub residual_norms: Vec<f64>,
    pub relative_residuals: Vec<f64>,
    pub left_orthogonality_error: f64,
    pub right_orthogonality_error: f64,
}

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
    context: ProjectionContext,
    training: ProjectionTraining,
    preprocessing: ProjectionPreprocessing,
    singular_values: Vec<f64>,
    loadings: Vec<f64>,
}

impl ProjectionModel {
    /// Fits PCA for an observations-by-features reference. Choose options
    /// that meet the solver's residual and orthogonality tolerances.
    pub fn fit_pca<T: ExactCast, I: Index, P: Index>(
        reference: SparseView<'_, T, I, P>,
        features: Vec<String>,
        context: ProjectionContext,
        options: SvdOptions,
    ) -> Result<Self, PcaError> {
        validate_features(&features, reference.shape().cols)?;
        context.validate()?;
        context.validate_values(reference.data())?;
        let result = pca(reference, options)?;
        Self::from_factor(
            features,
            ProjectionPreprocessing::Pca(result.centering),
            context,
            options,
            reference.shape().rows,
            result.decomposition,
        )
    }

    /// Fits TF-IDF followed by an uncentered decomposition for LSI.
    pub fn fit_lsi<T: ExactCast, I: Index, P: Index>(
        reference: SparseView<'_, T, I, P>,
        features: Vec<String>,
        context: ProjectionContext,
        scale: f64,
        profile: TfidfProfile,
        options: SvdOptions,
    ) -> Result<Self, PcaError> {
        validate_features(&features, reference.shape().cols)?;
        context.validate()?;
        if !matches!(
            context.input_state,
            MatrixState::Counts | MatrixState::FractionalCounts
        ) {
            return Err(
                Error::InvalidValue("LSI projection requires counts or fractional counts").into(),
            );
        }
        context.validate_values(reference.data())?;
        crate::tfidf::check_axis_budget(reference.shape(), options.memory_bytes)?;
        let model = TfidfModel::fit_positional(reference, scale, profile)?;
        let factor = model.decompose(reference, options)?;
        Self::from_factor(
            features,
            ProjectionPreprocessing::Lsi(model),
            context,
            options,
            reference.shape().rows,
            factor,
        )
    }

    fn from_factor(
        features: Vec<String>,
        preprocessing: ProjectionPreprocessing,
        context: ProjectionContext,
        options: SvdOptions,
        observations: u64,
        factor: TruncatedSvd,
    ) -> Result<Self, PcaError> {
        if !factor.converged {
            return Err(
                Error::InvalidValue("projection model requires a converged factorization").into(),
            );
        }
        Ok(Self {
            features,
            context,
            training: ProjectionTraining {
                options,
                observations,
                power_iterations: factor.power_iterations,
                managed_bytes: factor.managed_bytes,
                residual_norms: factor.residual_norms,
                relative_residuals: factor.relative_residuals,
                left_orthogonality_error: factor.left_orthogonality_error,
                right_orthogonality_error: factor.right_orthogonality_error,
            },
            preprocessing,
            singular_values: factor.singular_values,
            loadings: factor.right,
        })
    }

    pub fn features(&self) -> &[String] {
        &self.features
    }

    /// SHA-256 of length-prefixed feature IDs in their matrix order.
    pub fn feature_axis_sha256(&self) -> [u8; 32] {
        encoding::feature_axis_sha256(&self.features)
    }

    pub fn context(&self) -> &ProjectionContext {
        &self.context
    }

    pub fn training(&self) -> &ProjectionTraining {
        &self.training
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
    pub fn transform<T: ExactCast, I: Index, P: Index>(
        &self,
        query: SparseView<'_, T, I, P>,
        features: &[String],
        context: &ProjectionContext,
        max_values: usize,
    ) -> Result<Vec<f64>, Error> {
        if query.shape().cols != self.features.len() as u64 || features != self.features {
            return Err(Error::InvalidValue(
                "query feature IDs and order must match the model",
            ));
        }
        if context != &self.context {
            return Err(Error::InvalidValue(
                "query annotation, measurement units and preprocessing must match the model",
            ));
        }
        context.validate_values(query.data())?;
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

    /// Writes the little-endian version 3 projection format with a SHA-256 checksum.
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
