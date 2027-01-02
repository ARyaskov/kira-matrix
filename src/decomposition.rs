use nalgebra::{
    DMatrix, DVector,
    linalg::{SVD, SymmetricEigen},
};

use crate::{
    Error, ExactFloat, FeatureCenter, Index, MatrixOperator, SparseView, centering, filled,
};

#[derive(Debug)]
pub enum PcaError {
    Matrix(Error),
    Decomposition,
    Unconverged { power_iterations: usize },
}

impl From<Error> for PcaError {
    fn from(error: Error) -> Self {
        Self::Matrix(error)
    }
}

impl std::fmt::Display for PcaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Matrix(error) => write!(f, "{error}"),
            Self::Decomposition => write!(f, "projected SVD failed to converge"),
            Self::Unconverged { power_iterations } => write!(
                f,
                "decomposition did not meet the requested residual tolerance or orthogonality tolerance after {power_iterations} power iterations"
            ),
        }
    }
}

impl std::error::Error for PcaError {}

/// Rank, oversampling and resource limits for deterministic subspace iteration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SvdOptions {
    pub rank: usize,
    pub oversampling: usize,
    /// Power iterations to perform before the first convergence check.
    pub power_iterations: usize,
    /// Upper bound for adaptive iteration. Defaults to 32 or the initial
    /// iteration count when it is higher.
    pub max_power_iterations: Option<usize>,
    /// Return the final approximation if it misses the tolerance.
    pub allow_unconverged: bool,
    /// Iteration limit for each solve of the projected problem.
    pub projected_iterations: usize,
    pub seed: u64,
    pub tolerance: f64,
    pub memory_bytes: usize,
}

impl Default for SvdOptions {
    fn default() -> Self {
        Self {
            rank: 2,
            oversampling: 8,
            power_iterations: 2,
            max_power_iterations: None,
            allow_unconverged: false,
            projected_iterations: 4096,
            seed: 0,
            tolerance: 1e-8,
            memory_bytes: 1 << 30,
        }
    }
}

/// A thin factorization. Left and right vectors are in row-major panels
/// with one column per requested component.
#[derive(Debug)]
pub struct TruncatedSvd {
    pub singular_values: Vec<f64>,
    pub left: Vec<f64>,
    pub right: Vec<f64>,
    pub residual_norms: Vec<f64>,
    /// Componentwise residual norms, scaled by singular values with a roundoff floor.
    pub relative_residuals: Vec<f64>,
    /// Maximum of the left and right Gram errors.
    pub orthogonality_error: f64,
    pub left_orthogonality_error: f64,
    pub right_orthogonality_error: f64,
    pub residual_tolerance_met: bool,
    pub orthogonality_tolerance_met: bool,
    pub converged: bool,
    pub power_iterations: usize,
    pub managed_bytes: usize,
}

#[derive(Debug)]
pub struct PcaResult {
    pub decomposition: TruncatedSvd,
    pub means: Vec<f64>,
    /// Split feature means used by the centered operator.
    pub centering: Vec<FeatureCenter>,
    pub explained_variance: Vec<f64>,
}

/// Computes a centered decomposition without materializing centered entries.
pub fn pca<T: ExactFloat, I: Index, P: Index>(
    matrix: SparseView<'_, T, I, P>,
    mut options: SvdOptions,
) -> Result<PcaResult, PcaError> {
    let shape = matrix.shape();
    if shape.rows < 2 {
        return Err(Error::InvalidStructure("PCA requires at least two observations").into());
    }
    let cols = usize::try_from(shape.cols).map_err(|_| Error::Overflow("PCA feature count"))?;
    let retained = cols
        .checked_mul(size_of::<FeatureCenter>() + size_of::<f64>())
        .and_then(|bytes| bytes.checked_add(options.rank.checked_mul(size_of::<f64>())?))
        .ok_or(Error::Overflow("PCA memory"))?;
    let setup = cols
        .checked_mul(size_of::<FeatureCenter>() + size_of::<u64>() + size_of::<bool>())
        .ok_or(Error::Overflow("PCA centering setup"))?
        .max(centering::estimate_fit_bytes(cols)?);
    if setup > options.memory_bytes {
        return Err(Error::LimitExceeded("PCA centering setup").into());
    }
    options.memory_bytes = options
        .memory_bytes
        .checked_sub(retained)
        .ok_or(Error::LimitExceeded("PCA metadata bytes"))?;
    let centering = centering::fit(matrix)?;
    let centered = centering::SparseCentered::new(matrix, &centering)?;
    let mut decomposition = truncated_svd(&centered, options)?;
    decomposition.managed_bytes = (decomposition.managed_bytes + retained).max(setup);
    let mut explained_variance = crate::capacity(options.rank)?;
    let scale = ((shape.rows - 1) as f64).sqrt();
    for &singular in &decomposition.singular_values {
        let variance = (singular / scale).powi(2);
        if !variance.is_finite() {
            return Err(Error::Overflow("explained variance").into());
        }
        explained_variance.push(variance);
    }
    let mut means = crate::capacity(cols)?;
    means.extend(centering.iter().copied().map(FeatureCenter::mean));
    Ok(PcaResult {
        decomposition,
        means,
        centering,
        explained_variance,
    })
}

/// Computes a truncated SVD using a deterministic random subspace sketch,
/// reorthogonalized power iterations, and a thin projected SVD from nalgebra.
/// The solver checks residuals and orthogonality after the initial iterations
/// and at increasing intervals until convergence or the configured limit.
pub fn truncated_svd(
    operator: &impl MatrixOperator,
    options: SvdOptions,
) -> Result<TruncatedSvd, PcaError> {
    crate::check_hardware()?;
    let shape = operator.shape();
    let rows = usize::try_from(shape.rows).map_err(|_| Error::Overflow("SVD row count"))?;
    let cols = usize::try_from(shape.cols).map_err(|_| Error::Overflow("SVD column count"))?;
    let max_rank = rows.min(cols);
    let rank = options.rank;
    if rank == 0 || rank > max_rank {
        return Err(Error::InvalidStructure("SVD rank must fit both matrix dimensions").into());
    }
    if !options.tolerance.is_finite() || options.tolerance <= 0.0 {
        return Err(Error::InvalidValue("SVD tolerance must be finite and positive").into());
    }
    let maximum = options
        .max_power_iterations
        .unwrap_or(options.power_iterations.max(32));
    if maximum < options.power_iterations {
        return Err(Error::InvalidValue(
            "maximum power iterations must be at least the initial iteration count",
        )
        .into());
    }
    let width = rank.saturating_add(options.oversampling).min(max_rank);
    let row_panel = size(rows, width)?;
    let col_panel = size(cols, width)?;
    let square = size(width, width)?;
    let left_size = size(rows, rank)?;
    let right_size = size(cols, rank)?;
    if options.projected_iterations == 0 {
        return Err(
            Error::InvalidValue("projected SVD requires a positive iteration limit").into(),
        );
    }
    // Budget the retained panels and temporary projected solver arrays,
    // including bidiagonal or symmetric tridiagonal factors and sorting.
    let panel_elements = [
        row_panel, col_panel, col_panel, col_panel, col_panel, square, square, cols, cols, width,
        width, width, width, rank, rank, rank, left_size, right_size, left_size, right_size,
    ]
    .into_iter()
    .try_fold(0_usize, |total, count| total.checked_add(count))
    .and_then(|count| count.checked_mul(size_of::<f64>()))
    .ok_or(Error::Overflow("SVD total panels"))?;
    let solver_work = width
        .checked_mul(64)
        .ok_or(Error::Overflow("projected SVD workspace"))?;
    let operator_bytes = operator.workspace_bytes(width)?;
    let managed_bytes = panel_elements
        .checked_add(solver_work)
        .and_then(|bytes| bytes.checked_add(operator_bytes))
        .ok_or(Error::Overflow("SVD workspace"))?;
    if managed_bytes > options.memory_bytes {
        return Err(Error::LimitExceeded("SVD total workspace bytes").into());
    }

    let mut q = filled(row_panel, 0.0)?;
    let mut probe = filled(col_panel, 0.0)?;
    let mut state = options.seed;
    for value in &mut probe {
        *value = unit_uniform(&mut state);
    }
    operator.apply(false, width, &probe, &mut q)?;
    orthogonalize(&mut q, width)?;
    let mut iterations = 0;
    let mut checkpoint = options.power_iterations;
    loop {
        operator.apply(true, width, &q, &mut probe)?;
        for _ in iterations..checkpoint {
            orthogonalize(&mut probe, width)?;
            operator.apply(false, width, &probe, &mut q)?;
            orthogonalize(&mut q, width)?;
            operator.apply(true, width, &q, &mut probe)?;
        }
        iterations = checkpoint;
        let mut factor = projected_factor(operator, &q, &probe, width, options)?;
        factor.power_iterations = iterations;
        factor.managed_bytes = managed_bytes;
        if factor.converged {
            return Ok(factor);
        }
        if iterations == maximum {
            return if options.allow_unconverged {
                Ok(factor)
            } else {
                Err(PcaError::Unconverged {
                    power_iterations: iterations,
                })
            };
        }
        checkpoint = iterations.saturating_mul(2).max(1).min(maximum);
    }
}

fn projected_factor(
    operator: &impl MatrixOperator,
    q: &[f64],
    probe: &[f64],
    width: usize,
    options: SvdOptions,
) -> Result<TruncatedSvd, PcaError> {
    let cols = probe.len() / width;
    // Decompose A^T Q. Its left vectors are right vectors of A.
    let projected = DMatrix::from_fn(cols, width, |row, col| probe[row * width + col]);
    let result = SVD::try_new(
        projected,
        true,
        true,
        f64::EPSILON,
        options.projected_iterations,
    )
    .ok_or(PcaError::Decomposition)?;
    let factors = ProjectedFactors {
        feature_basis: result.u.expect("requested left projected vectors"),
        rotation: result.v_t.expect("requested right projected vectors"),
        values: result.singular_values,
    };
    let factor = lift_factor(operator, q, width, options, &factors)?;
    if factor.converged || factors.fits_projection(probe, width, options) {
        return Ok(factor);
    }

    // A bidiagonal solve can lose accuracy in a nearly deflated 2x2 block.
    // Only refine when the triplets miss the tolerance within the sketch.
    // More power iterations address errors from the sketch itself.
    drop(factors);
    if let Some(refined) = refine_projection(probe, width, options)
        && refined.fits_projection(probe, width, options)
    {
        drop(factor);
        return lift_factor(operator, q, width, options, &refined);
    }
    Ok(factor)
}

struct ProjectedFactors {
    feature_basis: DMatrix<f64>,
    rotation: DMatrix<f64>,
    values: DVector<f64>,
}

impl ProjectedFactors {
    fn fits_projection(&self, probe: &[f64], width: usize, options: SvdOptions) -> bool {
        let scale = self.values[0].max(f64::MIN_POSITIVE);
        (0..options.rank).all(|i| {
            let expected = self.values[i] / scale;
            let mut residual = 0.0_f64;
            for (row, panel) in probe.chunks_exact(width).enumerate() {
                let product: f64 = panel
                    .iter()
                    .zip(self.rotation.row(i).iter())
                    .map(|(value, weight)| (value / scale) * weight)
                    .sum();
                residual = residual.hypot(product - expected * self.feature_basis[(row, i)]);
            }
            for col in 0..width {
                let product: f64 = probe
                    .chunks_exact(width)
                    .zip(self.feature_basis.column(i).iter())
                    .map(|(panel, weight)| (panel[col] / scale) * weight)
                    .sum();
                residual = residual.hypot(product - expected * self.rotation[(i, col)]);
            }
            residual <= options.tolerance * expected + 32.0 * f64::EPSILON
        })
    }
}

fn refine_projection(probe: &[f64], width: usize, options: SvdOptions) -> Option<ProjectedFactors> {
    let scale = probe
        .iter()
        .fold(0.0_f64, |max, value| max.max(value.abs()));
    if scale == 0.0 || !scale.is_finite() {
        return None;
    }
    let projected = DMatrix::from_fn(probe.len() / width, width, |row, col| {
        probe[row * width + col] / scale
    });
    let eigen = SymmetricEigen::try_new(
        projected.tr_mul(&projected),
        f64::EPSILON,
        options.projected_iterations,
    )?;
    let mut order = crate::capacity(width).ok()?;
    order.extend(0..width);
    order.sort_unstable_by(|&a, &b| eigen.eigenvalues[b].total_cmp(&eigen.eigenvalues[a]));
    let largest = eigen.eigenvalues[order[0]];
    let smallest = eigen.eigenvalues[order[options.rank - 1]];
    // Squaring the spectrum can erase small singular values. Keep the direct
    // factor when any requested component is within the Gram roundoff floor.
    if !largest.is_finite() || !smallest.is_finite() || smallest <= largest * (64.0 * f64::EPSILON)
    {
        return None;
    }
    let mut values = DVector::from_fn(options.rank, |i, _| eigen.eigenvalues[order[i]].sqrt());
    let rotation = DMatrix::from_fn(options.rank, width, |i, j| {
        eigen.eigenvectors[(j, order[i])]
    });
    drop(eigen);
    let mut feature_basis = projected * rotation.transpose();
    for (i, mut component) in feature_basis.column_iter_mut().enumerate() {
        component.unscale_mut(values[i]);
        values[i] *= scale;
    }
    if values.iter().any(|value| !value.is_finite()) {
        return None;
    }
    Some(ProjectedFactors {
        feature_basis,
        rotation,
        values,
    })
}

fn lift_factor(
    operator: &impl MatrixOperator,
    q: &[f64],
    width: usize,
    options: SvdOptions,
    factors: &ProjectedFactors,
) -> Result<TruncatedSvd, PcaError> {
    let cols = factors.feature_basis.nrows();
    let rank = options.rank;
    let left_size = q.len() / width * rank;
    let right_size = cols * rank;

    let mut left = filled(left_size, 0.0)?;
    let mut right = filled(right_size, 0.0)?;
    for component in 0..rank {
        let feature_vector = factors.feature_basis.column(component);
        let pivot = feature_vector
            .iter()
            .max_by(|x, y| x.abs().total_cmp(&y.abs()))
            .expect("nonempty features");
        let sign = if pivot.is_sign_negative() { -1.0 } else { 1.0 };
        for (column, &value) in feature_vector.iter().enumerate() {
            right[column * rank + component] = sign * value;
        }
        let rotate = factors.rotation.row(component);
        for (row, basis) in q.chunks_exact(width).enumerate() {
            left[row * rank + component] = sign
                * basis
                    .iter()
                    .zip(rotate.iter())
                    .map(|(a, b)| a * b)
                    .sum::<f64>();
        }
    }

    let mut singular_values = crate::capacity(rank)?;
    singular_values.extend_from_slice(&factors.values.as_slice()[..rank]);
    let mut residual_norms = filled(rank, 0.0_f64)?;
    let mut forward = filled(left_size, 0.0)?;
    let mut adjoint = filled(right_size, 0.0)?;
    operator.apply(false, rank, &right, &mut forward)?;
    operator.apply(true, rank, &left, &mut adjoint)?;
    for (predicted, measured) in [
        (forward.chunks_exact(rank), left.chunks_exact(rank)),
        (adjoint.chunks_exact(rank), right.chunks_exact(rank)),
    ] {
        for (product, vector) in predicted.zip(measured) {
            for component in 0..rank {
                let difference =
                    product[component] - singular_values[component] * vector[component];
                residual_norms[component] = residual_norms[component].hypot(difference);
            }
        }
    }
    if residual_norms
        .iter()
        .chain(&singular_values)
        .any(|value| !value.is_finite())
    {
        return Err(Error::Overflow("SVD residual or singular value").into());
    }
    let left_orthogonality_error = orthogonality_error(&left, rank);
    let right_orthogonality_error = orthogonality_error(&right, rank);
    let orthogonality_error = left_orthogonality_error.max(right_orthogonality_error);
    let scale = singular_values[0].max(f64::MIN_POSITIVE);
    let roundoff = 32.0 * f64::EPSILON;
    let orthogonality_tolerance_met =
        orthogonality_error <= options.tolerance.max(roundoff * rank as f64);
    let mut relative_residuals = crate::capacity(rank)?;
    let mut residual_tolerance_met = true;
    for (&residual, &singular) in residual_norms.iter().zip(&singular_values) {
        // Compare in units of the largest returned value to avoid calculating
        // an absolute tolerance that could underflow at a small matrix scale.
        let relative_scale = singular / scale;
        let relative_to_leading = residual / scale;
        relative_residuals.push(relative_to_leading / relative_scale.max(roundoff));
        residual_tolerance_met &=
            relative_to_leading <= options.tolerance * relative_scale + roundoff;
    }
    Ok(TruncatedSvd {
        singular_values,
        left,
        right,
        residual_norms,
        relative_residuals,
        orthogonality_error,
        left_orthogonality_error,
        right_orthogonality_error,
        residual_tolerance_met,
        orthogonality_tolerance_met,
        converged: residual_tolerance_met && orthogonality_tolerance_met,
        power_iterations: 0,
        managed_bytes: 0,
    })
}

fn size(length: usize, width: usize) -> Result<usize, Error> {
    length
        .checked_mul(width)
        .ok_or(Error::Overflow("SVD panel dimensions"))
}

fn unit_uniform(state: &mut u64) -> f64 {
    // SplitMix64, converted to a reproducible centered uniform variate.
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut bits = *state;
    bits = (bits ^ (bits >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d049bb133111eb);
    ((bits ^ (bits >> 31)) >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0) - 0.5
}

fn orthogonalize(panel: &mut [f64], width: usize) -> Result<(), Error> {
    for col in 0..width {
        let original = column_norm(panel, width, col);
        let mut norm = reorthogonalize(panel, width, col);
        if norm <= original * (64.0 * f64::EPSILON) || norm == 0.0 {
            // Complete a rank-deficient sketch with an orthogonal direction
            // so zero singular components remain representable.
            for candidate in 0..panel.len() / width {
                for (index, row) in panel.chunks_exact_mut(width).enumerate() {
                    row[col] = f64::from(index == candidate);
                }
                norm = reorthogonalize(panel, width, col);
                if norm > 64.0 * f64::EPSILON {
                    break;
                }
            }
        }
        if !norm.is_finite() || norm == 0.0 {
            return Err(Error::InvalidValue("could not orthogonalize SVD sketch"));
        }
        for row in panel.chunks_exact_mut(width) {
            row[col] /= norm;
        }
    }
    Ok(())
}

fn column_norm(panel: &[f64], width: usize, col: usize) -> f64 {
    panel
        .chunks_exact(width)
        .fold(0.0_f64, |norm, row| norm.hypot(row[col]))
}

fn reorthogonalize(panel: &mut [f64], width: usize, col: usize) -> f64 {
    for _ in 0..2 {
        for previous in 0..col {
            let product: f64 = panel
                .chunks_exact(width)
                .map(|row| row[col] * row[previous])
                .sum();
            for row in panel.chunks_exact_mut(width) {
                row[col] -= product * row[previous];
            }
        }
    }
    column_norm(panel, width, col)
}

pub(crate) fn orthogonality_error(panel: &[f64], width: usize) -> f64 {
    let mut error = 0.0_f64;
    for i in 0..width {
        for j in 0..width {
            let gram: f64 = panel.chunks_exact(width).map(|row| row[i] * row[j]).sum();
            error = error.hypot(gram - f64::from(i == j));
        }
    }
    error
}
