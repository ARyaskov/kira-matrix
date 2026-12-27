use crate::{Error, ExactFloat, Index, Shape, SparseView, capacity, filled};

/// A matrix exposed by forward and transpose multiplication. Panels are
/// row-major and contain `width` right-hand sides. Implementations overwrite
/// the output and report additional workspace in bytes, excluding panels.
pub trait MatrixOperator {
    fn shape(&self) -> Shape;

    fn workspace_bytes(&self, width: usize) -> Result<usize, Error>;

    fn apply(
        &self,
        transpose: bool,
        width: usize,
        input: &[f64],
        output: &mut [f64],
    ) -> Result<(), Error>;
}

pub(crate) fn panel_shape(
    shape: Shape,
    transpose: bool,
    width: usize,
    input: &[f64],
    output: &[f64],
) -> Result<(), Error> {
    let shape = if transpose { shape.transpose() } else { shape };
    if shape.cols as u128 * width as u128 != input.len() as u128
        || shape.rows as u128 * width as u128 != output.len() as u128
    {
        return Err(Error::InvalidStructure(
            "operator panel shape does not match matrix dimensions",
        ));
    }
    if input.iter().any(|value| !value.is_finite()) {
        return Err(Error::InvalidValue("nonfinite operator input"));
    }
    Ok(())
}

impl<T: ExactFloat, I: Index, P: Index> MatrixOperator for SparseView<'_, T, I, P> {
    fn shape(&self) -> Shape {
        (*self).shape()
    }

    fn workspace_bytes(&self, _width: usize) -> Result<usize, Error> {
        Ok(0)
    }

    fn apply(
        &self,
        transpose: bool,
        width: usize,
        input: &[f64],
        output: &mut [f64],
    ) -> Result<(), Error> {
        let kernel = kira_matrix_core::support::RowKernel::new()?;
        panel_shape(self.shape(), transpose, width, input, output)?;
        output.fill(0.0);
        if width == 0 {
            return Ok(());
        }
        let view = if transpose { self.transpose() } else { *self };
        for (row, col, value) in view.entries() {
            let source = col as usize * width;
            let target = row as usize * width;
            kernel.add_scaled(
                &mut output[target..target + width],
                &input[source..source + width],
                value.exact_f64()?,
            );
        }
        validate_output(output)
    }
}

/// Subtracts the given feature means from every mathematical row lazily.
pub struct Centered<O> {
    inner: O,
    means: Vec<f64>,
}

impl<O: MatrixOperator> Centered<O> {
    pub fn new(inner: O, means: Vec<f64>) -> Result<Self, Error> {
        if inner.shape().cols != means.len() as u64 || means.iter().any(|value| !value.is_finite())
        {
            return Err(Error::InvalidValue("expected one finite mean per feature"));
        }
        Ok(Self { inner, means })
    }

    pub fn means(&self) -> &[f64] {
        &self.means
    }
}

impl<O: MatrixOperator> MatrixOperator for Centered<O> {
    fn shape(&self) -> Shape {
        self.inner.shape()
    }

    fn workspace_bytes(&self, width: usize) -> Result<usize, Error> {
        self.inner
            .workspace_bytes(width)?
            .checked_add(
                width
                    .checked_mul(size_of::<f64>())
                    .ok_or(Error::Overflow("centering workspace"))?,
            )
            .ok_or(Error::Overflow("centering workspace"))
    }

    fn apply(
        &self,
        transpose: bool,
        width: usize,
        input: &[f64],
        output: &mut [f64],
    ) -> Result<(), Error> {
        panel_shape(self.shape(), transpose, width, input, output)?;
        self.inner.apply(transpose, width, input, output)?;
        if width == 0 {
            return Ok(());
        }
        let mut correction = filled(width, 0.0)?;
        if transpose {
            for row in input.chunks_exact(width) {
                for (sum, &value) in correction.iter_mut().zip(row) {
                    *sum += value;
                }
            }
            for (&mean, feature) in self.means.iter().zip(output.chunks_exact_mut(width)) {
                for (value, &sum) in feature.iter_mut().zip(&correction) {
                    *value -= mean * sum;
                }
            }
        } else {
            for (&mean, feature) in self.means.iter().zip(input.chunks_exact(width)) {
                for (sum, &value) in correction.iter_mut().zip(feature) {
                    *sum += mean * value;
                }
            }
            for row in output.chunks_exact_mut(width) {
                for (value, &sum) in row.iter_mut().zip(&correction) {
                    *value -= sum;
                }
            }
        }
        validate_output(output)
    }
}

/// Applies finite column scale factors without modifying sparse storage.
pub struct Scaled<O> {
    inner: O,
    factors: Vec<f64>,
}

impl<O: MatrixOperator> Scaled<O> {
    pub fn new(inner: O, factors: Vec<f64>) -> Result<Self, Error> {
        if inner.shape().cols != factors.len() as u64
            || factors.iter().any(|value| !value.is_finite())
        {
            return Err(Error::InvalidValue(
                "expected one finite scale factor per feature",
            ));
        }
        Ok(Self { inner, factors })
    }
}

impl<O: MatrixOperator> MatrixOperator for Scaled<O> {
    fn shape(&self) -> Shape {
        self.inner.shape()
    }

    fn workspace_bytes(&self, width: usize) -> Result<usize, Error> {
        let scaled = self
            .factors
            .len()
            .checked_mul(width)
            .and_then(|length| length.checked_mul(size_of::<f64>()))
            .ok_or(Error::Overflow("scaling workspace"))?;
        self.inner
            .workspace_bytes(width)?
            .checked_add(scaled)
            .ok_or(Error::Overflow("scaling workspace"))
    }

    fn apply(
        &self,
        transpose: bool,
        width: usize,
        input: &[f64],
        output: &mut [f64],
    ) -> Result<(), Error> {
        panel_shape(self.shape(), transpose, width, input, output)?;
        if width == 0 {
            return Ok(());
        }
        if transpose {
            self.inner.apply(true, width, input, output)?;
            for (&factor, row) in self.factors.iter().zip(output.chunks_exact_mut(width)) {
                for value in row {
                    *value *= factor;
                }
            }
            validate_output(output)
        } else {
            let mut scaled = capacity(input.len())?;
            for (&factor, row) in self.factors.iter().zip(input.chunks_exact(width)) {
                scaled.extend(row.iter().map(|value| factor * value));
            }
            self.inner.apply(false, width, &scaled, output)
        }
    }
}

pub(crate) fn validate_output(output: &[f64]) -> Result<(), Error> {
    if output.iter().any(|value| !value.is_finite()) {
        return Err(Error::Overflow("matrix operator"));
    }
    Ok(())
}
