use kira_matrix_core::support::RowKernel;

use crate::{AccumulationMode, Error, ExactFloat, Index, Shape, SparseView, capacity, filled};

/// A matrix exposed by forward and transpose multiplication. Panels are
/// row-major and contain `width` right-hand sides. Implementations overwrite
/// the output and report additional workspace in bytes, excluding panels.
pub trait MatrixOperator {
    fn shape(&self) -> Shape;

    fn workspace_bytes(&self, width: usize) -> Result<usize, Error> {
        self.workspace_bytes_with_mode(width, AccumulationMode::default())
    }

    /// Maximum auxiliary memory required by either direction.
    fn workspace_bytes_with_mode(
        &self,
        width: usize,
        mode: AccumulationMode,
    ) -> Result<usize, Error>;

    fn apply(
        &self,
        transpose: bool,
        width: usize,
        input: &[f64],
        output: &mut [f64],
    ) -> Result<(), Error> {
        self.apply_with_mode(transpose, width, input, output, AccumulationMode::default())
    }

    fn apply_with_mode(
        &self,
        transpose: bool,
        width: usize,
        input: &[f64],
        output: &mut [f64],
        mode: AccumulationMode,
    ) -> Result<(), Error>;
}

/// Adds scaled rows with the same accumulation policy as sparse SpMM.
pub(crate) struct PanelSum<'a> {
    kernel: RowKernel,
    panel: &'a mut [f64],
    corrections: Vec<f64>,
}

impl<'a> PanelSum<'a> {
    pub(crate) fn new(panel: &'a mut [f64], mode: AccumulationMode) -> Result<Self, Error> {
        let kernel = RowKernel::new()?;
        let corrections = if mode == AccumulationMode::Fast {
            Vec::new()
        } else {
            filled(panel.len(), 0.0)?
        };
        Ok(Self {
            kernel,
            panel,
            corrections,
        })
    }

    pub(crate) fn add(&mut self, offset: usize, input: &[f64], weight: f64) -> Result<(), Error> {
        let range = offset..offset + input.len();
        let correction = if self.corrections.is_empty() {
            &mut []
        } else {
            &mut self.corrections[range.clone()]
        };
        self.kernel
            .accumulate_scaled(&mut self.panel[range], correction, input, weight)
    }

    /// Exposes the terms separately to retain the compensation when scaling
    /// or combining several partial panels.
    #[cfg(feature = "linalg")]
    pub(crate) fn parts(&self, offset: usize, len: usize) -> (&[f64], &[f64]) {
        let range = offset..offset + len;
        let corrections = if self.corrections.is_empty() {
            &[]
        } else {
            &self.corrections[range.clone()]
        };
        (&self.panel[range], corrections)
    }

    #[cfg(feature = "linalg")]
    pub(crate) fn add_parts(
        &mut self,
        offset: usize,
        (sum, correction): (&[f64], &[f64]),
        weight: f64,
    ) -> Result<(), Error> {
        self.add(offset, sum, weight)?;
        if !correction.is_empty() {
            self.add(offset, correction, weight)?;
        }
        Ok(())
    }

    pub(crate) fn finish(self) -> Result<(), Error> {
        RowKernel::finish_accumulation(self.panel, &self.corrections)
    }
}

pub(crate) fn compensation_bytes(
    shape: Shape,
    width: usize,
    mode: AccumulationMode,
) -> Result<usize, Error> {
    if mode == AccumulationMode::Fast || width == 0 {
        return Ok(0);
    }
    usize::try_from(shape.rows.max(shape.cols))
        .ok()
        .and_then(|extent| extent.checked_mul(width))
        .and_then(|elements| elements.checked_mul(size_of::<f64>()))
        .ok_or(Error::Overflow("operator compensation workspace"))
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

    fn workspace_bytes_with_mode(
        &self,
        width: usize,
        mode: AccumulationMode,
    ) -> Result<usize, Error> {
        compensation_bytes(self.shape(), width, mode)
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
        let view = if transpose { self.transpose() } else { *self };
        for (row, col, value) in view.entries() {
            let source = col as usize * width;
            let target = row as usize * width;
            sum.add(target, &input[source..source + width], value.exact_f64()?)?;
        }
        sum.finish()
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

    fn workspace_bytes_with_mode(
        &self,
        width: usize,
        mode: AccumulationMode,
    ) -> Result<usize, Error> {
        self.inner
            .workspace_bytes_with_mode(width, mode)?
            .checked_add(
                width
                    .checked_mul(
                        size_of::<f64>() * if mode == AccumulationMode::Fast { 1 } else { 2 },
                    )
                    .ok_or(Error::Overflow("centering workspace"))?,
            )
            .ok_or(Error::Overflow("centering workspace"))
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
        self.inner
            .apply_with_mode(transpose, width, input, output, mode)?;
        if width == 0 {
            return Ok(());
        }
        let mut correction = filled(width, 0.0)?;
        let mut sum = PanelSum::new(&mut correction, mode)?;
        if transpose {
            for row in input.chunks_exact(width) {
                sum.add(0, row, 1.0)?;
            }
            sum.finish()?;
            for (&mean, feature) in self.means.iter().zip(output.chunks_exact_mut(width)) {
                for (value, &sum) in feature.iter_mut().zip(&correction) {
                    *value -= mean * sum;
                }
            }
        } else {
            for (&mean, feature) in self.means.iter().zip(input.chunks_exact(width)) {
                sum.add(0, feature, mean)?;
            }
            sum.finish()?;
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

    fn workspace_bytes_with_mode(
        &self,
        width: usize,
        mode: AccumulationMode,
    ) -> Result<usize, Error> {
        let scaled = self
            .factors
            .len()
            .checked_mul(width)
            .and_then(|length| length.checked_mul(size_of::<f64>()))
            .ok_or(Error::Overflow("scaling workspace"))?;
        self.inner
            .workspace_bytes_with_mode(width, mode)?
            .checked_add(scaled)
            .ok_or(Error::Overflow("scaling workspace"))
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
        if width == 0 {
            return Ok(());
        }
        if transpose {
            self.inner
                .apply_with_mode(true, width, input, output, mode)?;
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
            self.inner
                .apply_with_mode(false, width, &scaled, output, mode)
        }
    }
}

pub(crate) fn validate_output(output: &[f64]) -> Result<(), Error> {
    if output.iter().any(|value| !value.is_finite()) {
        return Err(Error::Overflow("matrix operator"));
    }
    Ok(())
}
