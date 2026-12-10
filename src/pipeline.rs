use crate::{Error, ExactFloat, Index, SparseMatrix, SparseView};

/// An elementwise operation that leaves mathematical zero unchanged.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Transform {
    Scale(f64),
    Clip { min: f64, max: f64 },
    Log1p,
    Sqrt,
    Binarize,
}

impl Transform {
    fn apply(self, value: f64) -> Result<f64, Error> {
        let output = match self {
            Self::Scale(factor) if factor.is_finite() => value * factor,
            Self::Scale(_) => return Err(Error::InvalidValue("scale factor must be finite")),
            Self::Clip { min, max }
                if min.is_finite() && max.is_finite() && min <= 0.0 && max >= 0.0 =>
            {
                value.clamp(min, max)
            }
            Self::Clip { .. } => {
                return Err(Error::InvalidValue(
                    "sparse clipping needs finite bounds containing zero",
                ));
            }
            Self::Log1p if value > -1.0 => value.ln_1p(),
            Self::Log1p => {
                return Err(Error::InvalidValue("log1p requires values greater than -1"));
            }
            Self::Sqrt if value >= 0.0 => value.sqrt(),
            Self::Sqrt => {
                return Err(Error::InvalidValue(
                    "square root requires nonnegative values",
                ));
            }
            Self::Binarize => f64::from(value != 0.0),
        };
        output
            .is_finite()
            .then_some(output)
            .ok_or(Error::Overflow("sparse transformation"))
    }
}

/// A reusable plan for fusing value-only transforms into one sparse pass.
#[derive(Clone, Debug)]
pub struct TransformPlan {
    operations: Vec<Transform>,
}

impl TransformPlan {
    pub fn new(operations: Vec<Transform>) -> Result<Self, Error> {
        if operations.is_empty() {
            return Err(Error::InvalidStructure(
                "transform plan requires at least one operation",
            ));
        }
        for &operation in &operations {
            operation.apply(0.0)?;
        }
        Ok(Self { operations })
    }

    pub fn operations(&self) -> &[Transform] {
        &self.operations
    }

    pub fn execute<T: ExactFloat, I: Index, P: Index>(
        &self,
        input: SparseView<'_, T, I, P>,
    ) -> Result<SparseMatrix<f64, I, P>, Error> {
        input.map_zero_preserving(|value| {
            self.operations
                .iter()
                .try_fold(value.exact_f64()?, |value, operation| {
                    operation.apply(value)
                })
        })
    }
}

pub(crate) fn apply_single<T: ExactFloat, I: Index, P: Index>(
    input: SparseView<'_, T, I, P>,
    op: Transform,
) -> Result<SparseMatrix<f64, I, P>, Error> {
    input.map_zero_preserving(|value| op.apply(value.exact_f64()?))
}
