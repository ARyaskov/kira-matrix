use std::{fmt, num::NonZeroUsize};

use crate::{
    Axis, DType, Error, ExactCast, Index, Layout, Numeric, Parallelism, Shape, SparseView, Value,
    filled,
};

/// A reduction result carrying the mathematical value independently of the
/// primitive type used for the sparse data.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WideSum {
    Integer(i128),
    Real(f64),
}

/// Floating-point summation policy. Integer operations always check overflow.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AccumulationMode {
    /// Ordinary addition. Dense products can use the SIMD accumulation path.
    Fast,
    /// Neumaier compensation for rounded additions.
    #[default]
    Compensated,
    /// Compensated sums with fixed order per output coordinate.
    ///
    /// Independent rows can run in parallel without changing the result.
    /// This mode does not promise equality after permuting mathematical axes
    /// or with implementations that use fused multiply-add.
    Reproducible,
}

/// Neumaier compensation for real input and ordinary checked addition for integers.
#[derive(Clone, Copy, Debug, Default)]
pub struct CompensatedSum<T> {
    sum: T,
    correction: T,
}

impl<T: Value> CompensatedSum<T> {
    pub fn push(&mut self, value: T) -> Result<(), Error> {
        T::accumulate(&mut self.sum, &mut self.correction, value)
    }

    #[inline]
    pub fn push_with(&mut self, value: T, mode: AccumulationMode) -> Result<(), Error> {
        match mode {
            AccumulationMode::Fast => {
                self.sum = self.sum.add(value)?;
                Ok(())
            }
            AccumulationMode::Compensated | AccumulationMode::Reproducible => self.push(value),
        }
    }

    pub fn finish(self) -> Result<T, Error> {
        self.sum.add(self.correction)
    }
}

#[derive(Clone, Copy, Debug)]
pub enum WideAccumulator {
    Integer(i128),
    Real(CompensatedSum<f64>),
}

impl WideAccumulator {
    pub fn zero(dtype: DType) -> Self {
        if matches!(dtype, DType::F32 | DType::F64) {
            Self::Real(CompensatedSum::default())
        } else {
            Self::Integer(0)
        }
    }

    pub fn push(&mut self, value: Numeric) -> Result<(), Error> {
        match (self, value) {
            (Self::Integer(sum), Numeric::Integer(value)) => {
                *sum = sum
                    .checked_add(value)
                    .ok_or(Error::Overflow("integer sum"))?;
                Ok(())
            }
            (Self::Real(sum), Numeric::Float(value)) => sum.push(value),
            _ => Err(Error::InvalidStructure("inconsistent reduction dtype")),
        }
    }

    pub fn finish(self) -> Result<WideSum, Error> {
        match self {
            Self::Integer(value) => Ok(WideSum::Integer(value)),
            Self::Real(value) => Ok(WideSum::Real(value.finish()?)),
        }
    }
}

impl fmt::Display for WideSum {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Integer(value) => write!(f, "{value}"),
            Self::Real(value) => write!(f, "{value}"),
        }
    }
}

/// Dense vector using the same conversions for buffered and backed input.
pub enum ReductionVector {
    Integer(Vec<i128>),
    Real(Vec<f64>),
}

impl ReductionVector {
    pub fn new(dtype: DType, input: &[Numeric]) -> Result<Self, Error> {
        if matches!(dtype, DType::F32 | DType::F64) {
            let mut vector = crate::capacity(input.len())?;
            for &value in input {
                vector.push(f64::from_numeric(value)?);
            }
            Ok(Self::Real(vector))
        } else {
            let mut vector = crate::capacity(input.len())?;
            for &value in input {
                let Numeric::Integer(value) = value else {
                    return Err(Error::InvalidValue(
                        "integer matrix requires an integer vector",
                    ));
                };
                vector.push(value);
            }
            Ok(Self::Integer(vector))
        }
    }

    pub fn product(&self, index: usize, value: Numeric) -> Result<Numeric, Error> {
        match (self, value) {
            (Self::Integer(vector), Numeric::Integer(value)) => value
                .checked_mul(vector[index])
                .ok_or(Error::Overflow("integer multiplication"))
                .map(Numeric::Integer),
            (Self::Real(vector), Numeric::Float(value)) => {
                Ok(Numeric::Float(value * vector[index]))
            }
            _ => Err(Error::InvalidStructure("inconsistent matrix-vector dtype")),
        }
    }
}

impl<T: ExactCast, I: Index, P: Index> SparseView<'_, T, I, P> {
    /// Sums integer input in checked i128 and real input in f64.
    pub fn sum_wide(self) -> Result<WideSum, Error> {
        let mut sum = WideAccumulator::zero(T::DTYPE);
        for &value in self.data() {
            sum.push(value.numeric())?;
        }
        sum.finish()
    }

    /// Sums across the opposite axis with the same accumulator as backed reductions.
    pub fn sums_wide_parallel(
        self,
        axis: Axis,
        workers: NonZeroUsize,
    ) -> Result<Vec<WideSum>, Error>
    where
        T: Sync,
        I: Sync,
        P: Sync,
    {
        self.sums_wide_parallel_with_config(axis, workers.into())
    }

    pub fn sums_wide_parallel_with_config(
        self,
        axis: Axis,
        parallelism: Parallelism,
    ) -> Result<Vec<WideSum>, Error>
    where
        T: Sync,
        I: Sync,
        P: Sync,
    {
        let (count, _) = axis.order(self.shape().rows, self.shape().cols);
        let count = usize::try_from(count).map_err(|_| Error::Overflow("reduction axis"))?;
        let mut sums = filled(count, WideAccumulator::zero(T::DTYPE))?;
        if matches!(
            (self.layout(), axis),
            (Layout::Csr, Axis::Rows) | (Layout::Csc, Axis::Columns)
        ) {
            crate::parallel::for_each_chunk_mut(
                &mut sums,
                1,
                self.indptr(),
                crate::parallel::Workload::Reduction,
                parallelism,
                |start, output| {
                    for (major, sum) in (start..).zip(output) {
                        let (_, values) = self.segment(major).expect("validated segment");
                        for &value in values {
                            sum.push(value.numeric())?;
                        }
                    }
                    Ok(())
                },
            )?;
        } else {
            for (row, col, value) in self.entries() {
                let (target, _) = axis.order(row, col);
                sums[target as usize].push(value.numeric())?;
            }
        }
        sums.into_iter().map(WideAccumulator::finish).collect()
    }

    /// Multiplies with checked i128 integer products (including signed vector
    /// entries for unsigned sparse input) or finite f64 products.
    pub fn matvec_wide(self, input: &[Numeric]) -> Result<Vec<WideSum>, Error> {
        let shape = self.shape();
        if input.len() as u64 != shape.cols {
            return Err(Error::ShapeMismatch {
                left: shape,
                right: Shape::new(input.len() as u64, 1),
            });
        }
        let rows = usize::try_from(shape.rows).map_err(|_| Error::Overflow("row count"))?;
        let vector = ReductionVector::new(T::DTYPE, input)?;
        let mut output = filled(rows, WideAccumulator::zero(T::DTYPE))?;
        for (row, col, value) in self.entries() {
            output[row as usize].push(vector.product(col as usize, value.numeric())?)?;
        }
        output.into_iter().map(WideAccumulator::finish).collect()
    }
}
