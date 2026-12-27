use std::{fmt, num::NonZeroUsize};

use crate::{
    Axis, DType, Error, ExactCast, Index, Layout, Numeric, Shape, SparseView, Value, filled,
};

/// A reduction result carrying the mathematical value independently of the
/// primitive type used for the sparse data.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WideSum {
    Integer(i128),
    Real(f64),
}

impl WideSum {
    pub fn zero(dtype: DType) -> Self {
        if matches!(dtype, DType::F32 | DType::F64) {
            Self::Real(0.0)
        } else {
            Self::Integer(0)
        }
    }

    pub fn add_value(&mut self, value: Numeric) -> Result<(), Error> {
        match (self, value) {
            (Self::Integer(sum), Numeric::Integer(value)) => {
                *sum = sum
                    .checked_add(value)
                    .ok_or(Error::Overflow("integer sum"))?;
            }
            (Self::Real(sum), Numeric::Float(value)) => *sum = Value::add(*sum, value)?,
            _ => return Err(Error::InvalidStructure("inconsistent reduction dtype")),
        }
        Ok(())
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
        let mut sum = WideSum::zero(T::DTYPE);
        for &value in self.data() {
            sum.add_value(value.numeric())?;
        }
        Ok(sum)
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
        let (count, _) = axis.order(self.shape().rows, self.shape().cols);
        let count = usize::try_from(count).map_err(|_| Error::Overflow("reduction axis"))?;
        let mut sums = filled(count, WideSum::zero(T::DTYPE))?;
        if matches!(
            (self.layout(), axis),
            (Layout::Csr, Axis::Rows) | (Layout::Csc, Axis::Columns)
        ) {
            crate::parallel::for_each_chunk_mut(&mut sums, 1, workers, |start, output| {
                for (major, sum) in (start..).zip(output) {
                    let (_, values) = self.segment(major).expect("validated segment");
                    for &value in values {
                        sum.add_value(value.numeric())?;
                    }
                }
                Ok(())
            })?;
        } else {
            for (row, col, value) in self.entries() {
                let (target, _) = axis.order(row, col);
                sums[target as usize].add_value(value.numeric())?;
            }
        }
        Ok(sums)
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
        let mut output = filled(rows, WideSum::zero(T::DTYPE))?;
        for (row, col, value) in self.entries() {
            output[row as usize].add_value(vector.product(col as usize, value.numeric())?)?;
        }
        Ok(output)
    }
}
