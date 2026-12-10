use crate::{Axis, Error, Index, SparseView, Value, filled};

/// Converts a stored value to f64 only when exactly representable.
pub trait ExactFloat: Value {
    fn exact_f64(self) -> Result<f64, Error>;
}

fn check_integer_precision(magnitude: u64) -> Result<(), Error> {
    let bits = u64::BITS - magnitude.leading_zeros();
    if bits.saturating_sub(magnitude.trailing_zeros()) > f64::MANTISSA_DIGITS {
        return Err(Error::InvalidValue(
            "integer is not exactly representable in f64",
        ));
    }
    Ok(())
}

impl ExactFloat for u64 {
    fn exact_f64(self) -> Result<f64, Error> {
        check_integer_precision(self)?;
        Ok(self as f64)
    }
}

impl ExactFloat for i64 {
    fn exact_f64(self) -> Result<f64, Error> {
        check_integer_precision(self.unsigned_abs())?;
        Ok(self as f64)
    }
}

macro_rules! lossless_float {
    ($($kind:ty),+) => {$(
        impl ExactFloat for $kind {
            fn exact_f64(self) -> Result<f64, Error> { Ok(f64::from(self)) }
        }
    )+};
}
lossless_float!(bool, u8, u16, u32, i32, f32, f64);

/// Per-axis moments. Undefined values are represented by None.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moments {
    pub count: u64,
    pub stored: u64,
    pub nonzero: u64,
    pub mean: Option<f64>,
    pub variance: Option<f64>,
    pub min: Option<f64>,
    pub max: Option<f64>,
}

#[derive(Clone, Copy, Default)]
struct Running {
    stored: u64,
    nonzero: u64,
    mean: f64,
    m2: f64,
    min: f64,
    max: f64,
}

impl Running {
    fn observe(&mut self, value: f64) {
        self.stored += 1;
        self.nonzero += u64::from(value != 0.0);
        if self.stored == 1 {
            self.mean = value;
            self.min = value;
            self.max = value;
        } else {
            let delta = value - self.mean;
            self.mean += delta / self.stored as f64;
            self.m2 += delta * (value - self.mean);
            self.min = self.min.min(value);
            self.max = self.max.max(value);
        }
    }

    fn finish(self, count: u64, ddof: u64) -> Result<Moments, Error> {
        let mut result = Moments {
            count,
            stored: self.stored,
            nonzero: self.nonzero,
            mean: None,
            variance: None,
            min: None,
            max: None,
        };
        if count == 0 {
            return Ok(result);
        }

        let zeros = count - self.stored;
        let weight = self.stored as f64 / count as f64;
        let mean = self.mean * weight;
        let m2 = if zeros == 0 {
            self.m2
        } else {
            self.m2 + ((self.mean * weight) * self.mean) * zeros as f64
        };
        if !mean.is_finite() || !m2.is_finite() {
            return Err(Error::Overflow("statistical moments"));
        }

        result.mean = Some(mean);
        result.variance = count
            .checked_sub(ddof)
            .filter(|&n| n != 0)
            .map(|n| m2.max(0.0) / n as f64);
        result.min = Some(if zeros == 0 {
            self.min
        } else {
            self.min.min(0.0)
        });
        result.max = Some(if zeros == 0 {
            self.max
        } else {
            self.max.max(0.0)
        });
        Ok(result)
    }
}

impl<T: ExactFloat, I: Index, P: Index> SparseView<'_, T, I, P> {
    /// Uses Welford updates over stored values followed by a single merge
    /// with all implicit zeros. Work is linear in nnz and output length.
    pub fn moments(self, axis: Axis, ddof: u64) -> Result<Vec<Moments>, Error> {
        let (length, count) = axis.order(self.shape().rows, self.shape().cols);
        let length = usize::try_from(length).map_err(|_| Error::Overflow("axis length"))?;
        let mut running = filled(length, Running::default())?;
        for (row, col, value) in self.entries() {
            let (index, _) = axis.order(row, col);
            running[index as usize].observe(value.exact_f64()?);
        }
        running
            .into_iter()
            .map(|values| values.finish(count, ddof))
            .collect()
    }

    pub fn log1p(self) -> Result<crate::SparseMatrix<f64, I, P>, Error> {
        self.map_zero_preserving(|value| {
            let value = value.exact_f64()?;
            if value <= -1.0 {
                return Err(Error::InvalidValue("log1p requires values greater than -1"));
            }
            Ok(value.ln_1p())
        })
    }

    pub fn sqrt(self) -> Result<crate::SparseMatrix<f64, I, P>, Error> {
        self.map_zero_preserving(|value| {
            let value = value.exact_f64()?;
            if value < 0.0 {
                return Err(Error::InvalidValue(
                    "square root requires nonnegative values",
                ));
            }
            Ok(value.sqrt())
        })
    }

    /// Scales each nonnegative row to a target sum, preserving empty rows.
    /// Returned f64 results may be rounded by normalization arithmetic.
    pub fn normalize_rows(self, target: f64) -> Result<crate::SparseMatrix<f64, u64>, Error> {
        if !target.is_finite() || target <= 0.0 {
            return Err(Error::InvalidValue(
                "normalization target must be finite and positive",
            ));
        }
        let row_count =
            usize::try_from(self.shape().rows).map_err(|_| Error::Overflow("row count"))?;
        let mut sums = filled(row_count, 0.0_f64)?;
        for (row, _, value) in self.entries() {
            let value = value.exact_f64()?;
            if value < 0.0 {
                return Err(Error::InvalidValue(
                    "normalization requires nonnegative values",
                ));
            }
            let sum = &mut sums[row as usize];
            *sum = sum.add(value)?;
        }
        let mut transformed = crate::capacity(self.nnz())?;
        for (row, col, value) in self.entries() {
            let value = value.exact_f64()?;
            let total = sums[row as usize];
            let normalized = if total == 0.0 {
                0.0
            } else {
                (value / total) * target
            };
            transformed.push((row, col, normalized));
        }
        crate::CooMatrix::new(self.shape(), transformed)?.compress(
            self.layout(),
            crate::DuplicatePolicy::Reject,
            crate::ZeroPolicy::Keep,
        )
    }
}
