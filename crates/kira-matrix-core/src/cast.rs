use crate::{Error, ExactFloat, Index, SparseMatrix, SparseView, Transform};

/// An exact intermediate for the supported primitive values.
#[derive(Clone, Copy, Debug)]
pub enum Numeric {
    Integer(i128),
    Float(f64),
}

/// Checked dtype conversions for the supported primitive matrix values.
pub trait ExactCast: ExactFloat + 'static {
    fn numeric(self) -> Numeric;
    fn from_numeric(value: Numeric) -> Result<Self, Error>;
}

const CONVERSION: Error =
    Error::InvalidValue("value cannot be represented exactly in the target dtype");

impl Numeric {
    /// Check measurement semantics without rounding integers through f64.
    pub fn validate_count(self, fractional: bool, binary: bool) -> Result<(), Error> {
        let valid = match self {
            Self::Integer(v) => {
                v >= 0 && (fractional || v <= i128::from(u64::MAX)) && (!binary || v <= 1)
            }
            Self::Float(v) => {
                v.is_finite()
                    && v >= 0.0
                    && (fractional || (v.fract() == 0.0 && v < 18_446_744_073_709_551_616.0))
                    && (!binary || v == 0.0 || v == 1.0)
            }
        };
        if valid {
            Ok(())
        } else {
            Err(Error::InvalidValue(
                "value conflicts with declared measurement state",
            ))
        }
    }

    fn to_integer(self) -> Result<i128, Error> {
        match self {
            Self::Integer(value) => Ok(value),
            Self::Float(value)
                if value.is_finite()
                    && value.fract() == 0.0
                    && value >= i64::MIN as f64
                    && value < 18_446_744_073_709_551_616.0 =>
            {
                Ok(value as i128)
            }
            Self::Float(_) => Err(CONVERSION),
        }
    }

    fn to_float(self) -> Result<f64, Error> {
        match self {
            Self::Float(value) if value.is_finite() => Ok(value),
            Self::Float(_) => Err(CONVERSION),
            Self::Integer(value) if value < 0 => {
                i64::try_from(value).map_err(|_| CONVERSION)?.exact_f64()
            }
            Self::Integer(value) => u64::try_from(value).map_err(|_| CONVERSION)?.exact_f64(),
        }
    }
}

macro_rules! integer {
    ($($ty:ty),+) => {$(
        impl ExactCast for $ty {
            fn numeric(self) -> Numeric { Numeric::Integer(i128::from(self)) }
            fn from_numeric(value: Numeric) -> Result<Self, Error> {
                Self::try_from(value.to_integer()?).map_err(|_| CONVERSION)
            }
        }
    )+};
}
integer!(u8, u16, u32, u64, i32, i64);

impl ExactCast for bool {
    fn numeric(self) -> Numeric {
        Numeric::Integer(i128::from(self))
    }
    fn from_numeric(value: Numeric) -> Result<Self, Error> {
        match value.to_integer()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(CONVERSION),
        }
    }
}

impl ExactCast for f64 {
    fn numeric(self) -> Numeric {
        Numeric::Float(self)
    }
    fn from_numeric(value: Numeric) -> Result<Self, Error> {
        value.to_float()
    }
}

impl ExactCast for f32 {
    fn numeric(self) -> Numeric {
        Numeric::Float(f64::from(self))
    }
    fn from_numeric(value: Numeric) -> Result<Self, Error> {
        let value = value.to_float()?;
        let narrowed = value as Self;
        if f64::from(narrowed) == value {
            Ok(narrowed)
        } else {
            Err(CONVERSION)
        }
    }
}

impl<T: ExactCast, I: Index, P: Index> SparseView<'_, T, I, P> {
    /// Converts all values exactly and retains the sparse structure.
    pub fn cast<U: ExactCast>(self) -> Result<SparseMatrix<U, I, P>, Error> {
        self.map_zero_preserving(|value| U::from_numeric(value.numeric()))
    }

    /// Scales stored values after an exact conversion to f64.
    pub fn scale(self, factor: f64) -> Result<SparseMatrix<f64, I, P>, Error> {
        crate::pipeline::apply_single(self, Transform::Scale(factor))
    }

    /// Clips stored values to an interval containing zero.
    pub fn clip(self, min: f64, max: f64) -> Result<SparseMatrix<f64, I, P>, Error> {
        crate::pipeline::apply_single(self, Transform::Clip { min, max })
    }
}

impl<T: ExactCast, I: Index, P: Index> SparseMatrix<T, I, P> {
    /// Converts the values exactly, taking ownership of existing offsets and
    /// indices. When the scalar type already matches, reuses its buffer too.
    pub fn cast_into<U: ExactCast>(self) -> Result<SparseMatrix<U, I, P>, Error> {
        let view = self.view();
        let (shape, layout) = (view.shape(), view.layout());
        let (offsets, indices, mut values) = self.into_parts();
        let owned_values = &mut values as &mut dyn std::any::Any;
        let converted = if let Some(values) = owned_values.downcast_mut::<Vec<U>>() {
            std::mem::take(values)
        } else {
            let mut converted = crate::capacity(values.len())?;
            for value in values {
                converted.push(U::from_numeric(value.numeric())?);
            }
            converted
        };
        SparseMatrix::new(shape, layout, offsets, indices, converted)
    }
}

/// Validate raw values before any lossy conversion or duplicate reduction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MeasurementValidator {
    #[default]
    Finite,
    Counts,
    Fractional,
    Binary,
}
impl MeasurementValidator {
    pub fn check(self, value: Numeric) -> Result<(), Error> {
        match self {
            Self::Finite => match value {
                Numeric::Float(v) if !v.is_finite() => {
                    Err(Error::InvalidValue("nonfinite measurement"))
                }
                _ => Ok(()),
            },
            _ => value.validate_count(self == Self::Fractional, self == Self::Binary),
        }
    }
    pub fn check_slice<T: ExactCast>(self, values: &[T]) -> Result<(), Error> {
        values.iter().try_for_each(|v| self.check(v.numeric()))
    }
}
