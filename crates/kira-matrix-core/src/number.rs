use crate::Error;

mod sealed {
    pub trait Sealed {}
    impl Sealed for bool {}
    impl Sealed for u8 {}
    impl Sealed for u16 {}
    impl Sealed for u32 {}
    impl Sealed for u64 {}
    impl Sealed for i32 {}
    impl Sealed for i64 {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// Independently selectable width of a sparse coordinate or offset.
pub trait Index: sealed::Sealed + Copy + Ord + Default + std::hash::Hash {
    fn to_u64(self) -> u64;
    fn from_u64(value: u64) -> Result<Self, Error>;
}

macro_rules! index {
    ($($type:ty),+) => {$(
        impl Index for $type {
            fn to_u64(self) -> u64 { self.into() }

            fn from_u64(value: u64) -> Result<Self, Error> {
                Self::try_from(value).map_err(|_| Error::Overflow("index conversion"))
            }
        }
    )+};
}
index!(u32, u64);

/// Physical representation of the stored values.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DType {
    Bool,
    U8,
    U16,
    U32,
    U64,
    I32,
    I64,
    F32,
    F64,
}

/// Values accepted by canonical matrices. Floating-point values must be finite.
pub trait Value: sealed::Sealed + Copy + Default + PartialEq {
    const DTYPE: DType;
    type Sum: Value;
    fn valid(self) -> bool;
    fn is_zero(self) -> bool {
        self == Self::default()
    }
    fn add(self, other: Self) -> Result<Self, Error>;

    #[doc(hidden)]
    fn accumulate(sum: &mut Self, _correction: &mut Self, value: Self) -> Result<(), Error> {
        *sum = sum.add(value)?;
        Ok(())
    }

    fn widen(self) -> Self::Sum;
}

macro_rules! integer_value {
    ($type:ty, $dtype:ident, $sum:ty) => {
        impl Value for $type {
            const DTYPE: DType = DType::$dtype;
            type Sum = $sum;
            fn valid(self) -> bool {
                true
            }
            fn add(self, other: Self) -> Result<Self, Error> {
                self.checked_add(other)
                    .ok_or(Error::Overflow("integer addition"))
            }
            fn widen(self) -> Self::Sum {
                self.into()
            }
        }
    };
}
integer_value!(u8, U8, u64);
integer_value!(u16, U16, u64);
integer_value!(u32, U32, u64);
integer_value!(u64, U64, u64);
integer_value!(i32, I32, i64);
integer_value!(i64, I64, i64);

macro_rules! float_value {
    ($type:ty, $dtype:ident) => {
        impl Value for $type {
            const DTYPE: DType = DType::$dtype;
            type Sum = f64;
            fn valid(self) -> bool {
                self.is_finite()
            }
            fn add(self, other: Self) -> Result<Self, Error> {
                let sum = self + other;
                sum.is_finite()
                    .then_some(sum)
                    .ok_or(Error::Overflow("floating-point addition"))
            }
            fn accumulate(sum: &mut Self, correction: &mut Self, value: Self) -> Result<(), Error> {
                let next = sum.add(value)?;
                let lost = if sum.abs() >= value.abs() {
                    (*sum - next) + value
                } else {
                    (value - next) + *sum
                };
                *correction = correction.add(lost)?;
                *sum = next;
                Ok(())
            }

            fn widen(self) -> Self::Sum {
                self.into()
            }
        }
    };
}
float_value!(f32, F32);
float_value!(f64, F64);

impl Value for bool {
    const DTYPE: DType = DType::Bool;
    type Sum = u64;
    fn valid(self) -> bool {
        true
    }
    fn add(self, other: Self) -> Result<Self, Error> {
        Ok(self || other)
    }
    fn widen(self) -> Self::Sum {
        self.into()
    }
}
