use std::{cmp::Ordering, collections::HashMap};

use kira_matrix_core::support::CompensatedSum;

use crate::{
    AccumulationMode, Error, Index, Layout, Shape, SparseMatrix, SparseView, Value, ZeroPolicy,
    capacity, check_hardware, filled,
};

/// Checked multiplication and subtraction for arithmetic values.
pub trait Arithmetic: Value {
    fn multiply(self, other: Self) -> Result<Self, Error>;
    fn subtract(self, other: Self) -> Result<Self, Error>;
}

macro_rules! int_arithmetic {
    ($($kind:ty),+) => {$(
        impl Arithmetic for $kind {
            fn multiply(self, other: Self) -> Result<Self, Error> {
                self.checked_mul(other).ok_or(Error::Overflow("integer multiplication"))
            }
            fn subtract(self, other: Self) -> Result<Self, Error> {
                self.checked_sub(other).ok_or(Error::Overflow("integer subtraction"))
            }
        }
    )+};
}
int_arithmetic!(u8, u16, u32, u64, i32, i64);

macro_rules! float_arithmetic {
    ($($kind:ty),+) => {$(
        impl Arithmetic for $kind {
            fn multiply(self, other: Self) -> Result<Self, Error> {
                let result = self * other;
                result.is_finite().then_some(result).ok_or(Error::Overflow("floating-point multiplication"))
            }
            fn subtract(self, other: Self) -> Result<Self, Error> {
                let result = self - other;
                result.is_finite().then_some(result).ok_or(Error::Overflow("floating-point subtraction"))
            }
        }
    )+};
}
float_arithmetic!(f32, f64);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Elementwise {
    Add,
    Subtract,
    Multiply,
}

/// Combines CSR/CSC matrices into the left input's layout. Add and subtract
/// merge the union of stored coordinates. Multiply intersects them.
pub fn elementwise<T, R, I, P, J, Q>(
    left: SparseView<'_, T, I, P>,
    right: SparseView<'_, R, J, Q>,
    op: Elementwise,
    zeros: ZeroPolicy,
) -> Result<SparseMatrix<T::Sum, J>, Error>
where
    T: Value,
    R: Value<Sum = T::Sum>,
    T::Sum: Arithmetic,
    I: Index,
    P: Index,
    J: Index,
    Q: Index,
{
    elementwise_limited(left, right, op, zeros, usize::MAX)
}

/// Stop before appending an entry that exceeds the materialization budget.
pub fn elementwise_limited<T, R, I, P, J, Q>(
    left: SparseView<'_, T, I, P>,
    right: SparseView<'_, R, J, Q>,
    op: Elementwise,
    zeros: ZeroPolicy,
    limit: usize,
) -> Result<SparseMatrix<T::Sum, J>, Error>
where
    T: Value,
    R: Value<Sum = T::Sum>,
    T::Sum: Arithmetic,
    I: Index,
    P: Index,
    J: Index,
    Q: Index,
{
    if left.shape() != right.shape() {
        return Err(Error::ShapeMismatch {
            left: left.shape(),
            right: right.shape(),
        });
    }
    if left.layout() != right.layout() {
        let right = right.to_layout::<J, Q>(left.layout())?;
        return elementwise_limited(left, right.view(), op, zeros, limit);
    }

    let mut offsets = capacity(left.indptr().len())?;
    let mut indices = Vec::new();
    let mut values = Vec::new();
    offsets.push(0);
    for major in 0..left.indptr().len() - 1 {
        let (a_indices, a_values) = left.segment(major).expect("validated segment");
        let (b_indices, b_values) = right.segment(major).expect("validated segment");
        let mut a = a_indices
            .iter()
            .map(|index| index.to_u64())
            .zip(a_values.iter().map(|v| v.widen()))
            .peekable();
        let mut b = b_indices
            .iter()
            .map(|index| index.to_u64())
            .zip(b_values.iter().map(|v| v.widen()))
            .peekable();
        while a.peek().is_some() || b.peek().is_some() {
            let edge = match (a.peek(), b.peek()) {
                (Some((i, _)), Some((j, _))) => i.cmp(j),
                (Some(_), None) => Ordering::Less,
                (None, Some(_)) => Ordering::Greater,
                (None, None) => break,
            };
            let (key, lhs, rhs) = match edge {
                Ordering::Less => {
                    let (key, value) = a.next().expect("peeked input");
                    (key, value, T::Sum::default())
                }
                Ordering::Greater => {
                    let (key, value) = b.next().expect("peeked input");
                    (key, T::Sum::default(), value)
                }
                Ordering::Equal => {
                    let (key, lhs) = a.next().expect("peeked input");
                    let (_, rhs) = b.next().expect("peeked input");
                    (key, lhs, rhs)
                }
            };
            let value = match op {
                Elementwise::Add => lhs.add(rhs)?,
                Elementwise::Subtract => lhs.subtract(rhs)?,
                Elementwise::Multiply if edge == Ordering::Equal => lhs.multiply(rhs)?,
                Elementwise::Multiply => continue,
            };
            if zeros == ZeroPolicy::Keep || !value.is_zero() {
                if indices.len() >= limit {
                    return Err(Error::LimitExceeded("elementwise output entries"));
                }
                indices.try_reserve(1).map_err(|_| Error::Allocation)?;
                values.try_reserve(1).map_err(|_| Error::Allocation)?;
                indices.push(J::from_u64(key)?);
                values.push(value);
            }
        }
        offsets.push(values.len() as u64);
    }
    SparseMatrix::new(left.shape(), left.layout(), offsets, indices, values)
}

/// Multiplies a sparse matrix by a dense vector using widened checked
/// products and sums. The vector is checked for finite values up front.
pub fn matvec<T: Value, I: Index, P: Index>(
    matrix: SparseView<'_, T, I, P>,
    input: &[T::Sum],
) -> Result<Vec<T::Sum>, Error>
where
    T::Sum: Arithmetic,
{
    check_hardware()?;
    if input.len() as u64 != matrix.shape().cols {
        return Err(Error::ShapeMismatch {
            left: matrix.shape(),
            right: Shape::new(input.len() as u64, 1),
        });
    }
    if input.iter().any(|value| !value.valid()) {
        return Err(Error::InvalidValue("nonfinite dense input"));
    }
    let rows = usize::try_from(matrix.shape().rows).map_err(|_| Error::Overflow("row count"))?;
    let mut output = filled(rows, CompensatedSum::<T::Sum>::default())?;
    for (row, col, value) in matrix.entries() {
        let sum = &mut output[row as usize];
        sum.push(value.widen().multiply(input[col as usize])?)?;
    }
    output.into_iter().map(CompensatedSum::finish).collect()
}

/// Limits for sparse matrix multiplication. Entry limits bound logical
/// candidate buffers, and the product limit bounds numeric work.
#[derive(Clone, Copy, Debug)]
pub struct ProductLimits {
    pub output_entries: usize,
    pub row_candidates: usize,
    pub products: u64,
}

/// Row-expansion sparse matrix multiplication. CSR inputs permit direct row
/// access without an internal conversion or full symbolic copy of the output.
pub fn spgemm<T, R, I, P, J, Q>(
    left: SparseView<'_, T, I, P>,
    right: SparseView<'_, R, J, Q>,
    limits: ProductLimits,
) -> Result<SparseMatrix<T::Sum, J>, Error>
where
    T: Value,
    R: Value<Sum = T::Sum>,
    T::Sum: Arithmetic,
    I: Index,
    P: Index,
    J: Index,
    Q: Index,
{
    spgemm_with_mode(left, right, limits, AccumulationMode::default())
}

pub fn spgemm_with_mode<T, R, I, P, J, Q>(
    left: SparseView<'_, T, I, P>,
    right: SparseView<'_, R, J, Q>,
    limits: ProductLimits,
    mode: AccumulationMode,
) -> Result<SparseMatrix<T::Sum, J>, Error>
where
    T: Value,
    R: Value<Sum = T::Sum>,
    T::Sum: Arithmetic,
    I: Index,
    P: Index,
    J: Index,
    Q: Index,
{
    check_hardware()?;
    if left.shape().cols != right.shape().rows {
        return Err(Error::ShapeMismatch {
            left: left.shape(),
            right: right.shape(),
        });
    }
    if left.layout() != Layout::Csr || right.layout() != Layout::Csr {
        return Err(Error::InvalidStructure(
            "sparse multiplication requires CSR inputs",
        ));
    }
    let mut offsets = capacity(left.indptr().len())?;
    let mut indices = Vec::new();
    let mut values = Vec::new();
    let mut products = 0_u64;
    let mut candidates = HashMap::<J, CompensatedSum<T::Sum>>::new();
    let mut row_values = Vec::new();
    offsets.push(0);
    for row in 0..left.indptr().len() - 1 {
        let (a_indices, a_values) = left.segment(row).expect("validated row");
        for (&inner, &a) in a_indices.iter().zip(a_values) {
            if a.is_zero() {
                continue;
            }
            let a = a.widen();
            let (b_indices, b_values) = right
                .segment(inner.to_u64() as usize)
                .expect("validated inner dimension");
            for (&col, &b) in b_indices.iter().zip(b_values) {
                if b.is_zero() {
                    continue;
                }
                if products == limits.products {
                    return Err(Error::LimitExceeded("intermediate products"));
                }
                products += 1;
                let product = a.multiply(b.widen())?;
                if let Some(sum) = candidates.get_mut(&col) {
                    sum.push_with(product, mode)?;
                } else {
                    if candidates.len() == limits.row_candidates {
                        return Err(Error::LimitExceeded("row candidates"));
                    }
                    candidates.try_reserve(1).map_err(|_| Error::Allocation)?;
                    let mut sum = CompensatedSum::default();
                    sum.push_with(product, mode)?;
                    candidates.insert(col, sum);
                }
            }
        }
        row_values
            .try_reserve(candidates.len())
            .map_err(|_| Error::Allocation)?;
        for (col, sum) in candidates.drain() {
            let value = sum.finish()?;
            if !value.is_zero() {
                row_values.push((col, value));
            }
        }
        if row_values.len() > limits.output_entries - values.len() {
            return Err(Error::LimitExceeded("product output entries"));
        }
        row_values.sort_unstable_by_key(|&(col, _)| col);
        indices
            .try_reserve(row_values.len())
            .map_err(|_| Error::Allocation)?;
        values
            .try_reserve(row_values.len())
            .map_err(|_| Error::Allocation)?;
        for (col, value) in row_values.drain(..) {
            indices.push(col);
            values.push(value);
        }
        offsets.push(values.len() as u64);
    }
    SparseMatrix::new(
        Shape::new(left.shape().rows, right.shape().cols),
        Layout::Csr,
        offsets,
        indices,
        values,
    )
}
