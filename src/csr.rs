//! Borrow canonical CSR inputs, allocating only for a real layout conversion.
use crate::{Error, Index, Layout, SparseMatrix, SparseView, Value};
pub enum Csr<'a, T, I = u64, P = u64> {
    Borrowed(SparseView<'a, T, I, P>),
    Converted(SparseMatrix<T, I, P>),
}
impl<'a, T: Value, I: Index, P: Index> Csr<'a, T, I, P> {
    pub fn new(input: SparseView<'a, T, I, P>, max_rows: usize) -> Result<Self, Error> {
        if input.shape().rows > max_rows as u64 {
            return Err(Error::LimitExceeded("CSR row count"));
        }
        if input.layout() == Layout::Csr {
            Ok(Self::Borrowed(input))
        } else {
            Ok(Self::Converted(input.to_layout(Layout::Csr)?))
        }
    }
    pub fn view(&self) -> SparseView<'_, T, I, P> {
        match self {
            Self::Borrowed(view) => *view,
            Self::Converted(matrix) => matrix.view(),
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::Shape;
    #[test]
    fn only_the_opposite_layout_is_copied() {
        let input =
            SparseView::new(Shape::new(1, 2), Layout::Csr, &[0u64, 1], &[1u32], &[7u32]).unwrap();
        let held = Csr::new(input, 1).unwrap();
        assert!(std::ptr::eq(input.data(), held.view().data()));
        assert!(std::ptr::eq(input.indices(), held.view().indices()));
        assert!(Csr::new(input.transpose(), 1).is_err());
        let converted = Csr::new(input.transpose(), 2).unwrap();
        assert_eq!(converted.view().layout(), Layout::Csr);
        assert_eq!(converted.view().get(1, 0).unwrap(), 7);
    }
}
