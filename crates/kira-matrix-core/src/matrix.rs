use crate::{Error, Index, Value, capacity, filled};

/// Dimensions of the mathematical matrix, independent of storage orientation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Shape {
    pub rows: u64,
    pub cols: u64,
}

impl Shape {
    pub const fn new(rows: u64, cols: u64) -> Self {
        Self { rows, cols }
    }

    pub const fn transpose(self) -> Self {
        Self::new(self.cols, self.rows)
    }

    pub(crate) fn check(self, row: u64, col: u64) -> Result<(), Error> {
        if row >= self.rows || col >= self.cols {
            return Err(Error::Coordinate {
                row,
                col,
                shape: self,
            });
        }
        Ok(())
    }
}

/// Physical compressed orientation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Layout {
    Csr,
    Csc,
}

impl Layout {
    pub const fn opposite(self) -> Self {
        match self {
            Self::Csr => Self::Csc,
            Self::Csc => Self::Csr,
        }
    }

    pub const fn order(self, first: u64, second: u64) -> (u64, u64) {
        match self {
            Self::Csr => (first, second),
            Self::Csc => (second, first),
        }
    }

    pub fn major_len(self, shape: Shape) -> Result<usize, Error> {
        let (major, _) = self.order(shape.rows, shape.cols);
        usize::try_from(major).map_err(|_| Error::Overflow("major dimension"))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DuplicatePolicy {
    Reject,
    Sum,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ZeroPolicy {
    Keep,
    Drop,
}

/// A validated immutable view in CSR or CSC. Offsets and indices may have
/// different widths. The owner must retain the slices for the view's lifetime.
#[derive(Clone, Copy, Debug)]
pub struct SparseView<'a, T, I = u32, P = u64> {
    shape: Shape,
    layout: Layout,
    indptr: &'a [P],
    indices: &'a [I],
    data: &'a [T],
}

impl<'a, T: Value, I: Index, P: Index> SparseView<'a, T, I, P> {
    /// Validates offsets, bounds, strict segment ordering and finite values.
    pub fn new(
        shape: Shape,
        layout: Layout,
        indptr: &'a [P],
        indices: &'a [I],
        data: &'a [T],
    ) -> Result<Self, Error> {
        let (major, minor) = layout.order(shape.rows, shape.cols);
        if major.checked_add(1) != Some(indptr.len() as u64) || indptr[0].to_u64() != 0 {
            return Err(Error::InvalidStructure(
                "expected one offset per segment plus a terminal offset, starting at zero",
            ));
        }
        if indices.len() != data.len() || indptr[indptr.len() - 1].to_u64() != data.len() as u64 {
            return Err(Error::InvalidStructure(
                "terminal offset, index length and value length must match",
            ));
        }
        for pair in indptr.windows(2) {
            let start = pair[0].to_u64();
            let end = pair[1].to_u64();
            if start > end || end > data.len() as u64 {
                return Err(Error::InvalidStructure(
                    "offsets must be monotone and in bounds",
                ));
            }
            let segment = &indices[start as usize..end as usize];
            if segment.last().is_some_and(|index| index.to_u64() >= minor)
                || !segment.windows(2).all(|pair| pair[0] < pair[1])
            {
                return Err(Error::InvalidStructure(
                    "segment indices must be in bounds and strictly increasing",
                ));
            }
        }
        if !data.iter().all(|value| value.valid()) {
            return Err(Error::InvalidValue("nonfinite stored value"));
        }
        Ok(Self {
            shape,
            layout,
            indptr,
            indices,
            data,
        })
    }

    pub fn shape(self) -> Shape {
        self.shape
    }
    pub fn layout(self) -> Layout {
        self.layout
    }
    pub fn indptr(self) -> &'a [P] {
        self.indptr
    }
    pub fn indices(self) -> &'a [I] {
        self.indices
    }
    pub fn data(self) -> &'a [T] {
        self.data
    }
    pub fn nnz(self) -> usize {
        self.data.len()
    }
    pub fn count_nonzero(self) -> usize {
        self.data.iter().filter(|value| !value.is_zero()).count()
    }

    pub fn transpose(self) -> Self {
        Self {
            shape: self.shape.transpose(),
            layout: self.layout.opposite(),
            ..self
        }
    }

    pub fn segment(self, major: usize) -> Option<(&'a [I], &'a [T])> {
        let offsets = self.indptr.get(major..)?.first_chunk::<2>()?;
        let range = offsets[0].to_u64() as usize..offsets[1].to_u64() as usize;
        Some((&self.indices[range.clone()], &self.data[range]))
    }

    /// Iterates over stored coordinates in physical order, including stored zeros.
    pub fn entries(self) -> impl Iterator<Item = (u64, u64, T)> + use<'a, T, I, P> {
        self.indptr
            .windows(2)
            .enumerate()
            .flat_map(move |(major, pair)| {
                let range = pair[0].to_u64() as usize..pair[1].to_u64() as usize;
                self.indices[range.clone()]
                    .iter()
                    .zip(&self.data[range])
                    .map(move |(&minor, &value)| {
                        let (row, col) = self.layout.order(major as u64, minor.to_u64());
                        (row, col, value)
                    })
            })
    }

    pub fn get(self, row: u64, col: u64) -> Result<T, Error> {
        self.shape.check(row, col)?;
        let (major, minor) = self.layout.order(row, col);
        let (indices, values) = self
            .segment(major as usize)
            .expect("validated major dimension");
        Ok(indices
            .binary_search_by_key(&minor, |index| index.to_u64())
            .map_or_else(|_| T::default(), |i| values[i]))
    }

    /// Copies or redistributes the buffers in linear time. Mathematical axes
    /// are preserved, and output index width is checked independently.
    pub fn to_layout<J: Index, Q: Index>(
        self,
        layout: Layout,
    ) -> Result<SparseMatrix<T, J, Q>, Error> {
        if self.layout == layout {
            let mut indptr = capacity(self.indptr.len())?;
            for offset in self.indptr {
                indptr.push(Q::from_u64(offset.to_u64())?);
            }
            let mut indices = capacity(self.nnz())?;
            for index in self.indices {
                indices.push(J::from_u64(index.to_u64())?);
            }
            let mut data = capacity(self.nnz())?;
            data.extend_from_slice(self.data);
            return Ok(SparseMatrix {
                shape: self.shape,
                layout,
                indptr,
                indices,
                data,
            });
        }

        let size = layout
            .major_len(self.shape)?
            .checked_add(1)
            .ok_or(Error::Overflow("offset count"))?;
        let mut cursor = filled(size, 0_usize)?;
        for index in self.indices {
            cursor[index.to_u64() as usize + 1] += 1;
        }
        for position in 1..cursor.len() {
            cursor[position] += cursor[position - 1];
        }
        let mut indptr = capacity(size)?;
        for &offset in &cursor {
            indptr.push(Q::from_u64(offset as u64)?);
        }
        let mut indices = filled(self.nnz(), J::default())?;
        let mut data = filled(self.nnz(), T::default())?;
        for (row, col, value) in self.entries() {
            let (major, minor) = layout.order(row, col);
            let next = &mut cursor[major as usize];
            indices[*next] = J::from_u64(minor)?;
            data[*next] = value;
            *next += 1;
        }
        Ok(SparseMatrix {
            shape: self.shape,
            layout,
            indptr,
            indices,
            data,
        })
    }
}

/// Owned canonical compressed buffers.
#[derive(Clone, Debug)]
pub struct SparseMatrix<T, I = u32, P = u64> {
    shape: Shape,
    layout: Layout,
    indptr: Vec<P>,
    indices: Vec<I>,
    data: Vec<T>,
}

impl<T: Value, I: Index, P: Index> SparseMatrix<T, I, P> {
    pub fn new(
        shape: Shape,
        layout: Layout,
        indptr: Vec<P>,
        indices: Vec<I>,
        data: Vec<T>,
    ) -> Result<Self, Error> {
        SparseView::new(shape, layout, &indptr, &indices, &data)?;
        Ok(Self {
            shape,
            layout,
            indptr,
            indices,
            data,
        })
    }

    pub fn view(&self) -> SparseView<'_, T, I, P> {
        SparseView {
            shape: self.shape,
            layout: self.layout,
            indptr: &self.indptr,
            indices: &self.indices,
            data: &self.data,
        }
    }

    pub fn into_parts(self) -> (Vec<P>, Vec<I>, Vec<T>) {
        (self.indptr, self.indices, self.data)
    }
}

/// Owned coordinates with validated bounds and values. Coordinates are
/// zero-based and may be unsorted or repeated prior to compression.
#[derive(Clone, Debug)]
pub struct CooMatrix<T, I = u32> {
    shape: Shape,
    entries: Vec<(I, I, T)>,
}

impl<T: Value, I: Index> CooMatrix<T, I> {
    pub fn new(shape: Shape, entries: Vec<(I, I, T)>) -> Result<Self, Error> {
        for &(row, col, value) in &entries {
            shape.check(row.to_u64(), col.to_u64())?;
            if !value.valid() {
                return Err(Error::InvalidValue("nonfinite coordinate value"));
            }
        }
        Ok(Self { shape, entries })
    }

    pub fn shape(&self) -> Shape {
        self.shape
    }
    pub fn entries(&self) -> &[(I, I, T)] {
        &self.entries
    }

    /// Stable sorting preserves the caller's duplicate accumulation order.
    pub fn compress(
        self,
        layout: Layout,
        duplicates: DuplicatePolicy,
        zeros: ZeroPolicy,
    ) -> Result<SparseMatrix<T, I>, Error> {
        self.compress_with(layout, zeros, |group| {
            let (row, col, mut value) = group[0];
            if duplicates == DuplicatePolicy::Reject && group.len() > 1 {
                return Err(Error::Duplicate {
                    row: row.to_u64(),
                    col: col.to_u64(),
                });
            }
            for &(_, _, next) in &group[1..] {
                value = value.add(next)?;
            }
            Ok(value)
        })
    }

    /// Combines each nonempty group of equal coordinates in stable input order.
    /// The caller controls accumulation and diagnostics. The core owns ordering,
    /// compressed offsets, zero removal and validation of the reduced values.
    pub fn compress_with<E: From<Error>>(
        self,
        layout: Layout,
        zeros: ZeroPolicy,
        mut reduce: impl FnMut(&[(I, I, T)]) -> Result<T, E>,
    ) -> Result<SparseMatrix<T, I>, E> {
        let mut entries = self.entries;
        let key = |&(row, col, _): &(I, I, T)| layout.order(row.to_u64(), col.to_u64());
        if !entries.is_sorted_by_key(key) {
            entries.sort_by_key(key);
        }

        let size = layout
            .major_len(self.shape)?
            .checked_add(1)
            .ok_or(Error::Overflow("offset count"))?;
        let mut indptr = filled(size, 0_u64)?;
        let mut indices = capacity(entries.len())?;
        let mut data = capacity(entries.len())?;
        for group in entries.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1)) {
            let (row, col, _) = group[0];
            let value = reduce(group)?;
            if !value.valid() {
                return Err(Error::InvalidValue("nonfinite coordinate sum").into());
            }
            let (major, minor) = layout.order(row.to_u64(), col.to_u64());
            if zeros == ZeroPolicy::Keep || !value.is_zero() {
                indices.push(I::from_u64(minor)?);
                data.push(value);
                indptr[major as usize + 1] += 1;
            }
        }
        for position in 1..indptr.len() {
            indptr[position] += indptr[position - 1];
        }
        Ok(SparseMatrix {
            shape: self.shape,
            layout,
            indptr,
            indices,
            data,
        })
    }
}

/// Canonical sparse matrices with a runtime-selected primitive value type.
#[derive(Debug)]
pub enum TypedSparseMatrix {
    Bool(SparseMatrix<bool, u64>),
    U8(SparseMatrix<u8, u64>),
    U16(SparseMatrix<u16, u64>),
    U32(SparseMatrix<u32, u64>),
    U64(SparseMatrix<u64, u64>),
    I32(SparseMatrix<i32, u64>),
    I64(SparseMatrix<i64, u64>),
    F32(SparseMatrix<f32, u64>),
    F64(SparseMatrix<f64, u64>),
}
