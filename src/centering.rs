use crate::{
    AccumulationMode, Error, ExactFloat, Index, MatrixOperator, Shape, SparseView, capacity,
    filled,
    operator::{PanelSum, compensation_bytes, panel_shape},
};

/// A mean represented by two terms so small deviations survive rounding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeatureCenter {
    pub origin: f64,
    pub offset: f64,
}

impl FeatureCenter {
    pub fn mean(self) -> f64 {
        self.origin + self.offset
    }

    fn subtract_from(self, value: f64) -> f64 {
        let shifted = value - self.origin;
        if shifted.is_finite() {
            shifted - self.offset
        } else {
            value - self.mean()
        }
    }
}

#[derive(Default, Clone, Copy)]
struct ColumnFit {
    count: u64,
    first: f64,
    min: f64,
    max: f64,
}

impl ColumnFit {
    fn observe(&mut self, value: f64) {
        if self.count == 0 {
            self.first = value;
            self.min = value;
            self.max = value;
        } else {
            self.min = self.min.min(value);
            self.max = self.max.max(value);
        }
        self.count += 1;
    }

    fn origin(self, rows: u64) -> f64 {
        if self.count == rows
            && (self.min - self.first).is_finite()
            && (self.max - self.first).is_finite()
        {
            self.first
        } else {
            0.0
        }
    }
}

pub(crate) fn estimate_fit_bytes(features: usize) -> Result<usize, Error> {
    features
        .checked_mul(size_of::<ColumnFit>() + size_of::<FeatureCenter>() + size_of::<f64>())
        .ok_or(Error::Overflow("PCA centering fit"))
}

pub(crate) fn fit<T: ExactFloat, I: Index, P: Index>(
    matrix: SparseView<'_, T, I, P>,
) -> Result<Vec<FeatureCenter>, Error> {
    let shape = matrix.shape();
    let cols = usize::try_from(shape.cols).map_err(|_| Error::Overflow("PCA feature count"))?;
    let mut columns = filled(cols, ColumnFit::default())?;
    for (_, col, value) in matrix.entries() {
        columns[col as usize].observe(value.exact_f64()?);
    }
    let mut centers = capacity(cols)?;
    centers.extend(columns.into_iter().map(|column| FeatureCenter {
        origin: column.origin(shape.rows),
        offset: 0.0,
    }));
    let mut corrections = filled(cols, 0.0)?;
    let n = shape.rows as f64;
    for (_, col, value) in matrix.entries() {
        let index = col as usize;
        let center = &mut centers[index];
        let term = (value.exact_f64()? - center.origin) / n;
        let sum = center.offset;
        let next = sum + term;
        corrections[index] += if sum.abs() >= term.abs() {
            (sum - next) + term
        } else {
            (term - next) + sum
        };
        center.offset = next;
    }
    for (center, correction) in centers.iter_mut().zip(corrections) {
        center.offset += correction;
        if !center.offset.is_finite() || !center.mean().is_finite() {
            return Err(Error::Overflow("PCA feature mean"));
        }
    }
    Ok(centers)
}

/// Centers stored entries directly for fully stored columns. Remaining
/// columns with zero origins use an implicit rank-one correction. For a split
/// center with sparse query entries, visit only that column's implicit zeros
/// separately so the subtraction at stored entries retains small deviations.
pub(crate) struct SparseCentered<'a, 'c, T, I, P> {
    matrix: SparseView<'a, T, I, P>,
    centers: &'c [FeatureCenter],
    fully_stored: Vec<bool>,
    has_sparse_split_center: bool,
}

impl<'a, 'c, T: ExactFloat, I: Index, P: Index> SparseCentered<'a, 'c, T, I, P> {
    pub(crate) fn new(
        matrix: SparseView<'a, T, I, P>,
        centers: &'c [FeatureCenter],
    ) -> Result<Self, Error> {
        let shape = matrix.shape();
        if shape.cols != centers.len() as u64 {
            return Err(Error::InvalidStructure("expected one center per feature"));
        }
        let mut stored = filled(centers.len(), 0_u64)?;
        for (_, col, _) in matrix.entries() {
            stored[col as usize] += 1;
        }
        let mut fully_stored = capacity(stored.len())?;
        fully_stored.extend(stored.into_iter().map(|count| count == shape.rows));
        let has_sparse_split_center = centers
            .iter()
            .zip(&fully_stored)
            .any(|(center, stored)| !*stored && center.origin != 0.0);
        Ok(Self {
            matrix,
            centers,
            fully_stored,
            has_sparse_split_center,
        })
    }

    fn center_entries_directly(&self, column: usize) -> bool {
        self.fully_stored[column] || self.centers[column].origin != 0.0
    }
}

impl<T: ExactFloat, I: Index, P: Index> MatrixOperator for SparseCentered<'_, '_, T, I, P> {
    fn shape(&self) -> Shape {
        self.matrix.shape()
    }

    fn workspace_bytes_with_mode(
        &self,
        width: usize,
        mode: AccumulationMode,
    ) -> Result<usize, Error> {
        let compensation = compensation_bytes(self.shape(), width, mode)?;
        let column_bytes =
            size_of::<bool>() + usize::from(self.has_sparse_split_center) * size_of::<usize>();
        self.centers
            .len()
            .checked_mul(column_bytes)
            .and_then(|bytes| {
                let copies = if mode == AccumulationMode::Fast { 1 } else { 2 };
                bytes.checked_add(width.checked_mul(copies * size_of::<f64>())?)
            })
            .and_then(|bytes| bytes.checked_add(compensation))
            .ok_or(Error::Overflow("PCA centering workspace"))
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
        let mut next_implicit = if self.has_sparse_split_center {
            filled(self.centers.len(), 0_usize)?
        } else {
            Vec::new()
        };
        let mut add = |row: usize, column: usize, weight: f64| {
            let (target, source) = if transpose {
                (column, row)
            } else {
                (row, column)
            };
            let source = source * width;
            let target = target * width;
            sum.add(target, &input[source..source + width], weight)
        };
        for (row, col, value) in self.matrix.entries() {
            let row = row as usize;
            let column = col as usize;
            let value = value.exact_f64()?;
            let center = self.centers[column];
            if !self.fully_stored[column] && center.origin != 0.0 {
                // Both layouts visit each column's stored row indices in order.
                for missing in next_implicit[column]..row {
                    add(missing, column, center.subtract_from(0.0))?;
                }
                next_implicit[column] = row + 1;
            }
            let weight = if self.center_entries_directly(column) {
                center.subtract_from(value)
            } else {
                value
            };
            add(row, column, weight)?;
        }
        for (column, first_missing) in next_implicit.into_iter().enumerate() {
            let center = self.centers[column];
            if !self.fully_stored[column] && center.origin != 0.0 {
                for missing in first_missing..self.shape().rows as usize {
                    add(missing, column, center.subtract_from(0.0))?;
                }
            }
        }
        let mut correction = filled(width, 0.0)?;
        let mut correction_sum = PanelSum::new(&mut correction, mode)?;
        if transpose {
            for panel_row in input.chunks_exact(width) {
                correction_sum.add(0, panel_row, 1.0)?;
            }
            correction_sum.finish()?;
            for col in 0..self.centers.len() {
                if !self.center_entries_directly(col) {
                    sum.add(col * width, &correction, -self.centers[col].mean())?;
                }
            }
        } else {
            for (col, panel_col) in input.chunks_exact(width).enumerate() {
                if !self.center_entries_directly(col) {
                    correction_sum.add(0, panel_col, -self.centers[col].mean())?;
                }
            }
            correction_sum.finish()?;
            for row in 0..self.shape().rows as usize {
                sum.add(row * width, &correction, 1.0)?;
            }
        }
        sum.finish()
    }
}
