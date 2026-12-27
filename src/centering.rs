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

/// Centers stored entries directly for fully stored columns and uses a
/// shared correction panel for sparse columns. Sparse split centers remove
/// the zero contribution at each stored coordinate before inserting the
/// directly centered value, preserving small deviations.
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

    fn sparse_split_center(&self, column: usize) -> bool {
        !self.fully_stored[column] && self.centers[column].origin != 0.0
    }

    fn apply_forward(
        &self,
        width: usize,
        input: &[f64],
        mut output: PanelSum<'_>,
        mode: AccumulationMode,
    ) -> Result<(), Error> {
        if self.fully_stored.iter().any(|&stored| !stored) {
            let mut zero_panel = filled(width, 0.0)?;
            let mut baseline = PanelSum::new(&mut zero_panel, mode)?;
            for (column, panel_row) in input.chunks_exact(width).enumerate() {
                if !self.fully_stored[column] {
                    baseline.add(0, panel_row, self.centers[column].subtract_from(0.0))?;
                }
            }
            let baseline = baseline.parts(0, width);
            for row in 0..self.shape().rows as usize {
                output.add_parts(row * width, baseline, 1.0)?;
            }
        }
        for (row, col, value) in self.matrix.entries() {
            let target = row as usize * width;
            let column = col as usize;
            let source = &input[column * width..(column + 1) * width];
            let center = self.centers[column];
            let value = value.exact_f64()?;
            if self.sparse_split_center(column) {
                output.add(target, source, -center.subtract_from(0.0))?;
            }
            let weight = if self.center_entries_directly(column) {
                center.subtract_from(value)
            } else {
                value
            };
            output.add(target, source, weight)?;
        }
        output.finish()
    }

    fn apply_transpose(
        &self,
        width: usize,
        input: &[f64],
        mut output: PanelSum<'_>,
        mode: AccumulationMode,
    ) -> Result<(), Error> {
        let mut total_panel = filled(width, 0.0)?;
        let mut total = PanelSum::new(&mut total_panel, mode)?;
        if self.fully_stored.iter().any(|&stored| !stored) {
            for panel_row in input.chunks_exact(width) {
                total.add(0, panel_row, 1.0)?;
            }
        }
        let totals = total.parts(0, width);
        // Track the sums of input panel rows missing in each split column.
        // Start at the shared total and subtract only the rows stored there.
        let implicit_len = if self.has_sparse_split_center {
            self.centers.len() * width
        } else {
            0
        };
        let mut implicit_panel = filled(implicit_len, 0.0)?;
        let mut implicit = PanelSum::new(&mut implicit_panel, mode)?;
        for (column, center) in self.centers.iter().enumerate() {
            if self.sparse_split_center(column) {
                implicit.add_parts(column * width, totals, 1.0)?;
            } else if !self.fully_stored[column] {
                output.add_parts(column * width, totals, center.subtract_from(0.0))?;
            }
        }
        for (row, col, value) in self.matrix.entries() {
            let column = col as usize;
            let target = column * width;
            let source = row as usize * width;
            let source = &input[source..source + width];
            if self.sparse_split_center(column) {
                implicit.add(target, source, -1.0)?;
            }
            let value = value.exact_f64()?;
            let weight = if self.center_entries_directly(column) {
                self.centers[column].subtract_from(value)
            } else {
                value
            };
            output.add(target, source, weight)?;
        }
        if self.has_sparse_split_center {
            for (column, center) in self.centers.iter().enumerate() {
                if self.sparse_split_center(column) {
                    let target = column * width;
                    output.add_parts(
                        target,
                        implicit.parts(target, width),
                        center.subtract_from(0.0),
                    )?;
                }
            }
        }
        output.finish()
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
        let panels = if self.has_sparse_split_center {
            self.centers.len() + 1
        } else {
            1
        };
        let copies = if mode == AccumulationMode::Fast { 1 } else { 2 };
        let panel_bytes = panels
            .checked_mul(width)
            .and_then(|elements| elements.checked_mul(copies * size_of::<f64>()))
            .ok_or(Error::Overflow("PCA centering workspace"))?;
        self.centers
            .len()
            .checked_mul(size_of::<bool>())
            .and_then(|bytes| bytes.checked_add(panel_bytes))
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
        let output = PanelSum::new(output, mode)?;
        if transpose {
            self.apply_transpose(width, input, output, mode)
        } else {
            self.apply_forward(width, input, output, mode)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CooMatrix, DuplicatePolicy, Layout, ZeroPolicy};

    #[test]
    fn sparse_split_center_uses_the_correct_stored_and_implicit_contributions() {
        // The small first-row deviation in column 0 survives even though the
        // shared zero contribution from this column is of order 1e16.
        let centers = [
            FeatureCenter {
                origin: 1e16,
                offset: 1.0,
            },
            FeatureCenter {
                origin: 0.0,
                offset: 2.0,
            },
            FeatureCenter {
                origin: -3.0,
                offset: 0.5,
            },
        ];
        let entries = vec![
            (0u64, 0u64, 1e16),
            (0, 2, -3.0),
            (1, 1, 2.0),
            (2, 0, 1e16 + 2.0),
        ];
        for layout in [Layout::Csr, Layout::Csc] {
            let query = CooMatrix::new(Shape::new(3, 3), entries.clone())
                .unwrap()
                .compress(layout, DuplicatePolicy::Reject, ZeroPolicy::Keep)
                .unwrap();
            let operator = SparseCentered::new(query.view(), &centers).unwrap();
            let mut scores = [0.0; 3];
            operator.apply(false, 1, &[1.0; 3], &mut scores).unwrap();
            // Dense centered rows are [-1,-2,-0.5], [-1e16,0,2.5], [1,-2,2.5].
            assert_eq!(scores, [-3.5, -9_999_999_999_999_998.0, 1.5]);
            operator
                .apply(true, 1, &[1.0, 0.0, 1.0], &mut scores)
                .unwrap();
            assert_eq!(scores, [0.0, -4.0, 2.0]);
            operator
                .apply(true, 1, &[1e16, 1.0, -1e16], &mut scores)
                .unwrap();
            // At column 0 the input on its sole implicit position is exactly 1.
            assert_eq!(scores[0], -3e16);
        }
    }
}
