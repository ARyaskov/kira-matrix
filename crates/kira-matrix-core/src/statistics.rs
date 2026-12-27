use crate::{
    AccumulationMode, Axis, Error, Index, SparseView, Value, filled, reductions::CompensatedSum,
};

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
pub struct Running {
    stored: u64,
    nonzero: u64,
    origin: f64,
    mean_offset: f64,
    m2: f64,
    scale: f64,
    min: f64,
    max: f64,
}

impl Running {
    pub fn observe(&mut self, value: f64) {
        if self.stored == 0 {
            self.scale = 1.0;
        }
        self.stored += 1;
        self.nonzero += u64::from(value != 0.0);

        // Keep ordinary arithmetic unchanged. Larger magnitudes use a power
        // of two so the rescaling preserves representable differences.
        // Below 1e140, even squaring a worst-case difference and summing
        // u64::MAX terms cannot overflow.
        if value.abs() > 1e140 && value.abs() > self.scale {
            const EXPONENT_MASK: u64 = 0x7ff0_0000_0000_0000;
            let scale = f64::from_bits(value.abs().to_bits() & EXPONENT_MASK);
            if scale > self.scale {
                let ratio = self.scale / scale;
                self.origin *= ratio;
                self.mean_offset *= ratio;
                self.m2 = (self.m2 * ratio) * ratio;
                self.scale = scale;
            }
        }
        let scaled = value / self.scale;
        if self.stored == 1 {
            self.origin = scaled;
            self.min = value;
            self.max = value;
        } else {
            // Keep the fractional part of the mean when large values differ
            // by only a few units in the last place.
            let shifted = scaled - self.origin;
            let delta = shifted - self.mean_offset;
            self.mean_offset += delta / self.stored as f64;
            self.m2 += delta * (shifted - self.mean_offset);
            self.min = self.min.min(value);
            self.max = self.max.max(value);
        }
    }

    pub fn finish(self, count: u64, ddof: u64) -> Result<Moments, Error> {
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

        let zeros = count
            .checked_sub(self.stored)
            .ok_or(Error::InvalidStructure(
                "more recorded values than observations",
            ))?;
        let weight = self.stored as f64 / count as f64;
        let stored_mean = self.origin + self.mean_offset;
        let mean = (stored_mean * weight) * self.scale;
        let m2 = if zeros == 0 {
            self.m2
        } else {
            self.m2 + ((stored_mean * weight) * stored_mean) * zeros as f64
        };
        if !mean.is_finite() || !m2.is_finite() {
            return Err(Error::Overflow("statistical moments"));
        }

        result.mean = Some(mean);
        result.variance = count
            .checked_sub(ddof)
            .filter(|&n| n != 0)
            .map(|n| ((m2.max(0.0) / n as f64) * self.scale) * self.scale);
        if result
            .variance
            .is_some_and(|variance| !variance.is_finite())
        {
            return Err(Error::Overflow("statistical variance"));
        }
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
    /// Uses shifted Welford updates followed by one merge with implicit zeros.
    /// Work is linear in nnz and output length.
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
        crate::pipeline::apply_single(self, crate::Transform::Log1p)
    }

    pub fn sqrt(self) -> Result<crate::SparseMatrix<f64, I, P>, Error> {
        crate::pipeline::apply_single(self, crate::Transform::Sqrt)
    }

    /// Scales each nonnegative row to a target sum, preserving empty rows.
    /// Returned f64 results may be rounded by normalization arithmetic.
    pub fn normalize_rows(self, target: f64) -> Result<crate::SparseMatrix<f64, u64>, Error> {
        self.normalize(Axis::Rows, target, AccumulationMode::default())
    }

    /// Scales each nonnegative row or column to a target sum. Keeps the
    /// existing layout, index widths and explicit zeros.
    pub fn normalize_on_axis(
        self,
        axis: Axis,
        target: f64,
    ) -> Result<crate::SparseMatrix<f64, I, P>, Error> {
        self.normalize_on_axis_with_mode(axis, target, AccumulationMode::default())
    }

    pub fn normalize_on_axis_with_mode(
        self,
        axis: Axis,
        target: f64,
        mode: AccumulationMode,
    ) -> Result<crate::SparseMatrix<f64, I, P>, Error> {
        self.normalize(axis, target, mode)
    }

    fn normalize<J: Index, Q: Index>(
        self,
        axis: Axis,
        target: f64,
        mode: AccumulationMode,
    ) -> Result<crate::SparseMatrix<f64, J, Q>, Error> {
        if !target.is_finite() || target <= 0.0 {
            return Err(Error::InvalidValue(
                "normalization target must be finite and positive",
            ));
        }
        let (length, _) = axis.order(self.shape().rows, self.shape().cols);
        let length = usize::try_from(length).map_err(|_| Error::Overflow("normalization axis"))?;
        let mut sums = filled(length, CompensatedSum::<f64>::default())?;
        for (row, col, value) in self.entries() {
            let value = value.exact_f64()?;
            if value < 0.0 {
                return Err(Error::InvalidValue(
                    "normalization requires nonnegative values",
                ));
            }
            let (label, _) = axis.order(row, col);
            let sum = &mut sums[label as usize];
            sum.push_with(value, mode)?;
        }
        let sums = sums
            .into_iter()
            .map(CompensatedSum::finish)
            .collect::<Result<Vec<_>, _>>()?;
        self.map_coordinates(crate::ZeroPolicy::Keep, |row, col, value| {
            let (label, _) = axis.order(row, col);
            let total = sums[label as usize];
            Ok(if total == 0.0 {
                0.0
            } else {
                (value / total) * target
            })
        })
    }

    /// Computes KIRA's native smoothed TF-IDF, with observations on rows.
    /// Formula: scale * (x / row_sum) * (1 + ln((1 + rows) / (1 + df))).
    pub fn tfidf(self, scale: f64) -> Result<crate::SparseMatrix<f64, u64>, Error> {
        self.tfidf_with_mode(scale, AccumulationMode::default())
    }

    pub fn tfidf_with_mode(
        self,
        scale: f64,
        mode: AccumulationMode,
    ) -> Result<crate::SparseMatrix<f64, u64>, Error> {
        self.tfidf_with_indices(scale, mode)
    }

    /// Computes native TF-IDF and keeps the input index and offset widths.
    pub fn tfidf_compact(self, scale: f64) -> Result<crate::SparseMatrix<f64, I, P>, Error> {
        self.tfidf_with_indices(scale, AccumulationMode::default())
    }

    fn tfidf_with_indices<J: Index, Q: Index>(
        self,
        scale: f64,
        mode: AccumulationMode,
    ) -> Result<crate::SparseMatrix<f64, J, Q>, Error> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(Error::InvalidValue(
                "TF-IDF scale must be finite and positive",
            ));
        }
        let shape = self.shape();
        let rows = usize::try_from(shape.rows).map_err(|_| Error::Overflow("TF-IDF rows"))?;
        let cols = usize::try_from(shape.cols).map_err(|_| Error::Overflow("TF-IDF columns"))?;
        let mut sums = filled(rows, CompensatedSum::<f64>::default())?;
        let mut frequencies = filled(cols, 0_u64)?;
        for (row, col, value) in self.entries() {
            let value = value.exact_f64()?;
            if value < 0.0 {
                return Err(Error::InvalidValue("TF-IDF requires nonnegative values"));
            }
            sums[row as usize].push_with(value, mode)?;
            frequencies[col as usize] += u64::from(value > 0.0);
        }
        let sums = sums
            .into_iter()
            .map(CompensatedSum::finish)
            .collect::<Result<Vec<_>, _>>()?;
        let mut idf = crate::capacity(cols)?;
        idf.extend(
            frequencies
                .into_iter()
                .map(|df| 1.0 + ((1.0 + shape.rows as f64) / (1.0 + df as f64)).ln()),
        );
        self.map_coordinates(crate::ZeroPolicy::Drop, |row, col, value| {
            Ok(if value == 0.0 {
                0.0
            } else {
                (value / sums[row as usize]) * idf[col as usize] * scale
            })
        })
    }

    fn map_coordinates<J: Index, Q: Index>(
        self,
        zeros: crate::ZeroPolicy,
        mut transform: impl FnMut(u64, u64, f64) -> Result<f64, Error>,
    ) -> Result<crate::SparseMatrix<f64, J, Q>, Error> {
        let mut offsets = crate::capacity(self.indptr().len())?;
        let retained = if zeros == crate::ZeroPolicy::Keep {
            self.nnz()
        } else {
            self.count_nonzero()
        };
        let mut indices = crate::capacity(retained)?;
        let mut values = crate::capacity(retained)?;
        offsets.push(Q::default());
        for major in 0..self.indptr().len() - 1 {
            let (source_indices, source_values) = self.segment(major).expect("validated segment");
            for (&minor, &value) in source_indices.iter().zip(source_values) {
                let (row, col) = self.layout().order(major as u64, minor.to_u64());
                let mapped = transform(row, col, value.exact_f64()?)?;
                if !mapped.is_finite() {
                    return Err(Error::Overflow("sparse normalization result"));
                }
                if zeros == crate::ZeroPolicy::Keep || mapped != 0.0 {
                    indices.push(J::from_u64(minor.to_u64())?);
                    values.push(mapped);
                }
            }
            offsets.push(Q::from_u64(values.len() as u64)?);
        }
        crate::SparseMatrix::new(self.shape(), self.layout(), offsets, indices, values)
    }
}

impl<T: ExactFloat, I: Index, P: Index> SparseView<'_, T, I, P> {
    /// Linear-interpolated per-axis quantiles, including implicit zeros.
    /// Empty segments on a nonempty axis yield zero.
    pub fn quantile(self, axis: Axis, q: f64) -> Result<Vec<Option<f64>>, Error> {
        if !q.is_finite() || !(0.0..=1.0).contains(&q) {
            return Err(Error::InvalidValue("quantile must be between zero and one"));
        }
        let layout = match axis {
            Axis::Rows => crate::Layout::Csr,
            Axis::Columns => crate::Layout::Csc,
        };
        if self.layout() != layout {
            let converted = self.to_layout::<I, P>(layout)?;
            return converted.view().quantile(axis, q);
        }
        let (_, length) = axis.order(self.shape().rows, self.shape().cols);
        let mut result = crate::capacity(self.indptr().len() - 1)?;
        if length == 0 {
            result.resize(self.indptr().len() - 1, None);
            return Ok(result);
        }
        let position = (length - 1).exact_f64()? * q;
        let lower_rank = position.floor() as u64;
        let upper_rank = position.ceil() as u64;
        let weight = position.fract();
        let mut values = Vec::new();
        for major in 0..self.indptr().len() - 1 {
            let (_, segment) = self.segment(major).expect("validated segment");
            values.clear();
            values
                .try_reserve(segment.len())
                .map_err(|_| Error::Allocation)?;
            for &value in segment {
                values.push(value.exact_f64()?);
            }
            let zeros = length - values.len() as u64;
            let negative = values.iter().filter(|&&value| value < 0.0).count() as u64;
            let stored_index = |rank| {
                if rank < negative {
                    Some(rank as usize)
                } else if rank - negative < zeros {
                    None
                } else {
                    Some((rank - zeros) as usize)
                }
            };
            let lower_index = stored_index(lower_rank);
            let upper_index = stored_index(upper_rank);
            let (lower, upper) = match (lower_index, upper_index) {
                (None, None) => (0.0, 0.0),
                (None, Some(upper)) => {
                    (0.0, *values.select_nth_unstable_by(upper, f64::total_cmp).1)
                }
                (Some(lower), upper) => {
                    let (_, value, tail) = values.select_nth_unstable_by(lower, f64::total_cmp);
                    let upper = match upper {
                        None => 0.0,
                        Some(index) if index == lower => *value,
                        Some(_) => *tail
                            .iter()
                            .min_by(|a, b| a.total_cmp(b))
                            .expect("adjacent stored order statistic"),
                    };
                    (*value, upper)
                }
            };
            result.push(Some(if lower_rank == upper_rank {
                lower
            } else {
                lower * (1.0 - weight) + upper * weight
            }));
        }
        Ok(result)
    }
}
