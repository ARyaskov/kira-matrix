//! Rectangle reads with stable positional axis projection.

use std::ops::Range;

use super::Positions;
use crate::{
    anndata::{
        ArrayData, TransferError, array_types, element_count,
        stream::{Dtype, InputArray},
    },
    capacity,
};

pub(super) fn project(
    source: Box<dyn InputArray>,
    rows: &Positions,
    cols: Option<&Positions>,
    max: usize,
    path: &str,
) -> Result<Box<dyn InputArray>, TransferError> {
    let shape = source.shape();
    if shape.first() != Some(&rows.source)
        || cols.is_some_and(|col| shape.get(1) != Some(&col.source))
    {
        return Err(format!("{path}: array dimensions do not match the source axes").into());
    }

    let cols = cols.filter(|col| !col.is_identity());
    if rows.is_identity() && cols.is_none() {
        return Ok(source);
    }
    let mut shape = shape.to_vec();
    shape[0] = rows.len;
    if let Some(col) = cols {
        shape[1] = col.len;
    }
    if element_count(&shape)? > max {
        return Err(format!("{path}: selected array exceeds the entry limit").into());
    }
    Ok(Box::new(Projected {
        source,
        rows: rows.clone(),
        cols: cols.cloned(),
        shape,
    }))
}

struct Projected {
    source: Box<dyn InputArray>,
    rows: Positions,
    cols: Option<Positions>,
    shape: Vec<usize>,
}

impl InputArray for Projected {
    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn dtype(&self) -> Dtype {
        self.source.dtype()
    }

    fn read(&self, ranges: &[Range<usize>]) -> Result<ArrayData, TransferError> {
        let count = checked_size(&self.shape, ranges)?;
        if count == 0 {
            return empty(&self.dtype(), 0);
        }

        let mut input = ranges.to_vec();
        let row_start = ranges[0].start;
        let row_end = ranges[0].end;
        let first_row_run = ascending_end(&self.rows, row_start, row_end);

        if let Some(cols) = &self.cols {
            let col_start = ranges[1].start;
            let col_end = ranges[1].end;
            let first_col_run = ascending_end(cols, col_start, col_end);
            if first_col_run != col_end {
                let mut result = empty(&self.dtype(), count)?;
                for row in row_start..row_end {
                    let source_row = self.rows.at(row);
                    input[0] = source_row..source_row + 1;
                    let mut col = col_start;
                    while col < col_end {
                        let run_end = ascending_end(cols, col, col_end);
                        input[1] = mapped_run(cols, col, run_end);
                        append(&mut result, self.source.read(&input)?)?;
                        col = run_end;
                    }
                }
                return Ok(result);
            }
            input[1] = mapped_run(cols, col_start, col_end);
        }

        input[0] = mapped_run(&self.rows, row_start, first_row_run);
        if first_row_run == row_end {
            return self.source.read(&input);
        }
        let mut result = empty(&self.dtype(), count)?;
        append(&mut result, self.source.read(&input)?)?;
        let mut row = first_row_run;
        while row < row_end {
            let run_end = ascending_end(&self.rows, row, row_end);
            input[0] = mapped_run(&self.rows, row, run_end);
            append(&mut result, self.source.read(&input)?)?;
            row = run_end;
        }
        Ok(result)
    }
}

fn ascending_end(positions: &Positions, start: usize, limit: usize) -> usize {
    let first = positions.at(start);
    let mut end = start + 1;
    while end < limit && positions.at(end).checked_sub(first) == Some(end - start) {
        end += 1;
    }
    end
}

fn mapped_run(positions: &Positions, start: usize, end: usize) -> Range<usize> {
    let first = positions.at(start);
    first..first + (end - start)
}

pub(in crate::anndata) fn memory(shape: Vec<usize>, values: ArrayData) -> Box<dyn InputArray> {
    Box::new(MemoryArray {
        shape,
        dtype: values.dtype(),
        values,
    })
}

struct MemoryArray {
    shape: Vec<usize>,
    dtype: Dtype,
    values: ArrayData,
}

impl InputArray for MemoryArray {
    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn dtype(&self) -> Dtype {
        self.dtype.clone()
    }

    fn read(&self, ranges: &[Range<usize>]) -> Result<ArrayData, TransferError> {
        if element_count(&self.shape)? != self.values.len() {
            return Err("in-memory array payload does not match its shape".into());
        }

        let count = checked_size(&self.shape, ranges)?;
        let mut output = empty(&self.dtype, count)?;
        if count == 0 {
            return Ok(output);
        }
        let Some(tail) = ranges.last() else {
            append_range(&mut output, &self.values, 0..1)?;
            return Ok(output);
        };

        let head = &ranges[..ranges.len() - 1];
        let mut positions = head.iter().map(|axis| axis.start).collect::<Vec<_>>();
        loop {
            let offset = positions
                .iter()
                .zip(&self.shape)
                .fold(0, |flat, (&position, &len)| flat * len + position)
                * self.shape[self.shape.len() - 1];
            append_range(
                &mut output,
                &self.values,
                offset + tail.start..offset + tail.end,
            )?;

            let mut advanced = false;
            for (position, range) in positions.iter_mut().zip(head).rev() {
                *position += 1;
                if *position < range.end {
                    advanced = true;
                    break;
                }
                *position = range.start;
            }
            if !advanced {
                return Ok(output);
            }
        }
    }
}

pub(super) fn read_full(source: &dyn InputArray) -> Result<ArrayData, TransferError> {
    let ranges = source
        .shape()
        .iter()
        .map(|&size| 0..size)
        .collect::<Vec<_>>();
    source.read(&ranges)
}

fn checked_size(shape: &[usize], ranges: &[Range<usize>]) -> Result<usize, TransferError> {
    if shape.len() != ranges.len()
        || shape
            .iter()
            .zip(ranges)
            .any(|(&size, range)| range.start > range.end || range.end > size)
    {
        return Err("array rectangle is outside the declared shape".into());
    }
    element_count(&ranges.iter().map(Range::len).collect::<Vec<_>>())
}

pub(super) fn empty(dtype: &Dtype, len: usize) -> Result<ArrayData, TransferError> {
    macro_rules! construct {
        ([]; $(($variant:ident, $ty:ty, $zarr:ident)),+) => {
            match dtype {
                $(Dtype::$variant => Ok(ArrayData::$variant(capacity::<$ty>(len)?))),+,
                Dtype::Subarray { shape, dtype } => {
                    let capacity = element_count(shape)?.checked_mul(len).ok_or("subarray capacity overflow")?;
                    Ok(ArrayData::Subarray { shape: shape.clone(), values: Box::new(empty(dtype, capacity)?), len: 0 })
                }
                Dtype::FixedText { width, utf8 } => {
                    let capacity = width.checked_mul(len).ok_or("fixed text capacity overflow")?;
                    Ok(ArrayData::FixedText { width: *width, utf8: *utf8, bytes: crate::capacity(capacity)? })
                }
                Dtype::Record(fields) => {
                    let fields = fields.iter().map(|field| {
                        Ok((field.name.clone(), empty(&field.dtype, len)?))
                    }).collect::<Result<_, TransferError>>()?;
                    Ok(ArrayData::Record { fields, len: 0 })
                }
            }
        };
    }
    array_types!(construct)
}

pub(super) fn append(target: &mut ArrayData, payload: ArrayData) -> Result<(), TransferError> {
    macro_rules! extend {
        ([]; $(($variant:ident, $ty:ty, $zarr:ident)),+) => {
            match (target, payload) {
                $((ArrayData::$variant(target), ArrayData::$variant(mut payload)) => {
                    target.try_reserve(payload.len())?;
                    target.append(&mut payload);
                }),+,
                (
                    ArrayData::Record { fields: target, len: total },
                    ArrayData::Record { fields: payload, len },
                ) if target.len() == payload.len() => {
                    for ((target_name, target), (payload_name, payload)) in target.iter_mut().zip(payload) {
                        if target_name != &payload_name || payload.len() != len {
                            return Err("array record block does not match its field schema".into());
                        }
                        append(target, payload)?;
                    }
                    *total = total.checked_add(len).ok_or("array record length overflow")?;
                }
                (
                    ArrayData::Subarray { shape: target_shape, values: target, len: total },
                    ArrayData::Subarray { shape, values, len },
                ) if *target_shape == shape => {
                    append(target, *values)?;
                    *total = total.checked_add(len).ok_or("subarray length overflow")?;
                }
                (
                    ArrayData::FixedText { width: target_width, utf8: target_utf8, bytes: target },
                    ArrayData::FixedText { width, utf8, mut bytes },
                ) if *target_width == width && *target_utf8 == utf8 => {
                    target.try_reserve(bytes.len())?;
                    target.append(&mut bytes);
                }
                _ => return Err("array block does not match its declared type".into()),
            }
        };
    }
    array_types!(extend);
    Ok(())
}

pub(super) fn append_range(
    target: &mut ArrayData,
    source: &ArrayData,
    range: Range<usize>,
) -> Result<(), TransferError> {
    macro_rules! extend {
        ([]; $(($variant:ident, $ty:ty, $zarr:ident)),+) => {
            match (target, source) {
                $((ArrayData::$variant(target), ArrayData::$variant(source)) => {
                    let values = source.get(range).ok_or("array range is outside its payload")?;
                    target.try_reserve(values.len())?;
                    target.extend_from_slice(values);
                }),+,
                (
                    ArrayData::Record { fields: target, len: total },
                    ArrayData::Record { fields: source, len },
                ) if target.len() == source.len() && range.end <= *len && range.start <= range.end => {
                    for ((target_name, target), (source_name, source)) in target.iter_mut().zip(source) {
                        if target_name != source_name || source.len() != *len {
                            return Err("array record block does not match its field schema".into());
                        }
                        append_range(target, source, range.clone())?;
                    }
                    *total = total.checked_add(range.len()).ok_or("array record length overflow")?;
                }
                (
                    ArrayData::Subarray { shape: target_shape, values: target, len: total },
                    ArrayData::Subarray { shape, values, len },
                ) if target_shape == shape && range.end <= *len && range.start <= range.end => {
                    let flat = scaled_range(&range, element_count(shape)?)?;
                    append_range(target, values, flat)?;
                    *total = total.checked_add(range.len()).ok_or("subarray length overflow")?;
                }
                (
                    ArrayData::FixedText { width: target_width, utf8: target_utf8, bytes: target },
                    ArrayData::FixedText { width, utf8, bytes },
                ) if target_width == width && target_utf8 == utf8 => {
                    let values = bytes.get(scaled_range(&range, *width)?)
                        .ok_or("fixed text range is outside its payload")?;
                    target.try_reserve(values.len())?;
                    target.extend_from_slice(values);
                }
                _ => return Err("array block does not match its declared type".into()),
            }
        };
    }
    array_types!(extend);
    Ok(())
}

fn scaled_range(range: &Range<usize>, width: usize) -> Result<Range<usize>, TransferError> {
    let start = range
        .start
        .checked_mul(width)
        .ok_or("field range overflow")?;
    let end = range.end.checked_mul(width).ok_or("field range overflow")?;
    Ok(start..end)
}

#[cfg(test)]
mod tests {
    use std::{cell::RefCell, rc::Rc};

    use super::*;
    use crate::anndata::AxisSelection;

    type Reads = Rc<RefCell<Vec<Vec<Range<usize>>>>>;

    struct Recorded {
        source: Box<dyn InputArray>,
        reads: Reads,
    }

    impl InputArray for Recorded {
        fn shape(&self) -> &[usize] {
            self.source.shape()
        }

        fn dtype(&self) -> Dtype {
            self.source.dtype()
        }

        fn read(&self, ranges: &[Range<usize>]) -> Result<ArrayData, TransferError> {
            self.reads.borrow_mut().push(ranges.to_vec());
            self.source.read(ranges)
        }
    }

    #[test]
    fn projection_batches_rectangles_and_preserves_all_selected_order() -> Result<(), TransferError>
    {
        let reads = Rc::new(RefCell::new(Vec::new()));
        let source = Box::new(Recorded {
            source: memory(vec![4, 5, 2], ArrayData::U32((0..40).collect())),
            reads: Rc::clone(&reads),
        });
        let rows = Positions::new(4, AxisSelection::Indices(&[2, 0, 0]), 8)?;
        let cols = Positions::new(5, AxisSelection::Indices(&[3, 4, 0]), 8)?;
        let output = project(source, &rows, Some(&cols), 18, "/X")?;
        assert_eq!(output.shape(), [3, 3, 2]);
        assert!(matches!(
            output.read(&[0..3, 0..3, 1..2])?,
            ArrayData::U32(values) if values == [27, 29, 21, 7, 9, 1, 7, 9, 1]
        ));
        assert_eq!(
            *reads.borrow(),
            [
                vec![2..3, 3..5, 1..2],
                vec![2..3, 0..1, 1..2],
                vec![0..1, 3..5, 1..2],
                vec![0..1, 0..1, 1..2],
                vec![0..1, 3..5, 1..2],
                vec![0..1, 0..1, 1..2],
            ]
        );
        Ok(())
    }

    #[test]
    fn scalar_and_empty_record_blocks_retain_their_physical_types() -> Result<(), TransferError> {
        let scalar = memory(vec![], ArrayData::F64(vec![1.5]));
        assert!(matches!(read_full(scalar.as_ref())?, ArrayData::F64(values) if values == [1.5]));
        let records = memory(
            vec![2, 0],
            ArrayData::Record {
                fields: vec![("key".into(), ArrayData::I16(vec![]))],
                len: 0,
            },
        );
        assert!(
            matches!(read_full(records.as_ref())?, ArrayData::Record {fields, len:0}
            if matches!(fields.as_slice(), [(key, ArrayData::I16(values))]
                if key == "key" && values.is_empty()))
        );
        Ok(())
    }

    #[test]
    fn projects_fixed_width_and_subarray_record_fields() -> Result<(), TransferError> {
        let source = memory(
            vec![3],
            ArrayData::Record {
                fields: vec![
                    (
                        "quad".to_owned(),
                        ArrayData::Subarray {
                            shape: vec![2, 2],
                            values: Box::new(ArrayData::I32((0..12).collect())),
                            len: 3,
                        },
                    ),
                    (
                        "label".to_owned(),
                        ArrayData::FixedText {
                            width: 2,
                            utf8: false,
                            bytes: b"a\0bcde".to_vec(),
                        },
                    ),
                ],
                len: 3,
            },
        );
        let rows = Positions::new(3, AxisSelection::Indices(&[2, 2, 0]), 3)?;
        let result = read_full(project(source, &rows, None, 3, "/records")?.as_ref())?;
        let ArrayData::Record { fields, len: 3 } = result else {
            panic!("expected three projected records");
        };
        assert!(matches!(&fields[0].1,
            ArrayData::Subarray { shape, values, len: 3 }
            if shape == &[2, 2] && matches!(values.as_ref(),
                ArrayData::I32(values) if values == &[8, 9, 10, 11, 8, 9, 10, 11, 0, 1, 2, 3])));
        assert!(matches!(&fields[1].1,
            ArrayData::FixedText { width: 2, utf8: false, bytes } if bytes == b"dedea\0"));
        Ok(())
    }
}
