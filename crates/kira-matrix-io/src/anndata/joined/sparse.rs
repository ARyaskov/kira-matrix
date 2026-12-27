//! Typed sparse join spooling. Preserve every stored value bit in bounded runs.

use std::{
    fs::File,
    io::{BufReader, BufWriter, Read, Write},
    ops::Range,
    path::Path,
    rc::Rc,
};

use kira_matrix_core::{Axis, Error, Layout, Shape, Value};
use serde_json::json;
use tempfile::{NamedTempFile, TempPath};

use super::{encoding, group};
use crate::{
    Alignment, ConcatenateOptions, ConcatenationAxes,
    anndata::{
        ArrayData, TransferError,
        spool::{SortedRecords, read_word, seek_reader},
        stream::{Dtype, InputArray, InputKind, InputNode},
    },
    backed::Backing,
};

pub(super) fn spool_join<T: SpoolValue>(
    sources: [&Backing<'_, T>; 2],
    axes: &ConcatenationAxes,
    alignment: Option<&Alignment>,
    options: ConcatenateOptions<'_>,
    entry_limit: usize,
    scratch: &Path,
) -> Result<InputNode, TransferError> {
    let shape = Shape::new(
        axes.labels(Axis::Rows).len() as u64,
        axes.labels(Axis::Columns).len() as u64,
    );
    let layout = options.layout.unwrap_or(Layout::Csr);
    let maps = alignment.map(|a| [&a.left, &a.right]);
    let along = match options.axis {
        Axis::Rows => Layout::Csr,
        Axis::Columns => Layout::Csc,
    };
    let ordered = layout == along
        && sources.iter().all(|source| source.layout == layout)
        && maps.is_none_or(|maps| maps.iter().all(|map| map.iter().flatten().is_sorted()));

    let mut entries = BufWriter::new(NamedTempFile::new_in(scratch)?);
    let mut sort =
        (!ordered).then(|| SortedRecords::<3>::new(options.block_entries.get(), scratch));
    let mut nnz = 0_usize;
    for (side, source) in sources.into_iter().enumerate() {
        let offset = if side == 0 { 0 } else { axes.left_len as u64 };
        source.visit(
            0..source.layout.major_len(source.shape)?,
            options.block_entries,
            |row, col, value| {
                let (stacked, shared) = options.axis.order(row, col);
                if let Some(shared) = maps.map_or(Some(shared), |maps| maps[side][shared as usize])
                {
                    if nnz == entry_limit {
                        return Err(Error::LimitExceeded("streamed concatenation entries").into());
                    }
                    nnz += 1;
                    let (row, col) = options.axis.order(offset + stacked, shared);
                    let (major, minor) = layout.order(row, col);
                    let word = value.pack();
                    if let Some(sort) = &mut sort {
                        sort.push([major, minor, word])?;
                    } else {
                        for word in [major, minor, word] {
                            entries.write_all(&word.to_le_bytes())?;
                        }
                    }
                }
                Ok(())
            },
        )?;
    }
    if let Some(sort) = sort {
        sort.finish(&mut entries)?;
    }
    let entries = entries
        .into_inner()
        .map_err(|error| error.into_error())?
        .into_temp_path();

    let majors = layout.major_len(shape)?;
    let offsets = build_offsets(&entries, nnz, majors, scratch)?;
    let entries = Rc::new(entries);
    let group_encoding = match layout {
        Layout::Csr => "csr_matrix",
        Layout::Csc => "csc_matrix",
    };
    let mut attrs = encoding(group_encoding, "0.1.0");
    attrs.insert("shape".into(), json!([shape.rows, shape.cols]));
    let offset_len = majors
        .checked_add(1)
        .ok_or(Error::Overflow("joined sparse offset count"))?;
    let new_array = |shape, path, column| InputNode {
        attrs: encoding("array", "0.2.0"),
        kind: InputKind::Array(Box::new(SpoolArray::<T> {
            shape: [shape],
            path,
            column,
        })),
    };
    Ok(group(
        attrs,
        [
            (
                "indptr",
                new_array(offset_len, Rc::new(offsets), Column::Offsets),
            ),
            ("indices", new_array(nnz, entries.clone(), Column::Indices)),
            (
                "data",
                new_array(nnz, entries, Column::Values(std::marker::PhantomData)),
            ),
        ],
    ))
}

fn build_offsets(
    entries: &Path,
    nnz: usize,
    majors: usize,
    scratch: &Path,
) -> Result<TempPath, TransferError> {
    let mut input = BufReader::new(File::open(entries)?);
    let mut output = BufWriter::new(NamedTempFile::new_in(scratch)?);
    let mut next_major = 0;
    let mut previous = None;
    for position in 0..nnz {
        let major = usize::try_from(read_word(&mut input)?)?;
        let minor = read_word(&mut input)?;
        read_word(&mut input)?;
        if major >= majors || previous.is_some_and(|old| old >= (major, minor)) {
            return Err(Error::InvalidStructure(
                "joined sparse coordinates are not unique and sorted",
            )
            .into());
        }
        while next_major <= major {
            output.write_all(&i64::try_from(position)?.to_le_bytes())?;
            next_major += 1;
        }
        previous = Some((major, minor));
    }
    while next_major <= majors {
        output.write_all(&i64::try_from(nnz)?.to_le_bytes())?;
        next_major += 1;
    }
    if input.read(&mut [0; 1])? != 0 {
        return Err("sparse join spool contains trailing records".into());
    }
    Ok(output
        .into_inner()
        .map_err(|error| error.into_error())?
        .into_temp_path())
}

enum Column<T> {
    Offsets,
    Indices,
    Values(std::marker::PhantomData<T>),
}

struct SpoolArray<T> {
    shape: [usize; 1],
    path: Rc<TempPath>,
    column: Column<T>,
}

impl<T: SpoolValue> InputArray for SpoolArray<T> {
    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn dtype(&self) -> Dtype {
        match self.column {
            Column::Offsets | Column::Indices => Dtype::I64,
            Column::Values(_) => T::ARRAY_DTYPE,
        }
    }

    fn read(&self, ranges: &[Range<usize>]) -> Result<ArrayData, TransferError> {
        let [range] = ranges else {
            return Err("joined sparse arrays require a vector range".into());
        };
        match self.column {
            Column::Offsets => {
                let mut input = seek_reader(&self.path, range.start, 8)?;
                let mut values = crate::capacity(range.len())?;
                for _ in range.clone() {
                    values.push(i64::try_from(read_word(&mut input)?)?);
                }
                Ok(ArrayData::I64(values))
            }
            Column::Indices => {
                let mut input = seek_reader(&self.path, range.start, 24)?;
                let mut values = crate::capacity(range.len())?;
                for _ in range.clone() {
                    read_word(&mut input)?;
                    values.push(i64::try_from(read_word(&mut input)?)?);
                    read_word(&mut input)?;
                }
                Ok(ArrayData::I64(values))
            }
            Column::Values(_) => {
                let mut input = seek_reader(&self.path, range.start, 24)?;
                let mut values = crate::capacity(range.len())?;
                for _ in range.clone() {
                    read_word(&mut input)?;
                    read_word(&mut input)?;
                    values.push(T::unpack(read_word(&mut input)?));
                }
                Ok(T::payload(values))
            }
        }
    }
}

pub(super) trait SpoolValue: Value + 'static {
    const ARRAY_DTYPE: Dtype;
    fn pack(self) -> u64;
    fn unpack(word: u64) -> Self;
    fn payload(values: Vec<Self>) -> ArrayData;
}

macro_rules! spool_value {
    ($variant:ident, $type:ty, $pack:expr, $unpack:expr) => {
        impl SpoolValue for $type {
            const ARRAY_DTYPE: Dtype = Dtype::$variant;
            fn pack(self) -> u64 {
                $pack(self)
            }
            fn unpack(word: u64) -> Self {
                $unpack(word)
            }
            fn payload(values: Vec<Self>) -> ArrayData {
                ArrayData::$variant(values)
            }
        }
    };
}

spool_value!(Bool, bool, u64::from, |word| word != 0);
spool_value!(U8, u8, u64::from, |word| word as u8);
spool_value!(U16, u16, u64::from, |word| word as u16);
spool_value!(U32, u32, u64::from, |word| word as u32);
spool_value!(U64, u64, |value| value, |word| word);
spool_value!(I32, i32, |value| value as u64, |word| word as i32);
spool_value!(I64, i64, |value| value as u64, |word| word as i64);
spool_value!(F32, f32, |value: f32| u64::from(value.to_bits()), |word| {
    f32::from_bits(word as u32)
});
spool_value!(F64, f64, f64::to_bits, f64::from_bits);
