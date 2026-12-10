//! Disk-spooled sparse selection with bounded reads and sorted output segments.

use std::{
    cmp::Reverse,
    collections::{BTreeMap, BinaryHeap},
    fs::File,
    io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    ops::Range,
    path::Path,
    rc::Rc,
};

use tempfile::{NamedTempFile, TempPath};

use super::{
    Positions, SelectionContext, array, child, child_mut, invalid, projection, take_array,
};
use crate::{
    Error,
    anndata::{
        ArrayData, TransferError,
        stream::{Dtype, InputArray, InputKind, InputNode},
    },
    capacity,
    operations::selection_positions,
};

pub(super) fn project(
    children: &mut BTreeMap<String, InputNode>,
    major: &Positions,
    minor: &Positions,
    context: &SelectionContext<'_>,
    path: &str,
) -> Result<(), TransferError> {
    let offsets = array(child(children, "indptr", path)?, path)?;
    let keys = array(child(children, "indices", path)?, path)?;
    let data = array(child(children, "data", path)?, path)?;
    if offsets.shape()
        != [major
            .source
            .checked_add(1)
            .ok_or("sparse major dimension overflow")?]
        || !matches!(keys.shape(), [_])
        || keys.shape() != data.shape()
        || !offsets.dtype().integer()
        || !keys.dtype().integer()
        || matches!(data.dtype(), Dtype::Text | Dtype::Record(_))
    {
        return Err(invalid(path, "invalid sparse storage shapes or dtypes"));
    }
    let sources = SparseSource {
        offsets,
        keys,
        nnz: data.shape()[0],
    };
    let (spool, pointer_dtype, key_dtype) = spool(sources, major, minor, context, path)?;
    let spool = Rc::new(spool);
    let data_node = child_mut(children, "data", path)?;
    let source = take_array(data_node, path)?;
    data_node.kind = InputKind::Array(Box::new(ValueProjection {
        shape: [spool.nnz],
        spool: spool.clone(),
        source,
    }));
    child_mut(children, "indptr", path)?.kind = InputKind::Array(Box::new(IndexProjection {
        spool: spool.clone(),
        shape: [major.len + 1],
        dtype: pointer_dtype,
        offsets: true,
    }));
    child_mut(children, "indices", path)?.kind = InputKind::Array(Box::new(IndexProjection {
        shape: [spool.nnz],
        spool,
        dtype: key_dtype,
        offsets: false,
    }));
    Ok(())
}

struct SparseSource<'a> {
    offsets: &'a dyn InputArray,
    keys: &'a dyn InputArray,
    nnz: usize,
}

struct Spool {
    pointers: TempPath,
    entries: TempPath,
    nnz: usize,
}

fn spool(
    source: SparseSource<'_>,
    major: &Positions,
    minor: &Positions,
    context: &SelectionContext<'_>,
    path: &str,
) -> Result<(Spool, Dtype, Dtype), TransferError> {
    let mut offsets = BufWriter::new(NamedTempFile::new_in(context.scratch)?);
    let mut entries = BufWriter::new(NamedTempFile::new_in(context.scratch)?);
    let contiguous = minor.contiguous_range();
    let lookup = minor.indices().map(selection_positions).transpose()?;
    let mut offsets_reader = IndexReader::new(source.offsets, context.block);
    let mut keys_reader = IndexReader::new(source.keys, context.block);
    let mut nnz = 0_usize;
    let mut max_key = 0;
    offsets.write_all(&0_u64.to_le_bytes())?;
    if offsets_reader.get(0)? != 0 || offsets_reader.get(major.source)? != source.nnz as u64 {
        return Err(invalid(
            path,
            "sparse terminal offsets disagree with the stored count",
        ));
    }
    for row in 0..major.len {
        let start = offsets_reader.get(major.at(row))?;
        let end = offsets_reader.get(major.at(row) + 1)?;
        if start > end || end > source.nnz as u64 {
            return Err(invalid(
                path,
                "sparse offsets are not monotone and in bounds",
            ));
        }
        let mut sorted = SortedSegment::new(context.block, context.scratch);
        for position in start..end {
            let key = keys_reader.get(position as usize)?;
            if key >= minor.source as u64 {
                return Err(invalid(path, "sparse index is outside the minor dimension"));
            }
            let single;
            let targets = if let Some(range) = &contiguous {
                if !range.contains(&key) {
                    continue;
                }
                single = key - range.start;
                std::slice::from_ref(&single)
            } else {
                lookup
                    .as_ref()
                    .and_then(|lookup| lookup.get(&key))
                    .map(Vec::as_slice)
                    .unwrap_or_default()
            };
            nnz = nnz
                .checked_add(targets.len())
                .filter(|total| *total <= context.max_entries)
                .ok_or_else(|| invalid(path, "selected sparse entries exceed the entry limit"))?;
            for &target in targets {
                max_key = max_key.max(target);
                sorted.push((target, position))?;
            }
        }
        sorted.finish(&mut entries)?;
        offsets.write_all(&(nnz as u64).to_le_bytes())?;
    }
    let spool = Spool {
        pointers: offsets
            .into_inner()
            .map_err(|error| error.into_error())?
            .into_temp_path(),
        entries: entries
            .into_inner()
            .map_err(|error| error.into_error())?
            .into_temp_path(),
        nnz,
    };
    Ok((
        spool,
        widened(source.offsets.dtype(), nnz as u64),
        widened(source.keys.dtype(), max_key),
    ))
}

struct IndexReader<'a> {
    source: &'a dyn InputArray,
    block: usize,
    start: usize,
    data: ArrayData,
}

impl<'a> IndexReader<'a> {
    fn new(source: &'a dyn InputArray, block: usize) -> Self {
        Self {
            source,
            block,
            start: 0,
            data: ArrayData::U64(Vec::new()),
        }
    }

    fn get(&mut self, index: usize) -> Result<u64, TransferError> {
        if index < self.start || index - self.start >= self.data.len() {
            self.start = (index / self.block) * self.block;
            let end = self
                .start
                .saturating_add(self.block)
                .min(self.source.shape()[0]);
            self.data = self.source.read(std::slice::from_ref(&(self.start..end)))?;
            if self.data.len() != end - self.start {
                return Err("sparse index block length differs from the requested range".into());
            }
        }
        self.data
            .index(index - self.start)
            .ok_or_else(|| "sparse indexes must be nonnegative integers".into())
    }
}

fn widened(dtype: Dtype, largest: u64) -> Dtype {
    match dtype {
        Dtype::I8 if largest > i8::MAX as u64 => Dtype::I64,
        Dtype::I16 if largest > i16::MAX as u64 => Dtype::I64,
        Dtype::I32 if largest > i32::MAX as u64 => Dtype::I64,
        Dtype::U8 if largest > u8::MAX as u64 => Dtype::U64,
        Dtype::U16 if largest > u16::MAX as u64 => Dtype::U64,
        Dtype::U32 if largest > u32::MAX as u64 => Dtype::U64,
        value => value,
    }
}

struct IndexProjection {
    spool: Rc<Spool>,
    shape: [usize; 1],
    dtype: Dtype,
    offsets: bool,
}

impl InputArray for IndexProjection {
    fn shape(&self) -> &[usize] {
        &self.shape
    }
    fn dtype(&self) -> Dtype {
        self.dtype.clone()
    }
    fn read(&self, ranges: &[Range<usize>]) -> Result<ArrayData, TransferError> {
        let range = vector_range(ranges, self.shape[0])?;
        let (path, stride) = if self.offsets {
            (&self.spool.pointers, 8)
        } else {
            (&self.spool.entries, 16)
        };
        let mut file = seek_reader(path, range.start, stride)?;
        let mut values = capacity(range.len())?;
        for _ in range {
            values.push(read_word(&mut file)?);
            if !self.offsets {
                read_word(&mut file)?;
            }
        }
        indexes(&self.dtype, values)
    }
}

struct ValueProjection {
    spool: Rc<Spool>,
    shape: [usize; 1],
    source: Box<dyn InputArray>,
}

impl InputArray for ValueProjection {
    fn shape(&self) -> &[usize] {
        &self.shape
    }
    fn dtype(&self) -> Dtype {
        self.source.dtype()
    }
    fn read(&self, ranges: &[Range<usize>]) -> Result<ArrayData, TransferError> {
        let range = vector_range(ranges, self.shape[0])?;
        let mut reader = seek_reader(&self.spool.entries, range.start, 16)?;
        let mut positions = capacity(range.len())?;
        for _ in range {
            read_word(&mut reader)?;
            positions.push(usize::try_from(read_word(&mut reader)?)?);
        }
        let mut result = projection::empty(&self.dtype(), positions.len())?;
        for run in positions.chunk_by(|a, b| *b == *a || a.checked_add(1) == Some(*b)) {
            let base = run[0];
            let end = run[run.len() - 1]
                .checked_add(1)
                .ok_or(Error::Overflow("sparse value range"))?;
            let data = self.source.read(std::slice::from_ref(&(base..end)))?;
            if data.len() != end - base {
                return Err("sparse value block length differs from the requested range".into());
            }
            if data.len() == run.len() {
                projection::append(&mut result, data)?;
            } else {
                for &index in run {
                    projection::append_range(&mut result, &data, index - base..index - base + 1)?;
                }
            }
        }
        Ok(result)
    }
}

fn vector_range(ranges: &[Range<usize>], length: usize) -> Result<Range<usize>, TransferError> {
    match ranges {
        [range] if range.start <= range.end && range.end <= length => Ok(range.clone()),
        _ => Err("invalid projected sparse array range".into()),
    }
}

fn indexes(dtype: &Dtype, values: Vec<u64>) -> Result<ArrayData, TransferError> {
    macro_rules! cast {
        ($variant:ident, $type:ty) => {
            ArrayData::$variant(
                values
                    .into_iter()
                    .map(<$type>::try_from)
                    .collect::<Result<_, _>>()?,
            )
        };
    }
    Ok(match dtype {
        Dtype::I8 => cast!(I8, i8),
        Dtype::I16 => cast!(I16, i16),
        Dtype::I32 => cast!(I32, i32),
        Dtype::I64 => cast!(I64, i64),
        Dtype::U8 => cast!(U8, u8),
        Dtype::U16 => cast!(U16, u16),
        Dtype::U32 => cast!(U32, u32),
        Dtype::U64 => ArrayData::U64(values),
        _ => return Err("unsupported projected sparse index dtype".into()),
    })
}

fn seek_reader(path: &Path, start: usize, stride: u64) -> Result<BufReader<File>, TransferError> {
    let mut file = File::open(path)?;
    let offset = (start as u64)
        .checked_mul(stride)
        .ok_or(Error::Overflow("sparse spool offset"))?;
    file.seek(SeekFrom::Start(offset))?;
    Ok(BufReader::new(file))
}

type Entry = (u64, u64);

fn read_word(input: &mut impl Read) -> io::Result<u64> {
    let mut bytes = [0; 8];
    input.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

fn write_entry(output: &mut impl Write, (key, source): Entry) -> io::Result<()> {
    output.write_all(&key.to_le_bytes())?;
    output.write_all(&source.to_le_bytes())
}

fn read_entry(input: &mut impl std::io::BufRead) -> io::Result<Option<Entry>> {
    if input.fill_buf()?.is_empty() {
        return Ok(None);
    }
    Ok(Some((read_word(input)?, read_word(input)?)))
}

struct SortedSegment<'a> {
    limit: usize,
    scratch: &'a Path,
    rows: Vec<Entry>,
    runs: Vec<Option<TempPath>>,
}

impl<'a> SortedSegment<'a> {
    fn new(limit: usize, scratch: &'a Path) -> Self {
        Self {
            limit,
            scratch,
            rows: Vec::new(),
            runs: Vec::new(),
        }
    }

    fn push(&mut self, entry: Entry) -> Result<(), TransferError> {
        if self.rows.len() == self.limit {
            self.spill()?;
        }
        self.rows.try_reserve(1).map_err(|_| Error::Allocation)?;
        self.rows.push(entry);
        Ok(())
    }

    fn spill(&mut self) -> Result<(), TransferError> {
        self.rows.sort_unstable();
        let mut file = BufWriter::new(NamedTempFile::new_in(self.scratch)?);
        for entry in self.rows.drain(..) {
            write_entry(&mut file, entry)?;
        }
        let mut run = file
            .into_inner()
            .map_err(|error| error.into_error())?
            .into_temp_path();
        for level in &mut self.runs {
            if let Some(previous) = level.take() {
                let mut merged = BufWriter::new(NamedTempFile::new_in(self.scratch)?);
                merge([previous, run], &mut merged)?;
                run = merged
                    .into_inner()
                    .map_err(|error| error.into_error())?
                    .into_temp_path();
            } else {
                *level = Some(run);
                return Ok(());
            }
        }
        self.runs.push(Some(run));
        Ok(())
    }

    fn finish(mut self, output: &mut impl Write) -> Result<(), TransferError> {
        if self.runs.is_empty() {
            self.rows.sort_unstable();
            for entry in self.rows {
                write_entry(output, entry)?;
            }
            return Ok(());
        }
        if !self.rows.is_empty() {
            self.spill()?;
        }
        merge(self.runs.into_iter().flatten(), output)
    }
}

fn merge(
    runs: impl IntoIterator<Item = TempPath>,
    out: &mut impl Write,
) -> Result<(), TransferError> {
    let mut readers = runs
        .into_iter()
        .map(|path| {
            let file = File::open(&path)?;
            Ok((BufReader::new(file), path))
        })
        .collect::<io::Result<Vec<_>>>()?;
    let mut heads = BinaryHeap::new();
    for (index, (reader, _)) in readers.iter_mut().enumerate() {
        if let Some(entry) = read_entry(reader)? {
            heads.push(Reverse((entry, index)));
        }
    }
    while let Some(Reverse((entry, index))) = heads.pop() {
        write_entry(out, entry)?;
        if let Some(entry) = read_entry(&mut readers[index].0)? {
            heads.push(Reverse((entry, index)));
        }
    }
    Ok(())
}
