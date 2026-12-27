//! Fixed-width disk spill runs with an entry-bounded sort buffer.

use std::{
    cmp::Reverse,
    collections::BinaryHeap,
    fs::File,
    io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::Path,
};

use tempfile::{NamedTempFile, TempPath};

use super::TransferError;
use crate::Error;

pub(super) fn seek_reader(
    path: &Path,
    start: usize,
    stride: u64,
) -> Result<BufReader<File>, TransferError> {
    let mut file = File::open(path)?;
    let offset = (start as u64)
        .checked_mul(stride)
        .ok_or(Error::Overflow("sparse spool offset"))?;
    file.seek(SeekFrom::Start(offset))?;
    Ok(BufReader::new(file))
}

pub(super) fn read_word(input: &mut impl Read) -> io::Result<u64> {
    let mut bytes = [0; 8];
    input.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

fn write_entry<const N: usize>(output: &mut impl Write, record: [u64; N]) -> io::Result<()> {
    for word in record {
        output.write_all(&word.to_le_bytes())?;
    }
    Ok(())
}

fn read_entry<const N: usize>(input: &mut impl io::BufRead) -> io::Result<Option<[u64; N]>> {
    if input.fill_buf()?.is_empty() {
        return Ok(None);
    }
    let mut record = [0; N];
    for word in &mut record {
        *word = read_word(input)?;
    }
    Ok(Some(record))
}

pub(super) struct SortedRecords<'a, const N: usize> {
    limit: usize,
    scratch: &'a Path,
    rows: Vec<[u64; N]>,
    runs: Vec<Option<TempPath>>,
}

impl<'a, const N: usize> SortedRecords<'a, N> {
    pub(super) fn new(limit: usize, scratch: &'a Path) -> Self {
        Self {
            limit,
            scratch,
            rows: Vec::new(),
            runs: Vec::new(),
        }
    }

    pub(super) fn push(&mut self, entry: [u64; N]) -> Result<(), TransferError> {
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
                merge::<N>([previous, run], &mut merged)?;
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

    pub(super) fn finish(mut self, output: &mut impl Write) -> Result<(), TransferError> {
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
        merge::<N>(self.runs.into_iter().flatten(), output)
    }
}

fn merge<const N: usize>(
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
        if let Some(entry) = read_entry::<N>(reader)? {
            heads.push(Reverse((entry, index)));
        }
    }
    while let Some(Reverse((entry, index))) = heads.pop() {
        write_entry(out, entry)?;
        if let Some(entry) = read_entry::<N>(&mut readers[index].0)? {
            heads.push(Reverse((entry, index)));
        }
    }
    Ok(())
}
