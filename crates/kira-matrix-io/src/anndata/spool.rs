//! Fixed-width disk spill runs with an entry-bounded sort buffer.

use std::{
    fs::File,
    io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::Path,
};

use tempfile::{NamedTempFile, TempPath};

use super::TransferError;
use crate::Error;

const BUFFER_BYTES: usize = 8192;

/// Two selection writers, one intermediate run writer, and two run readers.
pub(super) const MAX_BUFFER_BYTES: usize = 5 * BUFFER_BYTES;

pub(super) fn reader(file: File) -> BufReader<File> {
    BufReader::with_capacity(BUFFER_BYTES, file)
}

pub(super) fn writer<T: Write>(file: T) -> BufWriter<T> {
    BufWriter::with_capacity(BUFFER_BYTES, file)
}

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
    Ok(reader(file))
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
        if self.rows.len() == self.rows.capacity() {
            let capacity = self.rows.len().saturating_mul(2).max(1).min(self.limit);
            self.rows
                .try_reserve_exact(capacity - self.rows.len())
                .map_err(|_| Error::Allocation)?;
        }
        self.rows.push(entry);
        Ok(())
    }

    fn spill(&mut self) -> Result<(), TransferError> {
        self.rows.sort_unstable();
        let mut file = writer(NamedTempFile::new_in(self.scratch)?);
        for entry in self.rows.drain(..) {
            write_entry(&mut file, entry)?;
        }
        let mut run = file
            .into_inner()
            .map_err(|error| error.into_error())?
            .into_temp_path();
        for level in &mut self.runs {
            if let Some(previous) = level.take() {
                let mut merged = writer(NamedTempFile::new_in(self.scratch)?);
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
        let mut remaining = self.runs.into_iter().flatten().peekable();
        let Some(mut run) = remaining.next() else {
            return Ok(());
        };
        while let Some(next) = remaining.next() {
            if remaining.peek().is_none() {
                return merge::<N>([run, next], output);
            }
            let mut merged = writer(NamedTempFile::new_in(self.scratch)?);
            merge::<N>([run, next], &mut merged)?;
            run = merged
                .into_inner()
                .map_err(|error| error.into_error())?
                .into_temp_path();
        }
        let mut input = reader(File::open(&run)?);
        io::copy(&mut input, output)?;
        Ok(())
    }
}

fn merge<const N: usize>(
    [left, right]: [TempPath; 2],
    out: &mut impl Write,
) -> Result<(), TransferError> {
    let mut left_reader = reader(File::open(&left)?);
    let mut right_reader = reader(File::open(&right)?);
    let mut lhs = read_entry::<N>(&mut left_reader)?;
    let mut rhs = read_entry::<N>(&mut right_reader)?;
    while let (Some(a), Some(b)) = (lhs, rhs) {
        if a <= b {
            write_entry(out, a)?;
            lhs = read_entry(&mut left_reader)?;
        } else {
            write_entry(out, b)?;
            rhs = read_entry(&mut right_reader)?;
        }
    }
    if let Some(record) = lhs {
        write_entry(out, record)?;
        io::copy(&mut left_reader, out)?;
    }
    if let Some(record) = rhs {
        write_entry(out, record)?;
        io::copy(&mut right_reader, out)?;
    }
    Ok(())
}
