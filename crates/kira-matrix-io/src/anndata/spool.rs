//! Fixed-width disk spill runs with an entry-bounded sort buffer.

use std::{
    cell::Cell,
    fs::File,
    io::{self, BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    ops::Deref,
    path::Path,
    rc::Rc,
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

/// Options for temporary sparse payload files.
#[derive(Clone, Copy, Debug, Default)]
pub struct ScratchOptions<'a> {
    /// Maximum total payload bytes across concurrently live scratch files.
    pub max_bytes: Option<u64>,
    /// Existing directory for scratch files. Defaults to the staging directory.
    pub directory: Option<&'a Path>,
}

pub(super) struct Scratch<'a> {
    directory: &'a Path,
    quota: Rc<Quota>,
}

struct Quota {
    max_bytes: u64,
    live_bytes: Cell<u64>,
}

impl<'a> Scratch<'a> {
    pub(super) fn new(default_directory: &'a Path, options: ScratchOptions<'a>) -> Self {
        Self {
            directory: options.directory.unwrap_or(default_directory),
            quota: Rc::new(Quota {
                max_bytes: options.max_bytes.unwrap_or(u64::MAX),
                live_bytes: Cell::new(0),
            }),
        }
    }

    pub(super) fn writer(&self) -> io::Result<SpoolWriter> {
        Ok(SpoolWriter {
            output: BufWriter::with_capacity(BUFFER_BYTES, NamedTempFile::new_in(self.directory)?),
            lease: Lease {
                quota: Rc::clone(&self.quota),
                bytes: 0,
            },
        })
    }
}

struct Lease {
    quota: Rc<Quota>,
    bytes: u64,
}

impl Lease {
    fn reserve(&mut self, bytes: u64) -> io::Result<()> {
        let new_size = self
            .quota
            .live_bytes
            .get()
            .checked_add(bytes)
            .filter(|size| *size <= self.quota.max_bytes)
            .ok_or_else(|| {
                io::Error::other("AnnData temporary sparse payload exceeds --max-temp-bytes")
            })?;
        self.quota.live_bytes.set(new_size);
        self.bytes += bytes;
        Ok(())
    }

    fn release(&mut self, bytes: u64) {
        self.quota
            .live_bytes
            .set(self.quota.live_bytes.get() - bytes);
        self.bytes -= bytes;
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        self.release(self.bytes);
    }
}

pub(super) struct SpoolWriter {
    output: BufWriter<NamedTempFile>,
    lease: Lease,
}

impl Write for SpoolWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let requested = u64::try_from(bytes.len()).map_err(io::Error::other)?;
        self.lease.reserve(requested)?;
        let result = self.output.write(bytes);
        let written = result.as_ref().copied().unwrap_or_default() as u64;
        self.lease.release(requested - written);
        result
    }

    fn flush(&mut self) -> io::Result<()> {
        self.output.flush()
    }
}

impl SpoolWriter {
    pub(super) fn finish(self) -> io::Result<SpoolPath> {
        Ok(SpoolPath {
            path: self
                .output
                .into_inner()
                .map_err(|error| error.into_error())?
                .into_temp_path(),
            _lease: self.lease,
        })
    }
}

pub(super) struct SpoolPath {
    path: TempPath,
    _lease: Lease,
}

impl Deref for SpoolPath {
    type Target = Path;

    fn deref(&self) -> &Path {
        &self.path
    }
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
    scratch: &'a Scratch<'a>,
    rows: Vec<[u64; N]>,
    runs: Vec<Option<SpoolPath>>,
}

impl<'a, const N: usize> SortedRecords<'a, N> {
    pub(super) fn new(limit: usize, scratch: &'a Scratch<'a>) -> Self {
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
        let mut file = self.scratch.writer()?;
        for entry in self.rows.drain(..) {
            write_entry(&mut file, entry)?;
        }
        let mut run = file.finish()?;
        for level in &mut self.runs {
            if let Some(previous) = level.take() {
                let mut merged = self.scratch.writer()?;
                merge::<N>([previous, run], &mut merged)?;
                run = merged.finish()?;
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
            let mut merged = self.scratch.writer()?;
            merge::<N>([run, next], &mut merged)?;
            run = merged.finish()?;
        }
        let mut input = reader(File::open(&*run)?);
        Ok(copy_remaining(&mut input, output)?)
    }
}

fn merge<const N: usize>(
    [left, right]: [SpoolPath; 2],
    out: &mut impl Write,
) -> Result<(), TransferError> {
    let mut left_reader = reader(File::open(&*left)?);
    let mut right_reader = reader(File::open(&*right)?);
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
        copy_remaining(&mut left_reader, out)?;
    }
    if let Some(record) = rhs {
        write_entry(out, record)?;
        copy_remaining(&mut right_reader, out)?;
    }
    Ok(())
}

fn copy_remaining(input: &mut impl BufRead, output: &mut impl Write) -> io::Result<()> {
    loop {
        let available = input.fill_buf()?;
        if available.is_empty() {
            return Ok(());
        }
        output.write_all(available)?;
        let count = available.len();
        input.consume(count);
    }
}
