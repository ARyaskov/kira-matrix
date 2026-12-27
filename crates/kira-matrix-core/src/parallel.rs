use std::{num::NonZeroUsize, thread};

use crate::{Error, capacity};

/// Processes disjoint chunks whose offsets and lengths are multiples of stride.
pub(crate) fn for_each_chunk_mut<T: Send>(
    output: &mut [T],
    stride: usize,
    requested: NonZeroUsize,
    operation: impl Fn(usize, &mut [T]) -> Result<(), Error> + Sync,
) -> Result<(), Error> {
    if output.is_empty() {
        return Ok(());
    }
    let available = thread::available_parallelism().map_or(1, NonZeroUsize::get);
    let workers = requested.get().min(available).min(output.len() / stride);
    if workers <= 1 {
        return operation(0, output);
    }
    let chunk_rows = (output.len() / stride).div_ceil(workers);
    let mut chunks = output.chunks_mut(chunk_rows * stride).enumerate();
    thread::scope(|scope| {
        let (first, items) = chunks.next().expect("nonempty output");
        let mut handles = capacity(workers - 1)?;
        for (chunk, items) in chunks {
            let operation = &operation;
            let offset = chunk * chunk_rows;
            handles.push(
                thread::Builder::new()
                    .spawn_scoped(scope, move || operation(offset, items))
                    .map_err(|_| Error::LimitExceeded("parallel worker resources"))?,
            );
        }
        let mut result = operation(first * chunk_rows, items);
        for handle in handles {
            let next = handle
                .join()
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
            result = result.and(next);
        }
        result
    })
}
