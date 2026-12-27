use std::{num::NonZeroUsize, thread};

use crate::{Error, Index, capacity};

/// Processes disjoint row chunks using compressed offsets as work estimates.
/// Every row adds a unit of work, including rows without stored entries.
pub(crate) fn for_each_chunk_mut<T: Send, P: Index>(
    output: &mut [T],
    stride: usize,
    offsets: &[P],
    min_work: u128,
    requested: NonZeroUsize,
    operation: impl Fn(usize, &mut [T]) -> Result<(), Error> + Sync,
) -> Result<(), Error> {
    if output.is_empty() {
        return Ok(());
    }
    debug_assert_eq!(output.len() / stride, offsets.len() - 1);
    let rows = offsets.len() - 1;
    let available = thread::available_parallelism().map_or(1, NonZeroUsize::get);
    let total = work_prefix(offsets, rows).saturating_mul(stride as u128);
    let workers = requested.get().min(available).min(rows);
    let workers = (workers as u128).min(total / min_work) as usize;
    if workers <= 1 {
        return operation(0, output);
    }
    let ends = chunk_ends(offsets, workers)?;
    thread::scope(|scope| {
        let (first, mut remaining) = output.split_at_mut(ends[0] * stride);
        let mut handles = capacity(workers - 1)?;
        for pair in ends.windows(2) {
            let row = pair[0];
            let (items, tail) = remaining.split_at_mut((pair[1] - row) * stride);
            remaining = tail;
            let operation = &operation;
            handles.push(
                thread::Builder::new()
                    .spawn_scoped(scope, move || operation(row, items))
                    .map_err(|_| Error::LimitExceeded("parallel worker resources"))?,
            );
        }
        let mut result = operation(0, first);
        for handle in handles {
            let next = handle
                .join()
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
            result = result.and(next);
        }
        result
    })
}

fn work_prefix<P: Index>(offsets: &[P], row: usize) -> u128 {
    u128::from(offsets[row].to_u64()) + row as u128
}

fn chunk_ends<P: Index>(offsets: &[P], workers: usize) -> Result<Vec<usize>, Error> {
    let rows = offsets.len() - 1;
    let total = work_prefix(offsets, rows);
    let mut ends = capacity(workers)?;
    let mut previous = 0;
    for chunk in 1..workers {
        let minimum = previous + 1;
        let maximum = rows - (workers - chunk);
        let target = total / workers as u128 * chunk as u128
            + (total % workers as u128) * chunk as u128 / workers as u128;
        let mut lo = minimum;
        let mut hi = maximum;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if work_prefix(offsets, mid) < target {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let best = if lo > minimum
            && work_prefix(offsets, lo - 1).abs_diff(target)
                < work_prefix(offsets, lo).abs_diff(target)
        {
            lo - 1
        } else {
            lo
        };
        ends.push(best);
        previous = best;
    }
    ends.push(rows);
    Ok(ends)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partition_follows_nonzeros_and_keeps_whole_rows() {
        let offsets = [0_u32, 10, 20, 30, 40, 40, 40, 40, 40, 40, 40, 40, 40];
        let ends = chunk_ends(&offsets, 4).unwrap();
        assert_eq!(ends, [1, 2, 4, 12]);
        let mut start = 0;
        let mut max_work = 0;
        for end in ends {
            max_work = max_work.max(work_prefix(&offsets, end) - work_prefix(&offsets, start));
            start = end;
        }
        assert!(max_work < 33); // Equal numbers of rows put 30 entries in one chunk.
    }

    #[test]
    fn partition_covers_empty_segments_without_empty_worker_ranges() {
        assert_eq!(chunk_ends(&[0_u64; 9], 4).unwrap(), [2, 4, 6, 8]);
        assert_eq!(
            chunk_ends(&[0_u64, 0, 1000, 1000, 1000], 4).unwrap(),
            [1, 2, 3, 4]
        );
    }
}
