use std::{num::NonZeroUsize, thread};

use crate::{AccumulationMode, Error, Index, capacity};

/// Limits parallel work and optionally overrides the estimated startup cost.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Parallelism {
    /// Upper bound on simultaneous workers, including the calling thread.
    pub max_workers: NonZeroUsize,
    /// Work units that a new worker must save. A unit is one compressed row
    /// or stored value per output lane. The default depends on the kernel.
    pub min_work_per_worker: Option<NonZeroUsize>,
}

impl From<NonZeroUsize> for Parallelism {
    fn from(max_workers: NonZeroUsize) -> Self {
        Self {
            max_workers,
            min_work_per_worker: None,
        }
    }
}

pub enum Workload {
    Reduction,
    Product(AccumulationMode),
}

impl Workload {
    pub fn startup_work(self) -> u128 {
        match self {
            Self::Reduction => 32_768,
            Self::Product(AccumulationMode::Fast) => 65_536,
            Self::Product(_) => 16_384,
        }
    }
}

/// Processes disjoint row chunks using compressed offsets as work estimates.
/// Every row adds a unit of work, including rows without stored entries.
pub(crate) fn for_each_chunk_mut<T: Send, P: Index>(
    output: &mut [T],
    stride: usize,
    offsets: &[P],
    workload: Workload,
    parallelism: Parallelism,
    operation: impl Fn(usize, &mut [T]) -> Result<(), Error> + Sync,
) -> Result<(), Error> {
    execute_chunks(output, stride, offsets, workload, parallelism, operation).map(|_| ())
}

/// Applies a fallible operation to disjoint output segments and counts workers.
pub fn execute_chunks<T: Send, P: Index, E: From<Error> + Send>(
    output: &mut [T],
    stride: usize,
    offsets: &[P],
    workload: Workload,
    parallelism: Parallelism,
    operation: impl Fn(usize, &mut [T]) -> Result<(), E> + Sync,
) -> Result<usize, E> {
    if output.is_empty() {
        return Ok(1);
    }
    debug_assert_eq!(output.len() / stride, offsets.len() - 1);
    let available = thread::available_parallelism().map_or(1, NonZeroUsize::get);
    let Some(ends) = plan_chunks(offsets, stride, workload, parallelism, available)? else {
        operation(0, output)?;
        return Ok(1);
    };
    let workers = ends.len();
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
        result.map(|()| workers)
    })
}

fn plan_chunks<P: Index>(
    offsets: &[P],
    stride: usize,
    workload: Workload,
    parallelism: Parallelism,
    available: usize,
) -> Result<Option<Vec<usize>>, Error> {
    let rows = offsets.len() - 1;
    let startup = parallelism
        .min_work_per_worker
        .map_or_else(|| workload.startup_work(), |work| work.get() as u128);
    let total = work_prefix(offsets, rows).saturating_mul(stride as u128);
    let limit = parallelism.max_workers.get().min(available).min(rows);
    let limit = (limit as u128).min(total / startup) as usize;
    let mut best = None;
    let mut best_cost = total;
    let mut workers = 2;
    while workers <= limit {
        let ends = chunk_ends(offsets, workers)?;
        let mut previous = 0;
        let mut longest = 0;
        for &end in &ends {
            longest = longest.max(work_prefix(offsets, end) - work_prefix(offsets, previous));
            previous = end;
        }
        let cost = longest
            .saturating_mul(stride as u128)
            .saturating_add(startup.saturating_mul((workers - 1) as u128));
        if cost < best_cost {
            best = Some(ends);
            best_cost = cost;
        }
        if workers == limit {
            break;
        }
        workers = workers.saturating_mul(2).min(limit);
    }
    Ok(best)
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

    #[test]
    fn planner_accounts_for_work_width_and_startup() {
        let segments = [0_u64, 2000, 4000, 6000, 8000];
        let options = NonZeroUsize::new(8).unwrap().into();
        assert!(
            plan_chunks(&segments, 1, Workload::Reduction, options, 8)
                .unwrap()
                .is_none()
        );
        assert!(
            plan_chunks(
                &segments,
                16,
                Workload::Product(AccumulationMode::Fast),
                options,
                8
            )
            .unwrap()
            .is_none()
        );
        let ends = plan_chunks(
            &segments,
            16,
            Workload::Product(AccumulationMode::Compensated),
            options,
            8,
        )
        .unwrap()
        .unwrap();
        assert_eq!(ends, [2, 4]);
        assert!(
            plan_chunks(
                &segments,
                16,
                Workload::Product(AccumulationMode::Compensated),
                options,
                1
            )
            .unwrap()
            .is_none()
        );
    }

    #[test]
    fn planner_avoids_indivisible_work_and_honors_the_override() {
        let skewed = [0_u64, 500_000, 500_000, 500_000, 500_000];
        let options = NonZeroUsize::new(4).unwrap().into();
        assert!(
            plan_chunks(&skewed, 1, Workload::Reduction, options, 4)
                .unwrap()
                .is_none()
        );
        let balanced = [0_u64, 1, 2, 3, 4, 5, 6, 7, 8];
        let forced = Parallelism {
            max_workers: NonZeroUsize::new(4).unwrap(),
            min_work_per_worker: NonZeroUsize::new(1),
        };
        assert_eq!(
            plan_chunks(&balanced, 1, Workload::Reduction, forced, 4)
                .unwrap()
                .unwrap(),
            [2, 4, 6, 8]
        );
        assert_eq!(
            plan_chunks(&balanced, 1, Workload::Reduction, forced, 2)
                .unwrap()
                .unwrap(),
            [4, 8]
        );
    }
}
