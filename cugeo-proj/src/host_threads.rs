// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Worker threads for large host transforms.
//!
//! A host transform uses at most `thread_limit()` threads, including the
//! calling thread. Helper threads come from one process-wide budget of
//! `thread_limit() - 1`. A call that finds the budget in use runs with fewer
//! helpers, so callers that already transform on many threads do not multiply
//! the thread count.

use crate::{Error, Result};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

pub(crate) const THREAD_LIMIT_VARIABLE: &str = "CUGEO_PROJ_HOST_THREADS";
const DEFAULT_THREAD_LIMIT: usize = 4;
/// Below this many rows per thread, starting a thread costs more than it saves.
pub(crate) const MINIMUM_ROWS_PER_THREAD: usize = 16_384;

struct HelperBudget {
    in_use: AtomicUsize,
}

static HELPERS: HelperBudget = HelperBudget {
    in_use: AtomicUsize::new(0),
};

/// Serializes tests that need the whole process-wide helper budget.
#[cfg(test)]
pub(crate) static WHOLE_BUDGET: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The configured maximum number of threads for one host transform.
pub(crate) fn thread_limit() -> Result<usize> {
    static LIMIT: OnceLock<std::result::Result<usize, String>> = OnceLock::new();
    LIMIT
        .get_or_init(|| {
            parse_thread_limit(
                std::env::var(THREAD_LIMIT_VARIABLE).ok().as_deref(),
                std::thread::available_parallelism().map_or(1, usize::from),
            )
        })
        .clone()
        .map_err(Error::InvalidArgument)
}

fn parse_thread_limit(value: Option<&str>, available: usize) -> std::result::Result<usize, String> {
    let requested = match value {
        None => DEFAULT_THREAD_LIMIT,
        Some(text) => match text.trim().parse::<usize>() {
            Ok(limit) if limit > 0 => limit,
            _ => {
                return Err(format!(
                    "{THREAD_LIMIT_VARIABLE} must be a positive integer, got {text:?}"
                ))
            }
        },
    };
    Ok(requested.min(available.max(1)))
}

/// Helper threads reserved from the process-wide budget. Dropping the
/// reservation returns them.
pub(crate) struct HelperReservation {
    budget: &'static HelperBudget,
    helpers: usize,
}

impl HelperReservation {
    pub(crate) fn helpers(&self) -> usize {
        self.helpers
    }
}

impl Drop for HelperReservation {
    fn drop(&mut self) {
        if self.helpers > 0 {
            self.budget.in_use.fetch_sub(self.helpers, Ordering::AcqRel);
        }
    }
}

/// Reserves helpers for a transform of `rows` rows under `limit` threads.
pub(crate) fn reserve_helpers(rows: usize, limit: usize) -> HelperReservation {
    HELPERS.reserve(rows, limit)
}

pub(crate) fn maximum_workers(rows: usize, limit: usize) -> usize {
    (rows / MINIMUM_ROWS_PER_THREAD).min(limit).max(1)
}

impl HelperBudget {
    fn reserve(&'static self, rows: usize, limit: usize) -> HelperReservation {
        let wanted = maximum_workers(rows, limit).saturating_sub(1);
        let budget = limit.saturating_sub(1);
        let mut in_use = self.in_use.load(Ordering::Acquire);
        loop {
            let helpers = wanted.min(budget.saturating_sub(in_use));
            if helpers == 0 {
                return HelperReservation {
                    budget: self,
                    helpers: 0,
                };
            }
            match self.in_use.compare_exchange_weak(
                in_use,
                in_use + helpers,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return HelperReservation {
                        budget: self,
                        helpers,
                    }
                }
                Err(current) => in_use = current,
            }
        }
    }
}

/// Rows that can be split into contiguous parts which share no memory.
pub(crate) trait RowParts: Sized + Send {
    fn rows(&self) -> usize;
    fn split_at(self, mid: usize) -> Result<(Self, Self)>;
}

/// Splits `rows` into one contiguous part per executor. The calling thread
/// transforms the first part, and one scoped helper thread transforms each
/// other part.
pub(crate) fn run_parts<E: Send, P: RowParts>(
    executors: &mut [E],
    mut rows: P,
    work: impl Fn(&mut E, P) + Sync,
) -> Result<()> {
    if let [executor] = executors {
        work(executor, rows);
        return Ok(());
    }
    let part = rows.rows().div_ceil(executors.len());
    let mut parts = crate::proj::crs::preparation::vector(executors.len())?;
    for _ in 1..executors.len() {
        let mid = part.min(rows.rows());
        let (head, tail) = rows.split_at(mid)?;
        parts.push(head);
        rows = tail;
    }
    parts.push(rows);
    let work = &work;
    std::thread::scope(|scope| {
        let mut assignments = executors.iter_mut().zip(parts);
        let (executor, rows) = assignments
            .next()
            .expect("a transform has a calling thread");
        for (helper, rows) in assignments {
            scope.spawn(move || work(helper, rows));
        }
        work(executor, rows);
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_limit_is_four_threads_or_fewer_cores() {
        assert_eq!(parse_thread_limit(None, 32), Ok(4));
        assert_eq!(parse_thread_limit(None, 2), Ok(2));
        assert_eq!(parse_thread_limit(None, 0), Ok(1));
    }

    #[test]
    fn an_explicit_limit_is_capped_at_the_available_cores() {
        assert_eq!(parse_thread_limit(Some("1"), 8), Ok(1));
        assert_eq!(parse_thread_limit(Some(" 2 "), 8), Ok(2));
        assert_eq!(parse_thread_limit(Some("16"), 8), Ok(8));
    }

    #[test]
    fn a_malformed_limit_is_rejected() {
        for value in ["0", "-1", "four", ""] {
            assert!(parse_thread_limit(Some(value), 8).is_err(), "{value:?}");
        }
    }

    fn budget() -> &'static HelperBudget {
        Box::leak(Box::new(HelperBudget {
            in_use: AtomicUsize::new(0),
        }))
    }

    #[test]
    fn small_batches_and_a_limit_of_one_reserve_no_helpers() {
        let budget = budget();
        assert_eq!(budget.reserve(MINIMUM_ROWS_PER_THREAD * 8, 1).helpers(), 0);
        assert_eq!(
            budget.reserve(2 * MINIMUM_ROWS_PER_THREAD - 1, 4).helpers(),
            0
        );
        assert_eq!(budget.reserve(2 * MINIMUM_ROWS_PER_THREAD, 4).helpers(), 1);
    }

    #[test]
    fn reservations_share_one_budget_and_return_it_on_drop() {
        let budget = budget();
        let rows = MINIMUM_ROWS_PER_THREAD * 64;
        let first = budget.reserve(rows, 4);
        assert_eq!(first.helpers(), 3);
        assert_eq!(budget.reserve(rows, 4).helpers(), 0);
        drop(first);
        let second = budget.reserve(3 * MINIMUM_ROWS_PER_THREAD, 4);
        assert_eq!(second.helpers(), 2);
        assert_eq!(budget.reserve(rows, 4).helpers(), 1);
    }
}
