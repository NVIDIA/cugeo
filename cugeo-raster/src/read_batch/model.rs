// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// Backend selection allowed by the native host batch planner.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BackendPolicy {
    /// Select among qualified native host backends. Phase 2 resolves this to
    /// [`Backend::NativeTiff`] and never falls back to an external library.
    Auto,
    /// Require the owned native TIFF parser and portable host reader.
    #[default]
    NativeTiff,
}

/// Deterministic retained-host-memory and backend policy for one reusable
/// batch plan.
///
/// `memory_budget_bytes` is retained as the compatibility spelling for the
/// total requested-capacity ceiling returned by
/// [`Self::retained_host_requested_bytes_budget`]. It covers the payload arena,
/// immutable schedule and control storage, reusable workspace and I/O scratch,
/// worker queue payload capacity, and requested worker stacks. Allocator
/// metadata and operating-system thread resources have no exact portable byte
/// query and are identified separately by [`ReadBatchMemoryInfo`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadPolicy {
    backend: BackendPolicy,
    memory_budget_bytes: usize,
    allow_sub_batches: bool,
    max_workers: usize,
}

impl ReadPolicy {
    pub fn new(
        backend: BackendPolicy,
        memory_budget_bytes: usize,
        allow_sub_batches: bool,
    ) -> Result<Self> {
        Self::with_max_workers(backend, memory_budget_bytes, allow_sub_batches, 0)
    }

    pub fn with_max_workers(
        backend: BackendPolicy,
        memory_budget_bytes: usize,
        allow_sub_batches: bool,
        max_workers: usize,
    ) -> Result<Self> {
        if memory_budget_bytes == 0 {
            return Err(Error::InvalidArgument(
                "read-many memory budget must be nonzero".into(),
            ));
        }
        if max_workers > MAX_BATCH_WORKERS {
            return Err(Error::InvalidArgument(format!(
                "read-many max_workers must be zero or at most {MAX_BATCH_WORKERS}"
            )));
        }
        Ok(Self {
            backend,
            memory_budget_bytes,
            allow_sub_batches,
            max_workers,
        })
    }

    pub const fn backend(self) -> BackendPolicy {
        self.backend
    }

    pub const fn memory_budget_bytes(self) -> usize {
        self.memory_budget_bytes
    }

    /// Total deterministic requested-capacity ceiling for resources retained
    /// by the reusable plan.
    pub const fn retained_host_requested_bytes_budget(self) -> usize {
        self.memory_budget_bytes
    }

    pub const fn allow_sub_batches(self) -> bool {
        self.allow_sub_batches
    }

    /// Requested native worker ceiling. Zero selects the deterministic native
    /// default, capped by both available host parallelism and eight workers.
    pub const fn max_workers(self) -> usize {
        self.max_workers
    }
}

impl Default for ReadPolicy {
    fn default() -> Self {
        Self {
            backend: BackendPolicy::NativeTiff,
            memory_budget_bytes: DEFAULT_BATCH_MEMORY_BUDGET_BYTES,
            allow_sub_batches: true,
            max_workers: 0,
        }
    }
}

/// Why a reusable read plan retained its native worker ceiling.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadWorkerSelection {
    /// The caller supplied an explicit nonzero `max_workers` value.
    Explicit = 1,
    /// Automatic policy kept the controller-only path below 32 MiB.
    AutomaticSmallOutput = 2,
    /// Automatic policy selected bounded host parallelism at or above 32 MiB.
    AutomaticLargeOutput = 3,
}

impl ReadWorkerSelection {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Explicit => "explicit-worker-ceiling",
            Self::AutomaticSmallOutput => "automatic-output-below-32-mib",
            Self::AutomaticLargeOutput => "automatic-output-at-least-32-mib",
        }
    }
}
