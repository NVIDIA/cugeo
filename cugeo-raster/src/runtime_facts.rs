// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Small typed vocabulary for internal execution and accounting facts.
//!
//! Public receipts remain operation-specific. These values prevent distinct
//! byte and timing meanings from collapsing while those receipts are built.

use crate::memory::{Layout, Residency};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ByteFacts {
    pub(crate) logical: usize,
    pub(crate) output: usize,
    pub(crate) copied: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AllocationFacts {
    pub(crate) count: usize,
    pub(crate) requested: usize,
    pub(crate) measured_high_water: Option<usize>,
    pub(crate) physical: Option<usize>,
    pub(crate) foreign: ForeignBytes,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ForeignBytes {
    None,
    Known(usize),
    Unknown,
}

impl ForeignBytes {
    pub(crate) const fn from_optional(present: bool, bytes: Option<usize>) -> Self {
        if !present {
            Self::None
        } else if let Some(bytes) = bytes {
            Self::Known(bytes)
        } else {
            Self::Unknown
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TransferFacts {
    pub(crate) host_to_device: usize,
    pub(crate) device_to_host: usize,
    pub(crate) device_to_device: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TimingFacts {
    pub(crate) preparation_ns: u64,
    pub(crate) submission_ns: Option<u64>,
    pub(crate) execution_ns: Option<u64>,
    pub(crate) total_ns: u64,
}

/// Inspectable policy input and selected route for one operation.
///
/// This is deliberately an internal fact record rather than a universal
/// planner. Each domain still owns its route enum and eligibility rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RouteDecision<R> {
    pub(crate) operation: &'static str,
    pub(crate) semantic_key: &'static str,
    pub(crate) source_layout: Option<Layout>,
    pub(crate) destination_layout: Layout,
    pub(crate) source_residency: Residency,
    pub(crate) destination_residency: Residency,
    pub(crate) backend_eligible: bool,
    pub(crate) first_rejection: Option<&'static str>,
    pub(crate) memory: AllocationFacts,
    pub(crate) transfers: TransferFacts,
    pub(crate) conversion_bytes: usize,
    pub(crate) tiles: usize,
    pub(crate) subbatches: usize,
    pub(crate) workers: usize,
    pub(crate) concurrency: usize,
    pub(crate) fallback_allowed: bool,
    pub(crate) selected: R,
}

impl<R> RouteDecision<R> {
    pub(crate) fn verify(&self) {
        debug_assert!(!self.operation.is_empty());
        debug_assert!(!self.semantic_key.is_empty());
        debug_assert!(self.backend_eligible || self.first_rejection.is_some());
        debug_assert!(self.tiles != 0 && self.subbatches != 0);
        debug_assert!(self.workers != 0 && self.concurrency != 0);
        debug_assert!(self.workers >= self.concurrency || self.workers == 1);
        let _ = (
            self.source_residency,
            self.destination_residency,
            self.conversion_bytes,
            self.fallback_allowed,
        );
    }
}

impl AllocationFacts {
    pub(crate) const fn requested(count: usize, requested: usize) -> Self {
        Self {
            count,
            requested,
            measured_high_water: None,
            physical: None,
            foreign: ForeignBytes::from_optional(false, None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_foreign_memory_is_not_zero() {
        let unknown = ForeignBytes::Unknown;
        assert_ne!(unknown, ForeignBytes::Known(0));
    }

    #[test]
    fn requested_allocation_does_not_claim_measurement_or_physical_bytes() {
        let facts = AllocationFacts::requested(2, 128);
        assert_eq!(facts.count, 2);
        assert_eq!(facts.requested, 128);
        assert_eq!(facts.measured_high_water, None);
        assert_eq!(facts.physical, None);
        assert_eq!(facts.foreign, ForeignBytes::None);
    }

    #[test]
    fn rejected_backend_requires_an_explanation() {
        let decision = RouteDecision {
            operation: "test",
            semantic_key: "test-v1",
            source_layout: None,
            destination_layout: Layout::TightlyPackedBip,
            source_residency: Residency::Host,
            destination_residency: Residency::Host,
            backend_eligible: false,
            first_rejection: Some("unsupported test shape"),
            memory: AllocationFacts::requested(0, 0),
            transfers: TransferFacts::default(),
            conversion_bytes: 0,
            tiles: 1,
            subbatches: 1,
            workers: 1,
            concurrency: 1,
            fallback_allowed: false,
            selected: 0_u8,
        };
        decision.verify();
        assert_eq!(decision.first_rejection, Some("unsupported test shape"));
    }
}
