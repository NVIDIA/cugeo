// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared one-in-flight admission for reusable CUDA preparations.

use crate::{Error, Result};
use std::sync::atomic::{AtomicBool, Ordering};

/// A non-blocking, one-slot admission gate.
///
/// Backend owners remain responsible for releasing the slot only after their
/// own completion rule has been satisfied. This type owns only the identical
/// atomic admission mechanic; it does not erase backend completion semantics.
pub(crate) struct OneInFlight {
    occupied: AtomicBool,
}

impl OneInFlight {
    pub(crate) const fn new() -> Self {
        Self {
            occupied: AtomicBool::new(false),
        }
    }

    pub(crate) fn try_acquire(&self, occupied_message: &'static str) -> Result<()> {
        self.occupied
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| ())
            .map_err(|_| Error::InvalidArgument(occupied_message.into()))
    }

    pub(crate) fn release(&self) {
        self.occupied.store(false, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admission_is_nonblocking_and_reusable_after_release() {
        let gate = OneInFlight::new();
        gate.try_acquire("busy").unwrap();
        assert!(gate.try_acquire("busy").is_err());
        gate.release();
        gate.try_acquire("busy").unwrap();
    }
}
