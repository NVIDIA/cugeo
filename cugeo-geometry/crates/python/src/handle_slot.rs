// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A shared handle that one Python object holds until it is released.
//!
//! The slot never lends its lock: `get` clones the handle and `take` moves it
//! out, each under the lock, and the caller reads or drops the handle after
//! the lock is released. Dropping the last reference to a native handle can
//! free device memory through a caller's memory resource, whose callbacks may
//! call back into the same Python object and so into the same slot.

use std::sync::{Arc, Mutex, PoisonError};

pub(crate) struct HandleSlot<T>(Mutex<Option<Arc<T>>>);

impl<T> HandleSlot<T> {
    pub(crate) fn new(handle: T) -> Self {
        Self(Mutex::new(Some(Arc::new(handle))))
    }

    /// The handle, unless it was taken.
    pub(crate) fn get(&self) -> Option<Arc<T>> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// The handle, leaving the slot empty.
    pub(crate) fn take(&self) -> Option<Arc<T>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).take()
    }

    /// As `take`, without locking, for the owner's `Drop`.
    pub(crate) fn take_mut(&mut self) -> Option<Arc<T>> {
        self.0
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
    }
}
