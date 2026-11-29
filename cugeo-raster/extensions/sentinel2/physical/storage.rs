// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::{Error, Result};
#[cfg(feature = "cuda")]
use std::sync::MutexGuard;
use std::sync::{Arc, Mutex};

pub(super) struct Storage {
    pub(super) limit: usize,
    live: Mutex<usize>,
    #[cfg(feature = "cuda")]
    preparing: Mutex<()>,
}
impl Storage {
    pub(super) fn new(limit: usize) -> Arc<Self> {
        Arc::new(Self {
            limit,
            live: Mutex::new(0),
            #[cfg(feature = "cuda")]
            preparing: Mutex::new(()),
        })
    }
    #[cfg(feature = "cuda")]
    pub(super) fn prepare(&self) -> Result<MutexGuard<'_, ()>> {
        self.preparing
            .lock()
            .map_err(|_| Error::Internal("physical preparation poisoned".into()))
    }
    #[cfg(feature = "cuda")]
    pub(super) fn live(&self) -> Result<usize> {
        self.live
            .lock()
            .map(|n| *n)
            .map_err(|_| Error::Internal("physical storage poisoned".into()))
    }
    pub(super) fn reserve(self: &Arc<Self>, bytes: usize) -> Result<Charge> {
        let mut live = self
            .live
            .lock()
            .map_err(|_| Error::Internal("physical storage poisoned".into()))?;
        let next = crate::io::host_memory::add(*live, bytes)?;
        if next > self.limit {
            return Err(Error::ResourceLimit(
                "physical retained storage exceeds cap".into(),
            ));
        }
        *live = next;
        Ok(Charge {
            storage: self.clone(),
            bytes,
        })
    }
}
pub(super) struct Charge {
    storage: Arc<Storage>,
    bytes: usize,
}
impl Drop for Charge {
    fn drop(&mut self) {
        *self.storage.live.lock().unwrap_or_else(|e| e.into_inner()) -= self.bytes;
    }
}
