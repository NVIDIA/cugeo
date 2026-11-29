// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Immutable device copies of decoded grids, shared by content digest, CUDA
//! context and device resource.

use super::GeodeticGrid;
use crate::cuda::{DeviceAllocation, DeviceResource};
use crate::proj::crs::preparation::{exhausted, hashmap_storage, HeapStorage, Preparation};
use crate::{Error, Result};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// Device samples of a grid's only subgrid, at file precision, returned to
/// their resource when the last route that reads them is released.
pub(crate) struct DeviceGrid {
    samples: DeviceAllocation,
}

impl HeapStorage for DeviceGrid {
    fn heap_bytes(&self) -> Result<usize> {
        Ok(0)
    }
}

impl DeviceGrid {
    pub(crate) fn samples(&self) -> *const f32 {
        self.samples.as_ptr().cast()
    }

    pub(crate) fn bytes(&self) -> usize {
        self.samples.bytes()
    }
}

/// Keyed by grid digest, context and resource identity, which is unique for
/// the life of the process.
type Store = Mutex<HashMap<(String, usize, u64), Weak<DeviceGrid>>>;

fn store() -> &'static Store {
    static STORE: OnceLock<Store> = OnceLock::new();
    STORE.get_or_init(Default::default)
}

/// Return the device copy of `grid` in `context` from `resource` and whether
/// this call uploaded it. Uploads occur once per live resource copy.
///
/// The caller must have made `context` current and admitted `resource`.
pub(crate) fn device_grid(
    grid: &GeodeticGrid,
    context: usize,
    resource: &DeviceResource,
    budget: &Preparation,
) -> Result<(Arc<DeviceGrid>, bool)> {
    let [subgrid] = grid.subgrids.as_slice() else {
        return Err(Error::Unsupported(format!(
            "grid {} has {} subgrids; device grids hold one",
            grid.sha256,
            grid.subgrids.len()
        )));
    };
    let key = (budget.string(&grid.sha256)?, context, resource.identity());
    let mut entries = store()
        .lock()
        .map_err(|_| Error::Io("device grid store lock poisoned".into()))?;
    if let Some(existing) = entries.get(&key).and_then(Weak::upgrade) {
        budget.external(existing.heap_bytes()?)?;
        return Ok((existing, false));
    }
    let bytes = std::mem::size_of_val(subgrid.samples.as_slice());
    let host = unsafe { std::slice::from_raw_parts(subgrid.samples.as_ptr().cast::<u8>(), bytes) };
    budget.retain(bytes)?;
    let device = budget.arc(DeviceGrid {
        samples: resource.upload(host)?,
    })?;
    entries.retain(|_, entry| entry.strong_count() > 0);
    if entries.len() == entries.capacity() {
        let bytes = hashmap_storage::<(String, usize, u64), Weak<DeviceGrid>>(
            entries.len().checked_add(1).ok_or_else(exhausted)?,
        )?;
        budget.retain(bytes)?;
        entries.try_reserve(1).map_err(|_| exhausted())?;
        budget.persist(bytes)?;
    }
    budget.persist(key.0.capacity())?;
    entries.insert(key, Arc::downgrade(&device));
    Ok((device, true))
}
