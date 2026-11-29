// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{MemoryResource, MemoryResourceInfo, MemoryResourceKind, MemoryResourceOptions};
use crate::memory::Residency;
use crate::{Error, Result};

pub(crate) struct GrowingPool {
    resource: Option<MemoryResource>,
    context: usize,
    device: i32,
    stream: usize,
    budget: usize,
    records: usize,
    pub(crate) retired_allocations: u64,
    pub(crate) retired_bytes: u64,
}

impl GrowingPool {
    pub(crate) unsafe fn new(
        context: usize,
        device: i32,
        stream: usize,
        budget: usize,
        records: usize,
    ) -> Result<Self> {
        Ok(Self {
            resource: Some(Self::create(context, device, budget, records)?),
            context,
            device,
            stream,
            budget,
            records,
            retired_allocations: 0,
            retired_bytes: 0,
        })
    }

    unsafe fn create(
        context: usize,
        device: i32,
        budget: usize,
        records: usize,
    ) -> Result<MemoryResource> {
        let capacity = budget
            .checked_sub(MemoryResource::control_bytes(records)?)
            .filter(|n| *n != 0)
            .ok_or_else(|| {
                Error::ResourceLimit("resource control storage exceeds capacity".into())
            })?;
        MemoryResource::cuda_async_pool(MemoryResourceOptions::new(
            MemoryResourceKind::CudaAsyncPool,
            Residency::CudaDevice,
            context,
            device,
            256,
            capacity,
            records,
        )?)
    }

    pub(crate) fn resource(&self) -> Result<&MemoryResource> {
        self.resource.as_ref().ok_or_else(|| {
            Error::ResourceLimit("bounded resource is unavailable after failed growth".into())
        })
    }
    pub(crate) fn control_bytes(&self) -> Result<usize> {
        MemoryResource::control_bytes(self.records)
    }
    pub(crate) fn info(&self) -> Result<MemoryResourceInfo> {
        self.resource()?.info()
    }

    pub(crate) fn allocation_totals(&self) -> Result<(usize, usize)> {
        let info = self.info()?;
        let count = info
            .successful_allocations
            .checked_add(self.retired_allocations)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| {
                Error::ResourceLimit("resource allocation count exceeds size_t".into())
            })?;
        let bytes = info
            .freed_bytes
            .checked_add(info.current_bytes)
            .and_then(|n| n.checked_add(self.retired_bytes))
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| {
                Error::ResourceLimit("resource allocation bytes exceed size_t".into())
            })?;
        Ok((count, bytes))
    }

    pub(crate) fn set_budget(&mut self, budget: usize) -> Result<bool> {
        if budget == self.budget {
            return Ok(false);
        }
        self.replace(budget, self.records)?;
        Ok(true)
    }

    fn replace(&mut self, budget: usize, records: usize) -> Result<()> {
        if MemoryResource::control_bytes(records)? >= budget {
            return Err(Error::ResourceLimit(
                "resource record storage exceeds capacity".into(),
            ));
        }
        crate::cuda::check(
            unsafe { crate::cuda::synchronize(self.stream as *mut std::ffi::c_void) },
            "retire bounded resource records",
        )?;
        let info = self.info()?;
        if info.live_allocation_count != 0 || info.pending_free_count != 0 {
            return Err(Error::Internal(
                "resource replacement retains live consumer allocations".into(),
            ));
        }
        self.retired_allocations = self
            .retired_allocations
            .checked_add(info.successful_allocations)
            .ok_or_else(|| Error::ResourceLimit("resource allocation count overflows".into()))?;
        self.retired_bytes = self
            .retired_bytes
            .checked_add(info.freed_bytes)
            .ok_or_else(|| Error::ResourceLimit("resource allocation bytes overflow".into()))?;
        self.resource.take();
        self.resource = Some(unsafe { Self::create(self.context, self.device, budget, records)? });
        self.records = records;
        self.budget = budget;
        Ok(())
    }

    /// Retry tracking exhaustion only after all consumer owners were dropped.
    /// Larger control tables consume the same cap, reducing payload capacity.
    pub(crate) fn grow_tracking(&mut self) -> Result<bool> {
        let info = self.info()?;
        if info.tracker_failures == 0 {
            return Ok(false);
        }
        let records = self
            .records
            .checked_mul(2)
            .ok_or_else(|| Error::ResourceLimit("resource record count overflows".into()))?;
        self.replace(self.budget, records)?;
        Ok(true)
    }
}
