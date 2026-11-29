// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::jpeg2000_batch::Jpeg2000BatchOptions;
use crate::jpeg2000_batch_accounting::MAX_AUTO_LANES;
use crate::jpeg2000_prepared::Jpeg2000ScratchLimit;
use crate::memory::Residency;
use crate::memory_resource::{
    MemoryAdmission, MemoryResource, MemoryResourceKind, MemoryResourceOptions,
};
use crate::{Error, Result};

/// Immutable resource owners and policy; no source, allocation stream or backing storage.
#[derive(Clone)]
pub struct PoolConfig {
    context: usize,
    device_ordinal: i32,
    resources: (MemoryResource, MemoryResource),
    device_bytes: usize,
    pinned_bytes: usize,
    device_records: u64,
    pinned_records: u64,
    decoder_lanes: usize,
    arena_capacity_bytes: usize,
    admission: Option<MemoryAdmission>,
    creator_pid: u32,
}

impl PoolConfig {
    /// Captures the current non-null context/device and clones the supplied finite
    /// device/pinned resource owners only after validation. Resources must share
    /// that context/device and guarantee at least four-byte alignment. Lane zero
    /// selects automatic useful growth up to eight lanes per bank; explicit lanes
    /// must be in 1..=8. Arena zero imposes no extra geometry cap. Admission is
    /// associated at construction and reserves device capacity once at creation.
    /// Invalid policy/context/alignment is InvalidArgument; missing CUDA is typed
    /// capability failure. Errors preserve all supplied owners for retry. The
    /// borrowed context and allocator owners must outlive retained native users.
    pub fn new(
        context: usize,
        resources: &(MemoryResource, MemoryResource),
        decoder_lanes: usize,
        arena_capacity_bytes: usize,
        admission: Option<&MemoryAdmission>,
    ) -> Result<Self> {
        resources.0.require_process()?;
        resources.1.require_process()?;
        if context == 0 || decoder_lanes > MAX_AUTO_LANES {
            return Err(Error::InvalidArgument(
                "invalid JPEG2000 pool context or lane policy".into(),
            ));
        }
        let actual_device = Self::current_device(context)?;
        let (device, pinned) = MemoryResource::require_pair_binding(
            "JPEG2000 pool",
            &resources.0,
            &resources.1,
            context,
        )?;
        if device.device_ordinal != actual_device {
            return Err(Error::InvalidArgument(
                "JPEG2000 pool resources do not match the current device".into(),
            ));
        }
        if device.guaranteed_alignment_bytes < 4 || pinned.guaranteed_alignment_bytes < 4 {
            return Err(Error::InvalidArgument(
                "JPEG2000 pool resources require four-byte alignment".into(),
            ));
        }
        Ok(Self {
            context,
            device_ordinal: device.device_ordinal,
            resources: resources.clone(),
            device_bytes: usize::try_from(device.hard_capacity_bytes).map_err(|_| {
                Error::ResourceLimit("device resource capacity exceeds size_t".into())
            })?,
            pinned_bytes: usize::try_from(pinned.hard_capacity_bytes).map_err(|_| {
                Error::ResourceLimit("pinned resource capacity exceeds size_t".into())
            })?,
            device_records: device.record_capacity,
            pinned_records: pinned.record_capacity,
            decoder_lanes,
            arena_capacity_bytes,
            admission: admission.cloned(),
            creator_pid: std::process::id(),
        })
    }

    pub(crate) fn automatic(context: usize) -> Result<Self> {
        let device = Self::current_device(context)?;
        let resource = |residency, bytes, records| {
            // The caller keeps the captured context live through all retained resources.
            let options = unsafe {
                MemoryResourceOptions::new(
                    MemoryResourceKind::CudaAsyncPool,
                    residency,
                    context,
                    device,
                    256,
                    bytes,
                    records,
                )?
            };
            MemoryResource::cuda_async_pool(options)
        };
        Self::new(
            context,
            &(
                resource(Residency::CudaDevice, usize::MAX, 256)?,
                resource(Residency::PinnedHost, 64 << 20, 128)?,
            ),
            0,
            0,
            None,
        )
    }

    fn current_device(context: usize) -> Result<i32> {
        Self::require_context(context)?;
        let mut device = -1;
        extern "C" {
            fn cuCtxGetDevice(device: *mut i32) -> i32;
        }
        let status = unsafe { cuCtxGetDevice(&mut device) };
        if status != 0 {
            return Err(Error::CudaUnavailable(format!(
                "cuCtxGetDevice failed with driver code {status}"
            )));
        }
        Ok(device)
    }

    pub fn context(&self) -> usize {
        self.context
    }
    pub fn device_ordinal(&self) -> i32 {
        self.device_ordinal
    }
    pub fn resources(&self) -> &(MemoryResource, MemoryResource) {
        &self.resources
    }
    pub fn device_bytes(&self) -> usize {
        self.device_bytes
    }
    pub fn device_records(&self) -> u64 {
        self.device_records
    }
    pub fn pinned_records(&self) -> u64 {
        self.pinned_records
    }
    pub fn decoder_lanes(&self) -> usize {
        self.decoder_lanes
    }
    pub fn admission(&self) -> Option<&MemoryAdmission> {
        self.admission.as_ref()
    }
    pub fn lane_ceiling(&self) -> usize {
        if self.decoder_lanes == 0 {
            MAX_AUTO_LANES
        } else {
            self.decoder_lanes
        }
    }

    pub(crate) fn require_context(expected: usize) -> Result<()> {
        let mut current = std::ptr::null_mut();
        let status = unsafe { crate::cuda::current_context_raw(&mut current) };
        if status != 0 {
            return Err(Error::CudaUnavailable(format!(
                "cuCtxGetCurrent failed with driver code {status}"
            )));
        }
        if expected == 0 || current as usize != expected {
            return Err(Error::InvalidArgument(
                "JPEG2000 pool context is not current".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn require_process(&self) -> Result<()> {
        if self.creator_pid != std::process::id() {
            return Err(Error::InvalidArgument(
                "JPEG2000 pool belongs to another process".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn require_current(&self) -> Result<()> {
        self.require_process()?;
        Self::require_context(self.context)?;
        self.resources.0.require_process()?;
        self.resources.1.require_process()?;
        Ok(())
    }

    pub(crate) fn options(&self) -> Result<Jpeg2000BatchOptions> {
        Ok(Jpeg2000BatchOptions {
            context: self.context,
            stream: 0,
            max_compressed_bytes: 0,
            device_scratch: Jpeg2000ScratchLimit::explicit(self.device_bytes)?,
            pinned_scratch: Jpeg2000ScratchLimit::explicit(self.pinned_bytes)?,
            decoder_lanes: self.decoder_lanes,
            arena_capacity_bytes: self.arena_capacity_bytes,
            native_capacity_bytes: self.device_bytes,
        })
    }

    pub(crate) fn inherit(&self, operation: Jpeg2000BatchOptions) -> Result<Jpeg2000BatchOptions> {
        self.inherit_operation(operation, true)
    }

    pub(crate) fn inherit_source_pair(
        &self,
        operation: Jpeg2000BatchOptions,
    ) -> Result<Jpeg2000BatchOptions> {
        self.inherit_operation(operation, false)
    }

    fn inherit_operation(
        &self,
        mut operation: Jpeg2000BatchOptions,
        immutable_arena: bool,
    ) -> Result<Jpeg2000BatchOptions> {
        self.require_current()?;
        if operation.max_compressed_bytes == 0 {
            return Err(Error::InvalidArgument(
                "JPEG2000 maximum compressed-byte capacity must be positive".into(),
            ));
        }
        if operation.context != self.context {
            return Err(Error::InvalidArgument(
                "JPEG2000 operation context conflicts with pool".into(),
            ));
        }
        if immutable_arena {
            if operation.arena_capacity_bytes != 0
                && operation.arena_capacity_bytes != self.arena_capacity_bytes
            {
                return Err(Error::InvalidArgument(
                    "JPEG2000 operation conflicts with immutable pool arena policy".into(),
                ));
            }
            operation.arena_capacity_bytes = self.arena_capacity_bytes;
        } else if self.arena_capacity_bytes != 0 {
            if operation.arena_capacity_bytes > self.arena_capacity_bytes {
                return Err(Error::InvalidArgument(
                    "JPEG2000 source arena exceeds pool policy".into(),
                ));
            }
            if operation.arena_capacity_bytes == 0 {
                operation.arena_capacity_bytes = self.arena_capacity_bytes;
            }
        }
        for (requested, configured) in [
            (&mut operation.native_capacity_bytes, self.device_bytes),
            (&mut operation.decoder_lanes, self.decoder_lanes),
        ] {
            if *requested != 0 && *requested != configured {
                return Err(Error::InvalidArgument(
                    "JPEG2000 operation conflicts with immutable pool policy".into(),
                ));
            }
            *requested = configured;
        }
        for (requested, capacity) in [
            (&mut operation.device_scratch, self.device_bytes),
            (&mut operation.pinned_scratch, self.pinned_bytes),
        ] {
            if requested
                .capacity_bytes()
                .is_some_and(|bytes| bytes != capacity)
            {
                return Err(Error::InvalidArgument(
                    "JPEG2000 scratch capacity conflicts with pool resource".into(),
                ));
            }
            *requested = Jpeg2000ScratchLimit::explicit(capacity)?;
        }
        Ok(operation)
    }
}
