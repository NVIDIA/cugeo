// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{MaskStaging, Result, Window};
use crate::cuda::PinnedBacking;
use crate::memory::Residency;
use crate::memory_resource::PreallocatedMemory;
use crate::tiff::writer_session::writer_workspace;
use crate::{
    Error, MemoryAdmissionLease, MemoryResource, MemoryResourceKind, MemoryResourceOptions,
    NativeDeviceRaster, NativeDeviceRasterMut, NativeSampleType,
};
use std::ffi::c_void;
use std::ptr;

// The synchronous workspace keeps this stable, borrowed owner until every
// resource clone has closed. Neither resources nor executions escape it.
unsafe extern "C" fn borrow_backing(_owner: *mut c_void) {}

pub(in crate::tiff) struct PackFacts {
    pub(in crate::tiff) device_to_host_bytes: u64,
    pub(in crate::tiff) completion_host_waits: u64,
    pub(in crate::tiff) resource_host_waits: u64,
}

/// Temporary admitted allocations only; shared PACK owns completion. Resource
/// controls are queried before construction. The pinned resource borrows its
/// stable backing, which is freed only after execution and resources close.
pub(in crate::tiff) struct PackedWorkspace {
    device: Option<MemoryResource>,
    output: *mut c_void,
    pinned: Option<MemoryResource>,
    pinned_active: bool,
    backing: Box<PinnedBacking>,
    bytes: usize,
    stream: usize,
    context: usize,
    primitive_budget: usize,
    pinned_waits: u64,
    device_waits: u64,
    _lease: MemoryAdmissionLease,
}

impl PackedWorkspace {
    pub(in crate::tiff) fn new(
        source: &NativeDeviceRaster<'_>,
        backing_bytes: usize,
        context: usize,
        stream: usize,
        usage: &mut crate::RasterWriteBudget,
    ) -> Result<Self> {
        let bytes = source
            .width()
            .div_ceil(8)
            .checked_mul(source.height())
            .ok_or_else(|| Error::ResourceLimit("encoded mask workspace overflows".into()))?;
        let primitive_budget = bytes
            .checked_mul(2)
            .and_then(|n| n.checked_add(backing_bytes))
            .and_then(|n| n.checked_add(std::mem::size_of::<crate::io::CudaMaskExecution>()))
            .ok_or_else(|| Error::ResourceLimit("mask retained backings overflow".into()))?;
        let controls = MemoryResource::control_bytes(1)?
            .checked_mul(2)
            .ok_or_else(|| Error::ResourceLimit("mask resource controls overflow".into()))?;
        let known = primitive_budget
            .checked_add(controls)
            .and_then(|n| n.checked_add(std::mem::size_of::<Self>()))
            .and_then(|n| n.checked_add(std::mem::size_of::<PinnedBacking>()))
            .and_then(|n| n.checked_add(3))
            .ok_or_else(|| {
                Error::ResourceLimit("mask workspace control extent overflows".into())
            })?;
        let lease = writer_workspace(known)?.ok_or_else(|| {
            Error::InvalidArgument("mask workspace requires writer admission".into())
        })?;
        usage.borrowed_device_backing_peak_bytes =
            usage.borrowed_device_backing_peak_bytes.max(backing_bytes);
        usage.mask_resource_control_peak_bytes =
            usage.mask_resource_control_peak_bytes.max(controls);
        let facts = crate::cuda::device_allocation_facts(context, source.as_ptr() as usize)?;
        let mut owner = Self {
            device: None,
            output: ptr::null_mut(),
            pinned: None,
            pinned_active: false,
            backing: crate::ffi::try_box(PinnedBacking::new(context, bytes)?)?,
            bytes,
            stream,
            context,
            primitive_budget,
            pinned_waits: 0,
            device_waits: 0,
            _lease: lease,
        };
        let device_options = unsafe {
            MemoryResourceOptions::new(
                MemoryResourceKind::CudaAsyncPool,
                Residency::CudaDevice,
                context,
                facts.device,
                256,
                bytes,
                1,
            )?
        };
        owner.device = Some(MemoryResource::cuda_async_pool(device_options)?);
        usage.mask_device_capacity_bytes = usage.mask_device_capacity_bytes.max(
            usize::try_from(
                owner
                    .device
                    .as_ref()
                    .expect("mask device resource")
                    .info()?
                    .hard_capacity_bytes,
            )
            .map_err(|_| Error::ResourceLimit("mask device capacity exceeds size_t".into()))?,
        );
        owner.output = owner
            .device
            .as_ref()
            .expect("mask device resource")
            .allocate(bytes, 256, stream)?;
        let pinned_options = unsafe {
            MemoryResourceOptions::new(
                MemoryResourceKind::Preallocated,
                Residency::PinnedHost,
                context,
                facts.device,
                1,
                bytes,
                1,
            )?
        };
        owner.pinned = Some(unsafe {
            MemoryResource::preallocated(
                pinned_options,
                PreallocatedMemory {
                    data: owner.backing.as_ptr(),
                    extent_bytes: bytes,
                    allocation_alignment: 1,
                    owner: (&mut *owner.backing as *mut PinnedBacking).cast(),
                    retain: borrow_backing,
                    release: borrow_backing,
                },
            )?
        });
        usage.mask_pinned_capacity_bytes = usage.mask_pinned_capacity_bytes.max(
            owner
                .pinned
                .as_ref()
                .expect("mask pinned resource")
                .preallocated_extent()?,
        );
        owner
            .pinned
            .as_ref()
            .expect("mask pinned resource")
            .allocate(bytes, 1, stream)?;
        owner.pinned_active = true;
        Ok(owner)
    }

    pub(in crate::tiff) fn write(
        mut self,
        mask: &mut MaskStaging,
        source: &NativeDeviceRaster<'_>,
        backing_bytes: usize,
        window: Window,
        buffer_bytes: usize,
    ) -> Result<PackFacts> {
        let mut splice = match super::workspace(window.width(), buffer_bytes) {
            Ok(workspace) => Some(workspace),
            Err(Error::ResourceLimit(_)) => None,
            Err(error) => return Err(error),
        };
        let mut fallback = [0; 3];
        let destination = unsafe {
            NativeDeviceRasterMut::from_raw(
                self.output.cast(),
                self.bytes,
                source.width().div_ceil(8),
                source.height(),
                1,
                source.width().div_ceil(8),
                1,
                1,
                NativeSampleType::U8,
            )?
        };
        let input = unsafe {
            NativeDeviceRaster::from_raw(
                source.as_ptr(),
                source.extent_bytes(),
                source.width(),
                source.height(),
                1,
                source.row_stride(),
                1,
                1,
                NativeSampleType::U8,
            )?
        };
        let retained_device = backing_bytes
            .checked_add(self.bytes)
            .ok_or_else(|| Error::ResourceLimit("mask device backings overflow".into()))?;
        let mut execution = unsafe {
            crate::io::enqueue_pack(
                input,
                destination,
                self.context,
                self.stream,
                retained_device,
                self.primitive_budget,
            )?
        };
        let result = (|| {
            unsafe {
                execution.download_packed(
                    self.pinned.as_ref().expect("mask pinned resource").clone(),
                    self.backing.as_ptr().cast(),
                    self.bytes,
                    self.bytes,
                    self.context,
                    self.stream,
                    retained_device,
                    self.primitive_budget,
                )?;
            }
            execution.wait()?;
            let packed = execution.packed_bytes()?;
            mask.write_packed(
                window,
                packed,
                splice.as_deref_mut().unwrap_or(&mut fallback),
            )
        })();
        let transferred = execution.packed_download_facts().2 as u64;
        let closed = execution.close();
        let facts = PackFacts {
            device_to_host_bytes: transferred,
            completion_host_waits: execution.host_waits() as u64,
            resource_host_waits: 0,
        };
        drop(execution);
        let resources_closed = self.close();
        result.and(closed).and(resources_closed)?;
        Ok(PackFacts {
            resource_host_waits: self
                .pinned_waits
                .checked_add(self.device_waits)
                .ok_or_else(|| Error::ResourceLimit("mask resource wait total overflows".into()))?,
            ..facts
        })
    }

    fn close(&mut self) -> Result<()> {
        if let Some(resource) = self.pinned.as_mut() {
            if self.pinned_active {
                unsafe {
                    resource.retire(self.backing.as_ptr(), self.bytes, 1, self.stream)?;
                }
                self.pinned_active = false;
            }
            self.pinned_waits = resource.host_waits()?;
            resource.close()?;
        }
        self.pinned.take();
        if let Some(resource) = self.device.as_mut() {
            if !self.output.is_null() {
                unsafe {
                    resource.retire(self.output, self.bytes, 256, self.stream)?;
                }
                self.output = ptr::null_mut();
            }
            self.device_waits = resource.host_waits()?;
            resource.close()?;
        }
        self.device.take();
        Ok(())
    }
}

impl Drop for PackedWorkspace {
    fn drop(&mut self) {
        if self.close().is_err() {
            std::process::abort();
        }
    }
}
