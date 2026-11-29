// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::cuda_compute::CudaMaskExecution;
use crate::cuda::{check_raw, require_context, require_device_buffer, require_stream, CudaEvent};
use crate::tiff::{NativeDeviceRaster, NativeDeviceRasterMut, NativeSampleType};
use crate::{Error, Result};
use std::ffi::{c_int, c_void};
use std::marker::PhantomData;
use std::ptr;

#[repr(C)]
struct PackParams {
    source: *const u8,
    destination: *mut u8,
    width: usize,
    height: usize,
    source_row_stride: usize,
    destination_row_stride: usize,
}

extern "C" {
    fn cugeo_raster_masks_cuda_pack(
        params: *const PackParams,
        stream: usize,
        event: *mut *mut c_void,
    ) -> c_int;
}

/// Pack one tight uint8 or byte-addressed boolean HW plane into independent
/// MSB-first rows. Every nonzero input is valid. Output has ceil(width/8) uint8
/// samples per row; unused low tail bits become zero and row padding is untouched.
/// The explicit CUDA stream may be a default token. No allocation, host transfer,
/// block planning or writer publication occurs. Budgets charge complete caller
/// device backings and the native execution record.
///
/// # Safety
/// Source/output backings and foreign owners remain live in the current context
/// through successful execution close. Producers precede this stream. Output
/// bytes are disjoint from inputs and other writes; no alias check or migration
/// occurs. Boolean source storage is interpreted as one-byte nonzero values.
pub unsafe fn enqueue_pack<'a>(
    source: NativeDeviceRaster<'a>,
    destination: NativeDeviceRasterMut<'a>,
    context: usize,
    stream: usize,
    retained_device_bytes: usize,
    budget: usize,
) -> Result<CudaMaskExecution<'a>> {
    let out = destination.as_view();
    if source.sample_type() != NativeSampleType::U8 || out.sample_type() != NativeSampleType::U8 {
        return Err(Error::Unsupported(
            "missing capability: mask packing requires byte samples".into(),
        ));
    }
    if source.bands() != 1 || out.bands() != 1 {
        return Err(Error::InvalidArgument(
            "mask packing requires HW planes".into(),
        ));
    }
    if source.pixel_stride() != 1
        || source.row_stride() != source.width()
        || out.pixel_stride() != 1
    {
        return Err(Error::Unsupported("missing capability: mask packing requires tight source rows and byte-contiguous packed rows".into()));
    }
    let row_bytes = source
        .width()
        .checked_add(7)
        .map(|v| v / 8)
        .ok_or_else(|| Error::ResourceLimit("packed mask row overflows".into()))?;
    if out.width() != row_bytes || out.height() != source.height() {
        return Err(Error::InvalidArgument(
            "packed output shape disagrees with source HW".into(),
        ));
    }
    row_bytes
        .checked_mul(source.height())
        .filter(|v| *v <= isize::MAX as usize)
        .ok_or_else(|| Error::ResourceLimit("packed mask payload overflows".into()))?;
    let minimum = super::cuda_compute::addressed_bytes([Some(&source), Some(out)])?;
    if retained_device_bytes < minimum {
        return Err(Error::Buffer(
            "mask packing retained capacity is below addressed spans".into(),
        ));
    }
    if retained_device_bytes
        .checked_add(std::mem::size_of::<CudaMaskExecution>())
        .is_none_or(|v| v > budget)
    {
        return Err(Error::ResourceLimit(
            "mask packing backing/records exceed resource budget".into(),
        ));
    }
    require_context(context)?;
    require_stream(context, stream)?;
    require_device_buffer(context, source.as_ptr() as usize, source.extent_bytes())?;
    require_device_buffer(context, out.as_ptr() as usize, out.extent_bytes())?;
    let params = PackParams {
        source: source.as_ptr(),
        destination: out.as_ptr().cast_mut(),
        width: source.width(),
        height: source.height(),
        source_row_stride: source.row_stride(),
        destination_row_stride: out.row_stride(),
    };
    let mut event = ptr::null_mut();
    check_raw(
        cugeo_raster_masks_cuda_pack(&params, stream, &mut event),
        "enqueue MSB-first mask packing",
    )?;
    Ok(CudaMaskExecution {
        event: CudaEvent::new(event, context),
        _input: None,
        _source: Some(source),
        _destination: destination,
        _packed: PhantomData,
        _finish: None,
        _download: None,
        _download_waits: 0,
    })
}

pub(super) struct PackedDownload {
    resource: crate::memory_resource::MemoryResource,
    pointer: *mut u8,
    bytes: usize,
    transferred: usize,
    ready: bool,
    retained_backing: usize,
}

impl CudaMaskExecution<'_> {
    /// Queue one tight encoded payload into an existing ACTIVE pinned-host
    /// allocation. Its exact-base span/readiness come from the resource owner;
    /// complete retained backing bytes come from the writer's allocation owner,
    /// never the resource quota or addressed span. No allocation/free occurs.
    /// Re-record the same event after copy, retaining the resource until close.
    /// Allocation/readiness/free facts outside this operation belong to the
    /// staging owner; resource wait observations are cumulative across clients.
    ///
    /// # Safety
    /// This execution was returned by enqueue_pack and is not closed. Use its
    /// same context/stream and complete device backing charge. `pointer` is an
    /// ACTIVE exact-base allocation of `resource`; its lease, whole backing,
    /// context and other foreign owners remain live without mutation/free or
    /// aliasing writes through successful close. `retained_backing_bytes` is
    /// the allocation owner's complete known retained backing, not a quota.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn download_packed(
        &mut self,
        resource: crate::memory_resource::MemoryResource,
        pointer: *mut u8,
        extent_bytes: usize,
        retained_backing_bytes: usize,
        context: usize,
        stream: usize,
        retained_device_bytes: usize,
        budget: usize,
    ) -> Result<()> {
        if self.event.is_closed() || self._download.is_some() {
            return Err(Error::InvalidArgument(
                "packed download requires an open execution without a download".into(),
            ));
        }
        require_context(context)?;
        if context != self.event.context() {
            return Err(Error::InvalidArgument(
                "packed download context differs from execution".into(),
            ));
        }
        require_stream(context, stream)?;
        let info = resource.require_binding(
            "packed mask download",
            crate::memory::Residency::PinnedHost,
            context,
            1,
        )?;
        if info.kind != crate::memory_resource::MemoryResourceKind::Preallocated {
            return Err(Error::Unsupported(
                "missing capability: packed download requires host-ready preallocated backing"
                    .into(),
            ));
        }
        let out = self._destination.as_view();
        if out.pixel_stride() != 1 || out.row_stride() != out.width() {
            return Err(Error::Unsupported(
                "missing capability: encoded download requires tight packed rows".into(),
            ));
        }
        let bytes = out
            .width()
            .checked_mul(out.height())
            .ok_or_else(|| Error::ResourceLimit("packed download payload overflows".into()))?;
        let source = self._source.as_ref().ok_or_else(|| {
            Error::InvalidArgument("packed download requires packed source execution".into())
        })?;
        let minimum = super::cuda_compute::addressed_bytes([Some(source), Some(out)])?;
        let minimum_backing = resource.preallocated_extent()?;
        if retained_backing_bytes < minimum_backing
            || extent_bytes < bytes
            || retained_backing_bytes < extent_bytes
            || retained_device_bytes < minimum
        {
            return Err(Error::Buffer(
                "packed download span/backing is too short".into(),
            ));
        }
        if retained_device_bytes
            .checked_add(std::mem::size_of::<Self>())
            .and_then(|v| v.checked_add(retained_backing_bytes))
            .is_none_or(|v| v > budget)
        {
            return Err(Error::ResourceLimit(
                "packed download span/backing/records exceed resource budget".into(),
            ));
        }
        resource.validate_active_span(pointer.cast(), extent_bytes, 1)?;
        resource.order_allocation(pointer.cast(), stream)?;
        self._download = Some(PackedDownload {
            resource,
            pointer,
            bytes,
            transferred: 0,
            ready: false,
            retained_backing: retained_backing_bytes,
        });
        let download = self
            ._download
            .as_mut()
            .expect("borrowed packed destination");
        let result = (|| {
            crate::cuda::cuda_copy_async(
                download.pointer.cast(),
                out.as_ptr().cast(),
                bytes,
                2,
                stream,
                "download encoded mask payload",
            )?;
            download.transferred = bytes;
            self.event.record(stream, "record encoded mask download")?;
            download.ready = true;
            Ok(())
        })();
        if result.is_err() {
            self._download_waits += 1;
            if crate::cuda::synchronize(stream as *mut c_void) != 0 {
                std::process::abort();
            }
        }
        result
    }

    /// Borrow completed encoded bytes until close. No host copy or wait is
    /// performed; a pending re-recorded completion is a resource error.
    pub fn packed_bytes(&mut self) -> Result<&[u8]> {
        if self._download.as_ref().is_none_or(|v| !v.ready) {
            return Err(Error::InvalidArgument(
                "execution has no submitted packed download".into(),
            ));
        }
        if !self.query()? {
            return Err(Error::Buffer("packed download is pending".into()));
        }
        let value = self._download.as_ref().expect("submitted packed download");
        Ok(unsafe { std::slice::from_raw_parts(value.pointer, value.bytes) })
    }

    pub(crate) fn has_packed_download(&self) -> bool {
        self._download.is_some()
    }
    pub(crate) fn packed_download_facts(&self) -> (usize, usize, usize) {
        self._download
            .as_ref()
            .map_or((0, 0, 0), |v| (v.retained_backing, v.bytes, v.transferred))
    }
    pub(crate) fn packed_resource_host_waits(&self) -> Result<Option<u64>> {
        self._download
            .as_ref()
            .map(|v| v.resource.host_waits())
            .transpose()
    }
}
