// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::cuda_compute::{
    enqueue_unpack_uploaded, CudaMaskExecution, CudaMaskReadExecution, CudaMaskReadReceipt,
};
use super::{BandMaskInfo, MaskReadPlan, MaskSourceKind};
use crate::cuda::{activate_context, require_context};
use crate::memory_resource::{MemoryResource, MemoryResourceKind};
use crate::tiff::{
    BatchFileReader, MaskStorageBlock, NativeDeviceRaster, NativeDeviceRasterMut, NativeSampleType,
};
use crate::{Error, Result};
use std::ffi::c_void;
use std::ptr;

#[cfg(feature = "nvtiff")]
impl crate::nvtiff::NvTiffPrepared {
    /// Plan nearest masks for this preparation's selected native image.
    /// An external byte-mask storage binding returns Unsupported.
    /// Geometry, one-based ordered/repeated indexes, dataset combination and
    /// source precedence use the retained dataset's mask planner. Dataset
    /// masks require no indexes. Invalid arguments, unsupported semantics and
    /// insufficient planning budget retain that planner's typed errors.
    ///
    /// The plan borrows this owner's source, opened file and sidecars. Codec
    /// close leaves that source retained while this owner lives. Planning
    /// acquires no decoder slot, submits no CUDA and requires no current
    /// stream/context; it proves no image or mask decode capability.
    pub fn plan_masks(
        &self,
        geometry: crate::ReadGeometryRequest,
        interpolation: crate::Interpolation,
        indexes: Option<&[u32]>,
        dataset_mask: bool,
        memory_budget_bytes: usize,
    ) -> Result<MaskReadPlan<'_>> {
        self.retained_dataset().plan_masks(
            self.mask_plan_image_index()?,
            geometry,
            interpolation,
            indexes,
            dataset_mask,
            memory_budget_bytes,
        )
    }
}

pub(super) struct StagedBlock<'a> {
    pub(super) block: MaskStorageBlock,
    pub(super) host_offset: usize,
    pub(super) device_offset: usize,
    pub(super) source_offset: usize,
    pub(super) destination_offset: usize,
    pub(super) output: Option<NativeDeviceRasterMut<'a>>,
}

pub(super) struct MaskStorageResources<'a> {
    pub(super) reader: BatchFileReader,
    pub(super) blocks: Vec<StagedBlock<'a>>,
    pub(super) device_resource: MemoryResource,
    pub(super) device: *mut c_void,
    pub(super) device_bytes: usize,
    pub(super) pinned_resource: MemoryResource,
    pub(super) pinned: *mut c_void,
    pub(super) pinned_bytes: usize,
    pub(super) context: usize,
    pub(super) stream: usize,
}

impl MaskStorageResources<'_> {
    pub(super) fn close(&mut self) -> Result<()> {
        let guard = activate_context(self.context)?;
        let result = (|| {
            if !self.pinned.is_null() {
                unsafe {
                    self.pinned_resource
                        .free(self.pinned, self.pinned_bytes, 1, self.stream)?;
                }
                self.pinned = ptr::null_mut();
            }
            if !self.device.is_null() {
                unsafe {
                    self.device_resource
                        .free(self.device, self.device_bytes, 1, self.stream)?;
                }
                self.device = ptr::null_mut();
            }
            Ok(())
        })();
        result.and(guard.restore())
    }
}

impl Drop for MaskStorageResources<'_> {
    fn drop(&mut self) {
        if self.close().is_err() {
            std::process::abort();
        }
    }
}

fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| Error::ResourceLimit("packed mask accounting overflows".into()))
}

pub(super) struct InternalParameters<'plan, 'buffers> {
    storage: &'plan crate::io::RasterSource,
    facts: BandMaskInfo,
    blocks: Vec<StagedBlock<'buffers>>,
    executions: Vec<CudaMaskExecution<'buffers>>,
    output_bytes: usize,
    output_extent_bytes: usize,
    retained_host_bytes: usize,
    pinned_bytes: usize,
    device_bytes: usize,
}

impl InternalParameters<'_, '_> {
    pub(super) fn requirements(&self) -> [usize; 3] {
        [
            self.device_bytes,
            self.pinned_bytes,
            self.retained_host_bytes,
        ]
    }
}

pub(super) fn admit<'plan>(
    plan: &'plan MaskReadPlan<'_>,
    band: usize,
) -> Result<(&'plan crate::io::RasterSource, BandMaskInfo)> {
    let facts = *plan
        .sources()
        .get(band)
        .ok_or_else(|| Error::InvalidArgument("mask plan band out of range".into()))?;
    if facts.kind != MaskSourceKind::Internal {
        return Err(Error::InvalidArgument(
            "mask source is not internal bit storage".into(),
        ));
    }
    let storage = plan.storage(band)?;
    let image = storage.batch_image(facts.storage_image)?;
    if image.compression != 1 {
        return Err(Error::Unsupported(
            "missing capability: compressed internal CUDA bit mask".into(),
        ));
    }
    storage.mask_storage_blocks(
        facts.storage_image,
        crate::io::Window::new(0, 0, image.width, image.height)?,
        facts.kind,
    )?;
    Ok((storage, facts))
}

/// Reserve validated block and completion parameters without I/O or CUDA.
///
/// # Safety
/// Returned views borrow the foreign output backing for `'buffers`; its owner
/// remains live through completion. The descriptor itself may be temporary.
pub(super) unsafe fn prepare<'plan, 'buffers>(
    plan: &'plan MaskReadPlan<'_>,
    band: usize,
    out: &NativeDeviceRaster<'_>,
    retained_device_bytes: usize,
    budget: usize,
) -> Result<InternalParameters<'plan, 'buffers>> {
    let (storage, facts) = admit(plan, band)?;
    let roi = plan.grids()[band].source.ok_or_else(|| {
        Error::Unsupported("missing capability: empty packed mask storage ROI".into())
    })?;
    if out.sample_type() != NativeSampleType::U8
        || out.bands() != 1
        || [out.width(), out.height()] != [roi.width(), roi.height()]
    {
        return Err(Error::InvalidArgument(
            "internal mask output disagrees with native storage ROI".into(),
        ));
    }
    if retained_device_bytes < super::cuda_compute::addressed_bytes([Some(out)])? {
        return Err(Error::Buffer(
            "mask device capacity is below output extent".into(),
        ));
    }
    let output_bytes = roi
        .width()
        .checked_mul(roi.height())
        .ok_or_else(|| Error::ResourceLimit("internal mask output overflows".into()))?;
    let output_extent_bytes = out.extent_bytes();
    let iterator = storage.mask_storage_blocks(facts.storage_image, roi, facts.kind)?;
    let count = iterator.clone().count();
    let record_bytes = count
        .checked_mul(std::mem::size_of::<StagedBlock>() + std::mem::size_of::<CudaMaskExecution>())
        .and_then(|v| v.checked_add(std::mem::size_of::<CudaMaskReadExecution>()))
        .ok_or_else(|| Error::ResourceLimit("packed mask records overflow".into()))?;
    if add(
        add(retained_device_bytes, plan.known_host_bytes()?)?,
        record_bytes,
    )? > budget
    {
        return Err(Error::ResourceLimit(
            "packed mask records exceed resource budget".into(),
        ));
    }
    let mut blocks = Vec::new();
    let mut executions = Vec::new();
    blocks
        .try_reserve_exact(count)
        .map_err(|_| Error::ResourceLimit("reserve packed mask blocks".into()))?;
    executions
        .try_reserve_exact(count)
        .map_err(|_| Error::ResourceLimit("reserve packed mask executions".into()))?;
    let (mut pinned_bytes, mut device_bytes) = (0usize, 0usize);
    for block in iterator {
        let block = block?;
        block.validate_lengths()?;
        if block.stored_bytes < block.decoded_bytes {
            return Err(Error::Io("packed mask chunk is truncated".into()));
        }
        let [crop_x, crop_y, width, height] = block.crop;
        let x = crop_x - block.origin[0];
        let y = crop_y - block.origin[1];
        let source_offset = y * block.row_bytes + x / 8;
        let destination_offset =
            block.destination[1] * out.row_stride() + block.destination[0] * out.pixel_stride();
        let output = NativeDeviceRasterMut::from_raw(
            out.as_ptr().cast_mut().wrapping_add(destination_offset),
            out.extent_bytes() - destination_offset,
            width,
            height,
            1,
            out.row_stride(),
            out.pixel_stride(),
            1,
            NativeSampleType::U8,
        )?;
        blocks.push(StagedBlock {
            block,
            host_offset: pinned_bytes,
            device_offset: device_bytes,
            source_offset,
            destination_offset: 0,
            output: Some(output),
        });
        pinned_bytes = add(pinned_bytes, block.stored_bytes)?;
        device_bytes = add(device_bytes, block.decoded_bytes)?;
    }
    let plan_host_bytes = plan.known_host_bytes()?;
    let retained_host_bytes = blocks
        .capacity()
        .checked_mul(std::mem::size_of::<StagedBlock>())
        .and_then(|v| {
            v.checked_add(
                executions
                    .capacity()
                    .checked_mul(std::mem::size_of::<CudaMaskExecution>())?,
            )
        })
        .and_then(|v| v.checked_add(std::mem::size_of::<CudaMaskReadExecution>()))
        .and_then(|v| v.checked_add(plan_host_bytes))
        .ok_or_else(|| Error::ResourceLimit("packed mask records overflow".into()))?;
    Ok(InternalParameters {
        storage,
        facts,
        blocks,
        executions,
        output_bytes,
        output_extent_bytes,
        retained_host_bytes,
        pinned_bytes,
        device_bytes,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn enqueue<'a>(
    plan: &MaskReadPlan<'_>,
    band: usize,
    destination: NativeDeviceRasterMut<'a>,
    context: usize,
    stream: usize,
    retained_device_bytes: usize,
    device_resource: MemoryResource,
    pinned_resource: MemoryResource,
    budget: usize,
) -> Result<CudaMaskReadExecution<'a>> {
    let out = destination.as_view();
    let InternalParameters {
        storage,
        facts,
        blocks,
        executions,
        output_bytes,
        output_extent_bytes,
        retained_host_bytes,
        pinned_bytes,
        device_bytes,
    } = prepare(plan, band, out, retained_device_bytes, budget)?;
    require_context(context)?;
    crate::cuda::require_device_buffer(context, out.as_ptr() as usize, out.extent_bytes())?;
    let (device_info, pinned_info) = MemoryResource::require_pair_binding(
        "internal mask storage",
        &device_resource,
        &pinned_resource,
        context,
    )?;
    if device_info.kind != MemoryResourceKind::Preallocated
        || pinned_info.kind != MemoryResourceKind::Preallocated
    {
        return Err(Error::Unsupported(
            "missing capability: internal mask storage requires host-ready preallocated resources"
                .into(),
        ));
    }
    let retained_device_bytes = add(
        retained_device_bytes,
        device_resource.preallocated_extent()?,
    )?;
    let retained_pinned_bytes = pinned_resource.preallocated_extent()?;
    if add(
        add(retained_device_bytes, retained_host_bytes)?,
        retained_pinned_bytes,
    )? > budget
    {
        return Err(Error::ResourceLimit(
            "packed mask storage exceeds resource budget".into(),
        ));
    }
    let reader = storage.batch_file_reader()?;
    let device = device_resource.allocate(device_bytes, 1, stream)?;
    let mut resources = MaskStorageResources {
        reader,
        blocks,
        device_resource,
        device,
        device_bytes,
        pinned_resource,
        pinned: ptr::null_mut(),
        pinned_bytes,
        context,
        stream,
    };
    resources.pinned = resources
        .pinned_resource
        .allocate(pinned_bytes, 1, stream)?;
    let mut execution = CudaMaskReadExecution {
        executions,
        resources: Some(resources),
        receipt: CudaMaskReadReceipt {
            output_bytes,
            output_extent_bytes,
            retained_device_bytes,
            retained_host_bytes,
            kernel_launches: 0,
            host_waits: 0,
            device_complete: false,
            context,
            stream,
            storage_read_bytes: 0,
            storage_read_calls: 0,
            decoded_bytes: output_bytes,
            host_to_device_bytes: 0,
            device_to_host_bytes: 0,
            device_to_device_bytes: 0,
            device_scratch_bytes: device_bytes,
            pinned_host_bytes: pinned_bytes,
            retained_pinned_host_bytes: retained_pinned_bytes,
            allocation_count: 2,
            storage_image: Some(facts.storage_image),
        },
    };
    let resources = execution
        .resources
        .as_mut()
        .expect("internal mask resources");
    for staged in &resources.blocks {
        let bytes = std::slice::from_raw_parts_mut(
            resources.pinned.cast::<u8>().add(staged.host_offset),
            staged.block.stored_bytes,
        );
        resources
            .reader
            .read_exact_at(
                staged.block.file_offset,
                bytes,
                &mut execution.receipt.storage_read_calls,
            )
            .map_err(|error| Error::Io(error.to_string()))?;
        execution.receipt.storage_read_bytes += staged.block.stored_bytes;
    }
    for staged in &mut resources.blocks {
        let block = staged.block;
        let x = block.crop[0] - block.origin[0];
        let output = staged
            .output
            .take()
            .expect("unsubmitted packed mask output");
        execution.executions.push(enqueue_unpack_uploaded(
            resources
                .device
                .cast::<u8>()
                .cast_const()
                .add(staged.device_offset + staged.source_offset),
            block.decoded_bytes - staged.source_offset,
            block.row_bytes,
            x % 8,
            u32::from(block.fill_order),
            output,
            context,
            stream,
            resources.pinned.cast::<u8>().add(staged.host_offset),
            resources.device.cast::<u8>().add(staged.device_offset),
            block.decoded_bytes,
        )?);
        execution.receipt.host_to_device_bytes += block.decoded_bytes;
        execution.receipt.kernel_launches += 1;
    }
    let _output_borrow = destination;
    Ok(execution)
}
