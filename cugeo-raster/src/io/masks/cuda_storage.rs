// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::cuda_compute::{
    CudaMaskExecution, CudaMaskInput, CudaMaskReadExecution, CudaMaskReadReceipt, CudaMaskSampling,
};
use super::cuda_internal::{MaskStorageResources, StagedBlock};
use super::{MaskReadPlan, MaskSourceKind};
use crate::cuda::{cuda_copy_2d_async, cuda_copy_async, require_stream};
use crate::memory_resource::{MemoryResource, MemoryResourceKind};
use crate::tiff::{NativeDeviceRaster, NativeDeviceRasterMut, NativeSampleType};
use crate::{Error, Result};
use std::ptr;

fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| Error::ResourceLimit("byte mask size overflows".into()))
}

fn multiply(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| Error::ResourceLimit("byte mask size overflows".into()))
}

pub(super) struct ExternalParameters<'plan, 'buffers> {
    storage: &'plan crate::io::RasterSource,
    facts: super::BandMaskInfo,
    grid: super::MaskGrid,
    sampling: CudaMaskSampling,
    blocks: Vec<StagedBlock<'buffers>>,
    executions: Vec<CudaMaskExecution<'buffers>>,
    output_bytes: usize,
    output_extent_bytes: usize,
    retained_host_bytes: usize,
    pinned_bytes: usize,
    device_bytes: usize,
    decoded_bytes: usize,
    block_bytes: usize,
    assembled_bytes: usize,
    layout: [usize; 6],
}

impl ExternalParameters<'_, '_> {
    pub(super) fn requirements(&self) -> [usize; 3] {
        [
            self.device_bytes,
            self.pinned_bytes,
            self.retained_host_bytes,
        ]
    }
}

/// Reserve validated byte-storage parameters without I/O, resources or CUDA.
pub(super) fn prepare<'plan, 'buffers>(
    plan: &'plan MaskReadPlan<'_>,
    band: usize,
    out: &NativeDeviceRaster<'_>,
    retained_device_bytes: usize,
    budget: usize,
) -> Result<ExternalParameters<'plan, 'buffers>> {
    let facts = *plan
        .sources()
        .get(band)
        .ok_or_else(|| Error::InvalidArgument("mask plan band out of range".into()))?;
    if facts.kind != MaskSourceKind::External {
        return Err(Error::InvalidArgument(
            "mask source is not external byte storage".into(),
        ));
    }
    let storage = plan.storage(band)?;
    let image = storage.batch_image(facts.storage_image)?;
    let grid = plan.grids()[band];
    let iterator = storage.mask_storage_blocks(
        facts.storage_image,
        grid.source
            .unwrap_or(crate::io::Window::new(0, 0, image.width, image.height)?),
        facts.kind,
    )?;
    let sampling = CudaMaskSampling::from_read_sampling(plan.sampling())?;
    if out.sample_type() != NativeSampleType::U8
        || out.bands() != 1
        || [out.height(), out.width()] != plan.sampling().geometry.output_shape
    {
        return Err(Error::InvalidArgument(
            "external mask output disagrees with native sampling".into(),
        ));
    }
    if retained_device_bytes < super::cuda_compute::addressed_bytes([Some(out)])? {
        return Err(Error::Buffer(
            "mask device capacity is below output extent".into(),
        ));
    }
    let output_bytes = multiply(out.width(), out.height())?;
    let output_extent_bytes = out.extent_bytes();
    super::cuda_compute::validate_output(out)?;
    sampling.validate(out)?;
    if grid.source.is_none() {
        let fixed = add(
            plan.known_host_bytes()?,
            std::mem::size_of::<CudaMaskReadExecution>(),
        )?;
        if add(
            add(retained_device_bytes, fixed)?,
            std::mem::size_of::<CudaMaskExecution>(),
        )? > budget
        {
            return Err(Error::ResourceLimit(
                "uncovered mask records exceed budget".into(),
            ));
        }
        let mut executions = Vec::new();
        executions
            .try_reserve_exact(1)
            .map_err(|_| Error::ResourceLimit("reserve uncovered mask execution".into()))?;
        let retained_host_bytes = add(
            fixed,
            multiply(
                executions.capacity(),
                std::mem::size_of::<CudaMaskExecution>(),
            )?,
        )?;
        if add(retained_device_bytes, retained_host_bytes)? > budget {
            return Err(Error::ResourceLimit(
                "uncovered mask records exceed budget".into(),
            ));
        }
        return Ok(ExternalParameters {
            storage,
            facts,
            grid,
            sampling,
            blocks: Vec::new(),
            executions,
            output_bytes,
            output_extent_bytes,
            retained_host_bytes,
            pinned_bytes: 0,
            device_bytes: 0,
            decoded_bytes: 0,
            block_bytes: 0,
            assembled_bytes: 0,
            layout: [0; 6],
        });
    }
    let roi = grid.source.unwrap();
    let pixels = multiply(roi.width(), roi.height())?;
    let decoded_bytes = multiply(pixels, image.bands)?;
    let planar = image.planar_configuration == 2;
    let pixel_stride = if planar { 1 } else { image.bands };
    let row_stride = multiply(roi.width(), pixel_stride)?;
    let band_stride = if planar { pixels } else { 1 };
    let count = iterator.clone().count();
    let record_bytes = multiply(count, std::mem::size_of::<StagedBlock>())?;
    let minimum_host = add(
        add(record_bytes, plan.known_host_bytes()?)?,
        std::mem::size_of::<CudaMaskReadExecution>() + std::mem::size_of::<CudaMaskExecution>(),
    )?;
    if add(retained_device_bytes, minimum_host)? > budget {
        return Err(Error::ResourceLimit(
            "byte mask records exceed budget".into(),
        ));
    }
    let mut blocks = Vec::new();
    blocks
        .try_reserve_exact(count)
        .map_err(|_| Error::ResourceLimit("reserve byte mask blocks".into()))?;
    let mut executions = Vec::new();
    executions
        .try_reserve_exact(1)
        .map_err(|_| Error::ResourceLimit("reserve byte mask execution".into()))?;
    let (mut pinned_bytes, mut block_bytes, mut assembled_bytes) = (0, 0, 0);
    for block in iterator {
        let block = block?;
        block.validate_lengths()?;
        if block.stored_bytes < block.decoded_bytes {
            return Err(Error::Io("external mask block is truncated".into()));
        }
        let bytes_per_pixel = block.pixel_bits / 8;
        let copy_width = multiply(block.crop[2], bytes_per_pixel)?;
        let source_offset = add(
            multiply(block.crop[1] - block.origin[1], block.row_bytes)?,
            multiply(block.crop[0] - block.origin[0], bytes_per_pixel)?,
        )?;
        let destination_offset = add(
            add(
                multiply(block.plane, band_stride)?,
                multiply(block.destination[1], row_stride)?,
            )?,
            multiply(block.destination[0], bytes_per_pixel)?,
        )?;
        let source_end = add(
            add(source_offset, multiply(block.crop[3] - 1, block.row_bytes)?)?,
            copy_width,
        )?;
        let destination_end = add(
            add(destination_offset, multiply(block.crop[3] - 1, row_stride)?)?,
            copy_width,
        )?;
        if copy_width > block.row_bytes
            || copy_width > row_stride
            || source_end > block.decoded_bytes
            || destination_end > decoded_bytes
        {
            return Err(Error::Io("external mask rectangle exceeds storage".into()));
        }
        blocks.push(StagedBlock {
            block,
            host_offset: pinned_bytes,
            device_offset: block_bytes,
            source_offset,
            destination_offset,
            output: None,
        });
        pinned_bytes = add(pinned_bytes, block.stored_bytes)?;
        block_bytes = add(block_bytes, block.decoded_bytes)?;
        assembled_bytes = add(assembled_bytes, multiply(copy_width, block.crop[3])?)?;
    }
    let device_bytes = add(block_bytes, decoded_bytes)?;
    if assembled_bytes != decoded_bytes {
        return Err(Error::Io(
            "external mask blocks do not cover the storage ROI".into(),
        ));
    }
    let retained_host_bytes = add(
        add(
            multiply(blocks.capacity(), std::mem::size_of::<StagedBlock>())?,
            multiply(
                executions.capacity(),
                std::mem::size_of::<CudaMaskExecution>(),
            )?,
        )?,
        add(
            plan.known_host_bytes()?,
            std::mem::size_of::<CudaMaskReadExecution>(),
        )?,
    )?;
    if add(retained_device_bytes, retained_host_bytes)? > budget {
        return Err(Error::ResourceLimit(
            "byte mask records exceed budget".into(),
        ));
    }
    Ok(ExternalParameters {
        storage,
        facts,
        grid,
        sampling,
        blocks,
        executions,
        output_bytes,
        output_extent_bytes,
        retained_host_bytes,
        pinned_bytes,
        device_bytes,
        decoded_bytes,
        block_bytes,
        assembled_bytes,
        layout: [
            roi.width(),
            roi.height(),
            image.bands,
            row_stride,
            pixel_stride,
            band_stride,
        ],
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
    let ExternalParameters {
        storage,
        facts,
        grid,
        sampling,
        blocks,
        mut executions,
        output_bytes,
        output_extent_bytes,
        retained_host_bytes,
        pinned_bytes,
        device_bytes,
        decoded_bytes,
        block_bytes,
        assembled_bytes,
        layout,
    } = prepare(plan, band, out, retained_device_bytes, budget)?;
    require_stream(context, stream)?;
    crate::cuda::require_device_buffer(context, out.as_ptr() as usize, out.extent_bytes())?;
    let (device_info, pinned_info) = MemoryResource::require_pair_binding(
        "external mask storage",
        &device_resource,
        &pinned_resource,
        context,
    )?;
    if device_info.kind != MemoryResourceKind::Preallocated
        || pinned_info.kind != MemoryResourceKind::Preallocated
    {
        return Err(Error::Unsupported(
            "missing capability: external mask storage requires host-ready preallocated resources"
                .into(),
        ));
    }
    let retained_device_bytes = add(
        retained_device_bytes,
        device_resource.preallocated_extent()?,
    )?;
    let retained_pinned_bytes = pinned_resource.preallocated_extent()?;
    if grid.source.is_none() {
        if add(
            add(retained_device_bytes, retained_host_bytes)?,
            retained_pinned_bytes,
        )? > budget
        {
            return Err(Error::ResourceLimit(
                "uncovered mask records exceed budget".into(),
            ));
        }
        let input = CudaMaskInput::new(facts, grid, None)?;
        input.validate_execution(&sampling, out, context)?;
        let reader = storage.batch_file_reader()?;
        executions.push(input.enqueue(sampling, destination, context, stream)?);
        return Ok(CudaMaskReadExecution {
            executions,
            resources: Some(MaskStorageResources {
                reader,
                blocks: Vec::new(),
                device_resource,
                device: ptr::null_mut(),
                device_bytes: 0,
                pinned_resource,
                pinned: ptr::null_mut(),
                pinned_bytes: 0,
                context,
                stream,
            }),
            receipt: CudaMaskReadReceipt {
                output_bytes,
                output_extent_bytes,
                retained_device_bytes,
                retained_host_bytes,
                kernel_launches: 1,
                host_waits: 0,
                device_complete: false,
                context,
                stream,
                storage_read_bytes: 0,
                storage_read_calls: 0,
                decoded_bytes: 0,
                host_to_device_bytes: 0,
                device_to_host_bytes: 0,
                device_to_device_bytes: 0,
                device_scratch_bytes: 0,
                pinned_host_bytes: 0,
                retained_pinned_host_bytes: retained_pinned_bytes,
                allocation_count: 0,
                storage_image: Some(facts.storage_image),
            },
        });
    }
    if add(
        add(retained_device_bytes, retained_host_bytes)?,
        retained_pinned_bytes,
    )? > budget
    {
        return Err(Error::ResourceLimit(
            "byte mask storage exceeds budget".into(),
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
    let assembled = device.cast::<u8>().add(block_bytes);
    let input = CudaMaskInput::new(
        facts,
        grid,
        Some(NativeDeviceRaster::from_raw(
            assembled,
            decoded_bytes,
            layout[0],
            layout[1],
            layout[2],
            layout[3],
            layout[4],
            layout[5],
            NativeSampleType::U8,
        )?),
    )?;
    input.validate_execution(&sampling, out, context)?;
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
            decoded_bytes,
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
    let resources = execution.resources.as_ref().expect("byte mask resources");
    for staged in &resources.blocks {
        resources
            .reader
            .read_exact_at(
                staged.block.file_offset,
                std::slice::from_raw_parts_mut(
                    resources.pinned.cast::<u8>().add(staged.host_offset),
                    staged.block.stored_bytes,
                ),
                &mut execution.receipt.storage_read_calls,
            )
            .map_err(|error| Error::Io(error.to_string()))?;
        execution.receipt.storage_read_bytes += staged.block.stored_bytes;
    }
    for staged in &resources.blocks {
        cuda_copy_async(
            device.cast::<u8>().add(staged.device_offset).cast(),
            resources.pinned.cast::<u8>().add(staged.host_offset).cast(),
            staged.block.decoded_bytes,
            1,
            stream,
            "upload external mask block",
        )?;
        execution.receipt.host_to_device_bytes += staged.block.decoded_bytes;
        cuda_copy_2d_async(
            assembled.add(staged.destination_offset).cast(),
            layout[3],
            device
                .cast::<u8>()
                .add(staged.device_offset + staged.source_offset)
                .cast(),
            staged.block.row_bytes,
            staged.block.crop[2] * (staged.block.pixel_bits / 8),
            staged.block.crop[3],
            3,
            stream,
            "assemble external mask ROI",
        )?;
    }
    execution.receipt.device_to_device_bytes = assembled_bytes;
    execution
        .executions
        .push(input.enqueue(sampling, destination, context, stream)?);
    execution.receipt.kernel_launches = 1;
    Ok(execution)
}
