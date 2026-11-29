// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::io::{BandMaskInfo, MaskGrid, MaskSourceKind};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CMaskGrid {
    pub abi_size: u32,
    pub flags: u32,
    pub width: usize,
    pub height: usize,
    pub scale: [f64; 2],
    pub has_source: u32,
    pub reserved0: u32,
    pub source_window: CWindow,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CMaskSamplingGrid {
    pub abi_size: u32,
    pub flags: u32,
    pub has_source: u32,
    pub reserved0: u32,
    pub image_width: usize,
    pub image_height: usize,
    pub output_height: usize,
    pub output_width: usize,
    pub destination_origin: [usize; 2],
    pub destination_to_source: [f64; 6],
    pub physical_bounds: [f64; 4],
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CMaskSampleSpec {
    pub abi_size: u32,
    pub flags: u32,
    pub source: CMaskSource,
    pub grid: CMaskGrid,
    pub sampling: CMaskSamplingGrid,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CMaskPixelFinishSpec {
    pub abi_size: u32,
    pub flags: u32,
    pub mode: u32,
    pub reserved0: u32,
    pub indexes: *const u32,
    pub index_count: u64,
    pub fills: *const f64,
    pub fill_count: u64,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CMaskCudaOptions {
    pub abi_size: u32,
    pub flags: u32,
    pub context: usize,
    pub stream: usize,
    pub memory_budget_bytes: usize,
    pub retained_device_bytes: usize,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CMaskCudaReceipt {
    pub abi_size: u32,
    pub flags: u32,
    pub operation: u32,
    pub device_complete: u32,
    pub output_bytes: u64,
    pub output_extent_bytes: u64,
    pub retained_device_bytes: u64,
    pub retained_host_bytes: u64,
    pub kernel_launches: u64,
    pub host_waits: u64,
    pub storage_read_bytes: u64,
    pub decoded_bytes: u64,
    pub host_to_device_bytes: u64,
    pub device_to_host_bytes: u64,
    pub pinned_resource_host_waits_total: u64,
    pub pinned_host_bytes: u64,
    pub retained_pinned_host_bytes: u64,
    pub storage_read_calls: u64,
    pub device_to_device_bytes: u64,
    pub device_scratch_bytes: u64,
    pub allocation_count: u64,
    pub storage_image: u64,
    pub has_storage_image: u32,
    pub reserved0: u32,
    pub context: usize,
    pub stream: usize,
}

pub struct CMaskCudaExecution {
    #[cfg(feature = "cuda")]
    inner: Option<MaskComputeExecution>,
    receipt: CMaskCudaReceipt,
    _plan: Option<std::sync::Arc<super::cuda_plan::RetainedMaskPlan>>,
}
#[cfg(feature = "cuda")]
// Inline completions keep fallible host allocation before device submission.
#[allow(clippy::large_enum_variant)]
enum MaskComputeExecution {
    Band(crate::io::CudaMaskExecution<'static>),
    Read(crate::io::CudaMaskReadExecution<'static>),
}

#[cfg(not(feature = "cuda"))]
fn missing_cuda() -> Error {
    Error::CudaUnavailable("library was built without CUDA mask execution".into())
}

unsafe fn mask_options<'a>(value: *const CMaskCudaOptions) -> Result<&'a CMaskCudaOptions> {
    validate_versioned_output(value, "mask_cuda_options", |_: &CMaskCudaOptions| true)?;
    let value = &*value;
    if value.context == 0 {
        return Err(Error::InvalidArgument("mask context is null".into()));
    }
    if value.retained_device_bytes > value.memory_budget_bytes {
        return Err(Error::ResourceLimit(
            "mask device backing exceeds budget".into(),
        ));
    }
    Ok(value)
}

unsafe fn mask_facts(value: &CMaskSource) -> Result<BandMaskInfo> {
    validate_versioned_output(value, "mask_source", |v: &CMaskSource| v.reserved0 == 0)?;
    if value.has_nodata > 1 || value.mask_flags & !15 != 0 {
        return Err(Error::InvalidArgument("invalid mask source flags".into()));
    }
    let kind = match value.kind {
        0 => MaskSourceKind::AllValid,
        1 => MaskSourceKind::Nodata,
        2 => MaskSourceKind::Alpha,
        3 => MaskSourceKind::Internal,
        4 => MaskSourceKind::External,
        _ => return Err(Error::InvalidArgument("unknown mask source kind".into())),
    };
    Ok(BandMaskInfo {
        kind,
        flags: value.mask_flags,
        storage_image: checked_image_index(value.storage_image)?,
        storage_band: checked_image_index(value.storage_band)?,
        nodata: (value.has_nodata != 0).then_some(value.nodata),
    })
}
unsafe fn mask_grid(value: &CMaskGrid) -> Result<MaskGrid> {
    validate_versioned_output(value, "mask_grid", |v: &CMaskGrid| v.reserved0 == 0)?;
    if value.has_source > 1 {
        return Err(Error::InvalidArgument("invalid mask coverage flag".into()));
    }
    crate::RasterExtent::new(value.width, value.height)?;
    if value.scale.iter().any(|v| !v.is_finite() || *v <= 0.0) {
        return Err(Error::InvalidArgument("invalid mask grid scale".into()));
    }
    abi(
        value.source_window.abi_size,
        std::mem::size_of::<CWindow>(),
        "mask source window",
    )?;
    if value.source_window.reserved != 0 {
        return Err(Error::InvalidArgument(
            "mask window reserved field is nonzero".into(),
        ));
    }
    let source = if value.has_source != 0 {
        Some(crate::io::Window::new(
            value.source_window.x,
            value.source_window.y,
            value.source_window.width,
            value.source_window.height,
        )?)
    } else {
        if [
            value.source_window.x,
            value.source_window.y,
            value.source_window.width,
            value.source_window.height,
        ] != [0; 4]
        {
            return Err(Error::InvalidArgument(
                "absent mask window must be zero".into(),
            ));
        }
        None
    };
    Ok(MaskGrid {
        width: value.width,
        height: value.height,
        scale: value.scale,
        source,
    })
}

/// Fixed native host record charge shared by primitive sample/OR admission and
/// their constructors. Callers add all concurrent records, device backings and
/// operation-specific dynamic storage. This query allocates nothing and never
/// initializes CUDA or submits work.
#[cfg(feature = "cuda")]
pub(in crate::ffi) const fn mask_cuda_primitive_host_bytes() -> usize {
    std::mem::size_of::<CMaskCudaExecution>()
}

#[cfg(feature = "cuda")]
fn receipt(
    options: &CMaskCudaOptions,
    output: &crate::tiff::NativeDeviceRaster<'_>,
    operation: u32,
) -> Result<CMaskCudaReceipt> {
    let output_bytes = output
        .width()
        .checked_mul(output.height())
        .and_then(|v| v.checked_mul(output.bands()))
        .and_then(|v| v.checked_mul(output.sample_type().size()))
        .ok_or_else(|| Error::ResourceLimit("mask output area overflows".into()))?;
    Ok(CMaskCudaReceipt {
        abi_size: std::mem::size_of::<CMaskCudaReceipt>() as u32,
        flags: 0,
        operation,
        device_complete: 0,
        output_bytes: output_bytes as u64,
        output_extent_bytes: output.extent_bytes() as u64,
        retained_device_bytes: options.retained_device_bytes as u64,
        retained_host_bytes: mask_cuda_primitive_host_bytes() as u64,
        kernel_launches: 1,
        host_waits: 0,
        storage_read_bytes: 0,
        decoded_bytes: 0,
        host_to_device_bytes: 0,
        device_to_host_bytes: 0,
        pinned_resource_host_waits_total: 0,
        pinned_host_bytes: 0,
        retained_pinned_host_bytes: 0,
        storage_read_calls: 0,
        device_to_device_bytes: 0,
        device_scratch_bytes: 0,
        allocation_count: 0,
        storage_image: 0,
        has_storage_image: 0,
        reserved0: 0,
        context: options.context,
        stream: options.stream,
    })
}

#[cfg(feature = "cuda")]
fn allocate_execution(
    options: &CMaskCudaOptions,
    minimum_device: usize,
    receipt: CMaskCudaReceipt,
) -> Result<Box<CMaskCudaExecution>> {
    if options.retained_device_bytes < minimum_device {
        return Err(Error::Buffer(
            "mask retained capacity is below addressed spans".into(),
        ));
    }
    if options
        .retained_device_bytes
        .checked_add(receipt.retained_host_bytes as usize)
        .is_none_or(|v| v > options.memory_budget_bytes)
    {
        return Err(Error::ResourceLimit(
            "mask retained backing/metadata exceeds resource budget".into(),
        ));
    }
    try_box(CMaskCudaExecution {
        inner: None,
        receipt,
        _plan: None,
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_mask_cuda_sample(
    spec: *const CMaskSampleSpec,
    decoded: *const CNativeRasterV1,
    destination: *const CNativeRasterV1,
    options: *const CMaskCudaOptions,
    output: *mut *mut CMaskCudaExecution,
    error: *mut CError,
) -> u32 {
    if !output.is_null() {
        *output = ptr::null_mut();
    }
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument("null mask execution output".into()));
        }
        validate_versioned_output(spec, "mask_sample_spec", |_: &CMaskSampleSpec| true)?;
        let spec = &*spec;
        let facts = mask_facts(&spec.source)?;
        let grid = mask_grid(&spec.grid)?;
        validate_versioned_output(
            &spec.sampling,
            "mask_sampling_grid",
            |v: &CMaskSamplingGrid| v.reserved0 == 0 && v.has_source <= 1,
        )?;
        let options = mask_options(options)?;
        #[cfg(feature = "cuda")]
        {
            let sampling = crate::io::CudaMaskSampling {
                image: crate::RasterExtent::new(
                    spec.sampling.image_width,
                    spec.sampling.image_height,
                )?,
                output_shape: [spec.sampling.output_height, spec.sampling.output_width],
                destination_origin: spec.sampling.destination_origin,
                destination_to_source: spec.sampling.destination_to_source,
                physical_bounds: spec.sampling.physical_bounds,
                has_source: spec.sampling.has_source != 0,
            };
            let destination = native_device_raster_mut(destination)?;
            let decoded = decoded
                .as_ref()
                .map(|v| native_device_raster(v))
                .transpose()?;
            let minimum = crate::io::masks::cuda_compute::addressed_bytes([
                Some(destination.as_view()),
                decoded.as_ref(),
            ])?;
            let input = crate::io::CudaMaskInput::new(facts, grid, decoded)?;
            let mut owner = allocate_execution(
                options,
                minimum,
                receipt(options, destination.as_view(), 0)?,
            )?;
            owner.inner = Some(MaskComputeExecution::Band(input.enqueue(
                sampling,
                destination,
                options.context,
                options.stream,
            )?));
            *output = Box::into_raw(owner);
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (facts, grid, options, decoded, destination);
            Err(missing_cuda())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_mask_cuda_any_valid(
    sampled: *const CNativeRasterV1,
    destination: *const CNativeRasterV1,
    options: *const CMaskCudaOptions,
    output: *mut *mut CMaskCudaExecution,
    error: *mut CError,
) -> u32 {
    if !output.is_null() {
        *output = ptr::null_mut();
    }
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument("null mask execution output".into()));
        }
        let options = mask_options(options)?;
        #[cfg(feature = "cuda")]
        {
            let sampled = native_device_raster(
                sampled
                    .as_ref()
                    .ok_or_else(|| Error::InvalidArgument("null sampled masks".into()))?,
            )?;
            let destination = native_device_raster_mut(destination)?;
            let minimum = crate::io::masks::cuda_compute::addressed_bytes([
                Some(&sampled),
                Some(destination.as_view()),
            ])?;
            let mut owner = allocate_execution(
                options,
                minimum,
                receipt(options, destination.as_view(), 1)?,
            )?;
            owner.inner = Some(MaskComputeExecution::Band(crate::io::enqueue_any_valid(
                sampled,
                destination,
                options.context,
                options.stream,
            )?));
            *output = Box::into_raw(owner);
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (sampled, destination, options);
            Err(missing_cuda())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_mask_cuda_pack(
    source: *const CNativeRasterV1,
    destination: *const CNativeRasterV1,
    options: *const CMaskCudaOptions,
    output: *mut *mut CMaskCudaExecution,
    error: *mut CError,
) -> u32 {
    if !output.is_null() {
        *output = ptr::null_mut();
    }
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "null mask packing execution output".into(),
            ));
        }
        let options = mask_options(options)?;
        #[cfg(feature = "cuda")]
        {
            let source = native_device_raster(
                source
                    .as_ref()
                    .ok_or_else(|| Error::InvalidArgument("null mask packing source".into()))?,
            )?;
            let destination = native_device_raster_mut(destination)?;
            let minimum = crate::io::masks::cuda_compute::addressed_bytes([
                Some(&source),
                Some(destination.as_view()),
            ])?;
            let mut owner = allocate_execution(
                options,
                minimum,
                receipt(options, destination.as_view(), 5)?,
            )?;
            let native = crate::io::enqueue_pack(
                source,
                destination,
                options.context,
                options.stream,
                options.retained_device_bytes,
                options
                    .memory_budget_bytes
                    .checked_sub(
                        mask_cuda_primitive_host_bytes()
                            - std::mem::size_of::<crate::io::CudaMaskExecution>(),
                    )
                    .ok_or_else(|| {
                        Error::ResourceLimit("mask packing execution budget exhausted".into())
                    })?,
            )?;
            owner.inner = Some(MaskComputeExecution::Band(native));
            *output = Box::into_raw(owner);
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (source, destination, options);
            Err(missing_cuda())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_mask_cuda_download_packed(
    execution: *mut CMaskCudaExecution,
    pinned_resource: *const CMemoryResource,
    pinned_destination: *mut u8,
    extent_bytes: usize,
    retained_backing_bytes: usize,
    memory_budget_bytes: usize,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let owner = execution
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("null packed execution".into()))?;
        if owner.receipt.operation != 5 {
            return Err(Error::InvalidArgument(
                "download requires mask packing execution".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        {
            let resource = super::super::super::memory::clone_memory_resource(pinned_resource)?;
            let value = match owner.inner.as_mut().expect("submitted mask execution") {
                MaskComputeExecution::Band(v) => v,
                _ => {
                    return Err(Error::InvalidArgument(
                        "download requires mask packing execution".into(),
                    ))
                }
            };
            let before = value.host_waits();
            let result = value.download_packed(
                resource,
                pinned_destination,
                extent_bytes,
                retained_backing_bytes,
                owner.receipt.context,
                owner.receipt.stream,
                owner.receipt.retained_device_bytes as usize,
                memory_budget_bytes
                    .checked_sub(
                        mask_cuda_primitive_host_bytes()
                            - std::mem::size_of::<crate::io::CudaMaskExecution>(),
                    )
                    .ok_or_else(|| {
                        Error::ResourceLimit("packed download execution budget exhausted".into())
                    })?,
            );
            let (capacity, bytes, transferred) = value.packed_download_facts();
            owner.receipt.host_waits += (value.host_waits() - before) as u64;
            owner.receipt.retained_host_bytes = mask_cuda_primitive_host_bytes() as u64;
            owner.receipt.retained_pinned_host_bytes = capacity as u64;
            owner.receipt.pinned_host_bytes = bytes as u64;

            owner.receipt.device_to_host_bytes = transferred as u64;
            if result.is_ok() {
                owner.receipt.device_complete = 0;
            }
            result
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (
                owner,
                pinned_resource,
                pinned_destination,
                extent_bytes,
                retained_backing_bytes,
                memory_budget_bytes,
            );
            Err(missing_cuda())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_mask_cuda_packed_bytes(
    execution: *mut CMaskCudaExecution,
    data: *mut *const u8,
    bytes: *mut usize,
    error: *mut CError,
) -> u32 {
    if !data.is_null() {
        *data = ptr::null();
    }
    if !bytes.is_null() {
        *bytes = 0;
    }
    call(error, || {
        if data.is_null() || bytes.is_null() {
            return Err(Error::InvalidArgument("null packed bytes output".into()));
        }
        let owner = execution
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("null packed execution".into()))?;
        #[cfg(feature = "cuda")]
        {
            if owner.receipt.operation != 5 {
                return Err(Error::InvalidArgument(
                    "packed bytes require mask packing execution".into(),
                ));
            }
            let value = match owner.inner.as_mut().expect("submitted mask execution") {
                MaskComputeExecution::Band(v) => v.packed_bytes()?,
                _ => {
                    return Err(Error::InvalidArgument(
                        "packed bytes require mask packing execution".into(),
                    ))
                }
            };
            *data = value.as_ptr();
            *bytes = value.len();
            owner.receipt.device_complete = 1;
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = owner;
            Err(missing_cuda())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_mask_cuda_unpack(
    packed: *const CNativeRasterV1,
    source_bit_offset: usize,
    fill_order: u32,
    destination: *const CNativeRasterV1,
    options: *const CMaskCudaOptions,
    output: *mut *mut CMaskCudaExecution,
    error: *mut CError,
) -> u32 {
    if !output.is_null() {
        *output = ptr::null_mut();
    }
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument("null mask execution output".into()));
        }
        let options = mask_options(options)?;
        if source_bit_offset > 7 || !matches!(fill_order, 1 | 2) {
            return Err(Error::InvalidArgument(
                "invalid TIFF bit offset/fill order".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        {
            let packed = native_device_raster(
                packed
                    .as_ref()
                    .ok_or_else(|| Error::InvalidArgument("null packed masks".into()))?,
            )?;
            let destination = native_device_raster_mut(destination)?;
            if packed.sample_type() != crate::NativeSampleType::U8
                || packed.bands() != 1
                || packed.pixel_stride() != 1
                || packed.height() != destination.as_view().height()
            {
                return Err(Error::InvalidArgument(
                    "packed mask must be one uint8 byte plane".into(),
                ));
            }
            let row_bytes = destination
                .as_view()
                .width()
                .checked_add(source_bit_offset)
                .map(|v| v.div_ceil(8))
                .ok_or_else(|| Error::ResourceLimit("packed mask row overflow".into()))?;
            if packed.width() < row_bytes {
                return Err(Error::Buffer("packed mask rows are too short".into()));
            }
            let minimum = crate::io::masks::cuda_compute::addressed_bytes([
                Some(&packed),
                Some(destination.as_view()),
            ])?;
            let mut owner = allocate_execution(
                options,
                minimum,
                receipt(options, destination.as_view(), 2)?,
            )?;
            owner.inner = Some(MaskComputeExecution::Band(crate::io::enqueue_unpack(
                packed.as_ptr(),
                packed.extent_bytes(),
                packed.row_stride(),
                source_bit_offset,
                fill_order,
                destination,
                options.context,
                options.stream,
            )?));
            *output = Box::into_raw(owner);
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (packed, destination, options);
            Err(missing_cuda())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_dataset_read_masks_cuda(
    dataset: *const NativeRasterSource,
    image_index: u64,
    geometry: *const CReadGeometryRequest,
    interpolation: u32,
    indexes: *const u32,
    index_count: u64,
    dataset_mask: u32,
    cancellation: *const CReadBatchCancellation,
    destination: *const CNativeRasterV1,
    options: *const CMaskCudaOptions,
    output: *mut *mut CMaskCudaExecution,
    error: *mut CError,
) -> u32 {
    if !output.is_null() {
        *output = ptr::null_mut();
    }
    call(error, || {
        if read_batch_cancellation_ref(cancellation)
            .is_some_and(crate::io::ReadCancellation::is_cancelled)
        {
            return Err(Error::Io("mask read cancelled before submission".into()));
        }
        if output.is_null() || dataset_mask > 1 {
            return Err(Error::InvalidArgument(
                "invalid mask execution output or dataset flag".into(),
            ));
        }
        let options = mask_options(options)?;
        let count = checked_ffi_count::<u32>(index_count, "mask selection")?;
        if indexes.is_null() && count != 0 {
            return Err(Error::InvalidArgument("null mask selection".into()));
        }
        let selection = if indexes.is_null() {
            None
        } else {
            Some(std::slice::from_raw_parts(indexes, count))
        };
        let plan = raster_source_ref(dataset)?.plan_masks(
            checked_image_index(image_index)?,
            super::super::geometry::read_geometry_request(geometry)?,
            crate::Interpolation::from_u32(interpolation)?,
            selection,
            dataset_mask != 0,
            options.memory_budget_bytes,
        )?;
        #[cfg(feature = "cuda")]
        {
            let destination = native_device_raster_mut(destination)?;
            let mut value = receipt(options, destination.as_view(), 3)?;
            value.kernel_launches = destination.as_view().bands() as u64;
            let mut owner =
                allocate_execution(options, destination.as_view().extent_bytes(), value)?;
            let read = plan.enqueue_all_valid_cuda(
                destination,
                options.context,
                options.stream,
                options.retained_device_bytes,
                options
                    .memory_budget_bytes
                    .checked_sub(mask_cuda_primitive_host_bytes())
                    .ok_or_else(|| {
                        Error::ResourceLimit("mask execution budget exhausted".into())
                    })?,
            )?;
            let facts = read.receipt();
            owner.receipt.retained_host_bytes += facts.retained_host_bytes as u64;
            owner.inner = Some(MaskComputeExecution::Read(read));
            *output = Box::into_raw(owner);
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (plan, options, destination);
            Err(missing_cuda())
        }
    })
}

struct FinishSpec<'a> {
    mode: u32,
    indexes: Option<&'a [u32]>,
    fills: &'a [f64],
}

unsafe fn finish_spec<'a>(spec: *const CMaskPixelFinishSpec) -> Result<FinishSpec<'a>> {
    validate_versioned_output(
        spec,
        "mask_pixel_finish_spec",
        |v: &CMaskPixelFinishSpec| v.reserved0 == 0 && v.mode <= 2,
    )?;
    let spec = &*spec;
    let indexes_len = checked_ffi_count::<u32>(spec.index_count, "pixel finishing selection")?;
    let fills_len = checked_ffi_count::<f64>(spec.fill_count, "pixel finishing fills")?;
    if (spec.indexes.is_null() && indexes_len != 0) || (spec.fills.is_null() && fills_len != 0) {
        return Err(Error::InvalidArgument(
            "null pixel finishing parameter storage".into(),
        ));
    }
    let indexes = if spec.indexes.is_null() {
        None
    } else {
        Some(std::slice::from_raw_parts(spec.indexes, indexes_len))
    };
    let fills = if spec.fills.is_null() {
        &[]
    } else {
        std::slice::from_raw_parts(spec.fills, fills_len)
    };
    Ok(FinishSpec {
        mode: spec.mode,
        indexes,
        fills,
    })
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
unsafe fn finish_input<'a>(
    mode: u32,
    indexes: Option<&[u32]>,
    fills: &[f64],
    source: *const CNativeRasterV1,
    masks: *const CNativeRasterV1,
    coverage: *const CNativeRasterV1,
    destination: *const CNativeRasterV1,
    options: &CMaskCudaOptions,
) -> Result<(
    crate::io::CudaPixelFinishInput<'a>,
    crate::NativeDeviceRasterMut<'a>,
)> {
    let source = native_device_raster(
        source
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("null pixel finishing source".into()))?,
    )?;
    let masks = masks
        .as_ref()
        .map(|view| native_device_raster(view))
        .transpose()?;
    let coverage = coverage
        .as_ref()
        .map(|view| native_device_raster(view))
        .transpose()?;
    let destination = native_device_raster_mut(destination)?;
    let mode = match mode {
        0 => crate::io::CudaPixelFillMode::Preserve,
        1 => crate::io::CudaPixelFillMode::InvalidBand,
        _ => crate::io::CudaPixelFillMode::Padding,
    };
    let owner_bytes = mask_cuda_primitive_host_bytes();
    let input = crate::io::CudaPixelFinishInput::new(
        source,
        masks,
        coverage,
        indexes,
        fills,
        mode,
        options
            .memory_budget_bytes
            .checked_sub(options.retained_device_bytes)
            .and_then(|v| {
                v.checked_sub(owner_bytes - std::mem::size_of::<crate::io::CudaPixelFinishInput>())
            })
            .ok_or_else(|| Error::ResourceLimit("pixel finishing input budget exhausted".into()))?,
    )?;
    Ok((input, destination))
}

/// Fixed C execution record charge for primitive mask sample/OR operations.
/// Initializes no CUDA context, allocates nothing and submits no work. Missing
/// CUDA support returns Unsupported and clears the required byte output.
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_mask_cuda_primitive_host_bytes(
    output: *mut usize,
    error: *mut CError,
) -> u32 {
    if !output.is_null() {
        *output = 0;
    }
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "null mask host charge output".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        {
            *output = mask_cuda_primitive_host_bytes();
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            Err(Error::Unsupported(
                "library was built without CUDA masks".into(),
            ))
        }
    })
}

/// Validate actual typed finishing inputs and return known retained C execution
/// record bytes. Uses the enqueue constructor/parameter reservation authority;
/// no context, device pointer access, GPU allocation or submission occurs.
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_mask_cuda_finish_host_bytes(
    spec: *const CMaskPixelFinishSpec,
    source: *const CNativeRasterV1,
    masks: *const CNativeRasterV1,
    coverage: *const CNativeRasterV1,
    destination: *const CNativeRasterV1,
    options: *const CMaskCudaOptions,
    output: *mut usize,
    error: *mut CError,
) -> u32 {
    if !output.is_null() {
        *output = 0;
    }
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "null finishing host charge output".into(),
            ));
        }
        let FinishSpec {
            mode,
            indexes,
            fills,
        } = finish_spec(spec)?;
        validate_versioned_output(options, "mask_cuda_options", |_: &CMaskCudaOptions| true)?;
        let options = &*options;
        #[cfg(feature = "cuda")]
        {
            let (input, destination) = finish_input(
                mode,
                indexes,
                fills,
                source,
                masks,
                coverage,
                destination,
                options,
            )?;
            let outer = mask_cuda_primitive_host_bytes()
                - std::mem::size_of::<crate::io::CudaMaskExecution>();
            let bytes = input.preflight(
                destination.as_view(),
                options.retained_device_bytes,
                options
                    .memory_budget_bytes
                    .checked_sub(outer)
                    .ok_or_else(|| {
                        Error::ResourceLimit("pixel finishing execution budget exhausted".into())
                    })?,
            )?;
            *output = bytes
                .checked_add(outer)
                .ok_or_else(|| Error::ResourceLimit("pixel finishing records overflow".into()))?;
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (
                mode,
                indexes,
                fills,
                source,
                masks,
                coverage,
                destination,
                options,
            );
            Err(Error::Unsupported(
                "library was built without CUDA masks".into(),
            ))
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_mask_cuda_finish_pixels(
    spec: *const CMaskPixelFinishSpec,
    source: *const CNativeRasterV1,
    masks: *const CNativeRasterV1,
    coverage: *const CNativeRasterV1,
    destination: *const CNativeRasterV1,
    options: *const CMaskCudaOptions,
    output: *mut *mut CMaskCudaExecution,
    error: *mut CError,
) -> u32 {
    if !output.is_null() {
        *output = ptr::null_mut();
    }
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "null pixel finishing execution output".into(),
            ));
        }
        let FinishSpec {
            mode,
            indexes,
            fills,
        } = finish_spec(spec)?;
        let options = mask_options(options)?;
        #[cfg(feature = "cuda")]
        {
            let (input, destination) = finish_input(
                mode,
                indexes,
                fills,
                source,
                masks,
                coverage,
                destination,
                options,
            )?;
            let owner_bytes = mask_cuda_primitive_host_bytes();
            let mut owner = allocate_execution(
                options,
                destination.as_view().extent_bytes(),
                receipt(options, destination.as_view(), 4)?,
            )?;
            owner.receipt.kernel_launches = input.output_bands() as u64;
            let execution = input.enqueue(
                destination,
                options.context,
                options.stream,
                options.retained_device_bytes,
                options
                    .memory_budget_bytes
                    .checked_sub(owner_bytes - std::mem::size_of::<crate::io::CudaMaskExecution>())
                    .ok_or_else(|| {
                        Error::ResourceLimit("pixel finishing execution budget exhausted".into())
                    })?,
            )?;
            owner.receipt.retained_host_bytes += execution.dynamic_host_bytes() as u64;
            owner.inner = Some(MaskComputeExecution::Band(execution));
            *output = Box::into_raw(owner);
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (
                mode,
                indexes,
                fills,
                options,
                source,
                masks,
                coverage,
                destination,
            );
            Err(missing_cuda())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_mask_cuda_query(
    execution: *mut CMaskCudaExecution,
    complete: *mut c_int,
    error: *mut CError,
) -> u32 {
    if !complete.is_null() {
        *complete = 0;
    }
    call(error, || {
        let owner = execution
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("null mask execution".into()))?;
        if complete.is_null() {
            return Err(Error::InvalidArgument("null mask completion output".into()));
        }
        #[cfg(feature = "cuda")]
        {
            let done = match owner.inner.as_mut().expect("submitted mask execution") {
                MaskComputeExecution::Band(v) => v.query()?,
                MaskComputeExecution::Read(v) => v.query()?,
            };
            owner.receipt.device_complete = done.into();
            *complete = done.into();
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = owner;
            Err(missing_cuda())
        }
    })
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_mask_cuda_wait(
    execution: *mut CMaskCudaExecution,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let owner = execution
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("null mask execution".into()))?;
        #[cfg(feature = "cuda")]
        {
            crate::cuda::require_context(owner.receipt.context)?;
            match owner.inner.as_mut().expect("submitted mask execution") {
                MaskComputeExecution::Band(v) => {
                    if !v.is_closed() {
                        let before = v.host_waits();
                        let result = if v.has_packed_download() {
                            if owner.receipt.device_complete == 0 {
                                v.wait()
                            } else {
                                Ok(())
                            }
                        } else {
                            v.wait().and_then(|()| v.close())
                        };
                        owner.receipt.host_waits += (v.host_waits() - before) as u64;
                        result?;
                    }
                }
                MaskComputeExecution::Read(v) => {
                    let result = v.wait();
                    owner.receipt.host_waits = v.receipt().host_waits as u64;
                    result?;
                }
            }
            owner.receipt.device_complete = 1;
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = owner;
            Err(missing_cuda())
        }
    })
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_mask_cuda_get_receipt(
    execution: *const CMaskCudaExecution,
    output: *mut CMaskCudaReceipt,
    error: *mut CError,
) -> u32 {
    call(error, || {
        initialize_versioned_output(output, "mask_cuda_receipt", |v: &CMaskCudaReceipt| {
            v.reserved0 == 0
        })?;
        let owner = execution
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("null mask execution".into()))?;
        let facts = owner.receipt;
        #[cfg(feature = "cuda")]
        let facts = {
            let mut facts = facts;
            if let Some(MaskComputeExecution::Band(value)) = owner.inner.as_ref() {
                if let Some(waits) = value.packed_resource_host_waits()? {
                    facts.pinned_resource_host_waits_total = waits;
                }
            }
            facts
        };
        *output = facts;
        Ok(())
    })
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_mask_cuda_close(
    execution: *mut *mut CMaskCudaExecution,
    error: *mut CError,
) -> u32 {
    if owner_slot_aliases_error(execution, error) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let slot = execution
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("null mask execution slot".into()))?;
        if slot.is_null() {
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        {
            let owner = &mut **slot;
            let guard = crate::cuda::activate_context(owner.receipt.context)?;
            let result = match owner.inner.as_mut().expect("submitted mask execution") {
                MaskComputeExecution::Band(v) => {
                    let before = v.host_waits();
                    let result = v.close();
                    owner.receipt.host_waits += (v.host_waits() - before) as u64;
                    result
                }
                MaskComputeExecution::Read(v) => {
                    let result = v.close();
                    owner.receipt.host_waits = v.receipt().host_waits as u64;
                    result
                }
            };
            let restored = guard.restore();
            result.and(restored)?;
            drop(Box::from_raw(*slot));
            *slot = ptr::null_mut();
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            Err(missing_cuda())
        }
    })
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_mask_cuda_release(execution: *mut CMaskCudaExecution) {
    if !execution.is_null() {
        drop(Box::from_raw(execution));
    }
}

#[cfg(test)]
include!("../../../../tests/abi/generated/src_ffi_io_masks_cuda_bridge.rs");

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_dataset_masks_cuda_admit(
    dataset: *const NativeRasterSource,
    image_index: u64,
    geometry: *const CReadGeometryRequest,
    interpolation: u32,
    indexes: *const u32,
    index_count: u64,
    dataset_mask: u32,
    cancellation: *const CReadBatchCancellation,
    memory_budget_bytes: usize,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if read_batch_cancellation_ref(cancellation)
            .is_some_and(crate::io::ReadCancellation::is_cancelled)
        {
            return Err(Error::Io("mask read cancelled before submission".into()));
        }
        if dataset_mask > 1 {
            return Err(Error::InvalidArgument("invalid dataset mask flag".into()));
        }
        let count = checked_ffi_count::<u32>(index_count, "mask selection")?;
        if indexes.is_null() && count != 0 {
            return Err(Error::InvalidArgument("null mask selection".into()));
        }
        let indexes = if indexes.is_null() {
            None
        } else {
            Some(std::slice::from_raw_parts(indexes, count))
        };
        let plan = raster_source_ref(dataset)?.plan_masks(
            checked_image_index(image_index)?,
            super::super::geometry::read_geometry_request(geometry)?,
            crate::Interpolation::from_u32(interpolation)?,
            indexes,
            dataset_mask != 0,
            memory_budget_bytes,
        )?;
        plan.admit_cuda_all_valid()?;
        #[cfg(feature = "cuda")]
        {
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            Err(missing_cuda())
        }
    })
}

#[cfg(all(test, feature = "cuda"))]
mod host_cost_tests;

#[cfg(all(test, feature = "cuda"))]
mod borrowed_pack_tests;

#[cfg(test)]
mod host_query_tests;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CMaskStorageRequirements {
    pub abi_size: u32,
    pub flags: u32,
    pub device_bytes: usize,
    pub pinned_bytes: usize,
    pub retained_host_bytes: usize,
}

#[cfg(feature = "cuda")]
fn storage_outer_bytes(owner: &super::cuda_plan::RetainedMaskPlan) -> Result<usize> {
    owner
        .host_bytes()?
        .checked_sub(owner.plan.known_host_bytes()?)
        .and_then(|n| {
            n.checked_add(
                std::mem::size_of::<CMaskCudaExecution>()
                    - std::mem::size_of::<crate::io::CudaMaskReadExecution>(),
            )
        })
        .ok_or_else(|| Error::ResourceLimit("mask storage owner bytes overflow".into()))
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_mask_plan_storage_requirements(
    plan: *const super::cuda_plan::CMaskPlan,
    position: usize,
    destination: *const CNativeRasterV1,
    retained_device_bytes: usize,
    memory_budget_bytes: usize,
    output: *mut CMaskStorageRequirements,
    error: *mut CError,
) -> u32 {
    call(error, || {
        initialize_versioned_output(
            output,
            "mask_storage_requirements",
            |_: &CMaskStorageRequirements| true,
        )?;
        let owner = super::cuda_plan::plan_ref(plan)?;
        let band = owner.band(position)?;
        #[cfg(feature = "cuda")]
        {
            let destination = native_device_raster(
                destination
                    .as_ref()
                    .ok_or_else(|| Error::InvalidArgument("null mask storage output".into()))?,
            )?;
            let outer = storage_outer_bytes(owner)?;
            let budget = memory_budget_bytes
                .checked_sub(outer)
                .ok_or_else(|| Error::ResourceLimit("mask storage owner exceeds budget".into()))?;
            let [device_bytes, pinned_bytes, host_bytes] = owner.plan.cuda_storage_requirements(
                band,
                &destination,
                retained_device_bytes,
                budget,
            )?;
            (*output).device_bytes = device_bytes;
            (*output).pinned_bytes = pinned_bytes;
            (*output).retained_host_bytes = host_bytes
                .checked_add(outer)
                .ok_or_else(|| Error::ResourceLimit("mask storage host bytes overflow".into()))?;
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (
                owner,
                band,
                destination,
                retained_device_bytes,
                memory_budget_bytes,
            );
            Err(missing_cuda())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_mask_plan_enqueue_storage(
    plan: *const super::cuda_plan::CMaskPlan,
    position: usize,
    destination: *const CNativeRasterV1,
    device: *const CMemoryResource,
    pinned: *const CMemoryResource,
    options: *const CMaskCudaOptions,
    output: *mut *mut CMaskCudaExecution,
    error: *mut CError,
) -> u32 {
    if !output.is_null() {
        *output = ptr::null_mut();
    }
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "null storage execution output".into(),
            ));
        }
        let plan = super::cuda_plan::plan_ref(plan)?;
        let band = plan.band(position)?;
        let options = mask_options(options)?;
        #[cfg(feature = "cuda")]
        {
            let destination = native_device_raster_mut(destination)?;
            let outer = storage_outer_bytes(plan)?;
            let budget = options
                .memory_budget_bytes
                .checked_sub(outer)
                .ok_or_else(|| Error::ResourceLimit("mask storage owner exceeds budget".into()))?;
            let [_, _, host_bytes] = plan.plan.cuda_storage_requirements(
                band,
                destination.as_view(),
                options.retained_device_bytes,
                budget,
            )?;
            let mut value = receipt(options, destination.as_view(), 6)?;
            value.retained_host_bytes = host_bytes
                .checked_add(outer)
                .ok_or_else(|| Error::ResourceLimit("mask storage host bytes overflow".into()))?
                as u64;
            let mut owner = allocate_execution(
                options,
                crate::io::masks::cuda_compute::addressed_bytes([Some(destination.as_view())])?,
                value,
            )?;
            owner._plan = Some(std::sync::Arc::clone(plan));
            let device = crate::ffi::memory::clone_memory_resource(device)?;
            let pinned = crate::ffi::memory::clone_memory_resource(pinned)?;
            let read = match plan.plan.sources()[band].kind {
                MaskSourceKind::Internal => plan.plan.enqueue_internal_storage_cuda(
                    band,
                    destination,
                    options.context,
                    options.stream,
                    options.retained_device_bytes,
                    device,
                    pinned,
                    budget,
                )?,
                MaskSourceKind::External => plan.plan.enqueue_external_cuda(
                    band,
                    destination,
                    options.context,
                    options.stream,
                    options.retained_device_bytes,
                    device,
                    pinned,
                    budget,
                )?,
                _ => {
                    return Err(Error::InvalidArgument(
                        "mask source has no storage stage".into(),
                    ))
                }
            };
            let facts = read.receipt();
            owner.receipt.retained_device_bytes = facts.retained_device_bytes as u64;
            owner.receipt.retained_host_bytes = facts
                .retained_host_bytes
                .checked_add(outer)
                .ok_or_else(|| Error::ResourceLimit("mask storage receipt overflows".into()))?
                as u64;
            owner.receipt.kernel_launches = facts.kernel_launches as u64;
            owner.receipt.storage_read_calls = facts.storage_read_calls;
            owner.receipt.device_to_device_bytes = facts.device_to_device_bytes as u64;
            owner.receipt.device_scratch_bytes = facts.device_scratch_bytes as u64;
            owner.receipt.allocation_count = facts.allocation_count as u64;
            owner.receipt.storage_image = facts.storage_image.unwrap_or(0) as u64;
            owner.receipt.has_storage_image = facts.storage_image.is_some().into();

            owner.receipt.storage_read_bytes = facts.storage_read_bytes as u64;
            owner.receipt.decoded_bytes = facts.decoded_bytes as u64;
            owner.receipt.host_to_device_bytes = facts.host_to_device_bytes as u64;
            owner.receipt.device_to_host_bytes = facts.device_to_host_bytes as u64;
            owner.receipt.pinned_host_bytes = facts.pinned_host_bytes as u64;
            owner.receipt.retained_pinned_host_bytes = facts.retained_pinned_host_bytes as u64;
            owner.inner = Some(MaskComputeExecution::Read(read));
            *output = Box::into_raw(owner);
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (plan, band, options, destination, device, pinned);
            Err(missing_cuda())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_mask_storage_resource_host_bytes(
    record_capacity: usize,
    output: *mut usize,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, output) {
        return Code::InvalidArgument as u32;
    }
    if !output.is_null() {
        *output = 0;
    }
    call(error, || {
        if output.is_null() || record_capacity == 0 {
            return Err(Error::InvalidArgument(
                "invalid resource control query output or capacity".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        {
            *output = crate::memory_resource::MemoryResource::control_bytes(record_capacity)?
                .checked_add(std::mem::size_of::<CMemoryResource>())
                .ok_or_else(|| Error::ResourceLimit("resource C owner bytes overflow".into()))?;
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            Err(Error::Unsupported(
                "resource control query requires CUDA".into(),
            ))
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_mask_cuda_validate_view(
    view: *const CNativeRasterV1,
    context: usize,
    stream: usize,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let view = view
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("null CUDA mask view".into()))?;
        #[cfg(feature = "cuda")]
        {
            let view = native_device_raster(view)?;
            crate::cuda::require_stream(context, stream)?;
            crate::io::masks::cuda_compute::validate_span(&view, context)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (view, context, stream);
            Err(missing_cuda())
        }
    })
}
