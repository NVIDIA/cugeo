// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::super::*;

#[repr(C)]
pub struct CNvTiffRecordCost {
    pub abi_size: u32,
    pub flags: u32,
    pub prepared_identity: usize,
    pub sampling_plan_identity: usize,
    pub prepared_bytes: u64,
    pub sampling_plan_bytes: u64,
    pub execution_bytes: u64,
}

#[cfg(feature = "nvtiff")]
fn write_record_cost(output: &mut CNvTiffRecordCost, cost: crate::NvTiffRecordCost) {
    output.prepared_identity = cost.prepared_identity;
    output.sampling_plan_identity = cost.sampling_plan_identity;
    output.prepared_bytes = cost.prepared_bytes as u64;
    output.sampling_plan_bytes = cost.sampling_plan_bytes as u64;
    output.execution_bytes = cost.execution_bytes as u64;
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_nvtiff_prepared_record_cost(
    prepared: *const NvTiffPrepared,
    output: *mut CNvTiffRecordCost,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, prepared)
        || ffi_error_aliases(error, output)
        || ffi_opaque_alias(prepared, output)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        initialize_versioned_output(output, "nvtiff_record_cost", |v: &CNvTiffRecordCost| {
            v.flags == 0
        })?;
        #[cfg(feature = "nvtiff")]
        {
            let prepared = prepared
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("null TIFF cost binding".into()))?;
            write_record_cost(&mut *output, prepared.record_cost()?);
            Ok(())
        }
        #[cfg(not(feature = "nvtiff"))]
        {
            let _ = prepared;
            Err(Error::Unsupported(
                "library was built without nvtiff".into(),
            ))
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_nvtiff_window_record_cost(
    prepared: *const NvTiffWindowPrepared,
    output: *mut CNvTiffRecordCost,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, prepared)
        || ffi_error_aliases(error, output)
        || ffi_opaque_alias(prepared, output)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        initialize_versioned_output(output, "nvtiff_record_cost", |v: &CNvTiffRecordCost| {
            v.flags == 0
        })?;
        #[cfg(feature = "nvtiff")]
        {
            let prepared = prepared
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("null TIFF cost binding".into()))?;
            write_record_cost(&mut *output, prepared.record_cost()?);
            Ok(())
        }
        #[cfg(not(feature = "nvtiff"))]
        {
            let _ = prepared;
            Err(Error::Unsupported(
                "library was built without nvtiff".into(),
            ))
        }
    })
}

unsafe fn initialize_receipt(output: *mut CNvTiffWindowReceipt) -> Result<()> {
    initialize_versioned_output(output, "nvtiff_window_receipt", |v| {
        v.reserved0 == 0 && v.reserved.iter().all(|x| *x == 0)
    })
}

#[cfg(feature = "nvtiff")]
fn write_receipt(output: &mut CNvTiffWindowReceipt, value: &crate::NvTiffWindowReceipt) {
    output.completion = value.completion as u32;
    output.sampling = crate::ffi::io::read_sampling_grid(
        Some(value.geometry),
        value
            .geometry
            .destination_to_source
            .expect("nonempty sampling map"),
        value.source_shape,
        value.interpolation,
    );
    let s = value.scratch;
    output.scratch = CRaster {
        abi_size: std::mem::size_of::<CRaster>() as u32,
        dtype: s.dtype as u32,
        data: ptr::null_mut(),
        extent_bytes: s.required_bytes,
        width: s.width,
        height: s.height,
        bands: s.bands,
        row_stride_bytes: s.row_stride_bytes,
        pixel_stride_bytes: s.pixel_stride_bytes,
        band_stride_bytes: s.band_stride_bytes,
    };
    output.decode_window = value
        .source
        .map_or([0; 4], |w| [w.x, w.y, w.width, w.height]);
    output.context = value.context;
    output.stream = value.stream;
    output.decode_required = value.source.is_some().into();
    output.has_compute = value.compute.is_some().into();
    if let Some(compute) = &value.compute {
        output.compute = compute_receipt_value(compute);
    }
    output.destination_capacity_bytes = value.destination_capacity_bytes as u64;
    output.status_capacity_bytes = value.status_capacity_bytes as u64;
    output.public_wait_count = value.public_wait_count;
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_nvtiff_window_prepare(
    dataset: *const NativeRasterSource,
    image_index: usize,
    request: *const CReadGeometryRequest,
    interpolation: u32,
    stream: usize,
    ordinary_read: u32,
    device: *const CMemoryResource,
    pinned: *const CMemoryResource,
    output: *mut *mut NvTiffWindowPrepared,
    receipt: *mut CNvTiffWindowReceipt,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, device)
        || ffi_error_aliases_opaque(error, pinned)
        || ffi_opaque_alias(device, request)
        || ffi_opaque_alias(device, output)
        || ffi_opaque_alias(device, receipt)
        || ffi_opaque_alias(pinned, request)
        || ffi_opaque_alias(pinned, output)
        || ffi_opaque_alias(pinned, receipt)
        || ffi_error_aliases(error, request)
        || ffi_error_aliases(error, output)
        || ffi_error_aliases(error, receipt)
        || ffi_control_alias(request, output)
        || ffi_control_alias(request, receipt)
        || ffi_control_alias(output, receipt)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        if output.is_null() || dataset.is_null() {
            return Err(Error::InvalidArgument(
                "TIFF window source/output is null".into(),
            ));
        }
        *output = ptr::null_mut();
        initialize_receipt(receipt)?;
        if ordinary_read > 1 || device.is_null() != pinned.is_null() {
            return Err(Error::InvalidArgument(
                "TIFF ordinary-read flag or resource pair is invalid".into(),
            ));
        }
        let request = crate::ffi::io::read_geometry_request(request)?;
        let interpolation = Interpolation::from_u32(interpolation)?;
        #[cfg(feature = "nvtiff")]
        {
            let dataset = std::sync::Arc::clone(crate::ffi::io::raster_dataset_ref(dataset)?);
            let resources = if device.is_null() {
                None
            } else {
                Some((
                    crate::ffi::memory::clone_memory_resource(device)?,
                    crate::ffi::memory::clone_memory_resource(pinned)?,
                ))
            };
            let prepared = crate::NvTiffWindowPrepared::new(
                dataset,
                image_index,
                request,
                interpolation,
                stream,
                ordinary_read != 0,
                resources,
            )?;
            write_receipt(&mut *receipt, prepared.receipt());
            *output = Box::into_raw(try_box(prepared)?);
            Ok(())
        }
        #[cfg(not(feature = "nvtiff"))]
        {
            let _ = (image_index, request, interpolation, stream, ordinary_read);
            Err(Error::Unsupported(
                "library was built without nvtiff".into(),
            ))
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_nvtiff_window_enqueue(
    prepared: *mut NvTiffWindowPrepared,
    io: *const CDecodeSamplingIo,
    output: *mut *mut NvTiffWindowExecution<'static>,
    receipt: *mut CNvTiffWindowReceipt,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, prepared)
        || ffi_error_aliases(error, io)
        || ffi_error_aliases(error, output)
        || ffi_error_aliases(error, receipt)
        || ffi_opaque_alias(prepared, io)
        || ffi_opaque_alias(prepared, output)
        || ffi_opaque_alias(prepared, receipt)
        || ffi_control_alias(io, output)
        || ffi_control_alias(io, receipt)
        || ffi_control_alias(output, receipt)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "TIFF sampling output is null".into(),
            ));
        }
        *output = ptr::null_mut();
        initialize_receipt(receipt)?;
        #[cfg(feature = "nvtiff")]
        {
            let prepared = prepared.as_mut().ok_or_else(|| {
                Error::InvalidArgument("TIFF sampling preparation is null".into())
            })?;
            let io = io
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("sampling IO is null".into()))?;
            let plan = prepared.receipt();
            let s = plan.scratch;
            let [h, w] = plan.geometry.output_shape;
            let io = sampling_io(io, s, [h, w, s.bands], s.dtype)?;
            if !io.sampled_scratch.is_null() || io.sampled_scratch_extent != 0 {
                return Err(Error::InvalidArgument(
                    "TIFF sampling requires empty sampled scratch".into(),
                ));
            }
            let execution = prepared.enqueue(io)?;
            write_receipt(&mut *receipt, &execution.receipt());
            *output = Box::into_raw(try_box(execution)?);
            Ok(())
        }
        #[cfg(not(feature = "nvtiff"))]
        {
            let _ = (prepared, io);
            Err(Error::Unsupported(
                "library was built without nvtiff".into(),
            ))
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_nvtiff_window_query(
    execution: *mut NvTiffWindowExecution<'static>,
    complete: *mut i32,
    receipt: *mut CNvTiffWindowReceipt,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, execution)
        || ffi_error_aliases(error, complete)
        || ffi_error_aliases(error, receipt)
        || ffi_opaque_alias(execution, complete)
        || ffi_opaque_alias(execution, receipt)
        || ffi_control_alias(complete, receipt)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        if complete.is_null() {
            return Err(Error::InvalidArgument("completion output is null".into()));
        }
        *complete = 0;
        initialize_receipt(receipt)?;
        #[cfg(feature = "nvtiff")]
        {
            let execution = execution
                .as_mut()
                .ok_or_else(|| Error::InvalidArgument("TIFF sampling execution is null".into()))?;
            *complete = execution.query()?.into();
            write_receipt(&mut *receipt, &execution.receipt());
            Ok(())
        }
        #[cfg(not(feature = "nvtiff"))]
        {
            let _ = execution;
            Err(Error::Unsupported(
                "library was built without nvtiff".into(),
            ))
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_nvtiff_window_wait(
    execution: *mut NvTiffWindowExecution<'static>,
    receipt: *mut CNvTiffWindowReceipt,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, execution)
        || ffi_error_aliases(error, receipt)
        || ffi_opaque_alias(execution, receipt)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        initialize_receipt(receipt)?;
        #[cfg(feature = "nvtiff")]
        {
            let execution = execution
                .as_mut()
                .ok_or_else(|| Error::InvalidArgument("TIFF sampling execution is null".into()))?;
            execution.wait()?;
            write_receipt(&mut *receipt, &execution.receipt());
            Ok(())
        }
        #[cfg(not(feature = "nvtiff"))]
        {
            let _ = execution;
            Err(Error::Unsupported(
                "library was built without nvtiff".into(),
            ))
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_nvtiff_window_prepared_close(
    owner: *mut *mut NvTiffWindowPrepared,
    error: *mut CError,
) -> u32 {
    if owner_slot_aliases_error(owner, error) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let slot = owner
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("TIFF prepared owner slot is null".into()))?;
        if slot.is_null() {
            return Ok(());
        }
        #[cfg(feature = "nvtiff")]
        {
            (**slot).close()?;
            release_boxed(*slot);
            *slot = ptr::null_mut();
            Ok(())
        }
        #[cfg(not(feature = "nvtiff"))]
        {
            Err(Error::Unsupported(
                "library was built without nvtiff".into(),
            ))
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_nvtiff_window_close(
    owner: *mut *mut NvTiffWindowExecution<'static>,
    error: *mut CError,
) -> u32 {
    if owner_slot_aliases_error(owner, error) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let slot = owner
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("TIFF execution owner slot is null".into()))?;
        if slot.is_null() {
            return Ok(());
        }
        #[cfg(feature = "nvtiff")]
        {
            (**slot).close()?;
            release_boxed(*slot);
            *slot = ptr::null_mut();
            Ok(())
        }
        #[cfg(not(feature = "nvtiff"))]
        {
            Err(Error::Unsupported(
                "library was built without nvtiff".into(),
            ))
        }
    })
}

#[cfg(test)]
include!("../../../tests/abi/generated/src_ffi_codecs_nvtiff_window.rs");

#[cfg(test)]
mod record_cost_tests {
    use super::*;
    #[test]
    fn record_cost_schema_and_feature_classes() {
        let mut error: CError = unsafe { std::mem::zeroed() };
        error.abi_size = std::mem::size_of_val(&error) as u32;
        for window in [false, true] {
            let mut output: CNvTiffRecordCost = unsafe { std::mem::zeroed() };
            output.abi_size = std::mem::size_of_val(&output) as u32;
            for (flags, size) in [
                (0, 0),
                (1, std::mem::size_of_val(&output)),
                (0, std::mem::size_of_val(&output)),
            ] {
                output.abi_size = size as u32;
                output.flags = flags;
                let code = unsafe {
                    if window {
                        cugeo_raster_nvtiff_window_record_cost(ptr::null(), &mut output, &mut error)
                    } else {
                        cugeo_raster_nvtiff_prepared_record_cost(
                            ptr::null(),
                            &mut output,
                            &mut error,
                        )
                    }
                };
                assert_eq!(
                    code,
                    if size == 0 || flags != 0 || cfg!(feature = "nvtiff") {
                        1
                    } else {
                        2
                    }
                );
            }
        }
    }
}
