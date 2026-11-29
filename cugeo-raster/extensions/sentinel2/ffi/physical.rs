// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::extensions::sentinel2::physical::{DirectGrid, GridSpec, PhysicalModel};

pub struct PhysicalModelHandle {
    native: PhysicalModel,
}
pub struct PhysicalGridHandle {
    native: DirectGrid,
}
#[repr(C)]
pub struct CPhysicalGridRequest {
    pub(super) abi_size: u32,
    pub(super) band: u32,
    pub(super) granule: usize,
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) offsets: [f64; 2],
    pub(super) steps: [f64; 2],
}
#[repr(C)]
pub struct CPhysicalGridFields {
    pub(super) abi_size: u32,
    pub(super) reserved: u32,
    pub(super) coordinates: [usize; 3],
    pub(super) status: usize,
    pub(super) shape: [usize; 2],
    pub(super) source_shape: [usize; 2],
    pub(super) producer_event: usize,
    pub(super) stream: usize,
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_physical_prepare(
    configuration: *const c_char,
    output: *mut *mut PhysicalModelHandle,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, output) || ffi_error_aliases(error, configuration) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        ffi_byte_span(output, 1, "physical model output")?;
        let slot = output
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("null physical model output".into()))?;
        *slot = ptr::null_mut();
        if configuration.is_null() {
            return Err(Error::InvalidArgument("null physical configuration".into()));
        }
        let configuration = CStr::from_ptr(configuration)
            .to_str()
            .map_err(|_| Error::InvalidArgument("physical configuration UTF-8".into()))?;
        *slot = Box::into_raw(Box::new(PhysicalModelHandle {
            native: PhysicalModel::prepare(configuration)?,
        }));
        Ok(())
    })
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_physical_inspect(
    owner: *const PhysicalModelHandle,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, owner)
        || raw_ranges_overlap(error, 1, buffer, capacity)
        || ffi_error_aliases(error, required)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        ffi_byte_span(required, 1, "physical inspection count")?;
        ffi_byte_span(buffer, capacity, "physical inspection buffer")?;
        if raw_ranges_overlap(buffer, capacity, required, 1)
            || raw_ranges_overlap(buffer, capacity, owner, 1)
            || ffi_opaque_alias(owner, required)
        {
            return Err(Error::InvalidArgument(
                "physical inspection outputs overlap".into(),
            ));
        }
        initialize_string_output(buffer, capacity, required);
        let owner = owner
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("null physical model".into()))?;
        write_string(owner.native.inspect(), buffer, capacity, required)
    })
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_physical_grid_prepare_cuda(
    owner: *const PhysicalModelHandle,
    request: *const CPhysicalGridRequest,
    context: usize,
    stream: usize,
    output: *mut *mut PhysicalGridHandle,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, output)
        || ffi_error_aliases_opaque(error, owner)
        || ffi_error_aliases(error, request)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        ffi_byte_span(output, 1, "physical grid output")?;
        ffi_byte_span(request, 1, "physical grid request")?;
        if ffi_opaque_alias(owner, output) || ffi_control_alias(request, output) {
            return Err(Error::InvalidArgument(
                "physical grid controls overlap".into(),
            ));
        }
        let slot = output
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("null physical grid output".into()))?;
        *slot = ptr::null_mut();
        let owner = owner
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("null physical model".into()))?;
        let request = request
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("null physical grid request".into()))?;
        abi(
            request.abi_size,
            std::mem::size_of::<CPhysicalGridRequest>(),
            "physical grid request",
        )?;
        let spec = GridSpec {
            band: request.band,
            granule: request.granule,
            shape: [request.height, request.width],
            offsets: request.offsets,
            steps: request.steps,
        };
        *slot = Box::into_raw(Box::new(PhysicalGridHandle {
            native: owner.native.prepare_grid_cuda(spec, context, stream)?,
        }));
        Ok(())
    })
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_physical_grid_enqueue_cuda(
    owner: *const PhysicalGridHandle,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, owner) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        owner
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("null physical grid".into()))?
            .native
            .enqueue()
    })
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_physical_grid_query(
    owner: *const PhysicalGridHandle,
    complete: *mut u32,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, owner) || ffi_error_aliases(error, complete) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        ffi_byte_span(complete, 1, "physical query output")?;
        if ffi_opaque_alias(owner, complete) {
            return Err(Error::InvalidArgument(
                "physical query controls overlap".into(),
            ));
        }
        let complete = complete
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("null physical query output".into()))?;
        *complete = 0;
        *complete = u32::from(
            owner
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("null physical grid".into()))?
                .native
                .query()?,
        );
        Ok(())
    })
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_physical_grid_wait(
    owner: *const PhysicalGridHandle,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, owner) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        owner
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("null physical grid".into()))?
            .native
            .wait()
    })
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_physical_grid_geolocation(
    owner: *const PhysicalGridHandle,
    output: *mut *mut geolocation::GeolocationGridHandle,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, output) || ffi_error_aliases_opaque(error, owner) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        ffi_byte_span(output, 1, "physical geolocation output")?;
        if ffi_opaque_alias(owner, output) {
            return Err(Error::InvalidArgument(
                "physical geolocation controls overlap".into(),
            ));
        }
        let slot = output
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("null geolocation output".into()))?;
        *slot = ptr::null_mut();
        #[cfg(not(feature = "cuda"))]
        {
            let _ = owner;
            Err(Error::Unsupported(
                "missing-capability: core CUDA is omitted".into(),
            ))
        }
        #[cfg(feature = "cuda")]
        {
            let grid = &owner
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("null physical grid".into()))?
                .native;
            let [x, y, _] = grid.fields()?;
            *slot = Box::into_raw(Box::new(
                geolocation::GeolocationGridHandle::from_retained_device(
                    [x, y],
                    grid.retain_output(
                        geolocation::GeolocationGridHandle::retained_device_control_bytes(),
                    )?,
                    grid.shape(),
                    grid.source_shape(),
                    grid.registration()?,
                    grid.crs(),
                    Some(-32768.),
                )?,
            ));
            Ok(())
        }
    })
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_physical_grid_get_fields(
    owner: *const PhysicalGridHandle,
    output: *mut CPhysicalGridFields,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, owner) || ffi_error_aliases(error, output) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        ffi_byte_span(output, 1, "physical fields output")?;
        if ffi_opaque_alias(owner, output) {
            return Err(Error::InvalidArgument(
                "physical fields controls overlap".into(),
            ));
        }
        initialize_versioned_output(output, "physical fields", |_| true)?;
        let _output = output
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("null physical fields output".into()))?;
        #[cfg(not(feature = "cuda"))]
        {
            let _ = owner;
            Err(Error::Unsupported(
                "missing-capability: core CUDA is omitted".into(),
            ))
        }
        #[cfg(feature = "cuda")]
        {
            let grid = &owner
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("null physical grid".into()))?
                .native;
            _output.coordinates = grid.fields()?.map(|p| p as usize);
            _output.status = grid.status()? as usize;
            _output.shape = grid.shape();
            _output.source_shape = grid.source_shape();
            _output.producer_event = grid.producer_event()?;
            _output.stream = grid.stream();
            Ok(())
        }
    })
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_physical_close(
    owner: *mut *mut PhysicalModelHandle,
    error: *mut CError,
) -> u32 {
    unsafe extern "C" fn release(owner: *mut PhysicalModelHandle) {
        if !owner.is_null() {
            unsafe {
                drop(Box::from_raw(owner));
            }
        }
    }
    unsafe { close_owned_ffi_slot(owner, error, "null physical model slot", release) }
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_physical_grid_close(
    owner: *mut *mut PhysicalGridHandle,
    error: *mut CError,
) -> u32 {
    unsafe extern "C" fn release(owner: *mut PhysicalGridHandle) {
        if !owner.is_null() {
            unsafe {
                drop(Box::from_raw(owner));
            }
        }
    }
    close_owned_ffi_slot_validated(owner, error, "null physical grid slot", release, |grid| {
        grid.native.close()
    })
}

#[cfg(test)]
include!("../../../tests/abi/generated/extensions_sentinel2_ffi_physical.rs");
