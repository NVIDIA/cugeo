// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use std::{
    ffi::{c_char, CStr},
    ptr, slice,
};

#[repr(C)]
pub struct NativeError {
    pub size: usize,
    pub kind: i32,
    pub message: [u8; 768],
}
#[repr(C)]
pub struct NativeBytes {
    pub data: *const u8,
    pub length: usize,
}
pub struct Bytes(Vec<u8>);
#[repr(C)]
#[derive(Clone, Copy)]
pub struct HostView {
    rows: *const f64,
    row_count: usize,
    raw: *const f64,
    raw_count: usize,
    pixels: *const f64,
    column_count: usize,
    sensor_lines: *const f64,
    label_columns: *const f64,
    label_column_count: usize,
    label_lines: *const f64,
    label_line_count: usize,
    west: f64,
    south: f64,
    east: f64,
    north: f64,
    tangent_margin: f64,
}
unsafe fn boundary(error: *mut NativeError, f: impl FnOnce() -> Result<()>) -> i32 {
    if error.is_null() {
        return 1;
    }
    if unsafe { (*error).size } != std::mem::size_of::<NativeError>() {
        return 1;
    }
    unsafe {
        (*error).kind = 0;
        (*error).message.fill(0);
    }
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(Ok(())) => 0,
        result => {
            let e = match result {
                Ok(Err(e)) => e,
                _ => Error::new(5, "caught native physical panic"),
            };
            unsafe {
                (*error).kind = e.kind;
                let bytes = e.detail.as_bytes();
                let n = bytes.len().min(767);
                (*error).message[..n].copy_from_slice(&bytes[..n]);
            }
            e.kind
        }
    }
}
unsafe fn json<'a>(input: *const u8, length: usize) -> Result<&'a [u8]> {
    if input.is_null() || length > isize::MAX as usize {
        return Err(Error::invalid("JSON argument extent"));
    }
    Ok(unsafe { slice::from_raw_parts(input, length) })
}
unsafe fn model<'a>(p: *mut Model) -> Result<&'a mut Model> {
    unsafe { p.as_mut() }.ok_or_else(|| Error::invalid("null physical model"))
}
unsafe fn text<'a>(p: *const c_char) -> Result<&'a str> {
    if p.is_null() {
        return Err(Error::invalid("null sensor name"));
    }
    unsafe { CStr::from_ptr(p) }
        .to_str()
        .map_err(|_| Error::invalid("sensor name UTF-8"))
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_local_physical_open(
    config: *const u8,
    length: usize,
    output: *mut *mut Model,
    error: *mut NativeError,
) -> i32 {
    if !output.is_null() {
        unsafe {
            output.write(ptr::null_mut());
        }
    }
    unsafe {
        boundary(error, || {
            if output.is_null() {
                return Err(Error::invalid("null model output"));
            }
            let config = serde_json::from_slice(json(config, length)?)
                .map_err(|e| Error::invalid(e.to_string()))?;
            output.write(Box::into_raw(Box::new(Model::open(config)?)));
            Ok(())
        })
    }
}
#[no_mangle]
/// Return an owned shared host-resource handle; null output on failure.
/// Limits count retained entries. The caller serializes close against open.
pub unsafe extern "C" fn cugeo_local_physical_resources_create(
    metadata: usize,
    calibration: usize,
    geoids: usize,
    hgt: usize,
    output: *mut *mut std::sync::Arc<shared::Resources>,
    error: *mut NativeError,
) -> i32 {
    if !output.is_null() {
        unsafe {
            output.write(ptr::null_mut());
        }
    }
    unsafe {
        boundary(error, || {
            if output.is_null() {
                return Err(Error::invalid("null resource output"));
            }
            output.write(Box::into_raw(Box::new(std::sync::Arc::new(
                shared::Resources::new(metadata, calibration, geoids, hgt),
            ))));
            Ok(())
        })
    }
}
#[no_mangle]
/// Release this handle and null it; models retain their independent Arc leases.
/// The pointer is null or a live handle from resources_create in this library.
pub unsafe extern "C" fn cugeo_local_physical_resources_close(
    owner: *mut *mut std::sync::Arc<shared::Resources>,
    error: *mut NativeError,
) -> i32 {
    unsafe {
        boundary(error, || {
            if owner.is_null() {
                return Err(Error::invalid("null resource owner"));
            }
            if !(*owner).is_null() {
                drop(Box::from_raw(*owner));
                owner.write(ptr::null_mut());
            }
            Ok(())
        })
    }
}
#[no_mangle]
/// Open a mutable model with a cloned immutable-resource lease; null on failure.
/// Resources stays live during this call. The model retains no caller JSON bytes.
pub unsafe extern "C" fn cugeo_local_physical_open_shared(
    resources: *const std::sync::Arc<shared::Resources>,
    config: *const u8,
    length: usize,
    output: *mut *mut Model,
    error: *mut NativeError,
) -> i32 {
    if !output.is_null() {
        unsafe {
            output.write(ptr::null_mut());
        }
    }
    unsafe {
        boundary(error, || {
            if output.is_null() || resources.is_null() {
                return Err(Error::invalid("null shared open argument"));
            }
            let config = serde_json::from_slice(json(config, length)?)
                .map_err(|e| Error::invalid(e.to_string()))?;
            output.write(Box::into_raw(Box::new(Model::open_shared(
                config,
                (*resources).clone(),
            )?)));
            Ok(())
        })
    }
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_local_physical_plan(
    owner: *mut Model,
    parameters: *const u8,
    length: usize,
    error: *mut NativeError,
) -> i32 {
    unsafe {
        boundary(error, || {
            model(owner)?.clear_plan()?;
            let p = serde_json::from_slice(json(parameters, length)?)
                .map_err(|e| Error::invalid(e.to_string()))?;
            model(owner)?.plan(p)
        })
    }
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_local_physical_host_view(
    owner: *mut Model,
    band: *const c_char,
    detector: *const c_char,
    output: *mut HostView,
    error: *mut NativeError,
) -> i32 {
    if !output.is_null() {
        unsafe {
            output.write(std::mem::zeroed());
        }
    }
    unsafe {
        boundary(error, || {
            if output.is_null() {
                return Err(Error::invalid("null host view"));
            }
            let m = model(owner)?;
            let band = text(band)?;
            let detector = text(detector)?;
            let p = m
                .plans
                .iter()
                .find(|p| p.descriptor.band == band && p.descriptor.detector == detector)
                .ok_or_else(|| Error::invalid("sensor not planned"))?;
            let region = m.regions[detector];
            output.write(HostView {
                rows: p.rows.as_ptr().cast(),
                row_count: p.rows.len(),
                raw: p.raw.as_ptr().cast(),
                raw_count: p.raw.len(),
                pixels: p.pixels.as_ptr(),
                column_count: p.pixels.len(),
                sensor_lines: p.lines.as_ptr(),
                label_columns: p.lattice.columns.as_ptr(),
                label_column_count: p.lattice.columns.len(),
                label_lines: p.lattice.lines.as_ptr(),
                label_line_count: p.lattice.lines.len(),
                west: region.west,
                south: region.south,
                east: region.east,
                north: region.north,
                tangent_margin: 1.1 * m.tangents[detector],
            });
            Ok(())
        })
    }
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_local_physical_describe(
    owner: *mut Model,
    output: *mut *mut Bytes,
    view: *mut NativeBytes,
    error: *mut NativeError,
) -> i32 {
    if !output.is_null() {
        unsafe {
            output.write(ptr::null_mut());
        }
    }
    if !view.is_null() {
        unsafe {
            view.write(NativeBytes {
                data: ptr::null(),
                length: 0,
            });
        }
    }
    unsafe {
        boundary(error, || {
            if output.is_null() || view.is_null() {
                return Err(Error::invalid("null description output"));
            }
            let b = Box::new(Bytes(model(owner)?.describe()?));
            view.write(NativeBytes {
                data: b.0.as_ptr(),
                length: b.0.len(),
            });
            output.write(Box::into_raw(b));
            Ok(())
        })
    }
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_local_physical_bytes_release(
    owner: *mut *mut Bytes,
    error: *mut NativeError,
) -> i32 {
    unsafe {
        boundary(error, || {
            if owner.is_null() {
                return Err(Error::invalid("null bytes slot"));
            }
            let p = owner.read();
            if !p.is_null() {
                owner.write(ptr::null_mut());
                drop(Box::from_raw(p));
            }
            Ok(())
        })
    }
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_local_physical_compute(
    owner: *mut Model,
    band: *const c_char,
    detector: *const c_char,
    context: usize,
    stream: usize,
    output: u64,
    output_bytes: usize,
    unresolved: u64,
    execution: *mut usize,
    error: *mut NativeError,
) -> i32 {
    if !execution.is_null() {
        unsafe {
            execution.write(usize::MAX);
        }
    }
    unsafe {
        boundary(error, || {
            if execution.is_null() {
                return Err(Error::invalid("null execution output"));
            }
            let index = model(owner)?.compute(
                text(band)?,
                text(detector)?,
                context,
                stream,
                output,
                output_bytes,
                unresolved,
            )?;
            execution.write(index);
            Ok(())
        })
    }
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_local_physical_wait(
    owner: *mut Model,
    index: usize,
    error: *mut NativeError,
) -> i32 {
    unsafe {
        boundary(error, || {
            if index == usize::MAX {
                model(owner)?.wait_all()
            } else {
                model(owner)?.wait(index)
            }
        })
    }
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_local_physical_query(
    owner: *mut Model,
    index: usize,
    ready: *mut u32,
    error: *mut NativeError,
) -> i32 {
    if !ready.is_null() {
        unsafe {
            ready.write(0);
        }
    }
    unsafe {
        boundary(error, || {
            if ready.is_null() {
                return Err(Error::invalid("null readiness output"));
            }
            ready.write(model(owner)?.query(index)? as u32);
            Ok(())
        })
    }
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_local_physical_close(
    owner: *mut *mut Model,
    error: *mut NativeError,
) -> i32 {
    unsafe {
        boundary(error, || {
            if owner.is_null() {
                return Err(Error::invalid("null model slot"));
            }
            let p = owner.read();
            if p.is_null() {
                return Ok(());
            }
            model(p)?.close()?;
            owner.write(ptr::null_mut());
            drop(Box::from_raw(p));
            Ok(())
        })
    }
}

/// Copy ITRS metre Sun vectors at supplied sensor lines, or planned lines for null/zero input.
#[no_mangle]
pub unsafe extern "C" fn cugeo_local_physical_sun_vectors(
    owner: *mut Model,
    band: *const c_char,
    detector: *const c_char,
    lines: *const f64,
    line_count: usize,
    output: *mut f64,
    count: usize,
    error: *mut NativeError,
) -> i32 {
    boundary(error, || {
        let selected = if lines.is_null() && line_count == 0 {
            None
        } else {
            if lines.is_null() || line_count == 0 || line_count > isize::MAX as usize / 8
                || lines as usize % 8 != 0 {
                return Err(Error::invalid("solar sensor line extent"));
            }
            Some(slice::from_raw_parts(lines, line_count))
        };
        let values = model(owner)?.sun_vectors(text(band)?, text(detector)?, selected)?;
        let length = values
            .len()
            .checked_mul(3)
            .ok_or_else(|| Error::invalid("solar vector extent overflow"))?;
        if output.is_null()
            || count != length
            || length > isize::MAX as usize / 8
            || output as usize % 8 != 0
        {
            return Err(Error::invalid("solar vector host output extent"));
        }
        ptr::copy_nonoverlapping(values.as_ptr().cast::<f64>(), output, length);
        Ok(())
    })
}

/// Configure explicit tile retention before any model acquires this owner.
#[no_mangle]
pub unsafe extern "C" fn cugeo_local_physical_resources_terrain(
    owner: *const std::sync::Arc<shared::Resources>,
    context: usize,
    capacity: usize,
    library: *const c_char,
    error: *mut NativeError,
) -> i32 {
    unsafe {
        boundary(error, || {
            let owner = owner
                .as_ref()
                .ok_or_else(|| Error::invalid("null resource owner"))?;
            if std::sync::Arc::strong_count(owner) != 1 {
                return Err(Error::invalid("configure terrain before opening models"));
            }
            let value = terrain::TileResources::new(
                std::path::Path::new(text(library)?),
                context,
                capacity,
            )
            .map_err(terrain_error)?;
            *owner
                .device_tiles
                .lock()
                .map_err(|_| Error::new(5, "resource owner poisoned"))? =
                Some(std::sync::Arc::new(value));
            Ok(())
        })
    }
}
/// Drop retained tiles. Native atlas/execution leases and their charges survive.
#[no_mangle]
pub unsafe extern "C" fn cugeo_local_physical_resources_terrain_clear(
    owner: *const std::sync::Arc<shared::Resources>,
    error: *mut NativeError,
) -> i32 {
    unsafe {
        boundary(error, || {
            let owner = owner
                .as_ref()
                .ok_or_else(|| Error::invalid("null resource owner"))?;
            if let Some(tiles) = owner
                .device_tiles
                .lock()
                .map_err(|_| Error::new(5, "resource owner poisoned"))?
                .as_ref()
            {
                tiles.clear().map_err(terrain_error)?;
            }
            Ok(())
        })
    }
}
/// Drop retained tiles without Rust handoff or native atlas/execution leases.
#[no_mangle]
pub unsafe extern "C" fn cugeo_local_physical_resources_terrain_evict_unused(
    owner: *const std::sync::Arc<shared::Resources>,
    error: *mut NativeError,
) -> i32 {
    unsafe {
        boundary(error, || {
            let owner = owner
                .as_ref()
                .ok_or_else(|| Error::invalid("null resource owner"))?;
            if let Some(tiles) = owner
                .device_tiles
                .lock()
                .map_err(|_| Error::new(5, "resource owner poisoned"))?
                .as_ref()
            {
                tiles.evict_unused().map_err(terrain_error)?;
            }
            Ok(())
        })
    }
}
/// Write nine size_t values described by TileResources::info; zero when disabled.
#[no_mangle]
pub unsafe extern "C" fn cugeo_local_physical_resources_terrain_info(
    owner: *const std::sync::Arc<shared::Resources>,
    output: *mut usize,
    error: *mut NativeError,
) -> i32 {
    unsafe {
        boundary(error, || {
            if output.is_null() {
                return Err(Error::invalid("null terrain info output"));
            }
            let out = std::slice::from_raw_parts_mut(output, 9);
            out.fill(0);
            let owner = owner
                .as_ref()
                .ok_or_else(|| Error::invalid("null resource owner"))?;
            if let Some(tiles) = owner
                .device_tiles
                .lock()
                .map_err(|_| Error::new(5, "resource owner poisoned"))?
                .as_ref()
            {
                out.copy_from_slice(&tiles.info().map_err(terrain_error)?);
            }
            Ok(())
        })
    }
}
/// Prepare the planned immutable tiles on one producer stream before slot use.
#[no_mangle]
pub unsafe extern "C" fn cugeo_local_physical_preload_terrain(
    owner: *mut Model,
    context: usize,
    stream: usize,
    error: *mut NativeError,
) -> i32 {
    unsafe {
        boundary(error, || {
            let model = model(owner)?;
            if model.plans.is_empty() {
                return Err(Error::invalid("plan before terrain preload"));
            }
            if model
                .terrain
                .shared
                .device_tiles
                .lock()
                .map_err(|_| Error::new(5, "resource owner poisoned"))?
                .is_none()
            {
                return Err(Error::invalid("enable terrain retention before preload"));
            }
            for region in model.regions.values() {
                let mut prepared = model
                    .terrain
                    .prepare(*region, context, stream)
                    .map_err(terrain_error)?;
                prepared.close().map_err(terrain_error)?;
            }
            Ok(())
        })
    }
}

/// Copy one ITRS Sun position (m) and first-order velocity (m/s), six host doubles.
#[no_mangle]
pub unsafe extern "C" fn cugeo_local_physical_sun_state(
    owner: *mut Model,
    band: *const c_char,
    detector: *const c_char,
    line: f64,
    output: *mut f64,
    count: usize,
    error: *mut NativeError,
) -> i32 {
    boundary(error, || {
        if output.is_null() || count != 6 || output as usize % 8 != 0 {
            return Err(Error::invalid("solar state host output extent"));
        }
        let state = model(owner)?.sun_state(text(band)?, text(detector)?, line)?;
        ptr::copy_nonoverlapping(state.as_ptr().cast::<f64>(), output, 6);
        Ok(())
    })
}
