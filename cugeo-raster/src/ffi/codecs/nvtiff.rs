// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_nvtiff_pool_configure_v1(
    device: *const CMemoryResource,
    pinned: *const CMemoryResource,
    slots: usize,
    error: *mut CError,
) -> u32 {
    call(error, || {
        #[cfg(feature = "nvtiff")]
        {
            let device = crate::ffi::memory::clone_memory_resource(device)?;
            let pinned = crate::ffi::memory::clone_memory_resource(pinned)?;
            crate::NvTiffPool::new(device, pinned, slots)?.configure_default()
        }
        #[cfg(not(feature = "nvtiff"))]
        {
            let _ = (device, pinned, slots);
            Err(Error::Unsupported(
                "library was built without nvtiff".into(),
            ))
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_nvtiff_pool_trim_v1(error: *mut CError) -> u32 {
    call(error, || {
        #[cfg(feature = "nvtiff")]
        {
            crate::NvTiffPool::trim_default()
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
pub unsafe extern "C" fn cugeo_raster_nvtiff_pool_shutdown_v1(error: *mut CError) -> u32 {
    call(error, || {
        #[cfg(feature = "nvtiff")]
        {
            crate::NvTiffPool::shutdown_default()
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
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_prepare_nvtiff(
    path: *const c_char,
    stream: usize,
    output: *mut *mut NvTiffPrepared,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "output prepared nvTIFF pointer is null".into(),
            ));
        }
        *output = ptr::null_mut();
        #[cfg(not(feature = "nvtiff"))]
        {
            let _ = (path, stream);
            return Err(Error::Unsupported(
                "library was built without the nvtiff feature".into(),
            ));
        }
        #[cfg(feature = "nvtiff")]
        {
            if path.is_null() {
                return Err(Error::InvalidArgument("dataset path is null".into()));
            }
            let path = CStr::from_ptr(path)
                .to_str()
                .map_err(|_| Error::InvalidArgument("dataset path is not UTF-8".into()))?;
            *output = Box::into_raw(Box::new(NvTiffPrepared::new(path, stream)?));
            Ok(())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_nvtiff_prepared_release(prepared: *mut NvTiffPrepared) {
    #[cfg(feature = "nvtiff")]
    release_boxed(prepared);
    #[cfg(not(feature = "nvtiff"))]
    let _ = prepared;
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_nvtiff_prepared_close_v1(
    prepared: *mut *mut NvTiffPrepared,
    error: *mut CError,
) -> u32 {
    if owner_slot_aliases_error(prepared, error) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let slot = prepared
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("prepared nvTIFF owner slot is null".into()))?;
        if slot.is_null() {
            return Ok(());
        }
        #[cfg(not(feature = "nvtiff"))]
        return Err(Error::Unsupported(
            "library was built without the nvtiff feature".into(),
        ));
        #[cfg(feature = "nvtiff")]
        {
            (**slot).close()?;
            release_boxed(*slot);
            *slot = ptr::null_mut();
            Ok(())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_decode_nvtiff_prepared(
    prepared: *const NvTiffPrepared,
    destination: *const CRaster,
    stream: usize,
    output: *mut *mut NvTiffDecode,
    error: *mut CError,
) -> u32 {
    cugeo_raster_decode_nvtiff_prepared_common(
        prepared,
        ptr::null(),
        destination,
        stream,
        output,
        error,
    )
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_decode_nvtiff_prepared_window(
    prepared: *const NvTiffPrepared,
    window: *const CWindow,
    destination: *const CRaster,
    stream: usize,
    output: *mut *mut NvTiffDecode,
    error: *mut CError,
) -> u32 {
    cugeo_raster_decode_nvtiff_prepared_common(prepared, window, destination, stream, output, error)
}

#[allow(clippy::needless_return)]
unsafe fn cugeo_raster_decode_nvtiff_prepared_common(
    prepared: *const NvTiffPrepared,
    window: *const CWindow,
    destination: *const CRaster,
    stream: usize,
    output: *mut *mut NvTiffDecode,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "output decode pointer is null".into(),
            ));
        }
        *output = ptr::null_mut();
        #[cfg(not(feature = "nvtiff"))]
        {
            let _ = (prepared, window, destination, stream);
            return Err(Error::Unsupported(
                "library was built without the nvtiff feature".into(),
            ));
        }
        #[cfg(feature = "nvtiff")]
        {
            let prepared = prepared
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("prepared nvTIFF is null".into()))?;
            let source_window = if window.is_null() {
                None
            } else {
                let window = window.as_ref().expect("checked non-null window");
                abi(window.abi_size, std::mem::size_of::<CWindow>(), "window")?;
                if window.reserved != 0 || window.width == 0 || window.height == 0 {
                    return Err(Error::InvalidArgument(
                        "decode window must be non-empty and reserved must be zero".into(),
                    ));
                }
                Some([window.x, window.y, window.width, window.height])
            };
            let destination = destination
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("destination raster is null".into()))?;
            abi(
                destination.abi_size,
                std::mem::size_of::<CRaster>(),
                "destination",
            )?;
            if let Some([_, _, width, height]) = source_window {
                if destination.width != width || destination.height != height {
                    return Err(Error::InvalidArgument(
                        "destination dimensions must match the decode window".into(),
                    ));
                }
            }
            let dtype = DataType::from_u32(destination.dtype)?;
            validate_layout(
                destination.data as usize,
                destination.extent_bytes,
                destination.width,
                destination.height,
                destination.bands,
                destination.row_stride_bytes,
                destination.pixel_stride_bytes,
                destination.band_stride_bytes,
                dtype,
            )?;
            *output = Box::into_raw(Box::new(prepared.enqueue(
                source_window,
                destination.data,
                destination.extent_bytes,
                destination.width,
                destination.height,
                destination.bands,
                destination.row_stride_bytes,
                destination.pixel_stride_bytes,
                destination.band_stride_bytes,
                destination.dtype,
                stream,
            )?));
            Ok(())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_decode_nvtiff(
    path: *const c_char,
    destination: *const CRaster,
    stream: usize,
    output: *mut *mut NvTiffDecode,
    error: *mut CError,
) -> u32 {
    cugeo_raster_decode_nvtiff_common(path, ptr::null(), destination, stream, output, error)
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_decode_nvtiff_window(
    path: *const c_char,
    window: *const CWindow,
    destination: *const CRaster,
    stream: usize,
    output: *mut *mut NvTiffDecode,
    error: *mut CError,
) -> u32 {
    cugeo_raster_decode_nvtiff_common(path, window, destination, stream, output, error)
}

#[allow(clippy::needless_return)]
unsafe fn cugeo_raster_decode_nvtiff_common(
    path: *const c_char,
    window: *const CWindow,
    destination: *const CRaster,
    stream: usize,
    output: *mut *mut NvTiffDecode,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "output decode pointer is null".into(),
            ));
        }
        *output = ptr::null_mut();
        #[cfg(not(feature = "nvtiff"))]
        {
            let _ = (path, window, destination, stream);
            return Err(Error::Unsupported(
                "library was built without the nvtiff feature".into(),
            ));
        }
        #[cfg(feature = "nvtiff")]
        {
            if path.is_null() {
                return Err(Error::InvalidArgument("dataset path is null".into()));
            }
            let path = CStr::from_ptr(path)
                .to_str()
                .map_err(|_| Error::InvalidArgument("dataset path is not UTF-8".into()))?;
            let source_window = if window.is_null() {
                None
            } else {
                let window = window.as_ref().expect("checked non-null window");
                abi(window.abi_size, std::mem::size_of::<CWindow>(), "window")?;
                if window.reserved != 0 || window.width == 0 || window.height == 0 {
                    return Err(Error::InvalidArgument(
                        "decode window must be non-empty and reserved must be zero".into(),
                    ));
                }
                Some([window.x, window.y, window.width, window.height])
            };
            let destination = destination
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("destination raster is null".into()))?;
            abi(
                destination.abi_size,
                std::mem::size_of::<CRaster>(),
                "destination",
            )?;
            if let Some([_, _, width, height]) = source_window {
                if destination.width != width || destination.height != height {
                    return Err(Error::InvalidArgument(
                        "destination dimensions must match the decode window".into(),
                    ));
                }
            }
            let dtype = DataType::from_u32(destination.dtype)?;
            validate_layout(
                destination.data as usize,
                destination.extent_bytes,
                destination.width,
                destination.height,
                destination.bands,
                destination.row_stride_bytes,
                destination.pixel_stride_bytes,
                destination.band_stride_bytes,
                dtype,
            )?;
            *output = Box::into_raw(Box::new(NvTiffDecode::enqueue(
                path,
                source_window,
                destination.data,
                destination.extent_bytes,
                destination.width,
                destination.height,
                destination.bands,
                destination.row_stride_bytes,
                destination.pixel_stride_bytes,
                destination.band_stride_bytes,
                destination.dtype,
                stream,
            )?));
            Ok(())
        }
    })
}

#[cfg(feature = "nvtiff")]
unsafe fn nvtiff_decode_mut<'a>(decode: *mut NvTiffDecode) -> Result<&'a mut NvTiffDecode> {
    decode
        .as_mut()
        .ok_or_else(|| Error::InvalidArgument("nvTIFF decode is null".into()))
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_nvtiff_decode_explain(
    decode: *const NvTiffDecode,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    call(error, || {
        #[cfg(not(feature = "nvtiff"))]
        {
            let _ = (decode, buffer, capacity, required);
            return Err(Error::Unsupported(
                "library was built without the nvtiff feature".into(),
            ));
        }
        #[cfg(feature = "nvtiff")]
        {
            let decode = decode
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("nvTIFF decode is null".into()))?;
            write_string(&decode.explain_json(), buffer, capacity, required)
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_nvtiff_decode_query(
    decode: *mut NvTiffDecode,
    complete: *mut i32,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if complete.is_null() {
            return Err(Error::InvalidArgument("complete pointer is null".into()));
        }
        #[cfg(not(feature = "nvtiff"))]
        {
            let _ = decode;
            return Err(Error::Unsupported(
                "library was built without the nvtiff feature".into(),
            ));
        }
        #[cfg(feature = "nvtiff")]
        {
            *complete = i32::from(nvtiff_decode_mut(decode)?.query()?);
            Ok(())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_nvtiff_decode_wait(
    decode: *mut NvTiffDecode,
    error: *mut CError,
) -> u32 {
    call(error, || {
        #[cfg(not(feature = "nvtiff"))]
        {
            let _ = decode;
            Err(Error::Unsupported(
                "library was built without the nvtiff feature".into(),
            ))
        }
        #[cfg(feature = "nvtiff")]
        nvtiff_decode_mut(decode)?.wait()
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_nvtiff_decode_release(decode: *mut NvTiffDecode) {
    #[cfg(feature = "nvtiff")]
    if !decode.is_null() {
        let value = &mut *decode;
        let Ok(guard) = value.context().and_then(activate_context) else {
            std::process::abort();
        };
        if value.close().is_err() || guard.restore().is_err() {
            std::process::abort();
        }
        release_boxed(decode);
    }
    #[cfg(not(feature = "nvtiff"))]
    let _ = decode;
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_nvtiff_decode_close_v1(
    decode: *mut *mut NvTiffDecode,
    error: *mut CError,
) -> u32 {
    if owner_slot_aliases_error(decode, error) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let decode = decode
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("nvTIFF decode handle pointer is null".into()))?;
        if decode.is_null() {
            return Ok(());
        }
        #[cfg(not(feature = "nvtiff"))]
        return Err(Error::Unsupported(
            "library was built without the nvtiff feature".into(),
        ));
        #[cfg(feature = "nvtiff")]
        {
            let value = &mut **decode;
            let guard = value.context().and_then(activate_context)?;
            let closed = value.close();
            let restored = guard.restore();
            match (closed, restored) {
                (_, Err(error)) => Err(error),
                (Err(error), Ok(())) => Err(error),
                (Ok(()), Ok(())) => {
                    release_boxed(*decode);
                    *decode = ptr::null_mut();
                    Ok(())
                }
            }
        }
    })
}
use super::super::*;
