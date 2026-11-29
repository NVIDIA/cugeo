// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_decode_nvimagecodec(
    path: *const c_char,
    extension_path: *const c_char,
    destination: *const CRaster,
    stream: usize,
    output: *mut *mut NvImageCodecDecode,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "output decode pointer is null".into(),
            ));
        }
        *output = ptr::null_mut();
        #[cfg(not(feature = "nvimagecodec"))]
        {
            let _ = (path, extension_path, destination, stream);
            return Err(Error::Unsupported(
                "library was built without the nvimagecodec feature".into(),
            ));
        }
        #[cfg(feature = "nvimagecodec")]
        {
            if path.is_null() {
                return Err(Error::InvalidArgument("dataset path is null".into()));
            }
            let path = CStr::from_ptr(path)
                .to_str()
                .map_err(|_| Error::InvalidArgument("dataset path is not UTF-8".into()))?;
            let extension_path = if extension_path.is_null() {
                None
            } else {
                Some(CStr::from_ptr(extension_path).to_str().map_err(|_| {
                    Error::InvalidArgument("nvImageCodec extension path is not UTF-8".into())
                })?)
            };
            let destination = destination
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("destination raster is null".into()))?;
            abi(
                destination.abi_size,
                std::mem::size_of::<CRaster>(),
                "destination",
            )?;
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
            *output = Box::into_raw(Box::new(NvImageCodecDecode::enqueue(
                path,
                extension_path,
                None,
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
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_decode_nvimagecodec_window(
    path: *const c_char,
    extension_path: *const c_char,
    window: *const CWindow,
    destination: *const CRaster,
    stream: usize,
    output: *mut *mut NvImageCodecDecode,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "output decode pointer is null".into(),
            ));
        }
        *output = ptr::null_mut();
        #[cfg(not(feature = "nvimagecodec"))]
        {
            let _ = (path, extension_path, window, destination, stream);
            return Err(Error::Unsupported(
                "library was built without the nvimagecodec feature".into(),
            ));
        }
        #[cfg(feature = "nvimagecodec")]
        {
            if path.is_null() {
                return Err(Error::InvalidArgument("dataset path is null".into()));
            }
            let path = CStr::from_ptr(path)
                .to_str()
                .map_err(|_| Error::InvalidArgument("dataset path is not UTF-8".into()))?;
            let extension_path = if extension_path.is_null() {
                None
            } else {
                Some(CStr::from_ptr(extension_path).to_str().map_err(|_| {
                    Error::InvalidArgument("nvImageCodec extension path is not UTF-8".into())
                })?)
            };
            let window = window
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("decode window is null".into()))?;
            abi(window.abi_size, std::mem::size_of::<CWindow>(), "window")?;
            if window.reserved != 0 || window.width == 0 || window.height == 0 {
                return Err(Error::InvalidArgument(
                    "decode window must be non-empty and reserved must be zero".into(),
                ));
            }
            let destination = destination
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("destination raster is null".into()))?;
            abi(
                destination.abi_size,
                std::mem::size_of::<CRaster>(),
                "destination",
            )?;
            if destination.width != window.width || destination.height != window.height {
                return Err(Error::InvalidArgument(
                    "destination dimensions must match the decode window".into(),
                ));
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
            *output = Box::into_raw(Box::new(NvImageCodecDecode::enqueue(
                path,
                extension_path,
                Some([window.x, window.y, window.width, window.height]),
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
#[cfg(feature = "nvimagecodec")]
unsafe fn nvdecode_mut<'a>(decode: *mut NvImageCodecDecode) -> Result<&'a mut NvImageCodecDecode> {
    decode
        .as_mut()
        .ok_or_else(|| Error::InvalidArgument("nvImageCodec decode is null".into()))
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_nvimagecodec_decode_explain(
    decode: *const NvImageCodecDecode,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    call(error, || {
        #[cfg(not(feature = "nvimagecodec"))]
        {
            let _ = (decode, buffer, capacity, required);
            return Err(Error::Unsupported(
                "library was built without the nvimagecodec feature".into(),
            ));
        }
        #[cfg(feature = "nvimagecodec")]
        {
            let decode = decode
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("nvImageCodec decode is null".into()))?;
            write_string(&decode.explain_json(), buffer, capacity, required)
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_nvimagecodec_decode_query(
    decode: *mut NvImageCodecDecode,
    complete: *mut i32,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if complete.is_null() {
            return Err(Error::InvalidArgument("complete pointer is null".into()));
        }
        #[cfg(not(feature = "nvimagecodec"))]
        {
            let _ = decode;
            return Err(Error::Unsupported(
                "library was built without the nvimagecodec feature".into(),
            ));
        }
        #[cfg(feature = "nvimagecodec")]
        {
            *complete = i32::from(nvdecode_mut(decode)?.query()?);
            Ok(())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_nvimagecodec_decode_wait(
    decode: *mut NvImageCodecDecode,
    error: *mut CError,
) -> u32 {
    call(error, || {
        #[cfg(not(feature = "nvimagecodec"))]
        {
            let _ = decode;
            Err(Error::Unsupported(
                "library was built without the nvimagecodec feature".into(),
            ))
        }
        #[cfg(feature = "nvimagecodec")]
        nvdecode_mut(decode)?.wait()
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_nvimagecodec_decode_release(decode: *mut NvImageCodecDecode) {
    #[cfg(feature = "nvimagecodec")]
    if !decode.is_null() {
        let value = &mut *decode;
        let Ok(guard) = activate_context(value.context()) else {
            std::process::abort();
        };
        if value.close_current().is_err() || guard.restore().is_err() {
            std::process::abort();
        }
        release_boxed(decode);
    }
    #[cfg(not(feature = "nvimagecodec"))]
    let _ = decode;
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_nvimagecodec_decode_close_v1(
    decode: *mut *mut NvImageCodecDecode,
    error: *mut CError,
) -> u32 {
    if owner_slot_aliases_error(decode, error) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let decode = decode.as_mut().ok_or_else(|| {
            Error::InvalidArgument("nvImageCodec decode handle pointer is null".into())
        })?;
        if decode.is_null() {
            return Ok(());
        }
        #[cfg(not(feature = "nvimagecodec"))]
        return Err(Error::Unsupported(
            "library was built without the nvimagecodec feature".into(),
        ));
        #[cfg(feature = "nvimagecodec")]
        {
            let value = &mut **decode;
            let guard = activate_context(value.context())?;
            let closed = value.close_current();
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
