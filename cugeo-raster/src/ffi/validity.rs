// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[cfg(feature = "cuda")]
extern "C" {
    fn cugeo_raster_cuda_convert_validity(io: *const CValidityIo) -> c_int;
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_validity_convert(
    io: *const CValidityIo,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let io = *io
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("validity IO is null".into()))?;
        abi(
            io.abi_size,
            std::mem::size_of::<CValidityIo>(),
            "validity IO",
        )?;
        if io.reserved != 0 || io.direction > 1 {
            return Err(Error::InvalidArgument(
                "invalid validity direction or reserved field".into(),
            ));
        }
        let residency = raster_residency(io.residency, "validity")?;
        if io.width == 0 || io.height == 0 || io.row_stride_bytes == 0 || io.pixel_stride_bytes == 0
        {
            return Err(Error::InvalidArgument(
                "validity dimensions and strides must be positive".into(),
            ));
        }
        let pixels = io
            .width
            .checked_mul(io.height)
            .ok_or_else(|| Error::Buffer("validity pixels overflow".into()))?;
        let row_bytes = (io.width - 1)
            .checked_mul(io.pixel_stride_bytes)
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| Error::Buffer("validity row extent overflows".into()))?;
        let required = (io.height - 1)
            .checked_mul(io.row_stride_bytes)
            .and_then(|n| n.checked_add(row_bytes))
            .ok_or_else(|| Error::Buffer("validity extent overflows".into()))?;
        if io.booleans.is_null()
            || io.bitmap.is_null()
            || io.extent_bytes < required
            || io.bitmap_bytes < pixels.div_ceil(8)
        {
            return Err(Error::Buffer("validity buffer is null or too small".into()));
        }
        for (pointer, extent) in [(io.booleans, io.extent_bytes), (io.bitmap, io.bitmap_bytes)] {
            (pointer as usize)
                .checked_add(extent)
                .ok_or_else(|| Error::Buffer("validity address extent overflows".into()))?;
        }
        if residency != Residency::CudaDevice {
            if io.cuda_context != 0 || io.stream != 0 {
                return Err(Error::InvalidArgument(
                    "host validity context and stream must be zero".into(),
                ));
            }
            for byte in 0..pixels.div_ceil(8) {
                let mut bits = if io.direction == 0 && pixels - byte * 8 >= 8 {
                    0
                } else {
                    *io.bitmap.add(byte)
                };
                for lane in 0..8.min(pixels - byte * 8) {
                    let index = byte * 8 + lane;
                    let value = io.booleans.add(
                        (index / io.width) * io.row_stride_bytes
                            + (index % io.width) * io.pixel_stride_bytes,
                    );
                    let mask = 1 << lane;
                    if io.direction == 0 {
                        bits = if *value != 0 {
                            bits | mask
                        } else {
                            bits & !mask
                        };
                    } else {
                        *value = u8::from(bits & mask != 0);
                    }
                }
                if io.direction == 0 {
                    *io.bitmap.add(byte) = bits;
                }
            }
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        {
            crate::cuda::require_stream(io.cuda_context, io.stream)?;
            crate::cuda::require_device_buffer(io.cuda_context, io.booleans as usize, required)?;
            crate::cuda::require_device_buffer(
                io.cuda_context,
                io.bitmap as usize,
                pixels.div_ceil(8),
            )?;
            crate::cuda::check(
                cugeo_raster_cuda_convert_validity(&io),
                "convert CUDA validity",
            )
        }
        #[cfg(not(feature = "cuda"))]
        Err(Error::CudaUnavailable(
            "library was built without the cuda feature".into(),
        ))
    })
}
