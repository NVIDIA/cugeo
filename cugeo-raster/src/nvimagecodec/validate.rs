// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn validate_batch_base(base: &ImageInfo) -> Result<()> {
    if base.index() != 0 || base.role() != ImageRole::Base {
        return Err(Error::Unsupported(
            "nvImageCodec batch supports only native dataset image 0/base IFD".into(),
        ));
    }
    if base.width() > u32::MAX as usize || base.height() > u32::MAX as usize {
        return Err(Error::Unsupported(
            "nvImageCodec base-image dimensions exceed uint32_t".into(),
        ));
    }
    if base.sample_type() != SampleType::U16
        || base.bands() != 3
        || base.bits_per_sample() != [16, 16, 16]
        || base
            .sample_formats()
            .iter()
            .any(|format| *format != SampleFormat::UnsignedInteger)
    {
        return Err(Error::Unsupported(
            "nvImageCodec batch is qualified only for homogeneous UInt16 C3 base imagery".into(),
        ));
    }
    if base.planar_configuration() != PlanarConfiguration::Contiguous {
        return Err(Error::Unsupported(
            "nvImageCodec batch requires contiguous source samples without conversion".into(),
        ));
    }
    Ok(())
}

fn validate_batch_request(
    base: &ImageInfo,
    request: &mut NvImageCodecBatchRequest<'_>,
    index: usize,
) -> Result<NativeBatchRequest> {
    let [x, y, width, height] = request.window.as_array();
    if x > c_int::MAX as usize || y > c_int::MAX as usize {
        return Err(Error::InvalidArgument(format!(
            "nvImageCodec batch request {index} origin exceeds int32_t"
        )));
    }
    if width == 0 || height == 0 || width > c_int::MAX as usize || height > c_int::MAX as usize {
        return Err(Error::InvalidArgument(format!(
            "nvImageCodec batch request {index} dimensions are empty or exceed int32_t"
        )));
    }
    if x > base.width()
        || y > base.height()
        || width > base.width() - x
        || height > base.height() - y
        || x.checked_add(width)
            .is_none_or(|end| end > c_int::MAX as usize)
        || y.checked_add(height)
            .is_none_or(|end| end > c_int::MAX as usize)
    {
        return Err(Error::InvalidArgument(format!(
            "nvImageCodec batch request {index} window is outside the native base image or codec range"
        )));
    }
    let destination = &mut request.destination;
    if destination.residency() != Residency::CudaDevice {
        return Err(Error::Buffer(format!(
            "nvImageCodec batch request {index} destination is not declared CUDA device memory"
        )));
    }
    if destination.width() != width
        || destination.height() != height
        || destination.bands() != 3
        || destination.dtype() != DataType::U16
    {
        return Err(Error::InvalidArgument(format!(
            "nvImageCodec batch request {index} destination shape/dtype does not match its UInt16 C3 window"
        )));
    }
    if !matches!(
        destination.layout(),
        Layout::TightlyPackedBip | Layout::PitchedBip
    ) {
        return Err(Error::Unsupported(format!(
            "nvImageCodec batch request {index} destination is not pitched BIP"
        )));
    }
    Ok(NativeBatchRequest {
        source_x: x,
        source_y: y,
        source_width: width,
        source_height: height,
        destination: destination.as_mut_ptr().cast(),
        destination_extent: destination.extent_bytes(),
        width: destination.width(),
        height: destination.height(),
        bands: destination.bands(),
        row_stride: destination.row_stride_bytes(),
        pixel_stride: destination.pixel_stride_bytes(),
        band_stride: destination.band_stride_bytes(),
        dtype: destination.dtype() as u32,
    })
}
