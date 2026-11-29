// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[allow(clippy::too_many_arguments)]
fn validate_scalar_request(
    base: &ImageInfo,
    window: Option<[usize; 4]>,
    destination: *mut c_void,
    extent: usize,
    width: usize,
    height: usize,
    bands: usize,
    row_stride: usize,
    pixel_stride: usize,
    band_stride: usize,
    dtype: u32,
) -> Result<()> {
    let source_dtype = base
        .legacy_dtype()
        .ok_or_else(|| Error::Unsupported("nvTIFF source sample type is unqualified".into()))?;
    let [x, y, w, h] = window.unwrap_or([0, 0, 0, 0]);
    let region = w != 0 || h != 0;
    let (w, h) = if region {
        (w, h)
    } else {
        (base.width(), base.height())
    };
    let invalid =
        || Error::InvalidArgument("destination layout or source window does not match TIFF".into());
    if destination.is_null()
        || width == 0
        || height == 0
        || bands != base.bands()
        || dtype != source_dtype as u32
        || width != w
        || height != h
        || x > i32::MAX as usize
        || y > i32::MAX as usize
        || x > base.width()
        || y > base.height()
        || w > base.width() - x
        || h > base.height() - y
        || w > u32::MAX as usize
        || h > u32::MAX as usize
    {
        return Err(invalid());
    }
    crate::raster::validate_mut_layout(
        destination as usize,
        extent,
        width,
        height,
        bands,
        row_stride,
        pixel_stride,
        band_stride,
        source_dtype,
    )?;
    if !crate::raster::is_pitched_bip(
        width,
        bands,
        row_stride,
        pixel_stride,
        band_stride,
        source_dtype.size(),
    ) {
        return Err(Error::Unsupported(
            "nvTIFF destination requires packed components and pitched BIP storage".into(),
        ));
    }
    let required = required_extent_bytes(
        width,
        height,
        bands,
        row_stride,
        pixel_stride,
        band_stride,
        source_dtype,
    )
    .map_err(|_| invalid())?;
    if required > extent || (destination as usize).checked_add(required).is_none() {
        return Err(invalid());
    }
    Ok(())
}

fn native_sample_formats(base: &ImageInfo) -> Result<Vec<u32>> {
    if base.bits_per_sample().len() != base.bands()
        || base.raw_sample_formats().len() != base.bands()
    {
        return Err(Error::Internal(
            "native TIFF base-image sample metadata is incomplete".into(),
        ));
    }
    Ok(base
        .raw_sample_formats()
        .iter()
        .copied()
        .map(u32::from)
        .collect())
}

pub(crate) fn validate_qualified_nvtiff_dataset(info: &DatasetInfo) -> Result<()> {
    if info.container() != ContainerFormat::ClassicTiff {
        return Err(Error::Unsupported(
            "direct nvTIFF is qualified only for classic TIFF; BigTIFF remains unqualified".into(),
        ));
    }
    if info.byte_order() != ByteOrder::Little {
        return Err(Error::Unsupported(
            "direct nvTIFF is qualified only for little-endian TIFF".into(),
        ));
    }
    let base = info
        .image(0)
        .ok_or_else(|| Error::Unsupported("nvTIFF requires a native TIFF base image".into()))?;
    if base.block_layout() == BlockLayout::Tiles {
        validate_tiled_c1_deflate_predictor2_base(base)
    } else {
        validate_batch_base(base)
    }
}

fn validate_tiled_c1_deflate_predictor2_base(base: &ImageInfo) -> Result<()> {
    if base.index() != 0 || base.role() != ImageRole::Base {
        return Err(Error::Unsupported(
            "direct nvTIFF supports only native dataset image 0/base IFD".into(),
        ));
    }
    if base.width() > u32::MAX as usize || base.height() > u32::MAX as usize {
        return Err(Error::Unsupported(
            "nvTIFF base-image dimensions exceed uint32_t".into(),
        ));
    }
    let tile_width = base.tile_width().unwrap_or(0);
    let tile_height = base.tile_height().unwrap_or(0);
    if tile_width == 0 || tile_height == 0 || tile_width % 16 != 0 || tile_height % 16 != 0 {
        return Err(Error::Unsupported(format!(
            "direct nvTIFF tiled decode requires nonzero tile dimensions that are multiples of 16; found {tile_width}x{tile_height}"
        )));
    }
    if base.sample_type() != SampleType::U16
        || base.bands() != 1
        || base.bits_per_sample() != [16]
        || base.sample_formats() != [SampleFormat::UnsignedInteger]
        || !base.extra_samples().is_empty()
        || base.photometric() != PhotometricInterpretation::BlackIsZero
    {
        return Err(Error::Unsupported(
            "direct nvTIFF tiled decode is qualified only for BlackIsZero UInt16 C1 without extra samples".into(),
        ));
    }
    if base.planar_configuration() != PlanarConfiguration::Contiguous {
        return Err(Error::Unsupported(
            "direct nvTIFF requires contiguous source samples without layout conversion".into(),
        ));
    }
    if base.compression() != Compression::Deflate || base.predictor() != 2 {
        return Err(Error::Unsupported(format!(
            "direct nvTIFF tiled compression/predictor cell is unqualified: compression={}, predictor={}",
            base.compression().name(),
            base.predictor()
        )));
    }
    if base.orientation() != 1 {
        return Err(Error::Unsupported(
            "direct nvTIFF orientation handling is unqualified; orientation must be 1".into(),
        ));
    }
    Ok(())
}

fn validate_batch_base(base: &ImageInfo) -> Result<()> {
    if base.index() != 0 || base.role() != ImageRole::Base {
        return Err(Error::Unsupported(
            "nvTIFF batch supports only native dataset image 0/base IFD".into(),
        ));
    }
    if base.width() > u32::MAX as usize || base.height() > u32::MAX as usize {
        return Err(Error::Unsupported(
            "nvTIFF base-image dimensions exceed uint32_t".into(),
        ));
    }
    if base.block_layout() != BlockLayout::Strips {
        return Err(Error::Unsupported(
            "direct nvTIFF batch and pool execution remain unqualified for tiled images".into(),
        ));
    }
    if !matches!(
        (base.sample_type(), base.bits_per_sample()),
        (SampleType::U8, [8, 8, 8]) | (SampleType::U16, [16, 16, 16])
    ) || base.bands() != 3
        || (base.sample_type() == SampleType::U8
            && (base.photometric() != PhotometricInterpretation::Rgb
                || !base.extra_samples().is_empty()))
        || base
            .sample_formats()
            .iter()
            .any(|format| *format != SampleFormat::UnsignedInteger)
    {
        return Err(Error::Unsupported(
            "nvTIFF batch is qualified only for homogeneous UInt8 or UInt16 C3 base imagery".into(),
        ));
    }
    if base.planar_configuration() != PlanarConfiguration::Contiguous {
        return Err(Error::Unsupported(
            "nvTIFF batch requires contiguous source samples without layout conversion".into(),
        ));
    }
    if base.compression() != Compression::None || base.predictor() != 1 {
        return Err(Error::Unsupported(format!(
            "direct nvTIFF compression/predictor cell is unqualified: compression={}, predictor={}",
            base.compression().name(),
            base.predictor()
        )));
    }
    if base.orientation() != 1 {
        return Err(Error::Unsupported(
            "direct nvTIFF orientation handling is unqualified; orientation must be 1".into(),
        ));
    }
    Ok(())
}

fn validate_batch_specification(
    base: &ImageInfo,
    specification: DeviceReadRequestSpec,
    index: usize,
) -> Result<()> {
    if specification.image_index() != 0 {
        return Err(Error::Unsupported(format!(
            "nvTIFF batch request {index} selects image {}; only image 0/base IFD is supported",
            specification.image_index()
        )));
    }
    let [x, y, width, height] = specification.window().as_array();
    if x > i32::MAX as usize || y > i32::MAX as usize {
        return Err(Error::InvalidArgument(format!(
            "nvTIFF batch request {index} origin exceeds int32_t"
        )));
    }
    if width > u32::MAX as usize || height > u32::MAX as usize {
        return Err(Error::InvalidArgument(format!(
            "nvTIFF batch request {index} dimensions exceed uint32_t"
        )));
    }
    if x > base.width()
        || y > base.height()
        || width > base.width() - x
        || height > base.height() - y
    {
        return Err(Error::InvalidArgument(format!(
            "nvTIFF batch request {index} window is outside the native base image"
        )));
    }
    let destination = specification.destination();
    if destination.residency() != Residency::CudaDevice {
        return Err(Error::Buffer(format!(
            "nvTIFF batch request {index} destination is not declared CUDA device memory"
        )));
    }
    if destination.width() != width
        || destination.height() != height
        || destination.bands() != 3
        || Some(destination.dtype()) != base.legacy_dtype()
    {
        return Err(Error::InvalidArgument(format!(
            "nvTIFF batch request {index} destination shape/dtype does not match its source-typed C3 window"
        )));
    }
    if !matches!(
        destination.layout(),
        Layout::TightlyPackedBip | Layout::PitchedBip
    ) {
        return Err(Error::Unsupported(format!(
            "nvTIFF batch request {index} destination is not pitched BIP"
        )));
    }
    Ok(())
}

fn validate_batch_request(
    base: &ImageInfo,
    request: &mut NvTiffBatchRequest<'_>,
    index: usize,
) -> Result<NativeBatchRequest> {
    let specification = request.specification();
    validate_batch_specification(base, specification, index)?;
    let [x, y, width, height] = request.window.as_array();
    let destination = &mut request.destination;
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

fn validate_qualified_nvtiff_source(view: &NvTiffSourceView) -> Result<()> {
    let storage = view.storage()?;
    let dataset = storage.dataset_info();
    let image = view.info()?;
    if dataset.container() != ContainerFormat::ClassicTiff
        || dataset.byte_order() != ByteOrder::Little
    {
        return Err(Error::Unsupported(
            "nvTIFF selected source requires little-endian classic TIFF".into(),
        ));
    }
    if view.is_mask() && storage.batch_image(view.image_index())?.fill_order != 1 {
        return Err(Error::Unsupported(
            "noncanonical byte-mask TIFF bit order is unqualified".into(),
        ));
    }
    let dtype = image.legacy_dtype().ok_or_else(|| {
        Error::Unsupported("nvTIFF selected source sample type is unqualified".into())
    })?;
    let format = if dtype == DataType::F32 {
        SampleFormat::IeeeFloatingPoint
    } else {
        SampleFormat::UnsignedInteger
    };
    if image.width() > u32::MAX as usize
        || image.height() > u32::MAX as usize
        || image.bands() == 0
        || image.bands() > 4
        || image
            .bits_per_sample()
            .iter()
            .any(|v| usize::from(*v) != dtype.size() * 8)
        || image.sample_formats().iter().any(|v| *v != format)
        || image.planar_configuration() != PlanarConfiguration::Contiguous
        || !matches!(
            image.photometric(),
            PhotometricInterpretation::BlackIsZero | PhotometricInterpretation::Rgb
        )
        || image.orientation() != 1
        || !matches!(image.raw_compression(), 1 | 5 | 8 | 32946)
        || !matches!(image.predictor(), 1 | 2)
        || (dtype == DataType::F32 && image.predictor() != 1)
        || (image.raw_compression() == 1 && image.predictor() != 1)
        || (view.is_mask() && dtype != DataType::U8)
        || (!view.is_mask() && !matches!(image.role(), ImageRole::Base | ImageRole::Overview))
    {
        return Err(Error::Unsupported(
            "nvTIFF selected image or external byte-mask profile is unqualified".into(),
        ));
    }
    if image.block_layout() == BlockLayout::Tiles {
        let (width, height) = (
            image.tile_width().unwrap_or(0),
            image.tile_height().unwrap_or(0),
        );
        if width == 0 || height == 0 || width % 16 != 0 || height % 16 != 0 {
            return Err(Error::Unsupported(
                "nvTIFF selected tile dimensions must be multiples of 16".into(),
            ));
        }
    }
    native_sample_formats(image)?;
    view.ifd_offset()?;
    Ok(())
}
