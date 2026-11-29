// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(feature = "cuda")]
fn validate_cuda_output(
    ortho: &OrthorectifyPlan,
    output: &OrthorectifyCudaFileOutput<'_>,
    destination_validity: Option<&[u8]>,
    status: &[PixelStatus],
) -> Result<()> {
    let options = ortho.options();
    let destination = options.destination();
    if (output.width, output.height, output.bands, output.dtype)
        != (
            destination.width(),
            destination.height(),
            options.bands(),
            options.dtype(),
        )
    {
        return Err(Error::InvalidArgument(
            "CUDA file output does not match the orthorectification plan".into(),
        ));
    }
    let pixels = destination
        .width()
        .checked_mul(destination.height())
        .ok_or_else(|| Error::ResourceLimit("CUDA output pixel count overflows size_t".into()))?;
    if status.len() < pixels {
        return Err(Error::Buffer(
            "CUDA file output status buffer is too small".into(),
        ));
    }
    if destination_validity.is_some_and(|bits| bits.len() < pixels.div_ceil(8)) {
        return Err(Error::Buffer(
            "CUDA file output validity bitmap is too small".into(),
        ));
    }
    Ok(())
}

fn source_is_native_endian(source: &RasterSource, sample_type: NativeSampleType) -> bool {
    sample_type == NativeSampleType::U8
        || (source.info().byte_order == "little" && cfg!(target_endian = "little"))
        || (source.info().byte_order == "big" && cfg!(target_endian = "big"))
}

fn byte_order_conversion(source: &RasterSource, sample_type: NativeSampleType) -> &'static str {
    if source_is_native_endian(source, sample_type) {
        "none"
    } else {
        "lossless scalar byte-order normalization to host order"
    }
}

fn terrain_conversion(source: &RasterSource, sample_type: NativeSampleType) -> [&'static str; 2] {
    let byte_order = byte_order_conversion(source, sample_type);
    [
        byte_order,
        "; terrain scale/offset and native-to-binary64 conversion occur only in TerrainView",
    ]
}

#[cfg(feature = "cuda")]
fn cuda_terrain_conversion(
    source: &RasterSource,
    sample_type: NativeSampleType,
) -> [&'static str; 2] {
    let byte_order = byte_order_conversion(source, sample_type);
    [
        byte_order,
        "; terrain scale/offset and native-to-binary64 conversion occur in CUDA terrain sampling",
    ]
}

fn file_window_receipt(
    source: &RasterSource,
    image_index: usize,
    window: PixelWindow,
    decoded_bytes: usize,
    conversion: &[&str],
    elapsed_ns: u64,
    leases: &mut Option<crate::MemoryAdmissionLease>,
) -> Result<FileWindowReceipt> {
    let image = source_image(source, image_index, "receipt")?;
    let sample_type = image.sample_type.ok_or_else(|| {
        Error::Unsupported(format!(
            "native TIFF receipt has unsupported bits={:?}, sample_format={:?}",
            image.bits_per_sample, image.sample_format
        ))
    })?;
    let (selected_blocks, selected_bytes, _) = selected_storage(image, window)?;
    let temporary_bytes = source.native_window_temporary_bytes(image_index, window)?;
    Ok(FileWindowReceipt {
        path: diagnostic_path(source.path(), leases)?,
        parser: "native-tiff",
        storage: "file-pread",
        image_index,
        ifd_offset: image.ifd_offset,
        ifd_role: if image.is_mask() {
            "mask"
        } else if image.is_reduced_resolution() {
            "overview"
        } else {
            "base"
        },
        window,
        selected_blocks,
        selected_bytes,
        sample_type,
        decoded_bytes,
        temporary_bytes,
        decoder_internal_bytes: Some(temporary_bytes),
        decoder: "native-tiff-uncompressed",
        decoded_residency: "host",
        source_byte_order: source.info().byte_order,
        decoded_byte_order: "host-native",
        decoded_layout: "packed-interleaved-positive-stride",
        conversion: diagnostic_text(conversion, leases)?,
        host_to_device_bytes: 0,
        device_to_host_bytes: 0,
        exact_window_is_full_image: window.x == 0
            && window.y == 0
            && window.width == image.width
            && window.height == image.height,
        elapsed_ns,
    })
}

#[cfg(all(feature = "cuda", feature = "nvtiff"))]
fn device_file_window_receipt(
    source: &RasterSource,
    image_index: usize,
    window: PixelWindow,
    decoded_bytes: usize,
    decoded_layout: Layout,
    elapsed_ns: u64,
    leases: &mut Option<crate::MemoryAdmissionLease>,
) -> Result<FileWindowReceipt> {
    let image = source_image(source, image_index, "device receipt")?;
    let sample_type = image.sample_type.ok_or_else(|| {
        Error::Unsupported(format!(
            "nvTIFF receipt has unsupported bits={:?}, sample_format={:?}",
            image.bits_per_sample, image.sample_format
        ))
    })?;
    let (selected_blocks, selected_bytes, _) = selected_storage(image, window)?;
    Ok(FileWindowReceipt {
        path: diagnostic_path(source.path(), leases)?,
        parser: "native-tiff-metadata+nvtiff-container",
        storage: "nvtiff-file-io",
        image_index,
        ifd_offset: image.ifd_offset,
        ifd_role: if image.is_mask() {
            "mask"
        } else if image.is_reduced_resolution() {
            "overview"
        } else {
            "base"
        },
        window,
        selected_blocks,
        selected_bytes,
        sample_type,
        decoded_bytes,
        temporary_bytes: 0,
        decoder_internal_bytes: None,
        decoder: "prepared-nvtiff-roi",
        decoded_residency: "device",
        source_byte_order: source.info().byte_order,
        decoded_byte_order: "device-native",
        decoded_layout: decoded_layout.as_str(),
        conversion: diagnostic_text(&["none"], leases)?,
        host_to_device_bytes: 0,
        device_to_host_bytes: 0,
        exact_window_is_full_image: window.x == 0
            && window.y == 0
            && window.width == image.width
            && window.height == image.height,
        elapsed_ns,
    })
}

fn selected_storage(image: &ImageInfo, window: PixelWindow) -> Result<(usize, u64, usize)> {
    let block_width = image.tile_width.unwrap_or(image.width);
    let block_height = image
        .tile_height
        .or(image.rows_per_strip)
        .unwrap_or(image.height)
        .min(image.height);
    if block_width == 0 || block_height == 0 {
        return Err(Error::Io("TIFF block dimensions are zero".into()));
    }
    let blocks_across = image.width.div_ceil(block_width);
    let blocks_down = image.height.div_ceil(block_height);
    let blocks_per_plane = blocks_across
        .checked_mul(blocks_down)
        .ok_or_else(|| Error::Io("TIFF block grid overflows size_t".into()))?;
    let planes = if image.planar_configuration == 2 {
        image.bands
    } else {
        1
    };
    let block_x0 = window.x / block_width;
    let block_y0 = window.y / block_height;
    let block_x1 = (window.x + window.width - 1) / block_width;
    let block_y1 = (window.y + window.height - 1) / block_height;
    let selected = (block_x1 - block_x0 + 1)
        .checked_mul(block_y1 - block_y0 + 1)
        .and_then(|value| value.checked_mul(planes))
        .ok_or_else(|| Error::Io("selected TIFF block count overflows size_t".into()))?;
    let mut bytes = 0u64;
    let mut maximum_block_bytes = 0u64;
    for plane in 0..planes {
        for block_y in block_y0..=block_y1 {
            for block_x in block_x0..=block_x1 {
                let index = plane * blocks_per_plane + block_y * blocks_across + block_x;
                let block_bytes = *image.chunk_byte_counts.get(index).ok_or_else(|| {
                    Error::Io("TIFF selected block is missing a byte count".into())
                })?;
                bytes = bytes
                    .checked_add(block_bytes)
                    .ok_or_else(|| Error::Io("selected TIFF bytes overflow u64".into()))?;
                maximum_block_bytes = maximum_block_bytes.max(block_bytes);
            }
        }
    }
    let maximum_block_bytes = usize::try_from(maximum_block_bytes)
        .map_err(|_| Error::Unsupported("TIFF block byte count exceeds size_t".into()))?;
    Ok((selected, bytes, maximum_block_bytes))
}

fn update_allocation_totals(
    receipt: &mut OrthorectifyFileReceipt,
    buffers: &OrthorectifyHostBuffers,
) {
    receipt.allocation_growths = buffers.allocation_growths;
    receipt.capacity_releases = buffers.capacity_releases;
}

fn decoded_bytes(width: usize, height: usize, bands: usize, element: usize) -> Result<usize> {
    width
        .checked_mul(height)
        .and_then(|value| value.checked_mul(bands))
        .and_then(|value| value.checked_mul(element))
        .ok_or_else(|| Error::ResourceLimit("decoded raster bytes overflow size_t".into()))
}
