// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

pub(in crate::ffi) unsafe fn validate_versioned_output<T, F>(
    output: *const T,
    name: &str,
    reserved_zero: F,
) -> Result<()>
where
    F: FnOnce(&T) -> bool,
{
    let output = output
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument(format!("{name} output is null")))?;
    abi(
        ptr::read(ptr::from_ref(output).cast::<u32>()),
        std::mem::size_of::<T>(),
        name,
    )?;
    if ptr::read(ptr::from_ref(output).cast::<u32>().add(1)) != 0 {
        return Err(Error::InvalidArgument(format!("{name}.flags must be zero")));
    }
    if !reserved_zero(output) {
        return Err(Error::InvalidArgument(format!(
            "{name}.reserved fields must be zero"
        )));
    }
    Ok(())
}

pub(in crate::ffi) unsafe fn initialize_count_output(required: *mut usize) {
    if let Some(required) = required.as_mut() {
        *required = 0;
    }
}

pub(in crate::ffi) unsafe fn initialize_query_buffer<T>(buffer: *mut T, capacity: usize) {
    if !buffer.is_null() && capacity != 0 {
        ptr::write_bytes(buffer, 0, capacity);
    }
}

pub(in crate::ffi) unsafe fn copy_query_slice<T: Copy>(
    values: &[T],
    buffer: *mut T,
    capacity: usize,
    required: *mut usize,
    name: &str,
) -> Result<()> {
    if required.is_null() {
        return Err(Error::InvalidArgument(format!(
            "{name} required-count pointer is null"
        )));
    }
    *required = values.len();
    if buffer.is_null() {
        return if capacity == 0 {
            Ok(())
        } else {
            Err(Error::InvalidArgument(format!(
                "{name} buffer is null with nonzero capacity"
            )))
        };
    }
    if capacity < values.len() {
        return Err(Error::Buffer(format!(
            "{name} buffer needs {} elements",
            values.len()
        )));
    }
    ptr::copy_nonoverlapping(values.as_ptr(), buffer, values.len());
    Ok(())
}

pub(in crate::ffi) fn native_sample_type(sample_type: SampleType) -> u32 {
    match sample_type {
        SampleType::U8 => C_SAMPLE_UINT8,
        SampleType::U16 => C_SAMPLE_UINT16,
        SampleType::I16 => C_SAMPLE_INT16,
        SampleType::I32 => C_SAMPLE_INT32,
        SampleType::F32 => C_SAMPLE_FLOAT32,
        SampleType::F64 => C_SAMPLE_FLOAT64,
        SampleType::Unsupported => C_SAMPLE_UNSUPPORTED,
    }
}

pub(in crate::ffi) fn compression(compression: IoCompression) -> u32 {
    match compression {
        IoCompression::None => C_COMPRESSION_NONE,
        IoCompression::Lzw => C_COMPRESSION_LZW,
        IoCompression::Jpeg => C_COMPRESSION_JPEG,
        IoCompression::Deflate => C_COMPRESSION_DEFLATE,
        IoCompression::Jpeg2000 => C_COMPRESSION_JPEG2000,
        IoCompression::Zstd => C_COMPRESSION_ZSTD,
        IoCompression::Other(_) => C_COMPRESSION_OTHER,
    }
}

pub(in crate::ffi) fn photometric(photometric: PhotometricInterpretation) -> u32 {
    match photometric.tiff_value() {
        0 => C_PHOTOMETRIC_WHITE_IS_ZERO,
        1 => C_PHOTOMETRIC_BLACK_IS_ZERO,
        2 => C_PHOTOMETRIC_RGB,
        3 => C_PHOTOMETRIC_PALETTE,
        4 => C_PHOTOMETRIC_MASK,
        5 => C_PHOTOMETRIC_SEPARATED,
        6 => C_PHOTOMETRIC_YCBCR,
        8 => C_PHOTOMETRIC_CIELAB,
        9 => C_PHOTOMETRIC_ICCLAB,
        10 => C_PHOTOMETRIC_ITULAB,
        32803 => C_PHOTOMETRIC_CFA,
        32844 => C_PHOTOMETRIC_LOGL,
        32845 => C_PHOTOMETRIC_LOGLUV,
        _ => C_PHOTOMETRIC_OTHER,
    }
}

pub(in crate::ffi) fn planar_configuration(value: PlanarConfiguration) -> u32 {
    match value {
        PlanarConfiguration::Contiguous => C_PLANAR_CONTIGUOUS,
        PlanarConfiguration::Separate => C_PLANAR_SEPARATE,
        PlanarConfiguration::Other(_) => C_PLANAR_OTHER,
    }
}

pub(in crate::ffi) fn image_role(role: ImageRole) -> u32 {
    match role {
        ImageRole::Base => C_IMAGE_ROLE_BASE,
        ImageRole::Overview => C_IMAGE_ROLE_OVERVIEW,
        ImageRole::Mask => C_IMAGE_ROLE_MASK,
        ImageRole::Image => C_IMAGE_ROLE_IMAGE,
    }
}

pub(in crate::ffi) unsafe fn c_window(window: *const CWindow) -> Result<[usize; 4]> {
    let window = window
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("source window is null".into()))?;
    abi(window.abi_size, std::mem::size_of::<CWindow>(), "window")?;
    if window.reserved != 0 {
        return Err(Error::InvalidArgument(
            "window.reserved must be zero".into(),
        ));
    }
    Ok([window.x, window.y, window.width, window.height])
}

pub(in crate::ffi) fn c_window_value(window: &CWindow, name: &str) -> Result<DatasetWindow> {
    abi(window.abi_size, std::mem::size_of::<CWindow>(), name)?;
    if window.reserved != 0 {
        return Err(Error::InvalidArgument(format!(
            "{name}.reserved must be zero"
        )));
    }
    DatasetWindow::new(window.x, window.y, window.width, window.height)
}

pub(in crate::ffi) fn checked_ffi_count<T>(count: u64, name: &str) -> Result<usize> {
    let count = usize::try_from(count)
        .map_err(|_| Error::InvalidArgument(format!("{name} exceeds size_t")))?;
    let bytes = count
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| Error::Buffer(format!("{name} byte extent overflows size_t")))?;
    if bytes > isize::MAX as usize {
        return Err(Error::Buffer(format!(
            "{name} byte extent exceeds the maximum C array size"
        )));
    }
    Ok(count)
}

pub(in crate::ffi) unsafe fn ffi_input_slice<'a, T>(
    values: *const T,
    count: usize,
    name: &str,
) -> Result<&'a [T]> {
    if count == 0 {
        return Ok(&[]);
    }
    if values.is_null() {
        return Err(Error::InvalidArgument(format!(
            "{name} is null with nonzero count"
        )));
    }
    Ok(slice::from_raw_parts(values, count))
}

pub(in crate::ffi) fn checked_image_index(image_index: u64) -> Result<usize> {
    usize::try_from(image_index)
        .map_err(|_| Error::InvalidArgument("image index exceeds size_t".into()))
}

pub(in crate::ffi) fn native_image(
    source: &crate::RasterSource,
    image_index: u64,
) -> Result<&TypedImageInfo> {
    let image_index = checked_image_index(image_index)?;
    source
        .dataset_info()
        .image(image_index)
        .ok_or_else(|| Error::InvalidArgument(format!("image index {image_index} is out of range")))
}

pub(in crate::ffi) fn block_layout(layout: BlockLayout) -> u32 {
    match layout {
        BlockLayout::Strips => C_BLOCK_STRIPS,
        BlockLayout::Tiles => C_BLOCK_TILES,
    }
}

pub(in crate::ffi) fn c_backend(backend: IoBackend) -> u32 {
    match backend {
        IoBackend::Unavailable => C_IO_BACKEND_UNAVAILABLE,
        IoBackend::NativeTiff => C_IO_BACKEND_NATIVE_TIFF,
        IoBackend::NvTiff => C_IO_BACKEND_NVTIFF,
        IoBackend::NvImageCodec => C_IO_BACKEND_NVIMAGECODEC,
    }
}

pub(in crate::ffi) fn c_backend_policy(policy: IoBackendPolicy) -> u32 {
    match policy {
        IoBackendPolicy::Auto => C_READ_BACKEND_AUTO,
        IoBackendPolicy::NativeTiff => C_READ_BACKEND_NATIVE_TIFF,
    }
}

pub(in crate::ffi) fn c_read_status(status: ReadStatus) -> u32 {
    match status {
        ReadStatus::Pending => C_READ_PENDING,
        ReadStatus::Completed => C_READ_COMPLETED,
        ReadStatus::Cancelled => C_READ_CANCELLED,
        ReadStatus::Failed => C_READ_FAILED,
    }
}

pub(in crate::ffi) fn c_read_batch_completion(completion: ReadBatchCompletion) -> u32 {
    match completion {
        ReadBatchCompletion::Complete => C_READ_BATCH_COMPLETE,
        ReadBatchCompletion::Cancelled => C_READ_BATCH_CANCELLED,
        ReadBatchCompletion::Failed => C_READ_BATCH_FAILED,
    }
}

pub(in crate::ffi) fn c_read_batch_memory_resource(resource: ReadBatchMemoryResource) -> u32 {
    match resource {
        ReadBatchMemoryResource::RustGlobalAllocator => C_READ_BATCH_MEMORY_RUST_GLOBAL_ALLOCATOR,
        ReadBatchMemoryResource::SystemThreadStack => C_READ_BATCH_MEMORY_SYSTEM_THREAD_STACK,
    }
}

pub(in crate::ffi) fn c_residency(residency: Residency) -> u32 {
    match residency {
        Residency::Host => C_RESIDENCY_HOST,
        Residency::PinnedHost => C_RESIDENCY_PINNED_HOST,
        Residency::CudaDevice => C_RESIDENCY_CUDA_DEVICE,
    }
}

pub(in crate::ffi) fn c_layout(layout: LayoutClass) -> u32 {
    match layout {
        LayoutClass::Bip => C_LAYOUT_BIP,
        LayoutClass::Bil => C_LAYOUT_BIL,
        LayoutClass::Bsq => C_LAYOUT_BSQ,
        LayoutClass::GeneralStrided => C_LAYOUT_STRIDED,
    }
}

pub(in crate::ffi) fn c_layout_detail(layout: Layout) -> u32 {
    match layout {
        Layout::TightlyPackedBip => C_LAYOUT_DETAIL_TIGHTLY_PACKED_BIP,
        Layout::PitchedBip => C_LAYOUT_DETAIL_PITCHED_BIP,
        Layout::TightlyPackedBil => C_LAYOUT_DETAIL_TIGHTLY_PACKED_BIL,
        Layout::PitchedBil => C_LAYOUT_DETAIL_PITCHED_BIL,
        Layout::TightlyPackedBsq => C_LAYOUT_DETAIL_TIGHTLY_PACKED_BSQ,
        Layout::PitchedBsq => C_LAYOUT_DETAIL_PITCHED_BSQ,
        Layout::SingleBandPacked => C_LAYOUT_DETAIL_SINGLE_BAND_PACKED,
        Layout::GeneralStrided => C_LAYOUT_DETAIL_GENERAL_STRIDED,
    }
}

pub(in crate::ffi) fn c_io_strategy(strategy: IoStrategy) -> u32 {
    match strategy {
        IoStrategy::Unavailable => C_IO_STRATEGY_UNAVAILABLE,
        IoStrategy::DirectPread => C_IO_STRATEGY_DIRECT_PREAD,
        IoStrategy::DirectPreadvScatter => C_IO_STRATEGY_DIRECT_PREADV_SCATTER,
        IoStrategy::BoundedRowStaging => C_IO_STRATEGY_BOUNDED_ROW_STAGING,
        IoStrategy::BoundedChunkCache => C_IO_STRATEGY_BOUNDED_CHUNK_CACHE,
        IoStrategy::BoundedCacheAndRowStaging => C_IO_STRATEGY_BOUNDED_CACHE_AND_ROW_STAGING,
        IoStrategy::BoundedChunkStaging => C_IO_STRATEGY_BOUNDED_CHUNK_STAGING,
    }
}

pub(in crate::ffi) fn c_conversions(conversions: &[Conversion]) -> u32 {
    conversions.iter().fold(0, |flags, conversion| {
        flags
            | match conversion {
                Conversion::Endian => C_CONVERSION_ENDIAN,
                Conversion::Predictor => C_CONVERSION_PREDICTOR,
                Conversion::Layout => C_CONVERSION_LAYOUT,
                Conversion::DType => C_CONVERSION_DTYPE,
                Conversion::Color => C_CONVERSION_COLOR,
                Conversion::Radiometric => C_CONVERSION_RADIOMETRIC,
            }
    })
}

pub(in crate::ffi) fn c_crs_kind(kind: CrsKind) -> u32 {
    match kind {
        CrsKind::GeographicEpsg => C_CRS_GEOGRAPHIC_EPSG,
        CrsKind::ProjectedEpsg => C_CRS_PROJECTED_EPSG,
        CrsKind::UserDefined => C_CRS_USER_DEFINED,
        CrsKind::Unsupported => C_CRS_UNSUPPORTED,
    }
}

pub(in crate::ffi) fn c_pixel_interpretation(value: PixelInterpretation) -> u32 {
    match value {
        PixelInterpretation::Absent => C_PIXEL_ABSENT,
        PixelInterpretation::Area => C_PIXEL_AREA,
        PixelInterpretation::Point => C_PIXEL_POINT,
        PixelInterpretation::Unsupported(_) => C_PIXEL_UNSUPPORTED,
    }
}

pub(in crate::ffi) unsafe fn write_georeference_v1(
    output: *mut CGeoreferenceV1,
    georeference: &Georeference,
) {
    if let Some(transform) = georeference.transform() {
        (*output).has_transform = 1;
        (*output).transform = transform;
    }
    let pixel_interpretation = georeference.pixel_interpretation();
    (*output).pixel_interpretation = c_pixel_interpretation(pixel_interpretation);
    (*output).geotiff_raster_type = pixel_interpretation.raw_value().map_or(0, u32::from);
    if let Some(crs) = georeference.crs() {
        (*output).crs_kind = c_crs_kind(crs.kind());
        if let Some(epsg) = crs.epsg() {
            (*output).has_epsg = 1;
            (*output).epsg = epsg;
        }
        (*output).crs_text_bytes = crs.text().map_or(0, |text| (text.len() + 1) as u64);
    } else {
        (*output).crs_kind = C_CRS_NONE;
    }
    if let Some(nodata) = georeference.nodata() {
        (*output).has_nodata = 1;
        (*output).nodata = nodata;
    }
    if georeference.has_rpc() {
        (*output).has_rpc = 1;
        (*output).rpc_coefficient_count = georeference
            .rpc_coefficients()
            .map_or(0, |values| values.len() as u64);
    }
}

pub(in crate::ffi) fn c_color_interpretation(value: ColorInterpretation) -> u32 {
    match value {
        ColorInterpretation::Unknown => C_COLOR_UNKNOWN,
        ColorInterpretation::Gray => C_COLOR_GRAY,
        ColorInterpretation::Red => C_COLOR_RED,
        ColorInterpretation::Green => C_COLOR_GREEN,
        ColorInterpretation::Blue => C_COLOR_BLUE,
        ColorInterpretation::Alpha => C_COLOR_ALPHA,
        ColorInterpretation::Palette => C_COLOR_PALETTE,
        ColorInterpretation::Undefined => C_COLOR_UNDEFINED,
    }
}

pub(in crate::ffi) fn c_metadata_status<T>(value: MetadataValue<T>) -> u32 {
    match value {
        MetadataValue::Absent => C_METADATA_ABSENT,
        MetadataValue::Present(_) => C_METADATA_PRESENT,
        MetadataValue::Unsupported => C_METADATA_UNSUPPORTED,
    }
}

pub(in crate::ffi) fn overview_indices(image: &TypedImageInfo) -> Vec<u64> {
    image
        .overview_image_indices()
        .iter()
        .map(|&index| index as u64)
        .collect()
}

pub(in crate::ffi) unsafe fn write_optional_string(
    value: Option<&str>,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
) -> Result<()> {
    match value {
        Some(value) => write_string(value, buffer, capacity, required),
        None => {
            if required.is_null() {
                return Err(Error::InvalidArgument(
                    "required-size pointer is null".into(),
                ));
            }
            *required = 0;
            if buffer.is_null() {
                if capacity == 0 {
                    Ok(())
                } else {
                    Err(Error::InvalidArgument(
                        "string buffer is null with nonzero capacity".into(),
                    ))
                }
            } else {
                if capacity != 0 {
                    *buffer = 0;
                }
                Ok(())
            }
        }
    }
}
