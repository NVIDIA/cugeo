// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_dataset_get_path_v1(
    dataset: *const NativeRasterSource,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    initialize_string_output(buffer, capacity, required);
    call(error, || {
        let path = raster_source_ref(dataset)?
            .dataset_info()
            .path()
            .to_string_lossy();
        write_string(&path, buffer, capacity, required)
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_dataset_get_crs_text_v1(
    dataset: *const NativeRasterSource,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    initialize_string_output(buffer, capacity, required);
    call(error, || {
        let text = raster_source_ref(dataset)?
            .dataset_info()
            .georeference()
            .crs()
            .and_then(Crs::text);
        write_optional_string(text, buffer, capacity, required)
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_dataset_get_crs_definition_v1(
    dataset: *const NativeRasterSource,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    initialize_string_output(buffer, capacity, required);
    call(error, || {
        let source = raster_source_ref(dataset)?;
        let _scope = source.metadata_scope()?;
        let definition = source
            .dataset_info()
            .georeference()
            .crs()
            .map(Crs::scoped_definition)
            .transpose()?;
        write_optional_string(definition.as_deref(), buffer, capacity, required)
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_dataset_get_geo_ascii_v1(
    dataset: *const NativeRasterSource,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    initialize_string_output(buffer, capacity, required);
    call(error, || {
        let text = raster_source_ref(dataset)?
            .dataset_info()
            .geo_ascii_params();
        write_optional_string(
            (!text.is_empty()).then_some(text),
            buffer,
            capacity,
            required,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_dataset_get_geo_keys_v1(
    dataset: *const NativeRasterSource,
    buffer: *mut u16,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    initialize_count_output(required);
    initialize_query_buffer(buffer, capacity);
    call(error, || {
        copy_query_slice(
            raster_source_ref(dataset)?
                .dataset_info()
                .geo_key_directory(),
            buffer,
            capacity,
            required,
            "GeoTIFF key-directory",
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_dataset_get_geo_doubles_v1(
    dataset: *const NativeRasterSource,
    buffer: *mut f64,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    initialize_count_output(required);
    initialize_query_buffer(buffer, capacity);
    call(error, || {
        copy_query_slice(
            raster_source_ref(dataset)?
                .dataset_info()
                .geo_double_params(),
            buffer,
            capacity,
            required,
            "GeoTIFF double parameters",
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_dataset_get_rpc_coefficients_v1(
    dataset: *const NativeRasterSource,
    buffer: *mut f64,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    initialize_count_output(required);
    initialize_query_buffer(buffer, capacity);
    call(error, || {
        let values = raster_source_ref(dataset)?
            .dataset_info()
            .georeference()
            .rpc_coefficients()
            .map_or(&[][..], |values| &values[..]);
        copy_query_slice(values, buffer, capacity, required, "RPC coefficients")
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_dataset_get_band_info_v1(
    dataset: *const NativeRasterSource,
    image_index: u64,
    buffer: *mut CBandInfoV1,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    initialize_count_output(required);
    call(error, || {
        if required.is_null() {
            return Err(Error::InvalidArgument(
                "band metadata required-count pointer is null".into(),
            ));
        }
        let image = native_image(raster_source_ref(dataset)?, image_index)?;
        *required = image.bands();
        if buffer.is_null() {
            return if capacity == 0 {
                Ok(())
            } else {
                Err(Error::InvalidArgument(
                    "band metadata buffer is null with nonzero capacity".into(),
                ))
            };
        }
        if capacity < image.bands() {
            return Err(Error::Buffer(format!(
                "band metadata buffer needs {} elements",
                image.bands()
            )));
        }
        for index in 0..image.bands() {
            validate_versioned_output(
                buffer.add(index),
                &format!("band_info_v1[{index}]"),
                |value: &CBandInfoV1| value.reserved.iter().all(|reserved| *reserved == 0),
            )?;
        }
        for (index, band) in image.band_infos().enumerate() {
            let output = buffer.add(index);
            ptr::write_bytes(output, 0, 1);
            (*output).abi_size = std::mem::size_of::<CBandInfoV1>() as u32;
            (*output).band_index = band.index() as u64;
            (*output).sample_type = native_sample_type(image.sample_type());
            (*output).bits_per_sample = u32::from(band.bits_per_sample());
            (*output).tiff_sample_format = u32::from(band.sample_format().tiff_value());
            (*output).color_interpretation = c_color_interpretation(band.color_interpretation());
            (*output).tiff_extra_sample = band.extra_sample().map_or(0, u32::from);
            if let Some(nodata) = band.nodata() {
                (*output).has_nodata = 1;
                (*output).nodata = nodata;
            }
            let scale = band.scale_metadata();
            (*output).scale_status = c_metadata_status(scale);
            match scale {
                MetadataValue::Absent | MetadataValue::Unsupported => {}
                MetadataValue::Present(scale) => {
                    (*output).scale = scale;
                }
            }
            let offset = band.offset_metadata();
            (*output).offset_status = c_metadata_status(offset);
            match offset {
                MetadataValue::Absent | MetadataValue::Unsupported => {}
                MetadataValue::Present(offset) => {
                    (*output).offset = offset;
                }
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_dataset_get_overview_indices_v1(
    dataset: *const NativeRasterSource,
    image_index: u64,
    buffer: *mut u64,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    initialize_count_output(required);
    initialize_query_buffer(buffer, capacity);
    call(error, || {
        let source = raster_source_ref(dataset)?;
        let image = native_image(source, image_index)?;
        copy_query_slice(
            &overview_indices(image),
            buffer,
            capacity,
            required,
            "overview indices",
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_dataset_get_sub_ifd_offsets_v1(
    dataset: *const NativeRasterSource,
    image_index: u64,
    buffer: *mut u64,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    initialize_count_output(required);
    initialize_query_buffer(buffer, capacity);
    call(error, || {
        copy_query_slice(
            native_image(raster_source_ref(dataset)?, image_index)?.sub_ifd_offsets(),
            buffer,
            capacity,
            required,
            "SubIFD offsets",
        )
    })
}
