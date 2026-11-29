// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

pub(in crate::ffi) mod cuda_bridge;
mod cuda_plan;

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_dataset_reopen(
    dataset: *const NativeRasterSource,
    output: *mut *mut NativeRasterSource,
    error: *mut CError,
) -> u32 {
    if !output.is_null() {
        *output = ptr::null_mut();
    }
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "null replacement source output".into(),
            ));
        }
        *output = Box::into_raw(try_box(std::sync::Arc::new(
            raster_dataset_ref(dataset)?.reopen()?,
        ))?);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_normalize_nodata(
    sample_type: u32,
    has_nodata: u32,
    declaration: f64,
    has_effective: *mut u32,
    effective: *mut f64,
    padding: *mut f64,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if has_nodata > 1 || has_effective.is_null() || effective.is_null() || padding.is_null() {
            return Err(Error::InvalidArgument(
                "invalid nodata normalization arguments".into(),
            ));
        }
        *has_effective = 0;
        *effective = 0.0;
        *padding = 0.0;
        let (value, fill) = c_native_sample_type(sample_type)?
            .normalize_nodata((has_nodata != 0).then_some(declaration));
        *has_effective = value.is_some().into();
        *effective = value.unwrap_or(0.0);
        *padding = fill;
        Ok(())
    })
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CMaskSource {
    pub abi_size: u32,
    pub flags: u32,
    pub kind: u32,
    pub mask_flags: u32,
    pub storage_image: u64,
    pub storage_band: u64,
    pub has_nodata: u32,
    pub reserved0: u32,
    pub nodata: f64,
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_dataset_mask_source(
    dataset: *const NativeRasterSource,
    image_index: u64,
    band_index: u64,
    output: *mut CMaskSource,
    error: *mut CError,
) -> u32 {
    call(error, || {
        initialize_versioned_output(output, "mask_source", |v: &CMaskSource| v.reserved0 == 0)?;
        let sources =
            raster_source_ref(dataset)?.mask_sources(checked_image_index(image_index)?)?;
        let index = checked_image_index(band_index)?;
        let source = sources
            .get(index)
            .ok_or_else(|| Error::InvalidArgument("mask band index out of range".into()))?;
        (*output).kind = source.kind as u32;
        (*output).mask_flags = source.flags;
        (*output).storage_image = source.storage_image as u64;
        (*output).storage_band = source.storage_band as u64;
        (*output).has_nodata = source.nodata.is_some().into();
        (*output).nodata = source.nodata.unwrap_or(0.0);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_dataset_masks_host_admit(
    dataset: *const NativeRasterSource,
    image_index: u64,
    geometry: *const CReadGeometryRequest,
    interpolation: u32,
    indexes: *const u32,
    index_count: u64,
    dataset_mask: u32,
    destination: *const CNativeRasterV1,
    policy: *const CReadPolicyV1,
    cancellation: *const CReadBatchCancellation,
    error: *mut CError,
) -> u32 {
    call(error, || {
        masks_host(
            dataset,
            image_index,
            geometry,
            interpolation,
            indexes,
            index_count,
            dataset_mask,
            destination,
            policy,
            cancellation,
            false,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_dataset_read_masks_host(
    dataset: *const NativeRasterSource,
    image_index: u64,
    geometry: *const CReadGeometryRequest,
    interpolation: u32,
    indexes: *const u32,
    index_count: u64,
    dataset_mask: u32,
    destination: *const CNativeRasterV1,
    policy: *const CReadPolicyV1,
    cancellation: *const CReadBatchCancellation,
    error: *mut CError,
) -> u32 {
    call(error, || {
        masks_host(
            dataset,
            image_index,
            geometry,
            interpolation,
            indexes,
            index_count,
            dataset_mask,
            destination,
            policy,
            cancellation,
            true,
        )
    })
}

#[allow(clippy::too_many_arguments)]
unsafe fn masks_host(
    dataset: *const NativeRasterSource,
    image_index: u64,
    geometry: *const CReadGeometryRequest,
    interpolation: u32,
    indexes: *const u32,
    index_count: u64,
    dataset_mask: u32,
    destination: *const CNativeRasterV1,
    policy: *const CReadPolicyV1,
    cancellation: *const CReadBatchCancellation,
    decode: bool,
) -> Result<()> {
    if dataset_mask > 1 {
        return Err(Error::InvalidArgument(
            "dataset_mask must be zero or one".into(),
        ));
    }
    let count = checked_ffi_count::<u32>(index_count, "mask band selection")?;
    let selection = if indexes.is_null() {
        if count != 0 {
            return Err(Error::InvalidArgument("null mask band selection".into()));
        }
        None
    } else {
        Some(std::slice::from_raw_parts(indexes, count))
    };
    let mut destination = native_raster_mut(
        destination
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("null mask output".into()))?,
    )?;
    let policy = c_read_policy(policy)?;
    if read_batch_cancellation_ref(cancellation)
        .is_some_and(crate::io::ReadCancellation::is_cancelled)
    {
        return Err(Error::Io("mask read cancelled before execution".into()));
    }
    let source = raster_source_ref(dataset)?;
    let execute = if decode {
        crate::RasterSource::read_masks_into
    } else {
        crate::RasterSource::admit_masks_host
    };
    execute(
        source,
        checked_image_index(image_index)?,
        geometry::read_geometry_request(geometry)?,
        crate::Interpolation::from_u32(interpolation)?,
        selection,
        dataset_mask != 0,
        &mut destination,
        policy.memory_budget_bytes(),
    )
}

#[cfg(test)]
include!("../../../tests/abi/generated/src_ffi_io_masks.rs");

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_dataset_prepare_nvtiff(
    dataset: *const NativeRasterSource,
    image_index: u64,
    mask_band: *const u64,
    stream: usize,
    device: *const CMemoryResource,
    pinned: *const CMemoryResource,
    output: *mut *mut NvTiffPrepared,
    source_info: *mut CRaster,
    error: *mut CError,
) -> u32 {
    if owner_slot_aliases_error(output, error)
        || ffi_error_aliases(error, source_info)
        || ffi_error_aliases(error, mask_band)
        || ffi_control_alias(output, source_info)
        || ffi_control_alias(mask_band, output)
        || ffi_control_alias(mask_band, source_info)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        if !output.is_null() {
            *output = ptr::null_mut();
        }
        if dataset.is_null() || output.is_null() || source_info.is_null() {
            return Err(Error::InvalidArgument(
                "null TIFF preparation output".into(),
            ));
        }
        *output = ptr::null_mut();
        abi(
            (*source_info).abi_size,
            std::mem::size_of::<CRaster>(),
            "TIFF source info",
        )?;
        if device.is_null() != pinned.is_null() {
            return Err(Error::InvalidArgument(
                "TIFF resources require a device/pinned pair".into(),
            ));
        }
        let image_index = checked_image_index(image_index)?;
        let mask_band = mask_band
            .as_ref()
            .map(|v| checked_image_index(*v))
            .transpose()?;
        #[cfg(feature = "nvtiff")]
        {
            let dataset = std::sync::Arc::clone(raster_dataset_ref(dataset)?);
            let resources = if device.is_null() {
                None
            } else {
                Some((
                    crate::ffi::memory::clone_memory_resource(device)?,
                    crate::ffi::memory::clone_memory_resource(pinned)?,
                ))
            };
            let prepared = crate::NvTiffPrepared::from_dataset(
                dataset,
                image_index,
                mask_band,
                stream,
                resources,
            )?;
            let image = prepared.source_info()?;
            let dtype = image
                .legacy_dtype()
                .ok_or_else(|| Error::Unsupported("TIFF source dtype is unqualified".into()))?;
            let band_stride_bytes = dtype.size();
            let pixel_stride_bytes = image
                .bands()
                .checked_mul(band_stride_bytes)
                .ok_or_else(|| Error::ResourceLimit("TIFF source pixel size overflow".into()))?;
            let row_stride_bytes = image
                .width()
                .checked_mul(pixel_stride_bytes)
                .ok_or_else(|| Error::ResourceLimit("TIFF source row size overflow".into()))?;
            let extent_bytes = image
                .height()
                .checked_mul(row_stride_bytes)
                .ok_or_else(|| Error::ResourceLimit("TIFF source size overflow".into()))?;
            let shape = CRaster {
                abi_size: std::mem::size_of::<CRaster>() as u32,
                dtype: dtype as u32,
                data: ptr::null_mut(),
                extent_bytes,
                width: image.width(),
                height: image.height(),
                bands: image.bands(),
                row_stride_bytes,
                pixel_stride_bytes,
                band_stride_bytes,
            };
            *output = Box::into_raw(try_box(prepared)?);
            *source_info = shape;
            Ok(())
        }
        #[cfg(not(feature = "nvtiff"))]
        {
            let _ = (dataset, image_index, mask_band, stream);
            Err(Error::Unsupported(
                "library was built without nvtiff".into(),
            ))
        }
    })
}

#[cfg(all(test, feature = "cuda"))]
mod cuda_plan_tests;
