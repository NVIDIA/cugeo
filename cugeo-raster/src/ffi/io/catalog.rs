// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::io::catalog::{GuardedCatalog, OwnedCatalog};
use crate::io::{MetadataAvailability, MetadataCatalog};

#[repr(C)]
pub struct CMetadataDomainV1 {
    pub abi_size: u32,
    pub flags: u32,
    pub band_index: i64,
    pub kind: u32,
    pub availability: u32,
    pub listed: u32,
    pub origin: u32,
    pub item_count: u64,
    pub reserved: [u64; 4],
}

pub(in crate::ffi) unsafe fn copy_catalog(
    catalog: &MetadataCatalog,
    output: *mut *mut OwnedCatalog,
) -> Result<()> {
    if output.is_null() {
        return Err(Error::InvalidArgument("metadata output is null".into()));
    }
    *output = Box::into_raw(try_box(GuardedCatalog::copy(catalog)?.into_owned()?)?);
    Ok(())
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_dataset_get_metadata_v1(
    dataset: *const NativeRasterSource,
    image_index: u64,
    output: *mut *mut OwnedCatalog,
    error: *mut CError,
) -> u32 {
    if !output.is_null() {
        *output = ptr::null_mut();
    }
    call(error, || {
        copy_catalog(
            native_image(raster_source_ref(dataset)?, image_index)?.metadata(),
            output,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_metadata_release_v1(metadata: *mut OwnedCatalog) {
    let _ = contain_panic(|| {
        if !metadata.is_null() {
            drop(Box::from_raw(metadata));
        }
    });
}

unsafe fn metadata_ref<'a>(metadata: *const OwnedCatalog) -> Result<&'a MetadataCatalog> {
    metadata
        .as_ref()
        .map(|owned| &**owned)
        .ok_or_else(|| Error::InvalidArgument("metadata is null".into()))
}

fn string_arguments(buffer: *mut c_char, capacity: usize, required: *mut usize) -> Result<()> {
    if required.is_null() || (buffer.is_null() && capacity != 0) {
        return Err(Error::InvalidArgument(
            "invalid metadata string output".into(),
        ));
    }
    Ok(())
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_metadata_get_counts_v1(
    metadata: *const OwnedCatalog,
    domains: *mut usize,
    bands: *mut usize,
    discovery: *mut u32,
    error: *mut CError,
) -> u32 {
    initialize_count_output(domains);
    initialize_count_output(bands);
    if !discovery.is_null() {
        *discovery = MetadataAvailability::Unavailable as u32;
    }
    call(error, || {
        if domains.is_null() || bands.is_null() || discovery.is_null() {
            return Err(Error::InvalidArgument(
                "metadata count output is null".into(),
            ));
        }
        let metadata = metadata_ref(metadata)?;
        *domains = metadata.domains.len();
        *bands = metadata.bands.len();
        *discovery = metadata.discovery as u32;
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_metadata_get_domain_v1(
    metadata: *const OwnedCatalog,
    domain_index: usize,
    output: *mut CMetadataDomainV1,
    error: *mut CError,
) -> u32 {
    call(error, || {
        initialize_versioned_output(output, "metadata_domain_v1", |value: &CMetadataDomainV1| {
            value.reserved.iter().all(|&value| value == 0)
        })?;
        let domain = metadata_ref(metadata)?
            .domains
            .get(domain_index)
            .ok_or_else(|| {
                Error::InvalidArgument("metadata domain index is out of range".into())
            })?;
        (*output).band_index = domain.band_index.map_or(-1, |band| band as i64);
        (*output).kind = domain.kind as u32;
        (*output).availability = domain.availability as u32;
        (*output).listed = u32::from(domain.listed);
        (*output).origin = domain.origin as u32;
        (*output).item_count = domain.items.len() as u64;
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_metadata_get_domain_name_v1(
    metadata: *const OwnedCatalog,
    domain_index: usize,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    initialize_string_output(buffer, capacity, required);
    call(error, || {
        string_arguments(buffer, capacity, required)?;
        let domain = metadata_ref(metadata)?
            .domains
            .get(domain_index)
            .ok_or_else(|| {
                Error::InvalidArgument("metadata domain index is out of range".into())
            })?;
        write_string(&domain.name, buffer, capacity, required)
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_metadata_get_item_v1(
    metadata: *const OwnedCatalog,
    domain_index: usize,
    item_index: usize,
    field: u32,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    initialize_string_output(buffer, capacity, required);
    call(error, || {
        string_arguments(buffer, capacity, required)?;
        let domain = metadata_ref(metadata)?
            .domains
            .get(domain_index)
            .ok_or_else(|| {
                Error::InvalidArgument("metadata domain index is out of range".into())
            })?;
        if domain.availability != MetadataAvailability::Present {
            return Err(Error::Unsupported(
                "metadata domain is unavailable or unsupported".into(),
            ));
        }
        let item = domain
            .items
            .get(item_index)
            .ok_or_else(|| Error::InvalidArgument("metadata item index is out of range".into()))?;
        match field {
            0 => write_optional_string(item.key.as_deref(), buffer, capacity, required),
            1 => write_string(&item.value, buffer, capacity, required),
            2 => write_string(&item.raw(), buffer, capacity, required),
            _ => Err(Error::InvalidArgument(
                "metadata item field is unknown".into(),
            )),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_metadata_get_band_text_v1(
    metadata: *const OwnedCatalog,
    band_index: usize,
    field: u32,
    status: *mut u32,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    initialize_string_output(buffer, capacity, required);
    if !status.is_null() {
        *status = MetadataAvailability::Unavailable as u32;
    }
    call(error, || {
        string_arguments(buffer, capacity, required)?;
        if status.is_null() {
            return Err(Error::InvalidArgument(
                "metadata status output is null".into(),
            ));
        }
        let band = metadata_ref(metadata)?
            .bands
            .get(band_index)
            .ok_or_else(|| Error::InvalidArgument("metadata band index is out of range".into()))?;
        let value = match field {
            0 => &band.description,
            1 => &band.unit,
            _ => return Err(Error::InvalidArgument("band text field is unknown".into())),
        };
        *status = c_metadata_status(match value {
            MetadataValue::Present(_) => MetadataValue::Present(()),
            MetadataValue::Absent => MetadataValue::Absent,
            MetadataValue::Unsupported => MetadataValue::Unsupported,
        });
        let value = match value {
            MetadataValue::Present(value) => Some(value.as_str()),
            _ => None,
        };
        write_optional_string(value, buffer, capacity, required)
    })
}

#[cfg(test)]
include!("../../../tests/abi/generated/src_ffi_io_catalog.rs");
