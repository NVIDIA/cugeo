// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::{Sentinel2Level, Sentinel2SubdatasetId, Sentinel2SubdatasetSelector};

#[repr(C)]
pub struct CSentinel2SubdatasetIdV1 {
    abi_size: u32,
    flags: u32,
    level: u32,
    selector: u32,
    epsg: u32,
    reserved0: u32,
}

#[repr(C)]
pub struct CSentinel2SubdatasetInfoV1 {
    abi_size: u32,
    flags: u32,
    level: u32,
    epsg: u32,
    resolution_metres: u32,
    has_transform: u32,
    band_count: u64,
    width: u64,
    height: u64,
    transform: [f64; 6],
    rgb_indexes: [u32; 3],
    sample_type: u32,
}

unsafe fn group_ref<'a>(group: *const Sentinel2Subdataset) -> Result<&'a Sentinel2Subdataset> {
    group
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("SAFE subdataset is null".into()))
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_product_subdataset_count_v1(
    product: *const Sentinel2Product,
    count: *mut usize,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, product) || ffi_error_aliases(error, count) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        ffi_byte_span(count, 1, "subdataset count")?;
        initialize_count_output(count);
        let count = count
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("subdataset count is null".into()))?;
        *count = product_ref(product)?.subdatasets()?.len();
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_product_get_subdataset_v1(
    product: *const Sentinel2Product,
    index: usize,
    identifier: *mut CSentinel2SubdatasetIdV1,
    path: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, product)
        || ffi_error_aliases(error, identifier)
        || ffi_error_aliases(error, path)
        || ffi_error_aliases(error, required)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let string = initialize_catalog_string(path, capacity, required);
        let record = initialize_catalog_record(identifier, "sentinel2_subdataset_id_v1", |value| {
            value.reserved0 == 0
        });
        string?;
        record?;
        let id = product_ref(product)?
            .subdatasets()?
            .into_iter()
            .nth(index)
            .ok_or_else(|| Error::InvalidArgument("subdataset index is out of range".into()))?;
        write_string(id.xml_path(), path, capacity, required)?;
        let identifier = &mut *identifier;
        identifier.level = id.level() as u32;
        identifier.selector = id.selector() as u32;
        identifier.epsg = id.epsg();
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_product_get_subdataset_name_v1(
    product: *const Sentinel2Product,
    index: usize,
    name: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, product)
        || ffi_error_aliases(error, name)
        || ffi_error_aliases(error, required)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        initialize_catalog_string(name, capacity, required)?;
        let id = product_ref(product)?
            .subdatasets()?
            .into_iter()
            .nth(index)
            .ok_or_else(|| Error::InvalidArgument("subdataset index is out of range".into()))?;
        write_string(&id.to_string(), name, capacity, required)
    })
}

unsafe fn read_id(
    record: *const CSentinel2SubdatasetIdV1,
    path: *const c_char,
) -> Result<Sentinel2SubdatasetId> {
    let id = record
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("SAFE subdataset identifier is null".into()))?;
    validate_v1_header(
        id.abi_size,
        std::mem::size_of::<CSentinel2SubdatasetIdV1>(),
        id.flags,
        "sentinel2_subdataset_id_v1",
    )?;
    if id.reserved0 != 0 {
        return Err(Error::InvalidArgument(
            "SAFE subdataset identifier has reserved flags".into(),
        ));
    }
    let level = match id.level {
        1 => Sentinel2Level::L1C,
        2 => Sentinel2Level::L2A,
        _ => {
            return Err(Error::Unsupported(
                "SAFE subdataset level is unsupported".into(),
            ))
        }
    };
    let selector = match id.selector {
        1 => Sentinel2SubdatasetSelector::Metres10,
        2 => Sentinel2SubdatasetSelector::Metres20,
        3 => Sentinel2SubdatasetSelector::Metres60,
        4 => Sentinel2SubdatasetSelector::Tci,
        _ => {
            return Err(Error::Unsupported(
                "SAFE subdataset selector is unsupported".into(),
            ))
        }
    };
    Sentinel2SubdatasetId::new(
        utf8_argument(path, "SAFE product XML path")?.into(),
        level,
        selector,
        id.epsg,
    )
}

unsafe fn open_group(
    out: *mut *mut Sentinel2Subdataset,
    error: *mut CError,
    identifier: impl FnOnce() -> Result<Sentinel2SubdatasetId>,
) -> u32 {
    call(error, || {
        initialize_catalog_handle(out)?;
        *out = Box::into_raw(try_box(Sentinel2Subdataset::open(&identifier()?)?)?);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_subdataset_open_v1(
    identifier: *const CSentinel2SubdatasetIdV1,
    path: *const c_char,
    out: *mut *mut Sentinel2Subdataset,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, identifier)
        || ffi_error_aliases(error, path)
        || ffi_error_aliases(error, out)
    {
        return Code::InvalidArgument as u32;
    }
    open_group(out, error, || read_id(identifier, path))
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_subdataset_open_name_v1(
    name: *const c_char,
    out: *mut *mut Sentinel2Subdataset,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, name) || ffi_error_aliases(error, out) {
        return Code::InvalidArgument as u32;
    }
    open_group(out, error, || {
        utf8_argument(name, "SAFE subdataset name")?.parse()
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_subdataset_get_info_v1(
    group: *const Sentinel2Subdataset,
    output: *mut CSentinel2SubdatasetInfoV1,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, group) || ffi_error_aliases(error, output) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        initialize_catalog_record(output, "sentinel2_subdataset_info_v1", |_| true)?;
        let group = group_ref(group)?;
        let grid = group.grid();
        let output = &mut *output;
        output.level = group.level() as u32;
        output.sample_type = crate::ffi::native_sample_type(Some(group.sample_type()).into());
        output.epsg = group.epsg();
        output.resolution_metres = grid.resolution_metres;
        output.band_count = group.bands().len() as u64;
        output.width = grid.width as u64;
        output.height = grid.height as u64;
        output.rgb_indexes = ["B04", "B03", "B02"].map(|name| {
            group
                .bands()
                .iter()
                .position(|&band| band == name)
                .map_or(0, |index| index as u32 + 1)
        });
        if let Some(transform) = grid.transform {
            output.has_transform = 1;
            output.transform = transform;
        }
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_subdataset_get_processing_baseline_v1(
    group: *const Sentinel2Subdataset,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, group)
        || ffi_error_aliases(error, buffer)
        || ffi_error_aliases(error, required)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        initialize_catalog_string(buffer, capacity, required)?;
        write_string(
            group_ref(group)?.processing_baseline(),
            buffer,
            capacity,
            required,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_subdataset_get_metadata_v1(
    group: *const Sentinel2Subdataset,
    output: *mut *mut crate::io::catalog::OwnedCatalog,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, group) || ffi_error_aliases(error, output) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        initialize_catalog_handle(output)?;
        *output = Box::into_raw(try_box(
            group_ref(group)?.metadata_catalog()?.into_owned()?,
        )?);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_subdataset_select_bands_v1(
    group: *const Sentinel2Subdataset,
    indexes: *const usize,
    count: usize,
    out: *mut *mut Sentinel2Reader,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, group)
        || ffi_error_aliases(error, indexes)
        || ffi_error_aliases(error, out)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        initialize_catalog_handle(out)?;
        if count == 0 {
            return Err(Error::InvalidArgument("SAFE band indexes are empty".into()));
        }
        ffi_byte_span(indexes, count, "SAFE band indexes")?;
        let reader = group_ref(group)?.open_bands(slice::from_raw_parts(indexes, count))?;
        *out = Box::into_raw(try_box(reader)?);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_subdataset_close_v1(
    group: *mut *mut Sentinel2Subdataset,
    error: *mut CError,
) -> u32 {
    close_owned_ffi_slot(group, error, "SAFE subdataset slot is null", release_boxed)
}

#[cfg(test)]
include!("../../../tests/abi/generated/src_ffi_sentinel2_subdatasets.rs");
