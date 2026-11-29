// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

unsafe fn initialize_catalog_handle<T>(output: *mut *mut T) -> Result<()> {
    ffi_byte_span(output, 1, "SAFE handle output")?;
    *output = ptr::null_mut();
    Ok(())
}

unsafe fn initialize_catalog_record<T>(
    output: *mut T,
    name: &str,
    reserved_zero: impl FnOnce(&T) -> bool,
) -> Result<()> {
    ffi_byte_span(output, 1, name)?;
    initialize_versioned_output(output, name, reserved_zero)
}

unsafe fn initialize_catalog_string(
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
) -> Result<()> {
    let count = ffi_byte_span(
        required,
        usize::from(!required.is_null()),
        "SAFE required count",
    );
    let first = ffi_byte_span(
        buffer,
        usize::from(!buffer.is_null() && capacity != 0),
        "SAFE string output",
    );
    let extent = ffi_byte_span(
        buffer,
        if buffer.is_null() { 0 } else { capacity },
        "SAFE string output",
    );
    if raw_ranges_overlap(buffer, capacity.min(1), required, 1)
        || (extent.is_ok() && raw_ranges_overlap(buffer, capacity, required, 1))
    {
        return Err(Error::InvalidArgument("SAFE string overlaps count".into()));
    }
    if count.is_ok() {
        initialize_count_output(required);
    }
    if first.is_ok() && !buffer.is_null() && capacity != 0 {
        *buffer = 0;
    }
    count?;
    first?;
    extent?;
    Ok(())
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_product_get_metadata_v1(
    product: *const Sentinel2Product,
    output: *mut *mut crate::io::catalog::OwnedCatalog,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, product) || ffi_error_aliases(error, output) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        initialize_catalog_handle(output)?;
        *output = Box::into_raw(try_box(
            product_ref(product)?.metadata_catalog()?.into_owned()?,
        )?);
        Ok(())
    })
}
use crate::Jpeg2000Source;
use crate::{
    Sentinel2AssetKind, Sentinel2BandDescriptor, Sentinel2BandMetadata, Sentinel2Product,
    Sentinel2Reader, Sentinel2SourceOffset, Sentinel2Subdataset,
};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CSentinel2InfoV1 {
    abi_size: u32,
    flags: u32,
    level: u32,
    has_epsg: u32,
    epsg: u32,
    baseline_major: u32,
    baseline_minor: u32,
    band_count: u64,
    missing_band_count: u64,
}

const _: [(); 48] = [(); std::mem::size_of::<CSentinel2InfoV1>()];

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CSentinel2BandDescriptorV1 {
    abi_size: u32,
    flags: u32,
    name: [c_char; 4],
    band_id: u32,
    resolution_metres: u32,
    present: u32,
}

const _: [(); 24] = [(); std::mem::size_of::<CSentinel2BandDescriptorV1>()];

#[repr(C)]
pub struct CSentinel2AssetDescriptorV1 {
    abi_size: u32,
    flags: u32,
    kind: u32,
    resolution_metres: u32,
    present: u32,
    reserved0: u32,
}

#[repr(C)]
pub struct CSentinel2AssetMetadataV1 {
    abi_size: u32,
    flags: u32,
    kind: u32,
    resolution_metres: u32,
    epsg: u32,
    has_transform: u32,
    width: u64,
    height: u64,
    transform: [f64; 6],
    has_nodata: u32,
    has_quantification: u32,
    nodata: f64,
    quantification: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CSentinel2BandMetadataV1 {
    abi_size: u32,
    flags: u32,
    name: [c_char; 4],
    band_id: u32,
    resolution_metres: u32,
    epsg: u32,
    has_nodata: u32,
    has_saturated: u32,
    source_offset_state: u32,
    has_conversion: u32,
    has_epsg: u32,
    has_transform: u32,
    has_quantification: u32,
    pixel_interpretation: u32,
    width: u64,
    height: u64,
    transform: [f64; 6],
    quantification: f64,
    source_offset_value: f64,
    scale: f64,
    offset: f64,
    nodata: f64,
    saturated: f64,
}

const _: [(); 168] = [(); std::mem::size_of::<CSentinel2BandMetadataV1>()];

fn band_name(name: &str) -> [c_char; 4] {
    let mut output = [0; 4];
    for (slot, byte) in output.iter_mut().zip(name.bytes()) {
        *slot = byte as c_char;
    }
    output
}

unsafe fn product_ref<'a>(product: *const Sentinel2Product) -> Result<&'a Sentinel2Product> {
    product
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("Sentinel-2 product is null".into()))
}

unsafe fn utf8_argument<'a>(value: *const c_char, name: &str) -> Result<&'a str> {
    let value = value
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument(format!("{name} is null")))?;
    CStr::from_ptr(value)
        .to_str()
        .map_err(|_| Error::InvalidArgument(format!("{name} is not UTF-8")))
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_product_open_v1(
    path: *const c_char,
    output: *mut *mut Sentinel2Product,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, path) || ffi_error_aliases(error, output) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        initialize_catalog_handle(output)?;
        let path = utf8_argument(path, "Sentinel-2 product path")?;
        *output = Box::into_raw(try_box(Sentinel2Product::open(path)?)?);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_product_info_v1(
    product: *const Sentinel2Product,
    output: *mut CSentinel2InfoV1,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, product) || ffi_error_aliases(error, output) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        initialize_catalog_record(output, "sentinel2_info_v1", |_| true)?;
        let product = product_ref(product)?;
        let (major, minor) = product.processing_baseline_version();
        let output = &mut *output;
        output.level = product.level() as u32;
        if let Some(epsg) = product.epsg() {
            output.has_epsg = 1;
            output.epsg = epsg;
        }
        output.baseline_major = major;
        output.baseline_minor = minor;
        output.band_count = product.bands().len() as u64;
        output.missing_band_count = product.missing_spectral_assets().count() as u64;
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_product_get_bands_v1(
    product: *const Sentinel2Product,
    buffer: *mut CSentinel2BandDescriptorV1,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, product)
        || raw_ranges_overlap(error, 1, buffer, capacity)
        || ffi_error_aliases(error, required)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        ffi_byte_span(required, 1, "SAFE required count")?;
        let buffer_span = ffi_byte_span(buffer, capacity, "SAFE band descriptors");
        if raw_ranges_overlap(buffer, capacity.min(1), required, 1)
            || (buffer_span.is_ok() && raw_ranges_overlap(buffer, capacity, required, 1))
        {
            return Err(Error::InvalidArgument(
                "band descriptors overlap count".into(),
            ));
        }
        initialize_count_output(required);
        if required.is_null() {
            return Err(Error::InvalidArgument(
                "Sentinel-2 band required-count pointer is null".into(),
            ));
        }
        let bands = product_ref(product)?.bands();
        *required = bands.len();
        buffer_span?;
        if buffer.is_null() {
            return if capacity == 0 {
                Ok(())
            } else {
                Err(Error::InvalidArgument(
                    "Sentinel-2 band buffer is null with nonzero capacity".into(),
                ))
            };
        }
        if capacity < bands.len() {
            return Err(Error::Buffer(format!(
                "Sentinel-2 band buffer needs {} elements",
                bands.len()
            )));
        }
        for index in 0..bands.len() {
            validate_versioned_output(
                buffer.add(index),
                &format!("sentinel2 band_descriptor_v1[{index}]"),
                |_: &CSentinel2BandDescriptorV1| true,
            )?;
        }
        for (index, band) in bands.iter().enumerate() {
            ptr::write(buffer.add(index), descriptor(band));
        }
        Ok(())
    })
}

fn descriptor(band: &Sentinel2BandDescriptor) -> CSentinel2BandDescriptorV1 {
    CSentinel2BandDescriptorV1 {
        abi_size: std::mem::size_of::<CSentinel2BandDescriptorV1>() as u32,
        flags: 0,
        name: band_name(band.name),
        band_id: band.band_id,
        resolution_metres: band.resolution_metres,
        present: u32::from(band.present),
    }
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_product_get_root_v1(
    product: *const Sentinel2Product,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, product)
        || raw_ranges_overlap(error, 1, buffer, capacity)
        || ffi_error_aliases(error, required)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        initialize_catalog_string(buffer, capacity, required)?;
        let root = product_ref(product)?
            .root()
            .to_str()
            .ok_or_else(|| Error::InvalidArgument("Sentinel-2 product root is not UTF-8".into()))?;
        write_string(root, buffer, capacity, required)
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_product_get_processing_baseline_v1(
    product: *const Sentinel2Product,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, product)
        || ffi_error_aliases(error, buffer)
        || ffi_error_aliases(error, required)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        initialize_catalog_string(buffer, capacity, required)?;
        write_string(
            product_ref(product)?.processing_baseline(),
            buffer,
            capacity,
            required,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_product_get_source_text_v1(
    product: *const Sentinel2Product,
    key: *const c_char,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, product)
        || raw_ranges_overlap(error, 1, buffer, capacity)
        || ffi_error_aliases(error, required)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        initialize_catalog_string(buffer, capacity, required)?;
        let product = product_ref(product)?;
        let key = utf8_argument(key, "Sentinel-2 source key")?;
        let value = product
            .source_metadata()
            .get(key)
            .map(String::as_str)
            .unwrap_or("");
        write_string(value, buffer, capacity, required)
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_product_get_band_path_v1(
    product: *const Sentinel2Product,
    index: usize,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, product)
        || raw_ranges_overlap(error, 1, buffer, capacity)
        || ffi_error_aliases(error, required)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        initialize_catalog_string(buffer, capacity, required)?;
        let band = product_ref(product)?.bands().get(index).ok_or_else(|| {
            Error::InvalidArgument(format!("Sentinel-2 band index {index} is out of range"))
        })?;
        let path = band.relative_path.to_string_lossy();
        write_string(&path, buffer, capacity, required)
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_product_asset_count_v1(
    product: *const Sentinel2Product,
    count: *mut usize,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, product) || ffi_error_aliases(error, count) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        ffi_byte_span(count, 1, "Sentinel-2 asset count")?;
        initialize_count_output(count);
        let count = count
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("Sentinel-2 asset count is null".into()))?;
        *count = product_ref(product)?.assets().len();
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_product_get_asset_v1(
    product: *const Sentinel2Product,
    index: usize,
    descriptor: *mut CSentinel2AssetDescriptorV1,
    path: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, product)
        || ffi_error_aliases(error, descriptor)
        || ffi_error_aliases(error, path)
        || ffi_error_aliases(error, required)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let string = initialize_catalog_string(path, capacity, required);
        let record =
            initialize_catalog_record(descriptor, "sentinel2_asset_descriptor_v1", |value| {
                value.reserved0 == 0
            });
        string?;
        record?;
        let asset = product_ref(product)?.assets().get(index).ok_or_else(|| {
            Error::InvalidArgument("Sentinel-2 asset index is out of range".into())
        })?;
        let relative = asset
            .relative_path
            .to_str()
            .ok_or_else(|| Error::InvalidArgument("Sentinel-2 asset path is not UTF-8".into()))?;
        write_string(relative, path, capacity, required)?;
        let descriptor = &mut *descriptor;
        descriptor.kind = asset.kind as u32;
        descriptor.resolution_metres = asset.resolution_metres;
        descriptor.present = u32::from(asset.present);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_product_open_asset(
    product: *const Sentinel2Product,
    kind: u32,
    resolution_metres: u32,
    metadata: *mut CSentinel2AssetMetadataV1,
    source: *mut *mut Jpeg2000Source,
    details: *mut *mut crate::io::catalog::OwnedCatalog,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, product)
        || ffi_error_aliases(error, metadata)
        || ffi_error_aliases(error, source)
        || ffi_error_aliases(error, details)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let source_output = initialize_catalog_handle(source);
        let details_output = initialize_catalog_handle(details);
        let record = initialize_catalog_record(metadata, "sentinel2_asset_metadata_v1", |_| true);
        source_output?;
        details_output?;
        record?;
        let kind = match kind {
            1 => Sentinel2AssetKind::Tci,
            2 => Sentinel2AssetKind::Scl,
            3 => Sentinel2AssetKind::CloudProbability,
            4 => Sentinel2AssetKind::SnowProbability,
            5 => Sentinel2AssetKind::Aot,
            6 => Sentinel2AssetKind::Wvp,
            _ => {
                return Err(Error::Unsupported(
                    "Sentinel-2 asset kind is unsupported".into(),
                ))
            }
        };
        let resolution = (resolution_metres != 0).then_some(resolution_metres);
        let asset = product_ref(product)?.open_asset(kind, resolution)?;
        let epsg = asset.epsg();
        let grid = asset.grid().clone();
        let nodata = asset.nodata();
        let quantification = asset.quantification();
        let mut catalog = crate::io::catalog::GuardedCatalog::new(0)?;
        if let Some(units) = asset.units() {
            catalog.set(None, "", "UNITS", units)?;
        }
        for (index, label) in asset.classes() {
            catalog.set(None, "SCENE_CLASSIFICATION", &index.to_string(), label)?;
        }
        catalog.set_origins(|_| true, crate::io::MetadataOrigin::SafeProduct);
        let catalog = try_box(catalog.into_owned()?)?;
        let boxed = try_box(asset.into_source())?;
        let metadata = &mut *metadata;
        if let Some(nodata) = nodata {
            metadata.has_nodata = 1;
            metadata.nodata = f64::from(nodata);
        }
        if let Some(quantification) = quantification {
            metadata.has_quantification = 1;
            metadata.quantification = quantification;
        }
        metadata.kind = kind as u32;
        metadata.resolution_metres = grid.resolution_metres;
        metadata.epsg = epsg;
        metadata.width = grid.width as u64;
        metadata.height = grid.height as u64;
        if let Some(transform) = grid.transform {
            metadata.has_transform = 1;
            metadata.transform = transform;
        }
        *source = Box::into_raw(boxed);
        *details = Box::into_raw(catalog);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_product_open_band_v1(
    product: *const Sentinel2Product,
    name: *const c_char,
    resolution_metres: u32,
    metadata: *mut CSentinel2BandMetadataV1,
    source: *mut *mut Jpeg2000Source,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, product)
        || ffi_error_aliases(error, name)
        || ffi_error_aliases(error, metadata)
        || ffi_error_aliases(error, source)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        if raw_ranges_overlap(metadata, 1, source, 1) {
            return Err(Error::InvalidArgument("band outputs overlap".into()));
        }
        let source_output = initialize_catalog_handle(source);
        let record = initialize_catalog_record(metadata, "sentinel2_band_metadata_v1", |_| true);
        source_output?;
        record?;
        let product = product_ref(product)?;
        let name = utf8_argument(name, "Sentinel-2 band name")?;
        let resolution = (resolution_metres != 0).then_some(resolution_metres);
        let (opened, band) = product.open_band(name, resolution)?.into_parts();
        let boxed = try_box(opened)?;
        write_band_metadata(&mut *metadata, &band);
        *source = Box::into_raw(boxed);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_product_release(product: *mut Sentinel2Product) {
    release_boxed(product);
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_product_close_v1(
    product: *mut *mut Sentinel2Product,
    error: *mut CError,
) -> u32 {
    close_owned_ffi_slot(
        product,
        error,
        "Sentinel-2 product handle pointer is null",
        cugeo_raster_sentinel2_product_release,
    )
}

#[cfg(test)]
include!("../../tests/abi/generated/src_ffi_sentinel2.rs");

#[cfg(test)]
pub(crate) fn assert_optional_metadata(
    product: &Sentinel2Product,
    epsg: Option<u32>,
    transform: Option<[f64; 6]>,
    quantification: Option<f64>,
) -> Box<Jpeg2000Source> {
    unsafe {
        let mut info: CSentinel2InfoV1 = std::mem::zeroed();
        ptr::write_bytes(&mut info, 0xa5, 1);
        info.abi_size = std::mem::size_of_val(&info) as u32;
        info.flags = 0;
        assert_eq!(
            cugeo_raster_sentinel2_product_info_v1(product, &mut info, ptr::null_mut()),
            0
        );
        assert_eq!(info.has_epsg, u32::from(epsg.is_some()));
        if let Some(expected) = epsg {
            assert_eq!(info.epsg, expected);
        }

        let mut metadata: CSentinel2BandMetadataV1 = std::mem::zeroed();
        ptr::write_bytes(&mut metadata, 0xa5, 1);
        metadata.abi_size = std::mem::size_of_val(&metadata) as u32;
        metadata.flags = 0;
        let mut source = ptr::null_mut();
        assert_eq!(
            cugeo_raster_sentinel2_product_open_band_v1(
                product,
                c"B02".as_ptr(),
                10,
                &mut metadata,
                &mut source,
                ptr::null_mut(),
            ),
            0
        );
        assert!(!source.is_null());
        let source = Box::from_raw(source);
        assert_eq!(metadata.has_epsg, u32::from(epsg.is_some()));
        assert_eq!(metadata.has_transform, u32::from(transform.is_some()));
        assert_eq!(
            metadata.has_quantification,
            u32::from(quantification.is_some())
        );
        if let Some(expected) = epsg {
            assert_eq!(metadata.epsg, expected);
        }
        if let Some(expected) = transform {
            assert_eq!(metadata.transform, expected);
        }
        assert_eq!(metadata.has_conversion, u32::from(quantification.is_some()));
        if let Some(expected) = quantification {
            assert_eq!(metadata.quantification, expected);
            assert_eq!(
                (metadata.scale, metadata.offset),
                (1.0 / expected, -1000.0 / expected)
            );
        }
        assert_eq!(metadata.source_offset_state, 1);
        assert_eq!(metadata.source_offset_value, -1000.0);
        assert_eq!((metadata.width, metadata.height), (12, 6));
        source
    }
}

fn write_band_metadata(output: &mut CSentinel2BandMetadataV1, band: &Sentinel2BandMetadata) {
    output.name = band_name(band.name);
    output.band_id = band.band_id.unwrap_or(u32::MAX);
    output.resolution_metres = band.resolution_metres;
    output.pixel_interpretation = u32::from(band.pixel_interpretation.raw_value().unwrap_or(0));
    if let Some(epsg) = band.epsg {
        output.has_epsg = 1;
        output.epsg = epsg;
    }
    output.width = band.width as u64;
    output.height = band.height as u64;
    if let Some(transform) = band.transform {
        output.has_transform = 1;
        output.transform = transform;
    }
    if let Some(quantification) = band.quantification {
        output.has_quantification = 1;
        output.quantification = quantification;
    }
    output.source_offset_state = match band.source_offset {
        Sentinel2SourceOffset::Absent => 0,
        Sentinel2SourceOffset::Numeric(value) => {
            output.source_offset_value = value;
            1
        }
        Sentinel2SourceOffset::NotApplicable => 2,
    };
    if let Some(conversion) = band.conversion {
        output.has_conversion = 1;
        output.scale = conversion.scale;
        output.offset = conversion.offset;
    }
    if let Some(nodata) = band.nodata {
        output.has_nodata = 1;
        output.nodata = nodata;
    }
    if let Some(saturated) = band.saturated {
        output.has_saturated = 1;
        output.saturated = saturated;
    }
}

unsafe fn reader_ref<'a>(reader: *const Sentinel2Reader) -> Result<&'a Sentinel2Reader> {
    reader
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("Sentinel-2 reader is null".into()))
}

use super::codecs::jpeg2000_pool::CJpeg2000Pool;
mod subdatasets;

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_product_open_bands_v1(
    product: *const Sentinel2Product,
    names: *const *const c_char,
    count: usize,
    resolution_metres: u32,
    output: *mut *mut Sentinel2Reader,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, product)
        || ffi_error_aliases(error, names)
        || ffi_error_aliases(error, output)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        initialize_catalog_handle(output)?;
        if count == 0 {
            return Err(Error::InvalidArgument(
                "Sentinel-2 reader output and band names are required".into(),
            ));
        }
        ffi_byte_span(names, count, "Sentinel-2 band names")?;
        let mut selected = crate::tiff::writer_session::writer_vec(count)?;
        for &name in slice::from_raw_parts(names, count) {
            selected.push(utf8_argument(name, "Sentinel-2 band name")?)?;
        }
        let resolution = (resolution_metres != 0).then_some(resolution_metres);
        *output = Box::into_raw(try_box(
            product_ref(product)?.open_bands(&selected, resolution)?,
        )?);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_reader_band_v1(
    reader: *const Sentinel2Reader,
    index: usize,
    output: *mut CSentinel2BandMetadataV1,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, reader) || ffi_error_aliases(error, output) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        initialize_catalog_record(output, "sentinel2_band_metadata_v1", |_| true)?;
        let band = reader_ref(reader)?.bands().nth(index).ok_or_else(|| {
            Error::InvalidArgument("Sentinel-2 band index is out of range".into())
        })?;
        write_band_metadata(&mut *output, band);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_reader_read_many_v1(
    reader: *const Sentinel2Reader,
    windows: *const CWindow,
    count: usize,
    output: *const CJpeg2000BatchOutputV1,
    options: *const CJpeg2000BatchOptionsV1,
    session: *const CJpeg2000Pool,
    receipt: *mut CJpeg2000BatchReceiptV1,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, reader)
        || ffi_error_aliases(error, windows)
        || ffi_error_aliases(error, output)
        || ffi_error_aliases(error, options)
        || ffi_error_aliases(error, session)
        || ffi_error_aliases(error, receipt)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        initialize_catalog_record(receipt, "jpeg2000_batch_receipt_v1", |value| {
            value.reserved == [0; 4]
        })?;
        let reader = reader_ref(reader)?;
        #[cfg(feature = "nvjpeg2k")]
        {
            use super::codecs::{
                jpeg2000_batch::{batch_descriptors, write_receipt},
                jpeg2000_pool::pool_ref,
            };
            let (windows, output, options, indexes) =
                batch_descriptors(windows, count, output, options)?;
            if indexes.is_some() {
                return Err(Error::InvalidArgument(
                    "SAFE reader bands are selected at open".into(),
                ));
            }
            let session = (!session.is_null())
                .then(|| pool_ref(session))
                .transpose()?;
            write_receipt(
                &mut *receipt,
                reader.read_many(&windows, output, options, session)?,
            );
            Ok(())
        }
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            let _ = (reader, windows, count, output, options, session);
            Err(Error::Unsupported(
                "SAFE device batches require the nvjpeg2k feature".into(),
            ))
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sentinel2_reader_close_v1(
    reader: *mut *mut Sentinel2Reader,
    error: *mut CError,
) -> u32 {
    close_owned_ffi_slot(
        reader,
        error,
        "Sentinel-2 reader slot is null",
        release_boxed,
    )
}
