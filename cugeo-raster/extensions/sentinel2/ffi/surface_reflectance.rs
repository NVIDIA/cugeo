// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

/// Synchronous CUDA atmospheric inversion; pointers and stream obey raster.h.
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_toa_to_surface_cuda(
    toa: *const CRaster,
    path: *const CRaster,
    transmission: *const CRaster,
    albedo: *const CRaster,
    output: *const CRaster,
    stream: usize,
    error: *mut CError,
) -> u32 {
    #[cfg(not(feature = "cuda"))]
    let _ = stream;
    #[cfg(feature = "extension-sentinel2")]
    {
        for pointer in [toa, path, transmission, albedo, output] {
            if ffi_error_aliases(error, pointer) {
                return super::Code::InvalidArgument as u32;
            }
        }
        call(error, || {
            for pointer in [toa, path, transmission, albedo, output] {
                ffi_byte_span(pointer, 1, "surface reflectance raster descriptor")?;
                super::abi(
                    unsafe { (*pointer).abi_size },
                    std::mem::size_of::<CRaster>(),
                    "surface reflectance raster descriptor",
                )?;
            }

            #[cfg(all(feature = "cuda", feature = "extension-sentinel2"))]
            {
                use super::{layout_copy_raster_mut, layout_copy_raster_ref, Residency};
                let toa = unsafe { layout_copy_raster_ref(&*toa, Residency::CudaDevice, "toa")? };
                let path =
                    unsafe { layout_copy_raster_ref(&*path, Residency::CudaDevice, "path")? };
                let transmission = unsafe {
                    layout_copy_raster_ref(&*transmission, Residency::CudaDevice, "transmission")?
                };
                let albedo =
                    unsafe { layout_copy_raster_ref(&*albedo, Residency::CudaDevice, "albedo")? };
                let output =
                    unsafe { layout_copy_raster_mut(&*output, Residency::CudaDevice, "output")? };
                unsafe {
                    crate::extensions::sentinel2::surface_reflectance::toa_to_surface_cuda(
                        toa,
                        path,
                        transmission,
                        albedo,
                        output,
                        stream,
                    )
                }
            }
            #[cfg(not(all(feature = "cuda", feature = "extension-sentinel2")))]
            Err(Error::Unsupported(
                "missing-capability: surface reflectance requires the cuda build feature".into(),
            ))
        })
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        for pointer in [toa, path, transmission, albedo, output] {
            if ffi_error_aliases(error, pointer) {
                return super::Code::InvalidArgument as u32;
            }
        }

        call(error, || {
            descriptors(toa, 1)?;
            descriptors(path, 1)?;
            descriptors(transmission, 1)?;
            descriptors(albedo, 1)?;
            descriptors(output, 1)?;

            let _ = (toa, path, transmission, albedo, output, stream, error);
            Err(super::extension_unavailable())
        })
    }
}

#[cfg(feature = "extension-sentinel2")]
use super::{Error as NativeError, Result as NativeResult};
#[cfg(feature = "extension-sentinel2")]
use crate::extensions::sentinel2::surface_reflectance::Sen2CorLut;

pub(super) fn controls<T>(pointer: *const T, count: usize, error: *const CError) -> bool {
    super::raw_ranges_overlap(error, 1, pointer, count)
}

pub(super) unsafe fn descriptors(pointer: *const CRaster, count: usize) -> Result<()> {
    ffi_byte_span(pointer, count, "surface-reflectance descriptors")?;
    for i in 0..count {
        super::abi(
            unsafe { (*pointer.add(i)).abi_size },
            std::mem::size_of::<CRaster>(),
            "surface-reflectance descriptor",
        )?;
    }
    Ok(())
}

#[cfg(all(feature = "cuda", feature = "extension-sentinel2"))]
pub(super) unsafe fn inputs<'a, const N: usize>(
    pointer: *const CRaster,
) -> NativeResult<[crate::memory::RasterView<'a>; N]> {
    let values: Vec<_> = (0..N)
        .map(|i| unsafe {
            super::layout_copy_raster_ref(
                &*pointer.add(i),
                super::Residency::CudaDevice,
                "radiometric input",
            )
        })
        .collect::<NativeResult<_>>()?;
    values
        .try_into()
        .map_err(|_| NativeError::Internal("radiometric input count".into()))
}

#[cfg(all(feature = "cuda", feature = "extension-sentinel2"))]
pub(super) unsafe fn outputs<'a, const N: usize>(
    pointer: *const CRaster,
) -> NativeResult<[crate::memory::RasterViewMut<'a>; N]> {
    let values: Vec<_> = (0..N)
        .map(|i| unsafe {
            super::layout_copy_raster_mut(
                &*pointer.add(i),
                super::Residency::CudaDevice,
                "radiometric output",
            )
        })
        .collect::<NativeResult<_>>()?;
    values
        .try_into()
        .map_err(|_| NativeError::Internal("radiometric output count".into()))
}

#[cfg(all(not(feature = "cuda"), feature = "extension-sentinel2"))]
fn unavailable() -> NativeResult<()> {
    Err(NativeError::Unsupported(
        "missing-capability: surface reflectance requires the cuda build feature".into(),
    ))
}

/// Decode external bytes into caller-owned host lattice storage.
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sen2cor_lut_decode(
    bytes: *const u8,
    length: usize,
    band: u32,
    resolution: u32,
    values: *mut f32,
    capacity: usize,
    error: *mut CError,
) -> u32 {
    #[cfg(feature = "extension-sentinel2")]
    {
        if controls(bytes, length, error) || controls(values, capacity, error) {
            return super::Code::InvalidArgument as u32;
        }
        call(error, || {
            ffi_byte_span(bytes, length, "LUT bytes")?;
            ffi_byte_span(values, capacity, "LUT host output")?;
            if length == 0
                || capacity != crate::extensions::sentinel2::surface_reflectance::LATTICE_FLOATS
            {
                return Err(NativeError::InvalidArgument(
                    "nonempty LUT bytes and exact lattice capacity are required".into(),
                ));
            }
            if super::raw_ranges_overlap(bytes, length, values, capacity) {
                return Err(NativeError::InvalidArgument(
                    "LUT host output overlaps source bytes".into(),
                ));
            }
            let table = Sen2CorLut::from_bytes(
                unsafe { std::slice::from_raw_parts(bytes, length) },
                band,
                resolution,
            )?;
            unsafe { std::ptr::copy_nonoverlapping(table.values().as_ptr(), values, capacity) };
            Ok(())
        })
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        if controls(bytes, length, error) || controls(values, capacity, error) {
            return super::Code::InvalidArgument as u32;
        }

        call(error, || {
            ffi_byte_span(bytes, length, "LUT bytes")?;
            ffi_byte_span(values, capacity, "LUT host output")?;
            if raw_ranges_overlap(bytes, length, values, capacity) {
                return Err(Error::InvalidArgument("LUT output aliases bytes".into()));
            }
            let _ = (bytes, length, band, resolution, values, capacity, error);
            Err(super::extension_unavailable())
        })
    }
}

/// Decode external bytes and synchronously upload one lattice.
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sen2cor_lut_upload(
    bytes: *const u8,
    length: usize,
    band: u32,
    resolution: u32,
    destination: *const CRaster,
    stream: usize,
    error: *mut CError,
) -> u32 {
    #[cfg(not(feature = "cuda"))]
    let _ = stream;
    #[cfg(feature = "extension-sentinel2")]
    {
        if controls(bytes, length, error) || controls(destination, 1, error) {
            return super::Code::InvalidArgument as u32;
        }
        call(error, || {
            ffi_byte_span(bytes, length, "LUT bytes")?;
            if length == 0 {
                return Err(NativeError::InvalidArgument("LUT bytes are empty".into()));
            }
            unsafe { descriptors(destination, 1) }?;

            let table = Sen2CorLut::from_bytes(
                unsafe { std::slice::from_raw_parts(bytes, length) },
                band,
                resolution,
            )?;
            #[cfg(all(feature = "cuda", feature = "extension-sentinel2"))]
            unsafe {
                crate::extensions::sentinel2::surface_reflectance::upload_lut_cuda(
                    &table,
                    outputs::<1>(destination)?.into_iter().next().unwrap(),
                    stream,
                )
            }
            #[cfg(not(all(feature = "cuda", feature = "extension-sentinel2")))]
            {
                let _ = table;
                unavailable()
            }
        })
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        if controls(bytes, length, error) || controls(destination, 1, error) {
            return super::Code::InvalidArgument as u32;
        }

        call(error, || {
            descriptors(destination, 1)?;

            let _ = (bytes, length, band, resolution, destination, stream, error);
            Err(super::extension_unavailable())
        })
    }
}

/// Sample five coordinate fields into six disjoint radiative fields.
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sen2cor_lut_sample_cuda(
    table: *const CRaster,
    coordinates: *const CRaster,
    destination: *const CRaster,
    stream: usize,
    error: *mut CError,
) -> u32 {
    #[cfg(not(feature = "cuda"))]
    let _ = stream;
    #[cfg(feature = "extension-sentinel2")]
    {
        if controls(table, 1, error)
            || controls(coordinates, 5, error)
            || controls(destination, 6, error)
        {
            return super::Code::InvalidArgument as u32;
        }
        call(error, || {
            unsafe {
                descriptors(table, 1)?;
                descriptors(coordinates, 5)?;
                descriptors(destination, 6)?;
            }

            #[cfg(all(feature = "cuda", feature = "extension-sentinel2"))]
            unsafe {
                crate::extensions::sentinel2::surface_reflectance::sample_lut_cuda(
                    inputs::<1>(table)?[0],
                    inputs(coordinates)?,
                    outputs(destination)?,
                    stream,
                )
            }
            #[cfg(not(all(feature = "cuda", feature = "extension-sentinel2")))]
            unavailable()
        })
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        if controls(table, 1, error)
            || controls(coordinates, 5, error)
            || controls(destination, 6, error)
        {
            return super::Code::InvalidArgument as u32;
        }

        call(error, || {
            descriptors(table, 1)?;
            descriptors(coordinates, 5)?;
            descriptors(destination, 6)?;

            let _ = (table, coordinates, destination, stream, error);
            Err(super::extension_unavailable())
        })
    }
}

/// Normalize SI transfer terms into dimensionless coefficient fields.
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_radiative_terms_normalize_cuda(
    source: *const CRaster,
    destination: *const CRaster,
    irradiance: f64,
    stream: usize,
    error: *mut CError,
) -> u32 {
    #[cfg(not(feature = "cuda"))]
    let _ = stream;
    #[cfg(feature = "extension-sentinel2")]
    {
        if controls(source, 5, error) || controls(destination, 3, error) {
            return super::Code::InvalidArgument as u32;
        }
        call(error, || {
            unsafe {
                descriptors(source, 5)?;
                descriptors(destination, 3)?;
            }

            if !irradiance.is_finite() || irradiance <= 0. {
                return Err(NativeError::InvalidArgument(
                    "irradiance must be finite positive".into(),
                ));
            }
            #[cfg(all(feature = "cuda", feature = "extension-sentinel2"))]
            unsafe {
                crate::extensions::sentinel2::surface_reflectance::normalize_terms_cuda(
                    inputs(source)?,
                    outputs(destination)?,
                    irradiance,
                    stream,
                )
            }
            #[cfg(not(all(feature = "cuda", feature = "extension-sentinel2")))]
            unavailable()
        })
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        if controls(source, 5, error) || controls(destination, 3, error) {
            return super::Code::InvalidArgument as u32;
        }

        call(error, || {
            descriptors(source, 5)?;
            descriptors(destination, 3)?;

            let _ = (source, destination, irradiance, stream, error);
            Err(super::extension_unavailable())
        })
    }
}

/// Encode physical reflectance into caller-owned UInt16 counts.
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_encode_l2a_cuda(
    surface: *const CRaster,
    destination: *const CRaster,
    quantification: f64,
    offset: f64,
    stream: usize,
    error: *mut CError,
) -> u32 {
    #[cfg(not(feature = "cuda"))]
    let _ = stream;
    #[cfg(feature = "extension-sentinel2")]
    {
        if controls(surface, 1, error) || controls(destination, 1, error) {
            return super::Code::InvalidArgument as u32;
        }
        call(error, || {
            unsafe {
                descriptors(surface, 1)?;
                descriptors(destination, 1)?;
            }

            if !quantification.is_finite() || quantification <= 0. || !offset.is_finite() {
                return Err(NativeError::InvalidArgument(
                    "quantification must be finite positive and offset finite".into(),
                ));
            }
            #[cfg(all(feature = "cuda", feature = "extension-sentinel2"))]
            unsafe {
                crate::extensions::sentinel2::surface_reflectance::encode_l2a_cuda(
                    inputs::<1>(surface)?[0],
                    outputs::<1>(destination)?.into_iter().next().unwrap(),
                    quantification,
                    offset,
                    stream,
                )
            }
            #[cfg(not(all(feature = "cuda", feature = "extension-sentinel2")))]
            unavailable()
        })
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        if controls(surface, 1, error) || controls(destination, 1, error) {
            return super::Code::InvalidArgument as u32;
        }

        call(error, || {
            descriptors(surface, 1)?;
            descriptors(destination, 1)?;

            let _ = (surface, destination, quantification, offset, stream, error);
            Err(super::extension_unavailable())
        })
    }
}

/// Query caller-owned DDV workspace without creating a CUDA context.
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_ddv_workspace_bytes(
    width: usize,
    height: usize,
    pixel_size_m: f64,
    bytes: *mut usize,
    error: *mut CError,
) -> u32 {
    #[cfg(feature = "extension-sentinel2")]
    {
        if controls(bytes, 1, error) {
            return super::Code::InvalidArgument as u32;
        }
        call(error, || {
            ffi_byte_span(bytes, 1, "DDV workspace byte count")?;
            let value =
                crate::extensions::sentinel2::surface_reflectance::visibility_workspace_bytes(
                    width,
                    height,
                    pixel_size_m,
                )?;
            unsafe {
                *bytes = value;
            }
            Ok(())
        })
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        if controls(bytes, 1, error) {
            return super::Code::InvalidArgument as u32;
        }

        call(error, || {
            ffi_byte_span(bytes, 1, "extension scalar output")?;
            *bytes = 0;
            let _ = (width, height, pixel_size_m, bytes, error);
            Err(super::extension_unavailable())
        })
    }
}

/// Retrieve a visibility field and support with explicit scratch and diagnostics.
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_ddv_retrieve_cuda(
    tables: *const CRaster,
    source: *const CRaster,
    destination: *const CRaster,
    parameters: *const f64,
    counts: *mut u64,
    statistics: *mut f64,
    stream: usize,
    error: *mut CError,
) -> u32 {
    #[cfg(not(feature = "cuda"))]
    let _ = stream;
    #[cfg(feature = "extension-sentinel2")]
    {
        if controls(tables, 2, error)
            || controls(source, 7, error)
            || controls(destination, 3, error)
            || controls(parameters, 4, error)
            || controls(counts, 4, error)
            || controls(statistics, 5, error)
        {
            return super::Code::InvalidArgument as u32;
        }
        call(error, || {
            unsafe {
                descriptors(tables, 2)?;
                descriptors(source, 7)?;
                descriptors(destination, 3)?;
            }
            ffi_byte_span(parameters, 4, "DDV parameters")?;
            ffi_byte_span(counts, 4, "DDV counters")?;
            ffi_byte_span(statistics, 5, "DDV statistics")?;
            if super::raw_ranges_overlap(counts, 4, statistics, 5) {
                return Err(NativeError::InvalidArgument(
                    "DDV diagnostic output ranges overlap".into(),
                ));
            }

            #[cfg(all(feature = "cuda", feature = "extension-sentinel2"))]
            {
                let values: [f64; 4] = unsafe { std::slice::from_raw_parts(parameters, 4) }
                    .try_into()
                    .unwrap();
                let [field, support, workspace] = unsafe { outputs::<3>(destination) }?;
                let result = unsafe {
                    crate::extensions::sentinel2::surface_reflectance::retrieve_visibility_cuda(
                        inputs(tables)?,
                        inputs(source)?,
                        field,
                        support,
                        workspace,
                        values,
                        stream,
                    )
                }?;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        [
                            result.valid_pixels,
                            result.ddv_pixels,
                            result.bounded_solutions,
                            u64::from(result.used_ddv),
                        ]
                        .as_ptr(),
                        counts,
                        4,
                    );
                    std::ptr::copy_nonoverlapping(
                        [
                            result.upper_threshold,
                            result.mean_retrieved_visibility_km,
                            result.mean_applied_visibility_km,
                            result.minimum_visibility_km,
                            result.maximum_visibility_km,
                        ]
                        .as_ptr(),
                        statistics,
                        5,
                    );
                }
                Ok(())
            }
            #[cfg(not(all(feature = "cuda", feature = "extension-sentinel2")))]
            unavailable()
        })
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        if controls(tables, 2, error)
            || controls(source, 7, error)
            || controls(destination, 3, error)
            || controls(parameters, 4, error)
            || controls(counts, 4, error)
            || controls(statistics, 5, error)
        {
            return super::Code::InvalidArgument as u32;
        }

        call(error, || {
            descriptors(tables, 2)?;
            descriptors(source, 7)?;
            descriptors(destination, 3)?;

            let _ = (
                tables,
                source,
                destination,
                parameters,
                counts,
                statistics,
                stream,
                error,
            );
            Err(super::extension_unavailable())
        })
    }
}

/// Calibrate corrected L1B DN with supplied gain, illumination and quality.
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_l1b_to_reflectance_cuda(
    source: *const CRaster,
    destination: *const CRaster,
    parameters: *const f64,
    stream: usize,
    error: *mut CError,
) -> u32 {
    #[cfg(not(feature = "cuda"))]
    let _ = stream;
    #[cfg(feature = "extension-sentinel2")]
    {
        if controls(source, 3, error)
            || controls(destination, 1, error)
            || controls(parameters, 5, error)
        {
            return super::Code::InvalidArgument as u32;
        }
        call(error, || {
            unsafe {
                descriptors(source, 3)?;
                descriptors(destination, 1)?;
            }
            ffi_byte_span(parameters, 5, "L1B calibration parameters")?;

            #[cfg(all(feature = "cuda", feature = "extension-sentinel2"))]
            unsafe {
                let values: [f64; 5] = std::slice::from_raw_parts(parameters, 5)
                    .try_into()
                    .unwrap();
                let [output] = outputs(destination)?;
                crate::extensions::sentinel2::surface_reflectance::l1b_to_reflectance_cuda(
                    inputs(source)?,
                    output,
                    values,
                    stream,
                )
            }
            #[cfg(not(all(feature = "cuda", feature = "extension-sentinel2")))]
            unavailable()
        })
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        if controls(source, 3, error)
            || controls(destination, 1, error)
            || controls(parameters, 5, error)
        {
            return super::Code::InvalidArgument as u32;
        }

        call(error, || {
            descriptors(source, 3)?;
            descriptors(destination, 1)?;

            let _ = (source, destination, parameters, stream, error);
            Err(super::extension_unavailable())
        })
    }
}

/// Write device quality validity; nine descriptors follow the C header contract.
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_quality_validity_cuda(
    source: *const CRaster,
    destination: *const CRaster,
    stream: usize,
    error: *mut CError,
) -> u32 {
    #[cfg(not(feature = "cuda"))]
    let _ = stream;
    #[cfg(feature = "extension-sentinel2")]
    {
        if controls(source, 9, error) || controls(destination, 1, error) {
            return super::Code::InvalidArgument as u32;
        }
        call(error, || {
            unsafe {
                descriptors(source, 9)?;
                descriptors(destination, 1)?;
            }

            #[cfg(all(feature = "cuda", feature = "extension-sentinel2"))]
            unsafe {
                crate::extensions::sentinel2::surface_reflectance::quality_validity_cuda(
                    inputs(source)?,
                    outputs::<1>(destination)?.into_iter().next().unwrap(),
                    stream,
                )
            }
            #[cfg(not(all(feature = "cuda", feature = "extension-sentinel2")))]
            unavailable()
        })
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        if controls(source, 9, error) || controls(destination, 1, error) {
            return super::Code::InvalidArgument as u32;
        }

        call(error, || {
            descriptors(source, 9)?;
            descriptors(destination, 1)?;

            let _ = (source, destination, stream, error);
            Err(super::extension_unavailable())
        })
    }
}

/// Compute local-grid illumination with an explicit gradient and pixel spacing.
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_terrain_illumination_cuda(
    source: *const CRaster,
    destination: *const CRaster,
    spacing: *const f64,
    horn: u32,
    stream: usize,
    error: *mut CError,
) -> u32 {
    #[cfg(not(feature = "cuda"))]
    let _ = stream;
    #[cfg(feature = "extension-sentinel2")]
    {
        if controls(source, 3, error)
            || controls(destination, 2, error)
            || controls(spacing, 2, error)
        {
            return super::Code::InvalidArgument as u32;
        }
        call(error, || {
            unsafe {
                descriptors(source, 3)?;
                descriptors(destination, 2)?;
            }
            ffi_byte_span(spacing, 2, "terrain pixel spacing")?;
            if horn > 1 {
                return Err(NativeError::InvalidArgument(
                    "terrain gradient flag must be zero or one".into(),
                ));
            }

            #[cfg(all(feature = "cuda", feature = "extension-sentinel2"))]
            unsafe {
                crate::extensions::sentinel2::surface_reflectance::terrain_illumination_cuda(
                    inputs(source)?,
                    outputs(destination)?,
                    [spacing.read(), spacing.add(1).read()],
                    horn != 0,
                    stream,
                )
            }
            #[cfg(not(all(feature = "cuda", feature = "extension-sentinel2")))]
            unavailable()
        })
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        if controls(source, 3, error)
            || controls(destination, 2, error)
            || controls(spacing, 2, error)
        {
            return super::Code::InvalidArgument as u32;
        }

        call(error, || {
            descriptors(source, 3)?;
            descriptors(destination, 2)?;

            let _ = (source, destination, spacing, horn, stream, error);
            Err(super::extension_unavailable())
        })
    }
}

/// Query the exact byte capacity of caller-owned correction scratch.
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_surface_correction_workspace_bytes(
    width: usize,
    height: usize,
    bytes: *mut usize,
    error: *mut CError,
) -> u32 {
    #[cfg(feature = "extension-sentinel2")]
    {
        if controls(bytes, 1, error) {
            return super::Code::InvalidArgument as u32;
        }
        call(error, || {
            ffi_byte_span(bytes, 1, "correction workspace byte count")?;
            let value =
                crate::extensions::sentinel2::surface_reflectance::correction_workspace_bytes(
                    width, height,
                )?;
            unsafe {
                *bytes = value;
            }
            Ok(())
        })
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        if controls(bytes, 1, error) {
            return super::Code::InvalidArgument as u32;
        }

        call(error, || {
            ffi_byte_span(bytes, 1, "extension scalar output")?;
            *bytes = 0;
            let _ = (width, height, bytes, error);
            Err(super::extension_unavailable())
        })
    }
}

/// Apply the experimental surface correction model using caller-owned scratch.
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_surface_correction_cuda(
    source: *const CRaster,
    destination: *const CRaster,
    parameters: *const f64,
    band: u32,
    mode: u32,
    stream: usize,
    error: *mut CError,
) -> u32 {
    #[cfg(not(feature = "cuda"))]
    let _ = stream;
    #[cfg(feature = "extension-sentinel2")]
    {
        if controls(source, 10, error)
            || controls(destination, 2, error)
            || controls(parameters, 2, error)
        {
            return super::Code::InvalidArgument as u32;
        }
        call(error, || {
            unsafe {
                descriptors(source, 10)?;
                descriptors(destination, 2)?;
            }
            ffi_byte_span(parameters, 2, "surface-correction parameters")?;
            let selected =
                crate::extensions::sentinel2::surface_reflectance::SurfaceCorrection::try_from(
                    mode,
                )?;

            #[cfg(all(feature = "cuda", feature = "extension-sentinel2"))]
            {
                let [output, workspace] = unsafe { outputs(destination) }?;
                unsafe {
                    crate::extensions::sentinel2::surface_reflectance::correct_surface_cuda(
                        inputs(source)?,
                        output,
                        workspace,
                        [parameters.read(), parameters.add(1).read()],
                        band,
                        selected,
                        stream,
                    )
                }
            }
            #[cfg(not(all(feature = "cuda", feature = "extension-sentinel2")))]
            {
                let _ = selected;
                let _ = band;
                unavailable()
            }
        })
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        if controls(source, 10, error)
            || controls(destination, 2, error)
            || controls(parameters, 2, error)
        {
            return super::Code::InvalidArgument as u32;
        }

        call(error, || {
            descriptors(source, 10)?;
            descriptors(destination, 2)?;

            let _ = (source, destination, parameters, band, mode, stream, error);
            Err(super::extension_unavailable())
        })
    }
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_terrain_coefficients_cuda(
    source: *const CRaster,
    destination: *const CRaster,
    parameters: *const f64,
    stream: usize,
    error: *mut CError,
) -> u32 {
    #[cfg(not(feature = "cuda"))]
    let _ = stream;
    #[cfg(feature = "extension-sentinel2")]
    {
        if controls(source, 10, error)
            || controls(destination, 4, error)
            || controls(parameters, 2, error)
        {
            return super::Code::InvalidArgument as u32;
        }
        call(error, || {
            descriptors(source, 10)?;
            descriptors(destination, 4)?;
            ffi_byte_span(parameters, 2, "terrain coefficient parameters")?;

            #[cfg(all(feature = "cuda", feature = "extension-sentinel2"))]
            {
                let [path, transmission, albedo, workspace] = outputs(destination)?;
                crate::extensions::sentinel2::surface_reflectance::terrain_coefficients_cuda(
                    inputs(source)?,
                    [path, transmission, albedo],
                    workspace,
                    [*parameters, *parameters.add(1)],
                    stream,
                )
            }
            #[cfg(not(all(feature = "cuda", feature = "extension-sentinel2")))]
            unavailable()
        })
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        if controls(source, 10, error)
            || controls(destination, 4, error)
            || controls(parameters, 2, error)
        {
            return super::Code::InvalidArgument as u32;
        }

        call(error, || {
            descriptors(source, 10)?;
            descriptors(destination, 4)?;

            let _ = (source, destination, parameters, stream, error);
            Err(super::extension_unavailable())
        })
    }
}
