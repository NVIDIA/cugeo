// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::surface_geometry::GeometryCoordinate;
use super::*;
#[cfg(all(feature = "cuda", feature = "extension-sentinel2"))]
#[cfg(feature = "extension-sentinel2")]
use crate::extensions::sentinel2::surface_reflectance::SurfaceFieldSampler as Sampler;
#[cfg(feature = "extension-sentinel2")]
use crate::extensions::sentinel2::surface_reflectance::SurfaceGeometryGrid;
#[cfg(not(all(feature = "cuda", feature = "extension-sentinel2")))]
pub struct Sampler {
    _private: (),
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_surface_field_sampler_create(
    transform: *const f64,
    epsg: u32,
    width: usize,
    height: usize,
    maximum_rows: usize,
    context: usize,
    output: *mut *mut Sampler,
    error: *mut CError,
) -> u32 {
    #[cfg(feature = "extension-sentinel2")]
    {
        if raw_ranges_overlap(error, 1, transform, 6) || ffi_error_aliases(error, output) {
            return Code::InvalidArgument as u32;
        }
        call(error, || {
            ffi_byte_span(transform, 6, "source sampler transform")?;
            ffi_byte_span(output, 1, "source sampler output")?;
            if raw_ranges_overlap(transform, 6, output, 1) {
                return Err(Error::InvalidArgument(
                    "sampler output aliases transform".into(),
                ));
            }
            *output = std::ptr::null_mut();
            let grid = SurfaceGeometryGrid {
                epsg,
                width,
                height,
                transform: std::slice::from_raw_parts(transform, 6).try_into().unwrap(),
            };
            grid.validate()?;
            if maximum_rows == 0 || context == 0 {
                return Err(Error::InvalidArgument(
                    "source sampler context/capacity".into(),
                ));
            }
            #[cfg(all(feature = "cuda", feature = "extension-sentinel2"))]
            {
                *output = Box::into_raw(try_box(Sampler::new_cuda(grid, context, maximum_rows)?)?);
                Ok(())
            }
            #[cfg(not(all(feature = "cuda", feature = "extension-sentinel2")))]
        Err(Error::Unsupported(
            "missing-capability: source field sampling requires CUDA support in raster and the selected cugeo-proj payload".into(),
        ))
        })
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        if raw_ranges_overlap(error, 1, transform, 6) || ffi_error_aliases(error, output) {
            return Code::InvalidArgument as u32;
        }

        call(error, || {
            ffi_byte_span(transform, 6, "source sampler transform")?;
            ffi_byte_span(output, 1, "extension handle output")?;
            if raw_ranges_overlap(transform, 6, output, 1) {
                return Err(Error::InvalidArgument(
                    "sampler output aliases transform".into(),
                ));
            }
            *output = ptr::null_mut();
            if maximum_rows == 0 || context == 0 {
                return Err(Error::InvalidArgument(
                    "source sampler context/capacity".into(),
                ));
            }
            let _ = (
                transform,
                epsg,
                width,
                height,
                maximum_rows,
                context,
                output,
                error,
            );
            Err(super::extension_unavailable())
        })
    }
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_surface_field_sampler_release(sampler: *mut Sampler) {
    #[cfg(feature = "extension-sentinel2")]
    {
        if !sampler.is_null() {
            drop(Box::from_raw(sampler));
        }
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        let _ = sampler;
    }
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_surface_field_sampler_workspace_bytes(
    width: usize,
    height: usize,
    output: *mut usize,
    error: *mut CError,
) -> u32 {
    #[cfg(feature = "extension-sentinel2")]
    {
        if ffi_error_aliases(error, output) {
            return Code::InvalidArgument as u32;
        }
        call(error, || {
            ffi_byte_span(output, 1, "source sampler scratch query")?;
            *output =
                crate::extensions::sentinel2::surface_reflectance::source_field_workspace_bytes(
                    width, height,
                )?;
            Ok(())
        })
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        if ffi_error_aliases(error, output) {
            return Code::InvalidArgument as u32;
        }

        call(error, || {
            ffi_byte_span(output, 1, "extension scalar output")?;
            *output = 0;
            let _ = (width, height, output, error);
            Err(super::extension_unavailable())
        })
    }
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_surface_field_sampler_sample_cuda(
    sampler: *mut Sampler,
    coordinates: *const GeometryCoordinate,
    registration: *const f64,
    origin_x: usize,
    origin_y: usize,
    input: *const CRaster,
    output: *const CRaster,
    scratch: *const CRaster,
    stream: usize,
    error: *mut CError,
) -> u32 {
    #[cfg(not(feature = "cuda"))]
    let _ = stream;
    #[cfg(feature = "extension-sentinel2")]
    {
        use super::surface_reflectance::controls;
        #[cfg(feature = "extension-sentinel2")]
        use super::surface_reflectance::descriptors;
        if controls(coordinates, 2, error)
            || controls(registration, 4, error)
            || controls(input, 3, error)
            || controls(output, 3, error)
            || controls(scratch, 1, error)
            || ffi_error_aliases_opaque(error, sampler)
        {
            return Code::InvalidArgument as u32;
        }
        call(error, || {
            ffi_byte_span(coordinates, 2, "source sampling coordinates")?;
            ffi_byte_span(registration, 4, "source registration")?;
            descriptors(input, 3)?;
            descriptors(output, 3)?;
            descriptors(scratch, 1)?;

            let sampler = sampler
                .as_mut()
                .ok_or_else(|| Error::InvalidArgument("null source sampler".into()))?;
            #[cfg(all(feature = "cuda", feature = "extension-sentinel2"))]
            {
                let input = surface_reflectance::inputs(input)?;
                let output = surface_reflectance::outputs(output)?;
                let [scratch] = surface_reflectance::outputs(scratch)?;
                let coordinates = [
                    super::surface_geometry::coordinate_view(&*coordinates)?,
                    super::surface_geometry::coordinate_view(&*coordinates.add(1))?,
                ];
                sampler.sample_cuda(
                    coordinates,
                    std::slice::from_raw_parts(registration, 4)
                        .try_into()
                        .unwrap(),
                    (origin_x, origin_y),
                    input,
                    output,
                    scratch,
                    stream,
                )
            }
            #[cfg(not(all(feature = "cuda", feature = "extension-sentinel2")))]
            {
                let _ = (sampler, origin_x, origin_y);
                Err(Error::Unsupported(
                "missing-capability: source field sampling requires CUDA support in raster and the selected cugeo-proj payload".into(),
            ))
            }
        })
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        use super::surface_reflectance::controls;
        #[cfg(feature = "extension-sentinel2")]
        use super::surface_reflectance::descriptors;
        if controls(coordinates, 2, error)
            || controls(registration, 4, error)
            || controls(input, 3, error)
            || controls(output, 3, error)
            || controls(scratch, 1, error)
            || ffi_error_aliases_opaque(error, sampler)
        {
            return Code::InvalidArgument as u32;
        }

        call(error, || {
            ffi_byte_span(coordinates, 2, "extension control records")?;
            for i in 0..2 {
                let control = &*coordinates.add(i);
                abi(
                    control.abi_size,
                    std::mem::size_of::<GeometryCoordinate>(),
                    "extension control",
                )?;
                validate_flags(control.flags, 0, "extension control")?;
            }
            super::surface_reflectance::descriptors(input, 3)?;
            super::surface_reflectance::descriptors(output, 3)?;
            super::surface_reflectance::descriptors(scratch, 1)?;

            let _ = (
                sampler,
                coordinates,
                registration,
                origin_x,
                origin_y,
                input,
                output,
                scratch,
                stream,
                error,
            );
            Err(super::extension_unavailable())
        })
    }
}
