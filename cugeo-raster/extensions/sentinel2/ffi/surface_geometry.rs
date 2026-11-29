// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
#[cfg(feature = "extension-sentinel2")]
use crate::extensions::sentinel2::surface_reflectance::{
    SurfaceAngleMetadata, SurfaceDem, SurfaceDemInterpolation, SurfaceGeometryGrid,
    SurfaceGeometryPlan, SurfaceHeightDatum, SurfaceViewing,
};
#[cfg(feature = "extension-sentinel2")]
use crate::HgtIndex;
use crate::Sentinel2Product;

#[repr(C)]
pub struct GeometryCoordinate {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    data: *const u8,
    extent_bytes: usize,
    width: usize,
    height: usize,
    row_stride: usize,
    pixel_stride: usize,
}
#[repr(C)]
pub struct GeometryOptions {
    abi_size: u32,
    flags: u32,
    epsg: u32,
    interpolation: u32,
    dem_kind: u32,
    height_datum: u32,
    width: usize,
    height: usize,
    transform: [f64; 6],
    metres_per_unit: f64,
    dem_path: *const c_char,
    hgt_cells: *const i32,
    hgt_cell_count: usize,
    dem_paths: *const *const c_char,
    dem_path_count: usize,
    mean_solar_zenith: f64,
    mean_solar_azimuth: f64,
    viewing_strategy: u32,
    viewing_detector_id: u32,
}
#[repr(C)]
pub struct GeometryInfo {
    abi_size: u32,
    flags: u32,
    epsg: u32,
    interpolation: u32,
    height_datum: u32,
    reserved: u32,
    width: usize,
    height: usize,
    staging_bytes: usize,
    resource_count: usize,
    irradiance_factor: f64,
    metres_per_unit: f64,
    viewing_zenith: [f64; 13],
    viewing_azimuth: [f64; 13],
    viewing_strategy: u32,
    viewing_detector_id: u32,
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_surface_geometry_compose_cuda(
    candidates: *const CRaster,
    outputs: *const CRaster,
    field_count: u32,
    selection: *const CNativeRasterV1,
    product_index: i32,
    mode: u32,
    stream: usize,
    error: *mut CError,
) -> u32 {
    use super::surface_reflectance::{controls, descriptors};
    let n = field_count as usize;
    if !matches!((mode, n), (0, 1 | 7) | (1, 2))
        || product_index < 0
        || (n != 1 && selection.is_null())
        || controls(candidates, n, error)
        || controls(outputs, n, error)
        || controls(selection, usize::from(!selection.is_null()), error)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        descriptors(candidates, n)?;
        descriptors(outputs, n)?;
        if !selection.is_null() {
            ffi_byte_span(selection, 1, "geometry selection")?;
        }
        #[cfg(all(feature = "cuda", feature = "extension-sentinel2"))]
        {
            let mut input = Vec::with_capacity(n);
            let mut output = Vec::with_capacity(n);
            for i in 0..n {
                input.push(layout_copy_raster_ref(
                    &*candidates.add(i),
                    Residency::CudaDevice,
                    "geometry candidate",
                )?);
                output.push(layout_copy_raster_mut(
                    &*outputs.add(i),
                    Residency::CudaDevice,
                    "geometry output",
                )?);
            }
            let selected = if selection.is_null() {
                None
            } else {
                Some(native_device_raster_mut(selection)?)
            };
            return crate::extensions::sentinel2::surface_reflectance::compose_surface_geometry_cuda(
                &input,
                &output,
                selected,
                product_index,
                mode,
                stream,
            );
        }
        #[cfg(not(all(feature = "cuda", feature = "extension-sentinel2")))]
        {
            let _ = stream;
            #[cfg(not(feature = "extension-sentinel2"))]
            {
                if !selection.is_null() {
                    abi(
                        (*selection).abi_size,
                        std::mem::size_of::<CNativeRasterV1>(),
                        "geometry selection",
                    )?;
                    validate_flags((*selection).flags, 0, "geometry selection")?;
                }
                Err(super::extension_unavailable())
            }
            #[cfg(feature = "extension-sentinel2")]
            Err(Error::Unsupported(
                "missing-capability: geometry composition requires CUDA".into(),
            ))
        }
    })
}
#[cfg(all(feature = "cuda", feature = "extension-sentinel2"))]
pub(super) unsafe fn coordinate_view(
    c: &GeometryCoordinate,
) -> Result<crate::geolocation::CoordinateView<'_>> {
    abi(
        c.abi_size,
        std::mem::size_of::<GeometryCoordinate>(),
        "Float64 coordinate",
    )?;
    if c.flags != 0 {
        return Err(Error::InvalidArgument("coordinate flags".into()));
    }
    crate::geolocation::CoordinateView::from_raw(
        c.data,
        c.extent_bytes,
        c.width,
        c.height,
        c.row_stride,
        c.pixel_stride,
        crate::geolocation::CoordinateType::F64,
        Residency::CudaDevice,
    )
}
#[cfg(feature = "extension-sentinel2")]
fn load_dem(
    options: &GeometryOptions,
    shared: Option<&std::sync::Arc<SurfaceDem>>,
) -> Result<SurfaceDem> {
    if options.flags != 0 || options.height_datum != 0 || options.dem_kind > 1 {
        return Err(Error::InvalidArgument(
            "invalid geometry flags, DEM kind or height datum".into(),
        ));
    }
    unsafe {
        let dem = if options.dem_kind == 0 {
            if options.dem_path_count != 0 {
                return Err(Error::InvalidArgument(
                    "HGT options contain GeoTIFF resources".into(),
                ));
            }
            let path = options
                .dem_path
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("null HGT directory".into()))?;
            let path = CStr::from_ptr(path)
                .to_str()
                .map_err(|_| Error::InvalidArgument("HGT directory is not UTF8".into()))?;
            if options.metres_per_unit != 1.0 {
                return Err(Error::InvalidArgument(
                    "HGT height units must be metres".into(),
                ));
            }
            let length = options
                .hgt_cell_count
                .checked_mul(2)
                .ok_or_else(|| Error::ResourceLimit("HGT cell count overflow".into()))?;
            ffi_byte_span(options.hgt_cells, length, "HGT cells")?;
            if length == 0 {
                return Err(Error::InvalidArgument(
                    "declare HGT cells explicitly".into(),
                ));
            }
            let cells = std::slice::from_raw_parts(options.hgt_cells, length)
                .chunks_exact(2)
                .map(|c| (c[0], c[1]))
                .collect::<Vec<_>>();
            let index = HgtIndex::scan_declared(std::path::Path::new(path), &cells)?;
            if let Some(shared) = shared {
                let identity = crate::extensions::sentinel2::surface_reflectance::DemIdentity::hgt(
                    &index, &cells,
                )?;
                if shared.identity != identity {
                    return Err(Error::InvalidArgument(
                        "shared HGT identity mismatch".into(),
                    ));
                }
                (**shared).clone()
            } else {
                SurfaceDem::from_hgt(&index, &cells)?
            }
        } else {
            if options.hgt_cell_count != 0 {
                return Err(Error::InvalidArgument("GeoTIFF DEM has HGT cells".into()));
            }
            if !options.dem_path.is_null() || options.dem_path_count == 0 {
                return Err(Error::InvalidArgument(
                    "declare GeoTIFF DEM path array".into(),
                ));
            }
            ffi_byte_span(
                options.dem_paths,
                options.dem_path_count,
                "GeoTIFF resource paths",
            )?;
            let mut paths = Vec::new();
            for &path in std::slice::from_raw_parts(options.dem_paths, options.dem_path_count) {
                if path.is_null() {
                    return Err(Error::InvalidArgument("null GeoTIFF resource path".into()));
                }
                let path = CStr::from_ptr(path).to_str().map_err(|_| {
                    Error::InvalidArgument("GeoTIFF resource path is not UTF8".into())
                })?;
                paths.push(std::path::PathBuf::from(path));
            }
            if let Some(shared) = shared {
                let identity =
                    crate::extensions::sentinel2::surface_reflectance::DemIdentity::geotiffs(
                        &paths,
                        options.metres_per_unit,
                    )?;
                if shared.identity != identity {
                    return Err(Error::InvalidArgument(
                        "shared GeoTIFF identity mismatch".into(),
                    ));
                }
                (**shared).clone()
            } else {
                SurfaceDem::from_geotiffs(
                    &paths,
                    options.metres_per_unit,
                    SurfaceHeightDatum::Egm96,
                )?
            }
        };
        Ok(dem)
    }
}

#[cfg(feature = "extension-sentinel2")]
unsafe fn create_plan(
    product: *const Sentinel2Product,
    options: *const GeometryOptions,
    output: *mut *mut SurfaceGeometryPlan,
    error: *mut CError,
    shared: Option<&std::sync::Arc<SurfaceDem>>,
) -> u32 {
    if ffi_error_aliases(error, options)
        || ffi_error_aliases(error, output)
        || ffi_error_aliases_opaque(error, product)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        ffi_byte_span(options, 1, "surface geometry options")?;
        ffi_byte_span(output, 1, "surface geometry plan output")?;
        if raw_ranges_overlap(options, 1, output, 1) {
            return Err(Error::InvalidArgument(
                "geometry plan output overlaps options".into(),
            ));
        }
        *output = std::ptr::null_mut();
        abi(
            (*options).abi_size,
            std::mem::size_of::<GeometryOptions>(),
            "surface geometry options",
        )?;
        let options = &*options;
        if options.flags != 0 || options.height_datum != 0 || options.dem_kind > 1 {
            return Err(Error::InvalidArgument(
                "invalid geometry flags, DEM kind or height datum".into(),
            ));
        }
        let product = product
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("null geometry product".into()))?;
        let viewing =
            SurfaceViewing::from_ids(options.viewing_strategy, options.viewing_detector_id)?;
        let dem = load_dem(options, shared)?;
        let mut plan = SurfaceGeometryPlan::new(
            SurfaceAngleMetadata::from_product_with_viewing(product, viewing)?,
            SurfaceGeometryGrid {
                epsg: options.epsg,
                width: options.width,
                height: options.height,
                transform: options.transform,
            },
            dem,
            SurfaceDemInterpolation::try_from(options.interpolation)?,
        )?;
        if !options.mean_solar_zenith.is_nan() || !options.mean_solar_azimuth.is_nan() {
            plan = plan.with_mean_solar(options.mean_solar_zenith, options.mean_solar_azimuth)?;
        }
        *output = Box::into_raw(try_box(plan)?);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_surface_geometry_plan_create(
    product: *const Sentinel2Product,
    options: *const GeometryOptions,
    output: *mut *mut SurfaceGeometryPlan,
    error: *mut CError,
) -> u32 {
    #[cfg(feature = "extension-sentinel2")]
    {
        create_plan(product, options, output, error, None)
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        if ffi_error_aliases(error, options)
            || ffi_error_aliases(error, output)
            || ffi_error_aliases_opaque(error, product)
        {
            return Code::InvalidArgument as u32;
        }

        call(error, || {
            ffi_byte_span(output, 1, "extension handle output")?;
            ffi_byte_span(options, 1, "extension control records")?;
            if raw_ranges_overlap(options, 1, output, 1) {
                return Err(Error::InvalidArgument(
                    "geometry output aliases options".into(),
                ));
            }
            *output = ptr::null_mut();
            for i in 0..1 {
                let control = &*options.add(i);
                abi(
                    control.abi_size,
                    std::mem::size_of::<GeometryOptions>(),
                    "extension control",
                )?;
                validate_flags(control.flags, 0, "extension control")?;
                if control.height_datum != 0 || control.dem_kind > 1 {
                    return Err(Error::InvalidArgument(
                        "invalid geometry DEM control".into(),
                    ));
                }
            }
            let _ = (product, options, output, error);
            Err(super::extension_unavailable())
        })
    }
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_surface_geometry_plan_release(
    plan: *mut SurfaceGeometryPlan,
) {
    #[cfg(feature = "extension-sentinel2")]
    {
        if !plan.is_null() {
            drop(Box::from_raw(plan));
        }
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        let _ = plan;
    }
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_surface_geometry_plan_info(
    plan: *const SurfaceGeometryPlan,
    output: *mut GeometryInfo,
    error: *mut CError,
) -> u32 {
    #[cfg(feature = "extension-sentinel2")]
    {
        if ffi_error_aliases(error, output) || ffi_error_aliases_opaque(error, plan) {
            return Code::InvalidArgument as u32;
        }
        call(error, || {
            ffi_byte_span(output, 1, "geometry info")?;
            abi(
                (*output).abi_size,
                std::mem::size_of::<GeometryInfo>(),
                "geometry info",
            )?;
            let plan = plan
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("null geometry plan".into()))?;
            *output = GeometryInfo {
                abi_size: std::mem::size_of::<GeometryInfo>() as u32,
                flags: u32::from(plan.mean_solar_angles().is_some()),
                epsg: plan.grid().epsg,
                interpolation: plan.interpolation() as u32,
                height_datum: 0,
                reserved: 0,
                width: plan.grid().width,
                height: plan.grid().height,
                staging_bytes: plan.staging_bytes()?,
                resource_count: plan.resources().count(),
                irradiance_factor: plan.angles().solar_irradiance_factor,
                metres_per_unit: plan.dem().metres_per_unit(),
                viewing_zenith: plan.angles().viewing.map(|v| v.unwrap().zenith),
                viewing_azimuth: plan.angles().viewing.map(|v| v.unwrap().azimuth),
                viewing_strategy: u32::from(matches!(
                    plan.angles().viewing_strategy,
                    SurfaceViewing::Nodal(_)
                )),
                viewing_detector_id: match plan.angles().viewing_strategy {
                    SurfaceViewing::Mean => 0,
                    SurfaceViewing::Nodal(id) => id,
                },
            };
            Ok(())
        })
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        if ffi_error_aliases(error, output) || ffi_error_aliases_opaque(error, plan) {
            return Code::InvalidArgument as u32;
        }

        call(error, || {
            ffi_byte_span(output, 1, "extension record output")?;
            initialize_versioned_output(output, "extension record", |_| true)?;
            let _ = (plan, output, error);
            Err(super::extension_unavailable())
        })
    }
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_surface_geometry_resource_path(
    plan: *const SurfaceGeometryPlan,
    index: usize,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    #[cfg(feature = "extension-sentinel2")]
    {
        if ffi_error_aliases_opaque(error, plan)
            || ffi_error_aliases(error, required)
            || raw_ranges_overlap(error, 1, buffer, capacity)
        {
            return Code::InvalidArgument as u32;
        }
        call(error, || {
            ffi_byte_span(required, 1, "geometry resource path size")?;
            if !buffer.is_null() {
                ffi_byte_span(buffer, capacity, "geometry resource path")?;
            }
            if raw_ranges_overlap(buffer, capacity, required, 1) {
                return Err(Error::InvalidArgument(
                    "resource path output overlaps size".into(),
                ));
            }
            let plan = plan
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("null surface geometry plan".into()))?;
            let path = plan.resources().nth(index).ok_or_else(|| {
                Error::InvalidArgument("geometry resource index outside inventory".into())
            })?;
            let path = path.to_str().ok_or_else(|| {
                Error::InvalidArgument("geometry resource path is not UTF8".into())
            })?;
            write_string(path, buffer, capacity, required)
        })
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        if ffi_error_aliases_opaque(error, plan)
            || ffi_error_aliases(error, required)
            || raw_ranges_overlap(error, 1, buffer, capacity)
        {
            return Code::InvalidArgument as u32;
        }

        call(error, || {
            ffi_byte_span(required, 1, "extension required count")?;
            if capacity != 0 {
                ffi_byte_span(buffer, capacity, "extension string output")?;
            }
            if raw_ranges_overlap(buffer, capacity, required, 1) {
                return Err(Error::InvalidArgument(
                    "extension string overlaps count".into(),
                ));
            }
            initialize_string_output(buffer, capacity, required);
            let _ = (plan, index, buffer, capacity, required, error);
            Err(super::extension_unavailable())
        })
    }
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_surface_geometry_workspace_bytes(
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
            ffi_byte_span(output, 1, "geometry workspace size")?;
            *output = SurfaceGeometryPlan::workspace_bytes(width, height)?;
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
pub unsafe extern "C" fn cugeo_raster_surface_geometry_illumination_workspace_bytes(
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
            ffi_byte_span(output, 1, "geometry workspace size")?;
            *output = SurfaceGeometryPlan::illumination_workspace_bytes(width, height)?;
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
#[cfg(all(feature = "cuda", feature = "extension-sentinel2"))]
#[cfg(feature = "extension-sentinel2")]
use crate::extensions::sentinel2::surface_reflectance::SurfaceGeometryPrepared as Prepared;
#[cfg(not(all(feature = "cuda", feature = "extension-sentinel2")))]
pub struct Prepared {
    _private: (),
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_surface_geometry_prepare_cuda(
    plan: *const SurfaceGeometryPlan,
    context: usize,
    maximum_rows: usize,
    stream: usize,
    output: *mut *mut Prepared,
    error: *mut CError,
) -> u32 {
    #[cfg(not(feature = "cuda"))]
    let _ = stream;
    #[cfg(feature = "extension-sentinel2")]
    {
        if ffi_error_aliases(error, output) || ffi_error_aliases_opaque(error, plan) {
            return Code::InvalidArgument as u32;
        }
        call(error, || {
            ffi_byte_span(output, 1, "geometry prepared output")?;
            *output = std::ptr::null_mut();
            let plan = plan
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("null geometry plan".into()))?;

            #[cfg(all(feature = "cuda", feature = "extension-sentinel2"))]
            {
                *output = Box::into_raw(try_box(plan.prepare_cuda(
                    context,
                    maximum_rows,
                    stream,
                )?)?);
                Ok(())
            }
            #[cfg(not(all(feature = "cuda", feature = "extension-sentinel2")))]
            {
                let _ = (plan, context, maximum_rows);
                Err(Error::Unsupported(
                "missing-capability: surface geometry requires CUDA support in raster and the selected cugeo-proj payload".into(),
            ))
            }
        })
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        if ffi_error_aliases(error, output) || ffi_error_aliases_opaque(error, plan) {
            return Code::InvalidArgument as u32;
        }

        call(error, || {
            ffi_byte_span(output, 1, "extension handle output")?;
            *output = ptr::null_mut();

            let _ = (plan, context, maximum_rows, stream, output, error);
            Err(super::extension_unavailable())
        })
    }
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_surface_geometry_prepared_release(prepared: *mut Prepared) {
    #[cfg(feature = "extension-sentinel2")]
    {
        if !prepared.is_null() {
            drop(Box::from_raw(prepared));
        }
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        let _ = prepared;
    }
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_surface_geometry_execute_cuda(
    prepared: *mut Prepared,
    origin_x: usize,
    origin_y: usize,
    coordinates: *const GeometryCoordinate,
    registration: *const f64,
    mode: u32,
    outputs: *const CRaster,
    workspace: *const CRaster,
    band_id: u32,
    stream: usize,
    error: *mut CError,
) -> u32 {
    #[cfg(not(feature = "cuda"))]
    let _ = stream;
    #[cfg(feature = "extension-sentinel2")]
    {
        geometry_execute(
            prepared,
            origin_x,
            origin_y,
            coordinates,
            registration,
            if matches!(mode, 0 | 1 | 3) {
                mode
            } else {
                u32::MAX
            },
            outputs,
            workspace,
            band_id,
            stream,
            error,
        )
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        if ffi_error_aliases_opaque(error, prepared)
            || ffi_error_aliases(error, coordinates)
            || ffi_error_aliases(error, registration)
            || ffi_error_aliases(error, outputs)
            || ffi_error_aliases(error, workspace)
        {
            return Code::InvalidArgument as u32;
        }
        call(error, || {
            ffi_byte_span(
                coordinates,
                if coordinates.is_null() { 0 } else { 2 },
                "extension control records",
            )?;
            for i in 0..(if coordinates.is_null() { 0 } else { 2 }) {
                let control = &*coordinates.add(i);
                abi(
                    control.abi_size,
                    std::mem::size_of::<GeometryCoordinate>(),
                    "extension control",
                )?;
                validate_flags(control.flags, 0, "extension control")?;
            }
            ffi_byte_span(
                outputs,
                match mode {
                    0 => 6,
                    3 => 2,
                    _ => 1,
                },
                "extension control records",
            )?;
            for i in 0..(match mode {
                0 => 6,
                3 => 2,
                _ => 1,
            }) {
                let control = &*outputs.add(i);
                abi(
                    control.abi_size,
                    std::mem::size_of::<CRaster>(),
                    "extension control",
                )?;
            }
            super::surface_reflectance::descriptors(workspace, 1)?;

            let _ = (
                prepared,
                origin_x,
                origin_y,
                coordinates,
                registration,
                mode,
                outputs,
                workspace,
                band_id,
                stream,
                error,
            );
            Err(super::extension_unavailable())
        })
    }
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_surface_geometry_sample_illumination_cuda(
    prepared: *mut Prepared,
    origin_x: usize,
    origin_y: usize,
    coordinates: *const GeometryCoordinate,
    registration: *const f64,
    output: *const CRaster,
    workspace: *const CRaster,
    stream: usize,
    error: *mut CError,
) -> u32 {
    #[cfg(not(feature = "cuda"))]
    let _ = stream;
    #[cfg(feature = "extension-sentinel2")]
    {
        geometry_execute(
            prepared,
            origin_x,
            origin_y,
            coordinates,
            registration,
            2,
            output,
            workspace,
            0,
            stream,
            error,
        )
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        if ffi_error_aliases_opaque(error, prepared)
            || ffi_error_aliases(error, coordinates)
            || ffi_error_aliases(error, registration)
            || ffi_error_aliases(error, output)
            || ffi_error_aliases(error, workspace)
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
            super::surface_reflectance::descriptors(output, 1)?;
            super::surface_reflectance::descriptors(workspace, 1)?;

            let _ = (
                prepared,
                origin_x,
                origin_y,
                coordinates,
                registration,
                output,
                workspace,
                stream,
                error,
            );
            Err(super::extension_unavailable())
        })
    }
}
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "extension-sentinel2")]
unsafe fn geometry_execute(
    prepared: *mut Prepared,
    origin_x: usize,
    origin_y: usize,
    coordinates: *const GeometryCoordinate,
    registration: *const f64,
    relative_only: u32,
    outputs: *const CRaster,
    workspace: *const CRaster,
    band_id: u32,
    stream: usize,
    error: *mut CError,
) -> u32 {
    #[cfg(not(feature = "cuda"))]
    let _ = stream;
    use super::surface_reflectance::controls;
    #[cfg(feature = "extension-sentinel2")]
    use super::surface_reflectance::descriptors;
    let output_count = match relative_only {
        0 => 6,
        3 => 2,
        _ => 1,
    };
    if controls(outputs, output_count, error)
        || controls(
            coordinates,
            if coordinates.is_null() { 0 } else { 2 },
            error,
        )
        || controls(
            registration,
            if registration.is_null() { 0 } else { 4 },
            error,
        )
        || ffi_error_aliases(error, workspace)
        || ffi_error_aliases_opaque(error, prepared)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        if relative_only > 3
            || (matches!(relative_only, 1 | 3)
                && (!coordinates.is_null() || !registration.is_null()))
            || (relative_only == 2 && (coordinates.is_null() || registration.is_null()))
        {
            return Err(Error::InvalidArgument(
                "invalid relative-azimuth execution mode".into(),
            ));
        }
        descriptors(outputs, output_count)?;
        descriptors(workspace, 1)?;
        if !coordinates.is_null() {
            ffi_byte_span(coordinates, 2, "solar coordinate descriptors")?;
            for i in 0..2 {
                abi(
                    (*coordinates.add(i)).abi_size,
                    std::mem::size_of::<GeometryCoordinate>(),
                    "solar coordinate descriptor",
                )?;
                if (*coordinates.add(i)).flags != 0 {
                    return Err(Error::InvalidArgument("solar coordinate flags".into()));
                }
            }
        }
        if !registration.is_null() {
            ffi_byte_span(registration, 4, "source registration")?;
            if coordinates.is_null() {
                return Err(Error::InvalidArgument(
                    "registered source query requires coordinates".into(),
                ));
            }
        }

        let prepared = prepared
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("null geometry prepared object".into()))?;
        #[cfg(all(feature = "cuda", feature = "extension-sentinel2"))]
        {
            if relative_only == 3 {
                let output = surface_reflectance::outputs::<2>(outputs)?;
                let [scratch] = surface_reflectance::outputs::<1>(workspace)?;
                return prepared.viewing_cuda(
                    (origin_x, origin_y),
                    output,
                    scratch,
                    band_id as usize,
                    stream,
                );
            }
            if relative_only == 1 {
                let [output] = surface_reflectance::outputs::<1>(outputs)?;
                let [scratch] = surface_reflectance::outputs::<1>(workspace)?;
                return prepared.relative_azimuth_cuda(
                    (origin_x, origin_y),
                    output,
                    scratch,
                    band_id as usize,
                    stream,
                );
            }
            if relative_only == 2 {
                let input = [
                    coordinate_view(&*coordinates)?,
                    coordinate_view(&*coordinates.add(1))?,
                ];
                let [output] = surface_reflectance::outputs::<1>(outputs)?;
                let [scratch] = surface_reflectance::outputs::<1>(workspace)?;
                return prepared.sample_registered_illumination_cuda(
                    input,
                    std::slice::from_raw_parts(registration, 4)
                        .try_into()
                        .unwrap(),
                    (origin_x, origin_y),
                    output,
                    scratch,
                    stream,
                );
            }
            let output = surface_reflectance::outputs(outputs)?;
            let [scratch] = surface_reflectance::outputs::<1>(workspace)?;
            if coordinates.is_null() {
                prepared.execute_cuda(
                    (origin_x, origin_y),
                    output,
                    scratch,
                    band_id as usize,
                    stream,
                )
            } else {
                if registration.is_null() && (origin_x != 0 || origin_y != 0) {
                    return Err(Error::InvalidArgument(
                        "solar query has nonzero destination origin".into(),
                    ));
                }
                let input = [
                    coordinate_view(&*coordinates)?,
                    coordinate_view(&*coordinates.add(1))?,
                ];
                if !registration.is_null() {
                    let r = std::slice::from_raw_parts(registration, 4)
                        .try_into()
                        .unwrap();
                    return prepared.sample_registered_solar_cuda(
                        input,
                        r,
                        (origin_x, origin_y),
                        output,
                        scratch,
                        band_id as usize,
                        stream,
                    );
                }
                prepared.sample_solar_cuda(
                    input[0],
                    input[1],
                    output,
                    scratch,
                    band_id as usize,
                    stream,
                )
            }
        }
        #[cfg(not(all(feature = "cuda", feature = "extension-sentinel2")))]
        {
            let _ = (prepared, origin_x, origin_y, band_id);
            Err(Error::Unsupported(
                "missing-capability: surface geometry requires CUDA support in raster and the selected cugeo-proj payload".into(),
            ))
        }
    })
}

#[cfg(test)]
include!("../../../tests/abi/generated/extensions_sentinel2_ffi_surface_geometry.rs");

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_source_illumination_workspace_bytes(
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
            ffi_byte_span(output, 1, "illumination workspace output")?;
            *output = crate::extensions::sentinel2::surface_reflectance::source_illumination_workspace_bytes(width, height)?;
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
pub unsafe extern "C" fn cugeo_raster_source_illumination_cuda(
    input: *const GeometryCoordinate,
    output: *const CRaster,
    scratch: *const CRaster,
    registration: *const f64,
    origin_x: usize,
    origin_y: usize,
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
        if controls(input, 6, error)
            || controls(output, 1, error)
            || controls(scratch, 1, error)
            || controls(registration, 4, error)
        {
            return Code::InvalidArgument as u32;
        }
        call(error, || {
            ffi_byte_span(input, 6, "physical solar inputs")?;
            ffi_byte_span(registration, 4, "source registration")?;
            descriptors(output, 1)?;
            descriptors(scratch, 1)?;
            #[cfg(not(all(feature = "cuda", feature = "extension-sentinel2")))]
            for i in 0..6 {
                let c = &*input.add(i);
                abi(
                    c.abi_size,
                    std::mem::size_of::<GeometryCoordinate>(),
                    "physical solar coordinate",
                )?;
                if c.flags != 0 {
                    return Err(Error::InvalidArgument("physical solar flags".into()));
                }
            }

            #[cfg(all(feature = "cuda", feature = "extension-sentinel2"))]
            {
                let values = [
                    coordinate_view(&*input.add(0))?,
                    coordinate_view(&*input.add(1))?,
                    coordinate_view(&*input.add(2))?,
                    coordinate_view(&*input.add(3))?,
                    coordinate_view(&*input.add(4))?,
                    coordinate_view(&*input.add(5))?,
                ];
                let [out] = surface_reflectance::outputs::<1>(output)?;
                let [work] = surface_reflectance::outputs::<1>(scratch)?;
                crate::extensions::sentinel2::surface_reflectance::source_illumination_cuda(
                    values,
                    out,
                    work,
                    std::slice::from_raw_parts(registration, 4)
                        .try_into()
                        .unwrap(),
                    (origin_x, origin_y),
                    stream,
                )
            }
            #[cfg(not(all(feature = "cuda", feature = "extension-sentinel2")))]
            {
                let _ = (origin_x, origin_y);
                Err(Error::Unsupported(
                    "missing-capability: source illumination requires cuda".into(),
                ))
            }
        })
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        use super::surface_reflectance::controls;
        #[cfg(feature = "extension-sentinel2")]
        use super::surface_reflectance::descriptors;
        if controls(input, 6, error)
            || controls(output, 1, error)
            || controls(scratch, 1, error)
            || controls(registration, 4, error)
        {
            return Code::InvalidArgument as u32;
        }

        call(error, || {
            ffi_byte_span(input, 6, "extension control records")?;
            for i in 0..6 {
                let control = &*input.add(i);
                abi(
                    control.abi_size,
                    std::mem::size_of::<GeometryCoordinate>(),
                    "extension control",
                )?;
                validate_flags(control.flags, 0, "extension control")?;
            }
            super::surface_reflectance::descriptors(output, 1)?;
            super::surface_reflectance::descriptors(scratch, 1)?;

            let _ = (
                input,
                output,
                scratch,
                registration,
                origin_x,
                origin_y,
                stream,
                error,
            );
            Err(super::extension_unavailable())
        })
    }
}

#[cfg(not(feature = "extension-sentinel2"))]
pub struct SurfaceGeometryPlan {
    _private: (),
}

#[cfg(all(cugeo_native_ortho, feature = "extension-sentinel2"))]
mod shared_dem {
    use super::*;
    use std::sync::Arc;
    #[cfg(feature = "cuda")]
    type Upload = Arc<crate::extensions::sentinel2::surface_reflectance::SurfaceDemUpload>;
    #[cfg(not(feature = "cuda"))]
    pub struct Upload;

    fn aliases<T, U>(input: *const T, output: *mut U, error: *mut CError) -> bool {
        ffi_error_aliases(error, input)
            || ffi_error_aliases(error, output)
            || raw_ranges_overlap(input, 1, output, 1)
    }

    #[no_mangle]
    pub unsafe extern "C" fn cugeo_local_surface_dem_create(
        options: *const GeometryOptions,
        output: *mut *mut Arc<SurfaceDem>,
        error: *mut CError,
    ) -> u32 {
        if aliases(options, output, error) {
            return Code::InvalidArgument as u32;
        }
        call(error, || {
            ffi_byte_span(output, 1, "DEM output")?;
            *output = std::ptr::null_mut();
            ffi_byte_span(options, 1, "DEM options")?;
            abi(
                (*options).abi_size,
                std::mem::size_of::<GeometryOptions>(),
                "DEM options",
            )?;
            *output = Box::into_raw(try_box(Arc::new(load_dem(&*options, None)?))?);
            Ok(())
        })
    }
    #[no_mangle]
    pub unsafe extern "C" fn cugeo_local_surface_dem_release(handle: *mut Arc<SurfaceDem>) {
        if !handle.is_null() {
            drop(Box::from_raw(handle));
        }
    }
    #[no_mangle]
    pub unsafe extern "C" fn cugeo_local_surface_dem_bytes(
        handle: *const Arc<SurfaceDem>,
        output: *mut usize,
        error: *mut CError,
    ) -> u32 {
        if aliases(handle, output, error) {
            return Code::InvalidArgument as u32;
        }
        call(error, || {
            ffi_byte_span(output, 1, "DEM bytes")?;
            *output = 0;
            let dem = handle
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("null DEM owner".into()))?;
            *output = dem.values.capacity() * 8;
            Ok(())
        })
    }
    #[no_mangle]
    pub unsafe extern "C" fn cugeo_local_surface_geometry_plan_create_with_dem(
        product: *const Sentinel2Product,
        options: *const GeometryOptions,
        dem: *const Arc<SurfaceDem>,
        output: *mut *mut SurfaceGeometryPlan,
        error: *mut CError,
    ) -> u32 {
        if aliases(dem, output, error) {
            return Code::InvalidArgument as u32;
        }
        if dem.is_null() {
            return call(error, || {
                ffi_byte_span(output, 1, "geometry output")?;
                *output = std::ptr::null_mut();
                Err(Error::InvalidArgument("null shared DEM".into()))
            });
        }
        create_plan(product, options, output, error, Some(&*dem))
    }
    #[no_mangle]
    pub unsafe extern "C" fn cugeo_local_surface_dem_upload(
        dem: *const Arc<SurfaceDem>,
        context: usize,
        stream: usize,
        output: *mut *mut Upload,
        error: *mut CError,
    ) -> u32 {
        if aliases(dem, output, error) {
            return Code::InvalidArgument as u32;
        }
        call(error, || {
            ffi_byte_span(output, 1, "DEM upload output")?;
            *output = std::ptr::null_mut();
            let dem = dem
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("null DEM owner".into()))?;
            #[cfg(feature = "cuda")]
            {
                *output = Box::into_raw(try_box(
                    crate::extensions::sentinel2::surface_reflectance::SurfaceDemUpload::new(
                        dem.clone(),
                        context,
                        stream,
                    )?,
                )?);
                Ok(())
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = (dem, context, stream);
                Err(Error::Unsupported("DEM upload requires CUDA".into()))
            }
        })
    }
    #[no_mangle]
    pub unsafe extern "C" fn cugeo_local_surface_dem_upload_release(handle: *mut Upload) {
        if !handle.is_null() {
            drop(Box::from_raw(handle));
        }
    }
    #[no_mangle]
    pub unsafe extern "C" fn cugeo_local_surface_dem_upload_bytes(
        handle: *const Upload,
        output: *mut usize,
        error: *mut CError,
    ) -> u32 {
        if aliases(handle, output, error) {
            return Code::InvalidArgument as u32;
        }
        call(error, || {
            ffi_byte_span(output, 1, "DEM upload bytes")?;
            *output = 0;
            let handle = handle
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("null DEM upload".into()))?;
            #[cfg(feature = "cuda")]
            {
                *output = handle.nbytes();
                Ok(())
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = handle;
                Err(Error::Unsupported("DEM upload requires CUDA".into()))
            }
        })
    }
    #[no_mangle]
    pub unsafe extern "C" fn cugeo_local_surface_geometry_prepare_with_dem(
        plan: *const SurfaceGeometryPlan,
        upload: *const Upload,
        context: usize,
        maximum_rows: usize,
        stream: usize,
        output: *mut *mut Prepared,
        error: *mut CError,
    ) -> u32 {
        if aliases(plan, output, error) || aliases(upload, output, error) {
            return Code::InvalidArgument as u32;
        }
        call(error, || {
            ffi_byte_span(output, 1, "shared geometry output")?;
            *output = std::ptr::null_mut();
            let plan = plan
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("null geometry plan".into()))?;
            let upload = upload
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("null DEM upload".into()))?;
            #[cfg(feature = "cuda")]
            {
                *output = Box::into_raw(try_box(plan.prepare_cuda_with_dem(
                    context,
                    maximum_rows,
                    stream,
                    upload.clone(),
                )?)?);
                Ok(())
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = (plan, upload, context, maximum_rows, stream);
                Err(Error::Unsupported("surface geometry requires CUDA".into()))
            }
        })
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::{
            ffi::CString,
            fs,
            time::{SystemTime, UNIX_EPOCH},
        };

        // On-demand CPU control of immutable orthometric snapshots and leases.
        #[test]
        fn orthometric_snapshot_identity_and_lease() {
            let root = std::env::temp_dir().join(format!(
                "cugeo-dem-{}-{}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            fs::create_dir(&root).unwrap();
            let path = root.join("N00E000.hgt");
            let n = 1201usize;
            let expected = (0..n * n)
                .map(|i| ((i / n + 3 * (i % n)) % 30000) as i16 - 10000)
                .collect::<Vec<_>>();
            let bytes = expected
                .iter()
                .flat_map(|v| v.to_be_bytes())
                .collect::<Vec<_>>();
            fs::write(&path, &bytes).unwrap();
            let directory = CString::new(root.to_str().unwrap()).unwrap();
            let cells = [0i32, 0];
            let options = GeometryOptions {
                abi_size: std::mem::size_of::<GeometryOptions>() as u32,
                metres_per_unit: 1.0,
                dem_path: directory.as_ptr(),
                hgt_cells: cells.as_ptr(),
                hgt_cell_count: 1,
                ..unsafe { std::mem::zeroed() }
            };
            let mut error: CError = unsafe { std::mem::zeroed() };
            error.abi_size = std::mem::size_of::<CError>() as u32;
            let mut owner = std::ptr::null_mut();
            unsafe {
                assert_eq!(
                    cugeo_local_surface_dem_create(&options, &mut owner, &mut error),
                    0
                );
                let lease = load_dem(&options, Some(&*owner)).unwrap();
                assert!(Arc::ptr_eq(&lease.values, &(*owner).values));
                let mut capacity = 0;
                assert_eq!(
                    cugeo_local_surface_dem_bytes(owner, &mut capacity, &mut error),
                    0
                );
                assert!(capacity >= expected.len() * 8);
                let replacement = root.join("replacement");
                fs::write(&replacement, &bytes).unwrap();
                fs::rename(replacement, &path).unwrap();
                assert!(matches!(
                    load_dem(&options, Some(&*owner)),
                    Err(Error::InvalidArgument(_))
                ));
                cugeo_local_surface_dem_release(owner);
                assert_eq!(lease.values.len(), expected.len());
                for (actual, expected) in lease.values.iter().zip(&expected) {
                    assert_eq!(*actual, f64::from(*expected));
                }
                owner = std::ptr::null_mut();
                assert_eq!(
                    cugeo_local_surface_dem_create(&options, &mut owner, &mut error),
                    0
                );
                cugeo_local_surface_dem_release(owner);
                assert_eq!(
                    cugeo_local_surface_dem_create(std::ptr::null(), &mut owner, &mut error),
                    Code::InvalidArgument as u32
                );
                assert!(owner.is_null());
            }
            fs::remove_dir_all(root).unwrap();
        }
    }
}
