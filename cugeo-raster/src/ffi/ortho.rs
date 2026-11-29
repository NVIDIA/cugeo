// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

fn checked_pixels(width: usize, height: usize, name: &str) -> Result<usize> {
    width
        .checked_mul(height)
        .ok_or_else(|| Error::Buffer(format!("{name} pixel count overflows size_t")))
}

fn required_range(pointer: *const c_void, bytes: usize, name: &str) -> Result<FfiByteSpan> {
    if pointer.is_null() {
        return Err(Error::Buffer(format!("{name} pointer is null")));
    }
    FfiByteSpan::new(pointer as usize, bytes, name)
}

fn optional_range(pointer: *const c_void, bytes: usize, name: &str) -> Result<Option<FfiByteSpan>> {
    if pointer.is_null() {
        return if bytes == 0 {
            Ok(None)
        } else {
            Err(Error::Buffer(format!(
                "{name} pointer is null with nonzero extent"
            )))
        };
    }
    required_range(pointer, bytes, name).map(Some)
}

fn validate_terrain_options(options: &CTerrainOptionsV1) -> Result<()> {
    validate_v1_header(
        options.abi_size,
        std::mem::size_of::<CTerrainOptionsV1>(),
        options.flags,
        "terrain_options",
    )?;
    if options.reserved0 != 0 || options.reserved1 != 0 {
        return Err(Error::InvalidArgument(
            "terrain_options reserved fields must be zero".into(),
        ));
    }
    validate_zero_reserved(&options.reserved, "terrain_options")?;
    if options.has_nodata > 1 {
        return Err(Error::InvalidArgument(
            "terrain_options.has_nodata must be zero or one".into(),
        ));
    }
    Ok(())
}

fn terrain_plan_from_options(options: &CTerrainOptionsV1) -> Result<TerrainPlan> {
    validate_terrain_options(options)?;
    TerrainPlan::raster(
        TerrainGrid::new(options.width, options.height, options.transform, unsafe {
            crate::crs::definition(options.crs)?
        })?,
        TerrainOptions {
            interpolation: Interpolation::from_u32(options.interpolation)?,
            dtype: TerrainDataType::from_u32(options.dtype)?,
            scale: options.scale,
            offset: options.offset,
            nodata: (options.has_nodata == 1).then_some(options.nodata),
            units: TerrainUnit::from_u32(options.units)?,
            vertical_reference: TerrainVerticalReference::from_u32(options.vertical_reference)?,
        },
    )
}

unsafe fn terrain_plan_ref<'a>(plan: *const Arc<TerrainPlan>) -> Result<&'a Arc<TerrainPlan>> {
    plan.as_ref()
        .ok_or_else(|| Error::InvalidArgument("terrain plan is null".into()))
}

fn validate_orthorect_options(options: &COrthorectOptionsV1) -> Result<()> {
    validate_v1_header(
        options.abi_size,
        std::mem::size_of::<COrthorectOptionsV1>(),
        options.flags,
        "orthorect_options",
    )?;
    validate_zero_reserved(&options.reserved, "orthorect_options")?;
    if options.has_terrain_coordinate_epoch > 1 {
        return Err(Error::InvalidArgument(
            "orthorect_options.has_terrain_coordinate_epoch must be zero or one".into(),
        ));
    }
    if options.terrain_vertical_crs.is_null()
        && (!options.terrain_grid_directory.is_null() || options.has_terrain_coordinate_epoch != 0)
    {
        return Err(Error::InvalidArgument(
            "orthorect_options terrain grid directory and epoch require terrain_vertical_crs"
                .into(),
        ));
    }
    if options.has_source_nodata > 1 {
        return Err(Error::InvalidArgument(
            "orthorect_options.has_source_nodata must be zero or one".into(),
        ));
    }
    Ok(())
}

fn validate_terrain_io_descriptor(io: &CTerrainIoV1) -> Result<(TerrainDataType, usize)> {
    validate_v1_header(
        io.abi_size,
        std::mem::size_of::<CTerrainIoV1>(),
        io.flags,
        "terrain_io",
    )?;
    if io.reserved0 != 0 {
        return Err(Error::InvalidArgument(
            "terrain_io.reserved0 must be zero".into(),
        ));
    }
    validate_zero_reserved(&io.reserved, "terrain_io")?;
    let dtype = TerrainDataType::from_u32(io.dtype)?;
    if io.width == 0 || io.height == 0 {
        return Err(Error::InvalidArgument(
            "terrain IO width and height must be nonzero".into(),
        ));
    }
    io.origin_x
        .checked_add(io.width)
        .and_then(|_| io.origin_y.checked_add(io.height))
        .ok_or_else(|| Error::Buffer("terrain IO window overflows size_t".into()))?;
    let item = dtype.size();
    if io.row_stride_bytes < item
        || io.pixel_stride_bytes < item
        || io.row_stride_bytes % item != 0
        || io.pixel_stride_bytes % item != 0
        || (io.data as usize) % item != 0
    {
        return Err(Error::Buffer(
            "terrain IO pointer and positive strides must be native-element aligned".into(),
        ));
    }
    let required = TerrainView::required_bytes(
        io.width,
        io.height,
        io.row_stride_bytes,
        io.pixel_stride_bytes,
        dtype,
    )?;
    if required > io.extent_bytes {
        return Err(Error::Buffer(format!(
            "terrain IO needs {required} bytes but extent is {}",
            io.extent_bytes
        )));
    }
    required_range(io.data.cast_const(), required, "terrain IO")?;
    let validity_required = checked_pixels(io.width, io.height, "terrain validity")?.div_ceil(8);
    if io.validity.is_null() {
        if io.validity_bytes != 0 {
            return Err(Error::Buffer(
                "terrain validity is null with nonzero extent".into(),
            ));
        }
    } else {
        if io.validity_bytes < validity_required {
            return Err(Error::Buffer("terrain validity bitmap is too small".into()));
        }
        required_range(io.validity.cast(), io.validity_bytes, "terrain validity")?;
    }
    Ok((dtype, required))
}

#[cfg(feature = "orthorect")]
unsafe fn terrain_view_from_io<'a>(io: &CTerrainIoV1) -> Result<TerrainView<'a>> {
    let (dtype, _) = validate_terrain_io_descriptor(io)?;
    let validity = optional_slice(io.validity, io.validity_bytes, "terrain validity")?;
    TerrainView::from_raw_window(
        io.data.cast_const().cast(),
        io.extent_bytes,
        io.origin_x,
        io.origin_y,
        io.width,
        io.height,
        io.row_stride_bytes,
        io.pixel_stride_bytes,
        dtype,
        validity,
    )
}

fn validate_tile_descriptor(tile: &COrthorectTileV1) -> Result<()> {
    validate_v1_header(
        tile.abi_size,
        std::mem::size_of::<COrthorectTileV1>(),
        tile.flags,
        "orthorect_tile",
    )?;
    validate_zero_reserved(&tile.reserved, "orthorect_tile")
}

#[cfg(feature = "orthorect")]
fn orthorect_tile_from_descriptor(tile: &COrthorectTileV1) -> Result<OrthorectifyTile> {
    validate_tile_descriptor(tile)?;
    OrthorectifyTile::new(tile.x, tile.y, tile.width, tile.height)
}

fn empty_geometry_result() -> CGeometryResultV1 {
    CGeometryResultV1 {
        abi_size: std::mem::size_of::<CGeometryResultV1>() as u32,
        flags: 0,
        tile_x: 0,
        tile_y: 0,
        tile_width: 0,
        tile_height: 0,
        has_source_window: 0,
        reserved0: 0,
        source_x: 0,
        source_y: 0,
        source_width: 0,
        source_height: 0,
        eligible_pixels: 0,
        rejected_pixels: 0,
        horizontal_coordinate_failures: 0,
        terrain_coordinate_failures: 0,
        terrain_coverage_failures: 0,
        terrain_nodata_failures: 0,
        terrain_vertical_failures: 0,
        sensor_footprint_failures: 0,
        sensor_numerical_failures: 0,
        source_coverage_failures: 0,
        source_nodata_failures: 0,
        reserved: [0; 4],
    }
}

fn empty_orthorect_result() -> COrthorectResultV1 {
    COrthorectResultV1 {
        abi_size: std::mem::size_of::<COrthorectResultV1>() as u32,
        flags: 0,
        tile_x: 0,
        tile_y: 0,
        tile_width: 0,
        tile_height: 0,
        has_source_window: 0,
        has_source_origin: 0,
        source_x: 0,
        source_y: 0,
        source_width: 0,
        source_height: 0,
        source_origin_x: 0,
        source_origin_y: 0,
        valid_pixels: 0,
        horizontal_coordinate_failures: 0,
        terrain_coordinate_failures: 0,
        terrain_coverage_failures: 0,
        terrain_nodata_failures: 0,
        terrain_vertical_failures: 0,
        sensor_footprint_failures: 0,
        sensor_numerical_failures: 0,
        source_coverage_failures: 0,
        source_nodata_failures: 0,
        reserved: [0; 4],
    }
}

unsafe fn initialize_geometry_result(result: *mut CGeometryResultV1) {
    if let Some(result) = result.as_mut() {
        *result = empty_geometry_result();
    }
}

unsafe fn initialize_orthorect_result(result: *mut COrthorectResultV1) {
    if let Some(result) = result.as_mut() {
        *result = empty_orthorect_result();
    }
}

#[cfg(feature = "orthorect")]
fn write_geometry_result(
    receipt: &OrthorectifyGeometryReceipt,
    rejected_pixels: u64,
    result: &mut CGeometryResultV1,
) {
    result.tile_x = receipt.tile.x;
    result.tile_y = receipt.tile.y;
    result.tile_width = receipt.tile.width;
    result.tile_height = receipt.tile.height;
    if let Some(window) = receipt.source_window {
        result.has_source_window = 1;
        result.source_x = window.x;
        result.source_y = window.y;
        result.source_width = window.width;
        result.source_height = window.height;
    }
    result.eligible_pixels = receipt.eligible_pixels;
    result.rejected_pixels = rejected_pixels;
    let failures = receipt.failures;
    result.horizontal_coordinate_failures = failures.horizontal_coordinate;
    result.terrain_coordinate_failures = failures.terrain_coordinate;
    result.terrain_coverage_failures = failures.terrain_coverage;
    result.terrain_nodata_failures = failures.terrain_nodata;
    result.terrain_vertical_failures = failures.terrain_vertical;
    result.sensor_footprint_failures = failures.sensor_footprint;
    result.sensor_numerical_failures = failures.sensor_numerical;
    result.source_coverage_failures = failures.source_coverage;
    result.source_nodata_failures = failures.source_nodata;
}

#[cfg(feature = "orthorect")]
fn write_orthorect_result(receipt: &OrthorectifyReceipt, result: &mut COrthorectResultV1) {
    result.tile_x = receipt.tile.x;
    result.tile_y = receipt.tile.y;
    result.tile_width = receipt.tile.width;
    result.tile_height = receipt.tile.height;
    if let Some(window) = receipt.source_window {
        result.has_source_window = 1;
        result.source_x = window.x;
        result.source_y = window.y;
        result.source_width = window.width;
        result.source_height = window.height;
    }
    if let Some((x, y)) = receipt.source_origin {
        result.has_source_origin = 1;
        result.source_origin_x = x;
        result.source_origin_y = y;
    }
    result.valid_pixels = receipt.valid_pixels;
    let failures = receipt.failures;
    result.horizontal_coordinate_failures = failures.horizontal_coordinate;
    result.terrain_coordinate_failures = failures.terrain_coordinate;
    result.terrain_coverage_failures = failures.terrain_coverage;
    result.terrain_nodata_failures = failures.terrain_nodata;
    result.terrain_vertical_failures = failures.terrain_vertical;
    result.sensor_footprint_failures = failures.sensor_footprint;
    result.sensor_numerical_failures = failures.sensor_numerical;
    result.source_coverage_failures = failures.source_coverage;
    result.source_nodata_failures = failures.source_nodata;
}

#[cfg(feature = "orthorect")]
fn json_number(value: f64) -> String {
    if value.is_nan() {
        "\"NaN\"".into()
    } else if value == f64::INFINITY {
        "\"Infinity\"".into()
    } else if value == f64::NEG_INFINITY {
        "\"-Infinity\"".into()
    } else {
        value.to_string()
    }
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_terrain_plan_create_raster(
    options: *const CTerrainOptionsV1,
    output: *mut *mut Arc<TerrainPlan>,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "output terrain-plan pointer is null".into(),
            ));
        }
        *output = ptr::null_mut();
        let options = options
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("terrain options are null".into()))?;
        *output = Box::into_raw(Box::new(Arc::new(terrain_plan_from_options(options)?)));
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_terrain_plan_release(plan: *mut Arc<TerrainPlan>) {
    release_boxed(plan);
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_terrain_plan_close_v1(
    plan: *mut *mut Arc<TerrainPlan>,
    error: *mut CError,
) -> u32 {
    close_owned_ffi_slot(
        plan,
        error,
        "terrain plan handle pointer is null",
        cugeo_raster_terrain_plan_release,
    )
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_terrain_plan_explain(
    plan: *const Arc<TerrainPlan>,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    initialize_string_output(buffer, capacity, required);
    call(error, || {
        write_string(
            &terrain_plan_ref(plan)?.explain_json(),
            buffer,
            capacity,
            required,
        )
    })
}

#[cfg(feature = "orthorect")]
unsafe fn orthorect_plan_ref<'a>(plan: *const c_void) -> Result<&'a Arc<OrthorectifyPlan>> {
    plan.cast::<Arc<OrthorectifyPlan>>()
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("orthorectification plan is null".into()))
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_orthorect_plan_create(
    sensor: *const SensorModelHandle,
    terrain: *const Arc<TerrainPlan>,
    options: *const COrthorectOptionsV1,
    output: *mut *mut c_void,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "output orthorectification-plan pointer is null".into(),
            ));
        }
        *output = ptr::null_mut();
        let options = options
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("orthorectification options are null".into()))?;
        validate_orthorect_options(options)?;
        let sensor = sensor_model_ref(sensor)?;
        let terrain = terrain_plan_ref(terrain)?;
        #[cfg(not(feature = "orthorect"))]
        {
            let _ = (sensor, terrain);
            return Err(Error::Unsupported(
                "library was built without the orthorect feature".into(),
            ));
        }
        #[cfg(feature = "orthorect")]
        {
            let datum = if options.terrain_vertical_crs.is_null() {
                None
            } else {
                if options.terrain_grid_directory.is_null() {
                    return Err(Error::InvalidArgument(
                        "orthorect_options.terrain_grid_directory is required with a vertical datum"
                            .into(),
                    ));
                }
                let directory = std::ffi::CStr::from_ptr(options.terrain_grid_directory)
                    .to_str()
                    .map_err(|_| {
                        Error::InvalidArgument(
                            "orthorect_options.terrain_grid_directory must be UTF-8".into(),
                        )
                    })?;
                Some(TerrainVerticalDatum::new(
                    crate::crs::definition(options.terrain_vertical_crs)?,
                    directory,
                    (options.has_terrain_coordinate_epoch == 1)
                        .then_some(options.terrain_coordinate_epoch),
                ))
            };
            let orthorect_options = OrthorectifyOptions::new(
                options.source_width,
                options.source_height,
                options.source_bands,
                DataType::from_u32(options.source_dtype)?,
                OrthorectifyGrid::new(
                    options.destination_width,
                    options.destination_height,
                    options.destination_transform,
                    crate::crs::definition(options.destination_crs)?,
                )?,
                WarpOptions {
                    nodata_policy: crate::warp::NodataPolicy::AnyBand,
                    invalid_output_policy: crate::warp::InvalidOutputPolicy::Fill,
                    interpolation: Interpolation::from_u32(options.interpolation)?,
                    source_nodata: (options.has_source_nodata == 1)
                        .then_some(options.source_nodata),
                    output_fill: options.output_fill,
                },
            )?;
            let sensor = Arc::new(sensor.clone());
            let plan = match datum {
                Some(datum) => OrthorectifyPlan::with_vertical_datum(
                    sensor,
                    Arc::clone(terrain),
                    orthorect_options,
                    datum,
                )?,
                None => OrthorectifyPlan::new(sensor, Arc::clone(terrain), orthorect_options)?,
            };
            *output = Box::into_raw(Box::new(Arc::new(plan))).cast();
            Ok(())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_orthorect_plan_release(plan: *mut c_void) {
    #[cfg(feature = "orthorect")]
    release_boxed(plan.cast::<Arc<OrthorectifyPlan>>());
    #[cfg(not(feature = "orthorect"))]
    let _ = plan;
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_orthorect_plan_close_v1(
    plan: *mut *mut c_void,
    error: *mut CError,
) -> u32 {
    #[cfg(not(feature = "orthorect"))]
    return unavailable_owned_ffi_slot(
        plan,
        error,
        "orthorectification plan handle pointer is null",
        Error::Unsupported("library was built without the orthorect feature".into()),
    );
    #[cfg(feature = "orthorect")]
    close_owned_ffi_slot(
        plan.cast::<*mut Arc<OrthorectifyPlan>>(),
        error,
        "orthorectification plan handle pointer is null",
        release_boxed,
    )
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_orthorect_plan_explain(
    plan: *const c_void,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    initialize_string_output(buffer, capacity, required);
    call(error, || {
        if plan.is_null() {
            return Err(Error::InvalidArgument(
                "orthorectification plan is null".into(),
            ));
        }
        #[cfg(not(feature = "orthorect"))]
        {
            let _ = (buffer, capacity, required);
            return Err(Error::Unsupported(
                "library was built without the orthorect feature".into(),
            ));
        }
        #[cfg(feature = "orthorect")]
        {
            let plan = orthorect_plan_ref(plan)?;
            let options = plan.options();
            let image = options.image_options();
            let nodata = image
                .source_nodata
                .map(json_number)
                .unwrap_or_else(|| "null".into());
            let interpolation = match image.interpolation {
                Interpolation::Nearest => "nearest",
                Interpolation::Bilinear => "bilinear",
            };
            let dtype = match options.dtype() {
                DataType::U8 => "uint8",
                DataType::U16 => "uint16",
                DataType::F32 => "float32",
            };
            let destination = options.destination();
            let sensor = plan.sensor().explain();
            let explanation = format!(
                concat!(
                    "{{\"schema_version\":2,\"kind\":\"rpc00b-raster-dem\",",
                    "\"source\":{{\"shape\":[{},{},{}],\"dtype\":\"{}\"}},",
                    "\"destination\":{{\"shape\":[{},{}],\"crs\":{},",
                    "\"transform\":{:?},\"grid_convention\":\"pixel-corner\"}},",
                    "\"image\":{{\"interpolation\":\"{}\",\"source_nodata\":{},",
                    "\"output_fill\":{}}},\"sensor\":{{\"kind\":\"{}\",",
                    "\"coefficient_count\":{},\"has_explicit_footprint\":{}}},",
                    "\"terrain\":{},\"vertical_datum\":{},",
                    "\"host_geometry\":{},\"cuda_geometry\":{}}}"
                ),
                options.source_height(),
                options.source_width(),
                options.bands(),
                dtype,
                destination.height(),
                destination.width(),
                serde_json::to_string(destination.crs()).expect("serialize destination CRS"),
                destination.transform(),
                interpolation,
                nodata,
                json_number(image.output_fill),
                sensor.kind().name(),
                sensor.coefficient_count(),
                sensor.has_explicit_footprint(),
                plan.terrain().explain_json(),
                plan.vertical_route()
                    .map_or_else(|| "null".into(), |route| route.explain_json()),
                true,
                cfg!(feature = "cuda"),
            );
            write_string(&explanation, buffer, capacity, required)
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_orthorect_plan_scratch_bytes(
    plan: *const c_void,
    tile: *const COrthorectTileV1,
    bytes: *mut usize,
    alignment: *mut usize,
    error: *mut CError,
) -> u32 {
    if let Some(bytes) = bytes.as_mut() {
        *bytes = 0;
    }
    if let Some(alignment) = alignment.as_mut() {
        *alignment = 0;
    }
    call(error, || {
        if bytes.is_null() || alignment.is_null() {
            return Err(Error::InvalidArgument(
                "scratch bytes and alignment output pointers must be non-null".into(),
            ));
        }
        if plan.is_null() {
            return Err(Error::InvalidArgument(
                "orthorectification plan is null".into(),
            ));
        }
        let tile = tile
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("orthorectification tile is null".into()))?;
        validate_tile_descriptor(tile)?;
        #[cfg(not(feature = "orthorect"))]
        return Err(Error::Unsupported(
            "library was built without the orthorect feature".into(),
        ));
        #[cfg(feature = "orthorect")]
        {
            let layout = orthorect_plan_ref(plan)?
                .geometry_host_scratch_layout(orthorect_tile_from_descriptor(tile)?)?;
            *bytes = layout.bytes;
            *alignment = layout.alignment;
            Ok(())
        }
    })
}

unsafe fn validate_geometry_result_output(result: *mut CGeometryResultV1) -> Result<()> {
    let result = result
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("geometry result pointer is null".into()))?;
    validate_v1_header(
        result.abi_size,
        std::mem::size_of::<CGeometryResultV1>(),
        result.flags,
        "geometry_result",
    )?;
    if result.reserved0 != 0 {
        return Err(Error::InvalidArgument(
            "geometry_result.reserved0 must be zero".into(),
        ));
    }
    validate_zero_reserved(&result.reserved, "geometry_result")
}

unsafe fn validate_orthorect_result_output(result: *mut COrthorectResultV1) -> Result<()> {
    let result = result.as_ref().ok_or_else(|| {
        Error::InvalidArgument("orthorectification result pointer is null".into())
    })?;
    validate_v1_header(
        result.abi_size,
        std::mem::size_of::<COrthorectResultV1>(),
        result.flags,
        "orthorect_result",
    )?;
    validate_zero_reserved(&result.reserved, "orthorect_result")
}

fn raster_is_zero(raster: &CRaster) -> bool {
    raster.abi_size == 0
        && raster.dtype == 0
        && raster.data.is_null()
        && raster.extent_bytes == 0
        && raster.width == 0
        && raster.height == 0
        && raster.bands == 0
        && raster.row_stride_bytes == 0
        && raster.pixel_stride_bytes == 0
        && raster.band_stride_bytes == 0
}

fn ortho_raster_range(raster: &CRaster, name: &str) -> Result<FfiByteSpan> {
    required_range(raster.data.cast_const(), raster.extent_bytes, name)
}

#[cfg(feature = "orthorect")]
unsafe fn orthorect_geometry_ref<'a>(
    geometry: *const COrthorectGeometry,
) -> Result<&'a COrthorectGeometry> {
    geometry
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("orthorectification geometry is null".into()))
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_orthorect_geometry_host(
    plan: *const c_void,
    terrain: *const CTerrainIoV1,
    tile: *const COrthorectTileV1,
    scratch: *mut c_void,
    scratch_bytes: usize,
    output: *mut *mut COrthorectGeometry,
    result: *mut CGeometryResultV1,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "output geometry pointer is null".into(),
            ));
        }
        *output = ptr::null_mut();
        validate_geometry_result_output(result)?;
        initialize_geometry_result(result);
        if plan.is_null() {
            return Err(Error::InvalidArgument(
                "orthorectification plan is null".into(),
            ));
        }
        let terrain = terrain
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("terrain IO is null".into()))?;
        let (_, terrain_required) = validate_terrain_io_descriptor(terrain)?;
        let tile = tile
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("orthorectification tile is null".into()))?;
        validate_tile_descriptor(tile)?;
        if scratch.is_null() {
            return Err(Error::Buffer("host geometry scratch is null".into()));
        }
        required_range(scratch.cast_const(), scratch_bytes, "host geometry scratch")?;
        #[cfg(not(feature = "orthorect"))]
        {
            let _ = terrain_required;
            return Err(Error::Unsupported(
                "library was built without the orthorect feature".into(),
            ));
        }
        #[cfg(feature = "orthorect")]
        {
            let plan = orthorect_plan_ref(plan)?;
            let tile = orthorect_tile_from_descriptor(tile)?;
            let layout = plan.geometry_host_scratch_layout(tile)?;
            if scratch_bytes < layout.bytes {
                return Err(Error::Buffer(format!(
                    "host geometry scratch needs {} bytes but extent is {scratch_bytes}",
                    layout.bytes
                )));
            }
            if (scratch as usize) % layout.alignment != 0 {
                return Err(Error::Buffer(format!(
                    "host geometry scratch must be aligned to {} bytes",
                    layout.alignment
                )));
            }
            let _ = required_range(scratch.cast_const(), layout.bytes, "host geometry scratch")?;
            let _ = required_range(terrain.data.cast_const(), terrain_required, "terrain IO")?;

            let terrain_view = terrain_view_from_io(terrain)?;
            let scratch_slice = slice::from_raw_parts_mut(scratch.cast::<u8>(), layout.bytes);
            let geometry = plan.geometry_host_into(terrain_view, tile, scratch_slice)?;
            let rejected = (layout.pixels as u64)
                .checked_sub(geometry.receipt().eligible_pixels)
                .ok_or_else(|| Error::Internal("geometry eligible count exceeds tile".into()))?;
            write_geometry_result(geometry.receipt(), rejected, &mut *result);
            *output = Box::into_raw(Box::new(COrthorectGeometry {
                inner: COrthorectGeometryInner::Host {
                    geometry: Box::new(geometry),
                    plan_start: Arc::as_ptr(plan) as usize,
                    scratch_start: scratch as usize,
                    scratch_bytes: layout.bytes,
                },
            }));
            Ok(())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_orthorect_geometry_release(
    geometry: *mut COrthorectGeometry,
) {
    #[cfg(feature = "orthorect")]
    if !geometry.is_null() {
        #[cfg(feature = "cuda")]
        if let COrthorectGeometryInner::Cuda(value) = &mut (*geometry).inner {
            let context = match value.context() {
                Ok(context) => context,
                Err(_) => std::process::abort(),
            };
            let Ok(guard) = activate_context(context) else {
                std::process::abort();
            };
            if value.close_current().is_err() || guard.restore().is_err() {
                std::process::abort();
            }
        }
        release_boxed(geometry);
    }
    #[cfg(not(feature = "orthorect"))]
    let _ = geometry;
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_orthorect_geometry_close_v1(
    geometry: *mut *mut COrthorectGeometry,
    error: *mut CError,
) -> u32 {
    if owner_slot_aliases_error(geometry, error) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let geometry = geometry.as_mut().ok_or_else(|| {
            Error::InvalidArgument("orthorectification geometry handle pointer is null".into())
        })?;
        if geometry.is_null() {
            return Ok(());
        }
        #[cfg(not(feature = "orthorect"))]
        return Err(Error::CudaUnavailable(
            "library was built without CUDA orthorectification support".into(),
        ));
        #[cfg(feature = "orthorect")]
        {
            match &mut (**geometry).inner {
                COrthorectGeometryInner::Host { .. } => {}
                #[cfg(feature = "cuda")]
                COrthorectGeometryInner::Cuda(value) => {
                    let guard = activate_context(value.context()?)?;
                    let closed = value.close_current();
                    let restored = guard.restore();
                    match (closed, restored) {
                        (_, Err(error)) => return Err(error),
                        (Err(error), Ok(())) => return Err(error),
                        (Ok(()), Ok(())) => {}
                    }
                }
            }
            release_boxed(*geometry);
            *geometry = ptr::null_mut();
            Ok(())
        }
    })
}

#[cfg(feature = "orthorect")]
#[allow(clippy::type_complexity)]
unsafe fn validate_host_sample_io<'a>(
    plan: &Arc<OrthorectifyPlan>,
    geometry: &OrthorectifyGeometryView<'_>,
    _scratch: FfiByteSpan,
    io: &'a COrthorectIoV1,
) -> Result<(
    Option<Raster<'a>>,
    Option<(usize, usize)>,
    RasterMut<'a>,
    Option<&'a [u8]>,
    Option<&'a mut [u8]>,
    &'a mut [PixelStatus],
)> {
    validate_v1_header(
        io.abi_size,
        std::mem::size_of::<COrthorectIoV1>(),
        io.flags,
        "orthorect_io",
    )?;
    if io.reserved0 != 0 || io.has_source > 1 {
        return Err(Error::InvalidArgument(
            "orthorect_io reserved0 must be zero and has_source must be zero or one".into(),
        ));
    }
    validate_zero_reserved(&io.reserved, "orthorect_io")?;
    let tile = geometry.tile();
    let pixels = checked_pixels(tile.width, tile.height, "orthorectification output")?;
    let destination = raster_mut(&io.destination)?;
    if (
        destination.width,
        destination.height,
        destination.bands,
        destination.dtype,
    ) != (
        tile.width,
        tile.height,
        plan.options().bands(),
        plan.options().dtype(),
    ) {
        return Err(Error::InvalidArgument(
            "destination raster does not match the geometry tile or image schema".into(),
        ));
    }
    let _ = ortho_raster_range(&io.destination, "orthorect destination")?;
    if io.status.is_null() || io.status_bytes < pixels {
        return Err(Error::Buffer(
            "orthorectification status is null or too small".into(),
        ));
    }
    let _ = required_range(io.status.cast(), pixels, "orthorect status")?;
    let destination_validity_required = pixels.div_ceil(8);
    if io.destination_validity.is_null() {
        if io.destination_validity_bytes != 0 {
            return Err(Error::Buffer(
                "destination validity is null with nonzero extent".into(),
            ));
        }
    } else if io.destination_validity_bytes < destination_validity_required {
        return Err(Error::Buffer(
            "destination validity bitmap is too small".into(),
        ));
    }
    let _ = optional_range(
        io.destination_validity.cast(),
        io.destination_validity_bytes,
        "destination validity",
    )?;
    let (source, source_origin, source_validity, _source_range, _source_validity_range) =
        if io.has_source == 1 {
            let source = raster_ref(&io.source)?;
            if (source.bands, source.dtype) != (plan.options().bands(), plan.options().dtype()) {
                return Err(Error::InvalidArgument(
                    "source view band count or dtype does not match the plan".into(),
                ));
            }
            let source_end_x = io
                .source_origin_x
                .checked_add(source.width)
                .ok_or_else(|| Error::Buffer("source view x range overflows size_t".into()))?;
            let source_end_y = io
                .source_origin_y
                .checked_add(source.height)
                .ok_or_else(|| Error::Buffer("source view y range overflows size_t".into()))?;
            if source_end_x > plan.options().source_width()
                || source_end_y > plan.options().source_height()
            {
                return Err(Error::InvalidArgument(
                    "source view lies outside the planned source image".into(),
                ));
            }
            let source_pixels = checked_pixels(source.width, source.height, "source validity")?;
            if io.source_validity.is_null() {
                if io.source_validity_bytes != 0 {
                    return Err(Error::Buffer(
                        "source validity is null with nonzero extent".into(),
                    ));
                }
            } else if io.source_validity_bytes < source_pixels.div_ceil(8) {
                return Err(Error::Buffer("source validity bitmap is too small".into()));
            }
            let source_validity = optional_slice(
                io.source_validity,
                io.source_validity_bytes,
                "source validity",
            )?;
            (
                Some(source),
                Some((io.source_origin_x, io.source_origin_y)),
                source_validity,
                Some(ortho_raster_range(&io.source, "orthorect source")?),
                optional_range(
                    io.source_validity.cast(),
                    io.source_validity_bytes,
                    "source validity",
                )?,
            )
        } else {
            if !raster_is_zero(&io.source)
                || io.source_origin_x != 0
                || io.source_origin_y != 0
                || !io.source_validity.is_null()
                || io.source_validity_bytes != 0
            {
                return Err(Error::InvalidArgument(
                    "absent source requires a completely zero source raster, origin, and validity"
                        .into(),
                ));
            }
            (None, None, None, None, None)
        };
    match geometry.source_window() {
        Some(window) if io.has_source != 1 || source_origin != Some((window.x, window.y)) => {
            return Err(Error::InvalidArgument(
                "source view must start at the exact geometry ROI origin".into(),
            ));
        }
        None if io.has_source != 0 => {
            return Err(Error::InvalidArgument(
                "empty geometry ROI requires an absent source".into(),
            ));
        }
        _ => {}
    }
    if let (Some(window), Some(source)) = (geometry.source_window(), source.as_ref()) {
        if source.width < window.width || source.height < window.height {
            return Err(Error::Buffer(
                "source view does not cover the complete geometry ROI".into(),
            ));
        }
    }

    // Descriptor, extent, shape, plan identity and ROI checks precede writes.
    // Output separation is a caller precondition.
    io.status.write_bytes(PixelStatus::Valid as u8, pixels);
    let status = slice::from_raw_parts_mut(io.status.cast::<PixelStatus>(), pixels);
    let destination_validity = optional_slice_mut(
        io.destination_validity,
        io.destination_validity_bytes,
        "destination validity",
    )?;
    let _ = plan;
    Ok((
        source,
        source_origin,
        destination,
        source_validity,
        destination_validity,
        status,
    ))
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_orthorect_sample_host(
    plan: *const c_void,
    geometry: *const COrthorectGeometry,
    io: *const COrthorectIoV1,
    result: *mut COrthorectResultV1,
    error: *mut CError,
) -> u32 {
    call(error, || {
        validate_orthorect_result_output(result)?;
        initialize_orthorect_result(result);
        if plan.is_null() {
            return Err(Error::InvalidArgument(
                "orthorectification plan is null".into(),
            ));
        }
        if geometry.is_null() {
            return Err(Error::InvalidArgument(
                "orthorectification geometry is null".into(),
            ));
        }
        let io = io
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("orthorectification IO is null".into()))?;
        #[cfg(not(feature = "orthorect"))]
        {
            let _ = io;
            return Err(Error::Unsupported(
                "library was built without the orthorect feature".into(),
            ));
        }
        #[cfg(feature = "orthorect")]
        {
            let plan = orthorect_plan_ref(plan)?;
            let geometry = orthorect_geometry_ref(geometry)?;
            let (geometry, plan_start, scratch_start, scratch_bytes) = match &geometry.inner {
                COrthorectGeometryInner::Host {
                    geometry,
                    plan_start,
                    scratch_start,
                    scratch_bytes,
                } => (geometry, plan_start, scratch_start, scratch_bytes),
                #[cfg(feature = "cuda")]
                COrthorectGeometryInner::Cuda(_) => {
                    return Err(Error::InvalidArgument(
                        "CUDA geometry cannot be sampled by the host entry point".into(),
                    ));
                }
            };
            if *plan_start != Arc::as_ptr(plan) as usize {
                return Err(Error::InvalidArgument(
                    "geometry belongs to a different orthorectification plan".into(),
                ));
            }
            let scratch =
                FfiByteSpan::new(*scratch_start, *scratch_bytes, "host geometry scratch")?;
            let (source, source_origin, destination, source_validity, destination_validity, status) =
                validate_host_sample_io(plan, geometry, scratch, io)?;
            let receipt = plan.sample_host_view(
                geometry,
                source,
                source_origin,
                destination,
                source_validity,
                destination_validity,
                status,
            )?;
            write_orthorect_result(&receipt, &mut *result);
            Ok(())
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_orthorect_host(
    plan: *const c_void,
    terrain: *const CTerrainIoV1,
    io: *const COrthorectIoV1,
    result: *mut COrthorectResultV1,
    error: *mut CError,
) -> u32 {
    call(error, || {
        validate_orthorect_result_output(result)?;
        initialize_orthorect_result(result);
        if plan.is_null() {
            return Err(Error::InvalidArgument(
                "orthorectification plan is null".into(),
            ));
        }
        let terrain = terrain
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("terrain IO is null".into()))?;
        let (_, terrain_required) = validate_terrain_io_descriptor(terrain)?;
        let io = io
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("orthorectification IO is null".into()))?;
        validate_v1_header(
            io.abi_size,
            std::mem::size_of::<COrthorectIoV1>(),
            io.flags,
            "orthorect_io",
        )?;
        if io.reserved0 != 0 || io.has_source != 1 {
            return Err(Error::InvalidArgument(
                "full host execution requires reserved0 zero and has_source one".into(),
            ));
        }
        validate_zero_reserved(&io.reserved, "orthorect_io")?;
        if io.source_origin_x != 0 || io.source_origin_y != 0 {
            return Err(Error::InvalidArgument(
                "full host execution requires source origin (0, 0)".into(),
            ));
        }
        let source = raster_ref(&io.source)?;
        let destination = raster_mut(&io.destination)?;
        let source_pixels = checked_pixels(source.width, source.height, "source validity")?;
        let destination_pixels = checked_pixels(
            destination.width,
            destination.height,
            "orthorectification output",
        )?;
        if io.source_validity.is_null() {
            if io.source_validity_bytes != 0 {
                return Err(Error::Buffer(
                    "source validity is null with nonzero extent".into(),
                ));
            }
        } else if io.source_validity_bytes < source_pixels.div_ceil(8) {
            return Err(Error::Buffer("source validity bitmap is too small".into()));
        }
        if io.destination_validity.is_null() {
            if io.destination_validity_bytes != 0 {
                return Err(Error::Buffer(
                    "destination validity is null with nonzero extent".into(),
                ));
            }
        } else if io.destination_validity_bytes < destination_pixels.div_ceil(8) {
            return Err(Error::Buffer(
                "destination validity bitmap is too small".into(),
            ));
        }
        if io.status.is_null() || io.status_bytes < destination_pixels {
            return Err(Error::Buffer(
                "orthorectification status is null or too small".into(),
            ));
        }
        let _ = ortho_raster_range(&io.source, "orthorect source")?;
        let _ = ortho_raster_range(&io.destination, "orthorect destination")?;
        let _ = required_range(io.status.cast(), destination_pixels, "orthorect status")?;
        let _ = optional_range(
            io.source_validity.cast(),
            io.source_validity_bytes,
            "source validity",
        )?;
        let _ = optional_range(
            io.destination_validity.cast(),
            io.destination_validity_bytes,
            "destination validity",
        )?;
        let _ = required_range(terrain.data.cast_const(), terrain_required, "terrain IO")?;
        let _ = optional_range(
            terrain.validity.cast(),
            terrain.validity_bytes,
            "terrain validity",
        )?;
        #[cfg(not(feature = "orthorect"))]
        {
            let _ = (source, destination);
            return Err(Error::Unsupported(
                "library was built without the orthorect feature".into(),
            ));
        }
        #[cfg(feature = "orthorect")]
        {
            let plan = orthorect_plan_ref(plan)?;
            if (source.width, source.height, source.bands, source.dtype)
                != (
                    plan.options().source_width(),
                    plan.options().source_height(),
                    plan.options().bands(),
                    plan.options().dtype(),
                )
                || (
                    destination.width,
                    destination.height,
                    destination.bands,
                    destination.dtype,
                ) != (
                    plan.options().destination().width(),
                    plan.options().destination().height(),
                    plan.options().bands(),
                    plan.options().dtype(),
                )
            {
                return Err(Error::InvalidArgument(
                    "full host raster shape, bands, or dtype does not match the plan".into(),
                ));
            }
            let terrain_view = terrain_view_from_io(terrain)?;
            plan.terrain().validate_view(&terrain_view)?;
            // Descriptor, extent and schema checks precede writes; output
            // separation is a caller precondition.
            io.status
                .write_bytes(PixelStatus::Valid as u8, destination_pixels);
            let status =
                slice::from_raw_parts_mut(io.status.cast::<PixelStatus>(), destination_pixels);
            let receipt = plan.orthorectify_host(
                source,
                terrain_view,
                destination,
                optional_slice(
                    io.source_validity,
                    io.source_validity_bytes,
                    "source validity",
                )?,
                optional_slice_mut(
                    io.destination_validity,
                    io.destination_validity_bytes,
                    "destination validity",
                )?,
                status,
            )?;
            write_orthorect_result(&receipt, &mut *result);
            Ok(())
        }
    })
}

#[cfg(all(feature = "cuda", feature = "orthorect"))]
unsafe fn orthorect_prepared_ref<'a>(
    prepared: *const COrthorectPrepared,
) -> Result<&'a COrthorectPrepared> {
    prepared
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("prepared orthorectification is null".into()))
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_orthorect_prepare_cuda(
    plan: *const c_void,
    cuda_context: usize,
    maximum_pixels: usize,
    output: *mut *mut COrthorectPrepared,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "output prepared-orthorectification pointer is null".into(),
            ));
        }
        *output = ptr::null_mut();
        if plan.is_null() {
            return Err(Error::InvalidArgument(
                "orthorectification plan is null".into(),
            ));
        }
        if cuda_context == 0 {
            return Err(Error::InvalidArgument("CUDA context is null".into()));
        }
        if maximum_pixels == 0 {
            return Err(Error::InvalidArgument(
                "CUDA orthorectification capacity must be nonzero".into(),
            ));
        }
        #[cfg(not(feature = "orthorect"))]
        return Err(Error::Unsupported(
            "library was built without the orthorect feature".into(),
        ));
        #[cfg(all(feature = "orthorect", not(feature = "cuda")))]
        return Err(Error::CudaUnavailable(
            "library was built without the cuda feature".into(),
        ));
        #[cfg(all(feature = "cuda", feature = "orthorect"))]
        {
            let prepared = orthorect_plan_ref(plan)?.prepare_cuda(cuda_context, maximum_pixels)?;
            *output = Box::into_raw(Box::new(COrthorectPrepared { prepared }));
            Ok(())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_orthorect_prepared_release(
    prepared: *mut COrthorectPrepared,
) {
    #[cfg(all(feature = "cuda", feature = "orthorect"))]
    release_boxed(prepared);
    #[cfg(not(all(feature = "cuda", feature = "orthorect")))]
    let _ = prepared;
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_orthorect_prepared_close_v1(
    prepared: *mut *mut COrthorectPrepared,
    error: *mut CError,
) -> u32 {
    #[cfg(not(feature = "orthorect"))]
    return unavailable_owned_ffi_slot(
        prepared,
        error,
        "prepared CUDA orthorectification handle pointer is null",
        Error::Unsupported("library was built without the orthorect feature".into()),
    );
    #[cfg(all(feature = "orthorect", not(feature = "cuda")))]
    return unavailable_owned_ffi_slot(
        prepared,
        error,
        "prepared CUDA orthorectification handle pointer is null",
        Error::CudaUnavailable("library was built without the cuda feature".into()),
    );
    #[cfg(all(feature = "cuda", feature = "orthorect"))]
    close_owned_ffi_slot(
        prepared,
        error,
        "prepared CUDA orthorectification handle pointer is null",
        cugeo_raster_orthorect_prepared_release,
    )
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_orthorect_cuda_scratch_bytes(
    prepared: *const COrthorectPrepared,
    tile: *const COrthorectTileV1,
    bytes: *mut usize,
    alignment: *mut usize,
    coordinate_workspace_upper_bound: *mut usize,
    error: *mut CError,
) -> u32 {
    if let Some(bytes) = bytes.as_mut() {
        *bytes = 0;
    }
    if let Some(alignment) = alignment.as_mut() {
        *alignment = 0;
    }
    if let Some(workspace) = coordinate_workspace_upper_bound.as_mut() {
        *workspace = 0;
    }
    call(error, || {
        if bytes.is_null() || alignment.is_null() || coordinate_workspace_upper_bound.is_null() {
            return Err(Error::InvalidArgument(
                "CUDA scratch byte, alignment, and coordinate-workspace outputs must be non-null"
                    .into(),
            ));
        }
        if prepared.is_null() {
            return Err(Error::InvalidArgument(
                "prepared orthorectification is null".into(),
            ));
        }
        let tile = tile
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("orthorectification tile is null".into()))?;
        validate_tile_descriptor(tile)?;
        #[cfg(not(all(feature = "cuda", feature = "orthorect")))]
        return Err(Error::CudaUnavailable(
            "library was built without CUDA orthorectification support".into(),
        ));
        #[cfg(all(feature = "cuda", feature = "orthorect"))]
        {
            let prepared = orthorect_prepared_ref(prepared)?;
            let layout = prepared
                .prepared
                .scratch_layout(orthorect_tile_from_descriptor(tile)?)?;
            *bytes = layout.bytes;
            *alignment = layout.alignment;
            *coordinate_workspace_upper_bound =
                prepared.prepared.coordinate_workspace_bytes_upper_bound()?;
            Ok(())
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_orthorect_geometry_cuda_enqueue(
    prepared: *const COrthorectPrepared,
    terrain: *const CTerrainIoV1,
    tile: *const COrthorectTileV1,
    scratch: *mut c_void,
    scratch_bytes: usize,
    status: *mut u8,
    status_bytes: usize,
    stream: usize,
    output: *mut *mut COrthorectGeometry,
    error: *mut CError,
) -> u32 {
    #[cfg(not(all(feature = "cuda", feature = "orthorect")))]
    let _ = stream;
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "output geometry pointer is null".into(),
            ));
        }
        *output = ptr::null_mut();

        if prepared.is_null() {
            return Err(Error::InvalidArgument(
                "prepared orthorectification is null".into(),
            ));
        }
        let terrain = terrain
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("terrain IO is null".into()))?;
        validate_terrain_io_descriptor(terrain)?;
        let tile = tile
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("orthorectification tile is null".into()))?;
        validate_tile_descriptor(tile)?;
        if scratch.is_null() {
            return Err(Error::Buffer("CUDA geometry scratch is null".into()));
        }
        required_range(scratch.cast_const(), scratch_bytes, "CUDA geometry scratch")?;
        let pixels = checked_pixels(tile.width, tile.height, "CUDA geometry")?;
        if status.is_null() || status_bytes < pixels {
            return Err(Error::Buffer(
                "CUDA geometry status is null or too small".into(),
            ));
        }
        required_range(status.cast(), status_bytes, "CUDA geometry status")?;
        #[cfg(not(all(feature = "cuda", feature = "orthorect")))]
        return Err(Error::CudaUnavailable(
            "library was built without CUDA orthorectification support".into(),
        ));
        #[cfg(all(feature = "cuda", feature = "orthorect"))]
        {
            let prepared = orthorect_prepared_ref(prepared)?;
            let terrain_view = OrthorectifyCudaTerrain::from_raw(
                terrain.data.cast_const(),
                terrain.extent_bytes,
                terrain.width,
                terrain.height,
                terrain.row_stride_bytes,
                terrain.pixel_stride_bytes,
                TerrainDataType::from_u32(terrain.dtype)?,
                terrain.validity,
                terrain.validity_bytes,
                (terrain.origin_x, terrain.origin_y),
            )?;
            let geometry = prepared.prepared.enqueue_geometry(
                terrain_view,
                orthorect_tile_from_descriptor(tile)?,
                scratch,
                scratch_bytes,
                status,
                status_bytes,
                stream,
            )?;
            *output = Box::into_raw(Box::new(COrthorectGeometry {
                inner: COrthorectGeometryInner::Cuda(geometry),
            }));
            Ok(())
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_orthorect_geometry_query(
    geometry: *const COrthorectGeometry,
    complete: *mut i32,
    error: *mut CError,
) -> u32 {
    if let Some(complete) = complete.as_mut() {
        *complete = 0;
    }
    call(error, || {
        if complete.is_null() {
            return Err(Error::InvalidArgument("complete pointer is null".into()));
        }
        if geometry.is_null() {
            return Err(Error::InvalidArgument(
                "orthorectification geometry is null".into(),
            ));
        }
        #[cfg(not(feature = "orthorect"))]
        return Err(Error::CudaUnavailable(
            "library was built without CUDA orthorectification support".into(),
        ));
        #[cfg(feature = "orthorect")]
        {
            let geometry = orthorect_geometry_ref(geometry)?;
            match &geometry.inner {
                COrthorectGeometryInner::Host { .. } => *complete = 1,
                #[cfg(feature = "cuda")]
                COrthorectGeometryInner::Cuda(geometry) => {
                    *complete = i32::from(geometry.query()?);
                }
            }
            Ok(())
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_orthorect_geometry_wait(
    geometry: *const COrthorectGeometry,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if geometry.is_null() {
            return Err(Error::InvalidArgument(
                "orthorectification geometry is null".into(),
            ));
        }
        #[cfg(not(feature = "orthorect"))]
        return Err(Error::CudaUnavailable(
            "library was built without CUDA orthorectification support".into(),
        ));
        #[cfg(feature = "orthorect")]
        {
            let geometry = orthorect_geometry_ref(geometry)?;
            match &geometry.inner {
                COrthorectGeometryInner::Host { .. } => Ok(()),
                #[cfg(feature = "cuda")]
                COrthorectGeometryInner::Cuda(geometry) => geometry.wait(),
            }
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_orthorect_geometry_result(
    geometry: *const COrthorectGeometry,
    result: *mut CGeometryResultV1,
    error: *mut CError,
) -> u32 {
    call(error, || {
        validate_geometry_result_output(result)?;
        initialize_geometry_result(result);
        if geometry.is_null() {
            return Err(Error::InvalidArgument(
                "orthorectification geometry is null".into(),
            ));
        }
        #[cfg(not(feature = "orthorect"))]
        return Err(Error::CudaUnavailable(
            "library was built without CUDA orthorectification support".into(),
        ));
        #[cfg(feature = "orthorect")]
        {
            let geometry = orthorect_geometry_ref(geometry)?;
            match &geometry.inner {
                COrthorectGeometryInner::Host { geometry, .. } => {
                    let pixels = checked_pixels(
                        geometry.tile().width,
                        geometry.tile().height,
                        "host geometry",
                    )? as u64;
                    let rejected = pixels
                        .checked_sub(geometry.receipt().eligible_pixels)
                        .ok_or_else(|| {
                            Error::Internal("geometry eligible count exceeds tile".into())
                        })?;
                    write_geometry_result(geometry.receipt(), rejected, &mut *result);
                }
                #[cfg(feature = "cuda")]
                COrthorectGeometryInner::Cuda(geometry) => {
                    let cuda_result = geometry.result()?;
                    write_geometry_result(
                        &cuda_result.receipt(),
                        cuda_result.rejected_pixels,
                        &mut *result,
                    );
                }
            }
            Ok(())
        }
    })
}

fn validate_c_raster_descriptor(raster: &CRaster, name: &str) -> Result<DataType> {
    abi(raster.abi_size, std::mem::size_of::<CRaster>(), name)?;
    let dtype = DataType::from_u32(raster.dtype)?;
    validate_layout(
        raster.data as usize,
        raster.extent_bytes,
        raster.width,
        raster.height,
        raster.bands,
        raster.row_stride_bytes,
        raster.pixel_stride_bytes,
        raster.band_stride_bytes,
        dtype,
    )?;
    required_range(raster.data.cast_const(), raster.extent_bytes, name)?;
    Ok(dtype)
}

fn validate_cuda_sample_io(io: &COrthorectIoV1) -> Result<()> {
    validate_v1_header(
        io.abi_size,
        std::mem::size_of::<COrthorectIoV1>(),
        io.flags,
        "orthorect_io",
    )?;
    if io.reserved0 != 0 || io.has_source > 1 {
        return Err(Error::InvalidArgument(
            "orthorect_io reserved0 must be zero and has_source must be zero or one".into(),
        ));
    }
    validate_zero_reserved(&io.reserved, "orthorect_io")?;
    validate_c_raster_descriptor(&io.destination, "orthorect destination")?;
    let pixels = checked_pixels(
        io.destination.width,
        io.destination.height,
        "orthorectification output",
    )?;
    if io.status.is_null() || io.status_bytes < pixels {
        return Err(Error::Buffer(
            "orthorectification status is null or too small".into(),
        ));
    }
    required_range(io.status.cast(), io.status_bytes, "orthorect status")?;
    if io.destination_validity.is_null() {
        if io.destination_validity_bytes != 0 {
            return Err(Error::Buffer(
                "destination validity is null with nonzero extent".into(),
            ));
        }
    } else if io.destination_validity_bytes < pixels.div_ceil(8) {
        return Err(Error::Buffer(
            "destination validity bitmap is too small".into(),
        ));
    }
    optional_range(
        io.destination_validity.cast(),
        io.destination_validity_bytes,
        "destination validity",
    )?;
    if io.has_source == 1 {
        validate_c_raster_descriptor(&io.source, "orthorect source")?;
        let source_pixels = checked_pixels(io.source.width, io.source.height, "source validity")?;
        if io.source_validity.is_null() {
            if io.source_validity_bytes != 0 {
                return Err(Error::Buffer(
                    "source validity is null with nonzero extent".into(),
                ));
            }
        } else if io.source_validity_bytes < source_pixels.div_ceil(8) {
            return Err(Error::Buffer("source validity bitmap is too small".into()));
        }
        optional_range(
            io.source_validity.cast(),
            io.source_validity_bytes,
            "source validity",
        )?;
    } else if !raster_is_zero(&io.source)
        || io.source_origin_x != 0
        || io.source_origin_y != 0
        || !io.source_validity.is_null()
        || io.source_validity_bytes != 0
    {
        return Err(Error::InvalidArgument(
            "absent source requires a completely zero source raster, origin, and validity".into(),
        ));
    }
    Ok(())
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_orthorect_sample_cuda_enqueue(
    geometry: *const COrthorectGeometry,
    io: *const COrthorectIoV1,
    stream: usize,
    output: *mut *mut COrthorectExecution,
    error: *mut CError,
) -> u32 {
    #[cfg(not(all(feature = "cuda", feature = "orthorect")))]
    let _ = stream;
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "output orthorectification-execution pointer is null".into(),
            ));
        }
        *output = ptr::null_mut();

        if geometry.is_null() {
            return Err(Error::InvalidArgument(
                "orthorectification geometry is null".into(),
            ));
        }
        let io = io
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("orthorectification IO is null".into()))?;
        validate_cuda_sample_io(io)?;
        #[cfg(not(all(feature = "cuda", feature = "orthorect")))]
        return Err(Error::CudaUnavailable(
            "library was built without CUDA orthorectification support".into(),
        ));
        #[cfg(all(feature = "cuda", feature = "orthorect"))]
        {
            let geometry = orthorect_geometry_ref(geometry)?;
            let COrthorectGeometryInner::Cuda(geometry) = &geometry.inner else {
                return Err(Error::InvalidArgument(
                    "host geometry cannot be sampled by the CUDA entry point".into(),
                ));
            };
            let sample_io = OrthorectifyCudaSampleIo::from_raw(
                if io.has_source == 1 {
                    io.source.data.cast_const()
                } else {
                    ptr::null()
                },
                if io.has_source == 1 {
                    io.source.extent_bytes
                } else {
                    0
                },
                if io.has_source == 1 {
                    io.source.width
                } else {
                    0
                },
                if io.has_source == 1 {
                    io.source.height
                } else {
                    0
                },
                if io.has_source == 1 {
                    io.source.row_stride_bytes
                } else {
                    0
                },
                if io.has_source == 1 {
                    io.source.pixel_stride_bytes
                } else {
                    0
                },
                if io.has_source == 1 {
                    io.source.band_stride_bytes
                } else {
                    0
                },
                io.source_validity,
                io.source_validity_bytes,
                io.destination.data,
                io.destination.extent_bytes,
                io.destination.width,
                io.destination.height,
                io.destination.row_stride_bytes,
                io.destination.pixel_stride_bytes,
                io.destination.band_stride_bytes,
                io.destination_validity,
                io.destination_validity_bytes,
                io.status,
                io.status_bytes,
            );
            let source_origin =
                (io.has_source == 1).then_some((io.source_origin_x, io.source_origin_y));
            let execution = geometry.sample(sample_io, source_origin, stream)?;
            *output = Box::into_raw(Box::new(COrthorectExecution { execution }));
            Ok(())
        }
    })
}

#[cfg(all(feature = "cuda", feature = "orthorect"))]
unsafe fn orthorect_execution_mut<'a>(
    execution: *mut COrthorectExecution,
) -> Result<&'a mut COrthorectExecution> {
    execution
        .as_mut()
        .ok_or_else(|| Error::InvalidArgument("CUDA orthorectification execution is null".into()))
}

#[cfg(all(feature = "cuda", feature = "orthorect"))]
unsafe fn orthorect_execution_ref<'a>(
    execution: *const COrthorectExecution,
) -> Result<&'a COrthorectExecution> {
    execution
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("CUDA orthorectification execution is null".into()))
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_orthorect_execution_query(
    execution: *mut COrthorectExecution,
    complete: *mut i32,
    error: *mut CError,
) -> u32 {
    if let Some(complete) = complete.as_mut() {
        *complete = 0;
    }
    call(error, || {
        if complete.is_null() {
            return Err(Error::InvalidArgument("complete pointer is null".into()));
        }
        if execution.is_null() {
            return Err(Error::InvalidArgument(
                "CUDA orthorectification execution is null".into(),
            ));
        }
        #[cfg(not(all(feature = "cuda", feature = "orthorect")))]
        return Err(Error::CudaUnavailable(
            "library was built without CUDA orthorectification support".into(),
        ));
        #[cfg(all(feature = "cuda", feature = "orthorect"))]
        {
            *complete = i32::from(orthorect_execution_mut(execution)?.execution.query()?);
            Ok(())
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_orthorect_execution_wait(
    execution: *mut COrthorectExecution,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if execution.is_null() {
            return Err(Error::InvalidArgument(
                "CUDA orthorectification execution is null".into(),
            ));
        }
        #[cfg(not(all(feature = "cuda", feature = "orthorect")))]
        return Err(Error::CudaUnavailable(
            "library was built without CUDA orthorectification support".into(),
        ));
        #[cfg(all(feature = "cuda", feature = "orthorect"))]
        orthorect_execution_mut(execution)?.execution.wait()
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_orthorect_execution_result(
    execution: *const COrthorectExecution,
    result: *mut COrthorectResultV1,
    error: *mut CError,
) -> u32 {
    call(error, || {
        validate_orthorect_result_output(result)?;
        initialize_orthorect_result(result);
        if execution.is_null() {
            return Err(Error::InvalidArgument(
                "CUDA orthorectification execution is null".into(),
            ));
        }
        #[cfg(not(all(feature = "cuda", feature = "orthorect")))]
        return Err(Error::CudaUnavailable(
            "library was built without CUDA orthorectification support".into(),
        ));
        #[cfg(all(feature = "cuda", feature = "orthorect"))]
        {
            let execution = execution.as_ref().ok_or_else(|| {
                Error::InvalidArgument("CUDA orthorectification execution is null".into())
            })?;
            let receipt = execution.execution.result()?;
            write_orthorect_result(&receipt, &mut *result);
            Ok(())
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_orthorect_execution_compute_receipt_v1(
    execution: *const COrthorectExecution,
    receipt: *mut CComputeReceiptV1,
    error: *mut CError,
) -> u32 {
    call(error, || {
        validate_compute_receipt_output(receipt)?;
        if execution.is_null() {
            return Err(Error::InvalidArgument(
                "CUDA orthorectification execution is null".into(),
            ));
        }
        #[cfg(not(all(feature = "cuda", feature = "orthorect")))]
        return Err(Error::CudaUnavailable(
            "library was built without CUDA orthorectification support".into(),
        ));
        #[cfg(all(feature = "cuda", feature = "orthorect"))]
        {
            *receipt = compute_receipt_value(
                orthorect_execution_ref(execution)?
                    .execution
                    .compute_receipt(),
            );
            Ok(())
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_orthorect_cuda_result_transfer_bytes(
    bytes: *mut usize,
    error: *mut CError,
) -> u32 {
    if let Some(bytes) = bytes.as_mut() {
        *bytes = 0;
    }
    call(error, || {
        if bytes.is_null() {
            return Err(Error::InvalidArgument(
                "CUDA result-transfer byte output is null".into(),
            ));
        }
        #[cfg(not(all(feature = "cuda", feature = "orthorect")))]
        return Err(Error::CudaUnavailable(
            "library was built without CUDA orthorectification support".into(),
        ));
        #[cfg(all(feature = "cuda", feature = "orthorect"))]
        {
            *bytes = OrthorectifyCudaExecution::result_transfer_bytes();
            Ok(())
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_orthorect_execution_release(
    execution: *mut COrthorectExecution,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if execution.is_null() {
            return Ok(());
        }
        #[cfg(not(all(feature = "cuda", feature = "orthorect")))]
        return Err(Error::CudaUnavailable(
            "library was built without CUDA orthorectification support".into(),
        ));
        #[cfg(all(feature = "cuda", feature = "orthorect"))]
        {
            // Do not consume the box unless the native execution proves that
            // its stored-context drain completed. A failure leaves this exact
            // opaque handle and all Rust owners valid for caller retry.
            (*execution).execution.release_without_result()?;
            release_boxed(execution);
            Ok(())
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_orthorect_execution_close_v1(
    execution: *mut *mut COrthorectExecution,
    error: *mut CError,
) -> u32 {
    if owner_slot_aliases_error(execution, error) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let slot = execution.as_mut().ok_or_else(|| {
            Error::InvalidArgument("CUDA orthorectification execution owner slot is null".into())
        })?;
        if slot.is_null() {
            return Ok(());
        }
        #[cfg(not(all(feature = "cuda", feature = "orthorect")))]
        return Err(Error::CudaUnavailable(
            "library was built without CUDA orthorectification support".into(),
        ));
        #[cfg(all(feature = "cuda", feature = "orthorect"))]
        {
            (**slot).execution.release_without_result()?;
            release_boxed(*slot);
            *slot = ptr::null_mut();
            Ok(())
        }
    })
}

#[cfg(feature = "orthorect")]
fn file_decoder(value: u32, name: &str) -> Result<FileDecoderBackend> {
    match value {
        1 => Ok(FileDecoderBackend::NativeTiff),
        2 => Ok(FileDecoderBackend::NvTiff),
        3 => Ok(FileDecoderBackend::NvImageCodec),
        _ => Err(Error::Unsupported(format!(
            "unknown {name} decoder code {value}"
        ))),
    }
}

#[cfg(feature = "orthorect")]
fn compute_backend(value: u32, name: &str) -> Result<OrthorectifyComputeBackend> {
    match value {
        1 => Ok(OrthorectifyComputeBackend::Host),
        2 => Ok(OrthorectifyComputeBackend::Cuda),
        _ => Err(Error::Unsupported(format!(
            "unknown {name} compute-backend code {value}"
        ))),
    }
}

fn validate_file_options_descriptor(options: &COrthorectFileOptionsV1) -> Result<()> {
    validate_v1_header(
        options.abi_size,
        std::mem::size_of::<COrthorectFileOptionsV1>(),
        options.flags,
        "orthorect_file_options",
    )?;
    validate_zero_reserved(&options.reserved, "orthorect_file_options")?;
    if !matches!(options.allocator, 1 | 2) {
        return Err(Error::Unsupported(format!(
            "unknown orthorectification allocator code {}",
            options.allocator
        )));
    }
    if !matches!(options.buffers, 1 | 2) {
        return Err(Error::Unsupported(format!(
            "unknown orthorectification buffer-policy code {}",
            options.buffers
        )));
    }
    if !matches!(options.dem_decoder, 1..=3)
        || !matches!(options.image_decoder, 1..=3)
        || !matches!(options.geometry_backend, 1 | 2)
        || !matches!(options.sampler_backend, 1 | 2)
    {
        return Err(Error::Unsupported(
            "orthorectification file options contain an unknown backend code".into(),
        ));
    }
    Ok(())
}

#[cfg(feature = "orthorect")]
fn file_options_from_descriptor(
    options: &COrthorectFileOptionsV1,
) -> Result<OrthorectifyFileOptions> {
    validate_file_options_descriptor(options)?;
    Ok(OrthorectifyFileOptions {
        image_index: options.image_index,
        dem_image_index: options.dem_image_index,
        preferred_tile: TileShape::new(options.preferred_width, options.preferred_height)
            .map_err(Error::from)?,
        minimum_tile: TileShape::new(options.minimum_width, options.minimum_height)
            .map_err(Error::from)?,
        budget_bytes: options.budget_bytes,
        backends: OrthorectifyBackendPolicy {
            dem_decoder: file_decoder(options.dem_decoder, "DEM")?,
            image_decoder: file_decoder(options.image_decoder, "image")?,
            geometry: compute_backend(options.geometry_backend, "geometry")?,
            sampler: compute_backend(options.sampler_backend, "sampler")?,
        },
        allocator: match options.allocator {
            1 => OrthorectifyAllocatorPolicy::RustGlobal,
            2 => OrthorectifyAllocatorPolicy::CallerOwnedDevice,
            _ => unreachable!("validated allocator policy"),
        },
        buffers: match options.buffers {
            1 => OrthorectifyBufferPolicy::LibraryReusable,
            2 => OrthorectifyBufferPolicy::CallerReusable,
            _ => unreachable!("validated buffer policy"),
        },
    })
}

#[cfg(feature = "orthorect")]
unsafe fn orthorect_file_plan_ref<'a>(
    plan: *const COrthorectFilePlan,
) -> Result<&'a COrthorectFilePlan> {
    plan.as_ref()
        .ok_or_else(|| Error::InvalidArgument("orthorectification file plan is null".into()))
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_orthorect_file_plan_open(
    plan: *const c_void,
    image_path: *const c_char,
    dem_path: *const c_char,
    options: *const COrthorectFileOptionsV1,
    output: *mut *mut COrthorectFilePlan,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "output orthorectification-file-plan pointer is null".into(),
            ));
        }
        *output = ptr::null_mut();
        if plan.is_null() {
            return Err(Error::InvalidArgument(
                "orthorectification plan is null".into(),
            ));
        }
        if image_path.is_null() || dem_path.is_null() {
            return Err(Error::InvalidArgument(
                "orthorectification image and DEM paths must be non-null".into(),
            ));
        }
        let image_path = CStr::from_ptr(image_path)
            .to_str()
            .map_err(|_| Error::InvalidArgument("image path is not UTF-8".into()))?;
        let dem_path = CStr::from_ptr(dem_path)
            .to_str()
            .map_err(|_| Error::InvalidArgument("DEM path is not UTF-8".into()))?;
        let options = options.as_ref().ok_or_else(|| {
            Error::InvalidArgument("orthorectification file options are null".into())
        })?;
        validate_file_options_descriptor(options)?;
        #[cfg(not(feature = "orthorect"))]
        {
            let _ = (image_path, dem_path);
            return Err(Error::Unsupported(
                "library was built without the orthorect feature".into(),
            ));
        }
        #[cfg(feature = "orthorect")]
        {
            let file_plan = OrthorectifyFilePlan::open(
                Arc::clone(orthorect_plan_ref(plan)?),
                image_path,
                dem_path,
                file_options_from_descriptor(options)?,
            )?;
            *output = Box::into_raw(Box::new(COrthorectFilePlan {
                plan: Arc::new(file_plan),
            }));
            Ok(())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_orthorect_file_plan_release(plan: *mut COrthorectFilePlan) {
    #[cfg(feature = "orthorect")]
    release_boxed(plan);
    #[cfg(not(feature = "orthorect"))]
    let _ = plan;
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_orthorect_file_plan_close_v1(
    plan: *mut *mut COrthorectFilePlan,
    error: *mut CError,
) -> u32 {
    #[cfg(not(feature = "orthorect"))]
    return unavailable_owned_ffi_slot(
        plan,
        error,
        "orthorectification file plan handle pointer is null",
        Error::Unsupported("library was built without the orthorect feature".into()),
    );
    #[cfg(feature = "orthorect")]
    close_owned_ffi_slot(
        plan,
        error,
        "orthorectification file plan handle pointer is null",
        cugeo_raster_orthorect_file_plan_release,
    )
}

#[cfg(feature = "orthorect")]
fn decoder_name(value: FileDecoderBackend) -> &'static str {
    match value {
        FileDecoderBackend::NativeTiff => "native-tiff",
        FileDecoderBackend::NvTiff => "nvtiff",
        FileDecoderBackend::NvImageCodec => "nvimagecodec",
    }
}

#[cfg(feature = "orthorect")]
fn compute_name(value: OrthorectifyComputeBackend) -> &'static str {
    match value {
        OrthorectifyComputeBackend::Host => "host",
        OrthorectifyComputeBackend::Cuda => "cuda",
    }
}

#[cfg(feature = "orthorect")]
fn file_creation_json(memory: Option<crate::io::HostMemoryInfo>) -> Result<String> {
    serde_json::to_string(&memory).map_err(|error| Error::Internal(error.to_string()))
}

#[cfg(feature = "orthorect")]
fn file_sources_json(memory: Option<[crate::io::HostMemoryInfo; 2]>) -> Result<String> {
    serde_json::to_string(&memory).map_err(|error| Error::Internal(error.to_string()))
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_orthorect_file_plan_explain(
    plan: *const COrthorectFilePlan,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    initialize_string_output(buffer, capacity, required);
    call(error, || {
        if plan.is_null() {
            return Err(Error::InvalidArgument(
                "orthorectification file plan is null".into(),
            ));
        }
        #[cfg(not(feature = "orthorect"))]
        {
            let _ = (buffer, capacity, required);
            return Err(Error::Unsupported(
                "library was built without the orthorect feature".into(),
            ));
        }
        #[cfg(feature = "orthorect")]
        {
            let plan = orthorect_file_plan_ref(plan)?;
            let options = plan.plan.options();
            let creation = file_creation_json(Some(plan.plan.memory_info()?))?;
            let explanation = format!(
                concat!(
                    "{{\"schema_version\":1,\"kind\":\"bounded-file-orthorectification\",",
                    "\"image_index\":{},\"dem_image_index\":{},\"preferred_tile\":[{},{}],",
                    "\"minimum_tile\":[{},{}],\"budget_bytes\":{},\"controller_creation\":{},\"source_creation\":{},",
                    "\"backends\":{{\"dem_decoder\":\"{}\",\"image_decoder\":\"{}\",",
                    "\"geometry\":\"{}\",\"sampler\":\"{}\"}},",
                    "\"allocator\":\"{}\",\"buffer_policy\":\"{}\",",
                    "\"fallback\":null}}"
                ),
                options.image_index,
                options.dem_image_index,
                options.preferred_tile.height,
                options.preferred_tile.width,
                options.minimum_tile.height,
                options.minimum_tile.width,
                options.budget_bytes,
                creation,
                file_sources_json(Some(plan.plan.source_memory_info()?))?,
                decoder_name(options.backends.dem_decoder),
                decoder_name(options.backends.image_decoder),
                compute_name(options.backends.geometry),
                compute_name(options.backends.sampler),
                match options.allocator {
                    OrthorectifyAllocatorPolicy::RustGlobal => "rust-global",
                    OrthorectifyAllocatorPolicy::CallerOwnedDevice => "caller-owned-device",
                    OrthorectifyAllocatorPolicy::RmmDevice => "rmm-device",
                },
                match options.buffers {
                    OrthorectifyBufferPolicy::LibraryReusable => "library-reusable",
                    OrthorectifyBufferPolicy::CallerReusable => "caller-reusable",
                },
            );
            write_string(&explanation, buffer, capacity, required)
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_orthorect_host_buffers_create(
    output: *mut *mut COrthorectHostBuffers,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "output host-buffer pointer is null".into(),
            ));
        }
        *output = ptr::null_mut();
        #[cfg(not(feature = "orthorect"))]
        return Err(Error::Unsupported(
            "library was built without the orthorect feature".into(),
        ));
        #[cfg(feature = "orthorect")]
        {
            *output = Box::into_raw(Box::new(COrthorectHostBuffers {
                buffers: OrthorectifyHostBuffers::new(),
            }));
            Ok(())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_orthorect_host_buffers_release(
    buffers: *mut COrthorectHostBuffers,
) {
    #[cfg(feature = "orthorect")]
    release_boxed(buffers);
    #[cfg(not(feature = "orthorect"))]
    let _ = buffers;
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_orthorect_host_buffers_close_v1(
    buffers: *mut *mut COrthorectHostBuffers,
    error: *mut CError,
) -> u32 {
    #[cfg(not(feature = "orthorect"))]
    return unavailable_owned_ffi_slot(
        buffers,
        error,
        "orthorectification host buffers handle pointer is null",
        Error::Unsupported("library was built without the orthorect feature".into()),
    );
    #[cfg(feature = "orthorect")]
    close_owned_ffi_slot(
        buffers,
        error,
        "orthorectification host buffers handle pointer is null",
        cugeo_raster_orthorect_host_buffers_release,
    )
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_orthorect_host_buffers_retained_bytes(
    buffers: *const COrthorectHostBuffers,
    bytes: *mut usize,
    error: *mut CError,
) -> u32 {
    if let Some(bytes) = bytes.as_mut() {
        *bytes = 0;
    }
    call(error, || {
        if bytes.is_null() {
            return Err(Error::InvalidArgument("byte output pointer is null".into()));
        }
        if buffers.is_null() {
            return Err(Error::InvalidArgument("host buffers are null".into()));
        }
        #[cfg(not(feature = "orthorect"))]
        return Err(Error::Unsupported(
            "library was built without the orthorect feature".into(),
        ));
        #[cfg(feature = "orthorect")]
        {
            *bytes = (*buffers).buffers.retained_bytes();
            Ok(())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_orthorect_cancellation_create(
    output: *mut *mut COrthorectCancellation,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "output cancellation pointer is null".into(),
            ));
        }
        *output = ptr::null_mut();
        #[cfg(not(feature = "orthorect"))]
        return Err(Error::Unsupported(
            "library was built without the orthorect feature".into(),
        ));
        #[cfg(feature = "orthorect")]
        {
            *output = Box::into_raw(Box::new(COrthorectCancellation {
                cancellation: OrthorectifyCancellation::new(),
            }));
            Ok(())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_orthorect_cancellation_cancel(
    cancellation: *mut COrthorectCancellation,
) {
    #[cfg(feature = "orthorect")]
    if let Some(cancellation) = cancellation.as_ref() {
        cancellation.cancellation.cancel();
    }
    #[cfg(not(feature = "orthorect"))]
    let _ = cancellation;
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_orthorect_cancellation_release(
    cancellation: *mut COrthorectCancellation,
) {
    #[cfg(feature = "orthorect")]
    release_boxed(cancellation);
    #[cfg(not(feature = "orthorect"))]
    let _ = cancellation;
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_orthorect_cancellation_close_v1(
    cancellation: *mut *mut COrthorectCancellation,
    error: *mut CError,
) -> u32 {
    #[cfg(not(feature = "orthorect"))]
    return unavailable_owned_ffi_slot(
        cancellation,
        error,
        "orthorectification cancellation handle pointer is null",
        Error::Unsupported("library was built without the orthorect feature".into()),
    );
    #[cfg(feature = "orthorect")]
    close_owned_ffi_slot(
        cancellation,
        error,
        "orthorectification cancellation handle pointer is null",
        cugeo_raster_orthorect_cancellation_release,
    )
}

fn validate_file_output_descriptor(output: &COrthorectFileOutputV1) -> Result<usize> {
    validate_v1_header(
        output.abi_size,
        std::mem::size_of::<COrthorectFileOutputV1>(),
        output.flags,
        "orthorect_file_output",
    )?;
    validate_zero_reserved(&output.reserved, "orthorect_file_output")?;
    validate_c_raster_descriptor(&output.destination, "orthorect file destination")?;
    let pixels = checked_pixels(
        output.destination.width,
        output.destination.height,
        "orthorectification file output",
    )?;
    if output.status.is_null() || output.status_bytes < pixels {
        return Err(Error::Buffer(
            "orthorectification file status is null or too small".into(),
        ));
    }
    let _ = ortho_raster_range(&output.destination, "orthorect file destination")?;
    let _ = required_range(
        output.status.cast(),
        output.status_bytes,
        "orthorect file status",
    )?;
    let _ = if output.destination_validity.is_null() {
        if output.destination_validity_bytes != 0 {
            return Err(Error::Buffer(
                "file destination validity is null with nonzero extent".into(),
            ));
        }
        None
    } else {
        if output.destination_validity_bytes < pixels.div_ceil(8) {
            return Err(Error::Buffer(
                "file destination validity bitmap is too small".into(),
            ));
        }
        optional_range(
            output.destination_validity.cast(),
            output.destination_validity_bytes,
            "file destination validity",
        )?
    };

    Ok(pixels)
}

#[cfg(feature = "orthorect")]
fn json_quote(value: &str) -> String {
    let mut output = String::with_capacity(value.len() + 2);
    output.push('"');
    for character in value.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            value if value < ' ' => {
                use std::fmt::Write as _;
                let _ = write!(output, "\\u{:04x}", value as u32);
            }
            value => output.push(value),
        }
    }
    output.push('"');
    output
}

#[cfg(feature = "orthorect")]
fn optional_json_string(value: Option<&str>) -> String {
    value.map(json_quote).unwrap_or_else(|| "null".into())
}

#[cfg(feature = "orthorect")]
fn file_window_json(value: Option<&crate::FileWindowReceipt>) -> String {
    let Some(value) = value else {
        return "null".into();
    };
    format!(
        concat!(
            "{{\"path\":{},\"parser\":{},\"storage\":{},",
            "\"window\":[{},{},{},{}],\"selected_blocks\":{},",
            "\"storage_read_bytes\":{},\"decoded_bytes\":{},",
            "\"temporary_bytes\":{},\"decoder_internal_bytes\":{},",
            "\"decoder\":{},\"decoded_residency\":{},\"decoded_layout\":{},",
            "\"conversion\":{},\"host_to_device_bytes\":{},",
            "\"device_to_host_bytes\":{},\"elapsed_ns\":{}}}"
        ),
        json_quote(&value.path.to_string_lossy()),
        json_quote(value.parser),
        json_quote(value.storage),
        value.window.x,
        value.window.y,
        value.window.width,
        value.window.height,
        value.selected_blocks,
        value.selected_bytes,
        value.decoded_bytes,
        value.temporary_bytes,
        value
            .decoder_internal_bytes
            .map_or_else(|| "null".into(), |bytes| bytes.to_string()),
        json_quote(value.decoder),
        json_quote(value.decoded_residency),
        json_quote(value.decoded_layout),
        json_quote(&value.conversion),
        value.host_to_device_bytes,
        value.device_to_host_bytes,
        value.elapsed_ns,
    )
}

#[cfg(feature = "orthorect")]
fn file_receipt_json(receipt: &OrthorectifyFileReceipt) -> Result<String> {
    use std::fmt::Write as _;
    let creation = file_creation_json(receipt.controller_creation)?;
    let completion = match receipt.completion {
        OrthorectifyFileCompletion::Complete => "complete",
        OrthorectifyFileCompletion::Cancelled => "cancelled",
        OrthorectifyFileCompletion::Failed => "failed",
    };
    let buffer_policy = match receipt.buffers {
        OrthorectifyBufferPolicy::LibraryReusable => "library-reusable",
        OrthorectifyBufferPolicy::CallerReusable => "caller-reusable",
    };
    let mut json = format!(
        concat!(
            "{{\"schema_version\":1,\"completion\":\"{}\",\"budget_bytes\":{},",
            "\"preferred_tile\":[{},{}],\"minimum_tile\":[{},{}],",
            "\"backends\":{{\"dem_decoder\":\"{}\",\"image_decoder\":\"{}\",",
            "\"geometry\":\"{}\",\"sampler\":\"{}\"}},",
            "\"allocator\":\"rust-global\",\"buffer_policy\":\"{}\",",
            "\"image_open\":{{\"path\":{},\"parser\":\"{}\",\"elapsed_ns\":{}}},",
            "\"dem_open\":{{\"path\":{},\"parser\":\"{}\",\"elapsed_ns\":{}}},",
            "\"completed_pixels\":{},\"peak_live_bytes\":{},\"controller_creation\":{},\"source_creation\":{},\"diagnostics\":{},\"incomplete_dem_read\":{},",
            "\"allocation_growths\":{},\"capacity_releases\":{},",
            "\"host_to_device_bytes\":{},\"device_to_host_bytes\":{},",
            "\"fallback\":{},\"tiles\":["
        ),
        completion,
        receipt.budget_bytes,
        receipt.preferred_tile.height,
        receipt.preferred_tile.width,
        receipt.minimum_tile.height,
        receipt.minimum_tile.width,
        decoder_name(receipt.backends.dem_decoder),
        decoder_name(receipt.backends.image_decoder),
        compute_name(receipt.backends.geometry),
        compute_name(receipt.backends.sampler),
        buffer_policy,
        json_quote(&receipt.image_open.path.to_string_lossy()),
        receipt.image_open.parser,
        receipt.image_open.elapsed_ns,
        json_quote(&receipt.dem_open.path.to_string_lossy()),
        receipt.dem_open.parser,
        receipt.dem_open.elapsed_ns,
        receipt.completed_pixels,
        receipt.peak_live_bytes,
        creation,
        file_sources_json(receipt.source_creation)?,
        file_creation_json(receipt.diagnostics)?,
        file_window_json(receipt.incomplete_dem_read.as_ref()),
        receipt.allocation_growths,
        receipt.capacity_releases,
        receipt.host_to_device_bytes,
        receipt.device_to_host_bytes,
        optional_json_string(receipt.fallback.as_deref()),
    );
    for (index, tile) in receipt.tiles.iter().enumerate() {
        if index != 0 {
            json.push(',');
        }
        let window = tile.result.source_window.map_or_else(
            || "null".into(),
            |window| {
                format!(
                    "[{},{},{},{}]",
                    window.x, window.y, window.width, window.height
                )
            },
        );
        let failures = tile.result.failures;
        let _ = write!(
            json,
            concat!(
                "{{\"tile\":[{},{},{},{}],\"source_window\":{},\"valid_pixels\":{},",
                "\"dem_read\":{},\"image_read\":{},\"diagnostic_retained_bytes\":{},",
                "\"failures\":{{\"horizontal_coordinate\":{},\"terrain_coordinate\":{},",
                "\"terrain_coverage\":{},\"terrain_nodata\":{},\"terrain_vertical\":{},",
                "\"sensor_footprint\":{},\"sensor_numerical\":{},\"source_coverage\":{},",
                "\"source_nodata\":{}}},\"geometry\":{},\"sampler\":{},",
                "\"memory\":{{\"payload_bytes\":{},\"padding_bytes\":{},",
                "\"peak_live_bytes\":{},\"base_alignment\":{}}},",
                "\"allocation\":{{\"source\":{},\"growths\":{},\"capacity_releases\":{},",
                "\"retained_bytes\":{}}},\"synchronization\":{},\"fallback\":{},",
                "\"timings_ns\":{{\"terrain_window\":{},\"geometry\":{},\"sampling\":{}}}}}"
            ),
            tile.tile.x,
            tile.tile.y,
            tile.tile.width,
            tile.tile.height,
            window,
            tile.result.valid_pixels,
            file_window_json(tile.dem_read.as_ref()),
            file_window_json(tile.image_read.as_ref()),
            tile.diagnostic_retained_bytes,
            failures.horizontal_coordinate,
            failures.terrain_coordinate,
            failures.terrain_coverage,
            failures.terrain_nodata,
            failures.terrain_vertical,
            failures.sensor_footprint,
            failures.sensor_numerical,
            failures.source_coverage,
            failures.source_nodata,
            json_quote(tile.geometry),
            json_quote(tile.sampler),
            tile.bytes.payload_bytes,
            tile.bytes.padding_bytes,
            tile.bytes.peak_live_bytes,
            tile.bytes.required_base_alignment,
            json_quote(tile.allocation.source),
            tile.allocation.growths,
            tile.allocation.capacity_releases,
            tile.allocation.retained_bytes_after_tile,
            json_quote(tile.synchronization),
            optional_json_string(tile.fallback.as_deref()),
            tile.timings.terrain_window_ns,
            tile.timings.geometry_ns,
            tile.timings.sampling_ns,
        );
    }
    let _ = write!(
        json,
        "],\"planning_probe_count\":{}}}",
        receipt.planning_probes.len()
    );
    Ok(json)
}

#[cfg(all(feature = "cuda", feature = "orthorect"))]
fn device_file_receipt_json(receipt: &OrthorectifyDeviceFileReceiptV2) -> Result<String> {
    use std::fmt::Write as _;
    let creation = file_creation_json(receipt.controller_creation)?;
    let completion = match receipt.completion {
        OrthorectifyFileCompletion::Complete => "complete",
        OrthorectifyFileCompletion::Cancelled => "cancelled",
        OrthorectifyFileCompletion::Failed => "failed",
    };
    let mut json = format!(
        concat!(
            "{{\"schema_version\":1,\"kind\":\"bounded-file-orthorectification\",",
            "\"completion\":{},\"route\":{},\"fallback\":null,",
            "\"budget_bytes\":{},\"preferred_tile\":[{},{}],",
            "\"minimum_tile\":[{},{}],\"completed_pixels\":{},",
            "\"peak_live_bytes\":{},\"controller_creation\":{},\"source_creation\":{},\"diagnostics\":{},\"incomplete_dem_read\":{},\"host_to_device_bytes\":{},",
            "\"device_to_host_bytes\":{},\"device_to_device_bytes\":{},",
            "\"prepare\":{{\"context\":{},\"stream\":{},\"maximum_pixels\":{},",
            "\"coordinate_workspace_bytes_upper_bound\":{},\"image_decoder\":{},",
            "\"decoder_internal_bytes\":{}}},\"tiles\":["
        ),
        json_quote(completion),
        json_quote(receipt.prepare.image_decoder),
        receipt.budget_bytes,
        receipt.preferred_tile.height,
        receipt.preferred_tile.width,
        receipt.minimum_tile.height,
        receipt.minimum_tile.width,
        receipt.completed_pixels,
        receipt.peak_live_bytes,
        creation,
        file_sources_json(receipt.source_creation)?,
        file_creation_json(receipt.diagnostics)?,
        file_window_json(receipt.incomplete_dem_read.as_ref()),
        receipt.host_to_device_bytes,
        receipt.device_to_host_bytes,
        receipt.sampler_device_to_device_transfer_bytes,
        receipt.prepare.context,
        receipt.prepare.stream,
        receipt.prepare.maximum_pixels,
        receipt.prepare.coordinate_workspace_bytes_upper_bound,
        json_quote(receipt.prepare.image_decoder),
        receipt
            .prepare
            .decoder_internal_bytes
            .map_or_else(|| "null".into(), |bytes| bytes.to_string()),
    );
    for (index, tile) in receipt.tiles.iter().enumerate() {
        if index != 0 {
            json.push(',');
        }
        let _ = write!(
            json,
            concat!(
                "{{\"tile\":[{},{},{},{}],\"dem_read\":{},\"image_read\":{},\"diagnostic_retained_bytes\":{},",
                "\"geometry\":{},\"sampler\":{},\"host_to_device_bytes\":{},",
                "\"device_to_host_bytes\":{},\"synchronization\":{},",
                "\"fallback\":null,\"peak_live_bytes\":{},",
                "\"valid_pixels\":{},\"timings_ns\":{{\"terrain_window\":{},",
                "\"geometry\":{},\"sampling\":{}}}}}"
            ),
            tile.tile.x,
            tile.tile.y,
            tile.tile.width,
            tile.tile.height,
            file_window_json(tile.dem_read.as_ref()),
            file_window_json(tile.image_read.as_ref()),
            tile.diagnostic_retained_bytes,
            json_quote(tile.geometry),
            json_quote(tile.sampler),
            tile.host_to_device_bytes,
            tile.device_to_host_bytes,
            json_quote(tile.synchronization),
            tile.bytes.peak_live_bytes,
            tile.result.valid_pixels,
            tile.timings.terrain_window_ns,
            tile.timings.geometry_ns,
            tile.timings.sampling_ns,
        );
    }
    let _ = write!(
        json,
        "],\"planning_probe_count\":{},\"synchronized\":true,\"wait_count\":{}}}",
        receipt.planning_probes.len(),
        receipt.tiles.len().saturating_mul(2),
    );
    Ok(json)
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_orthorect_file_execute_host(
    plan: *const COrthorectFilePlan,
    output: *const COrthorectFileOutputV1,
    cancellation: *const COrthorectCancellation,
    buffers: *mut COrthorectHostBuffers,
    execution: *mut *mut COrthorectFileExecution,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if execution.is_null() {
            return Err(Error::InvalidArgument(
                "output file-execution pointer is null".into(),
            ));
        }
        *execution = ptr::null_mut();
        if plan.is_null() {
            return Err(Error::InvalidArgument(
                "orthorectification file plan is null".into(),
            ));
        }
        let output = output.as_ref().ok_or_else(|| {
            Error::InvalidArgument("orthorectification file output is null".into())
        })?;
        let pixels = validate_file_output_descriptor(output)?;
        #[cfg(not(feature = "orthorect"))]
        {
            let _ = (cancellation, buffers, pixels);
            return Err(Error::Unsupported(
                "library was built without the orthorect feature".into(),
            ));
        }
        #[cfg(feature = "orthorect")]
        {
            let plan = orthorect_file_plan_ref(plan)?;
            let ortho = plan.plan.orthorectify_plan().options();
            let destination = raster_mut(&output.destination)?;
            if (
                destination.width,
                destination.height,
                destination.bands,
                destination.dtype,
            ) != (
                ortho.destination().width(),
                ortho.destination().height(),
                ortho.bands(),
                ortho.dtype(),
            ) {
                return Err(Error::InvalidArgument(
                    "file destination shape, bands, or dtype does not match the plan".into(),
                ));
            }
            let cancellation = cancellation.as_ref().map(|value| &value.cancellation);
            match plan.plan.options().buffers {
                OrthorectifyBufferPolicy::LibraryReusable if !buffers.is_null() => {
                    return Err(Error::InvalidArgument(
                        "library-reusable policy requires a null caller buffer handle".into(),
                    ));
                }
                OrthorectifyBufferPolicy::CallerReusable if buffers.is_null() => {
                    return Err(Error::InvalidArgument(
                        "caller-reusable policy requires a host buffer handle".into(),
                    ));
                }
                _ => {}
            }
            output.status.write_bytes(PixelStatus::Valid as u8, pixels);
            let status = slice::from_raw_parts_mut(output.status.cast::<PixelStatus>(), pixels);
            let validity = optional_slice_mut(
                output.destination_validity,
                output.destination_validity_bytes,
                "file destination validity",
            )?;
            let result = if buffers.is_null() {
                plan.plan
                    .execute_host(destination, validity, status, cancellation)
            } else {
                plan.plan.execute_host_with_buffers(
                    destination,
                    validity,
                    status,
                    cancellation,
                    &mut (*buffers).buffers,
                )
            };
            match result {
                Ok(receipt) => {
                    *execution = Box::into_raw(Box::new(COrthorectFileExecution {
                        receipt: COrthorectFileExecutionReceipt::Host(receipt),
                    }));
                    Ok(())
                }
                Err(failure) => {
                    let receipt = *failure.receipt;
                    let execution_handle = COrthorectFileExecution {
                        receipt: COrthorectFileExecutionReceipt::Host(receipt),
                    };
                    *execution = Box::into_raw(Box::new(execution_handle));
                    Err(failure.error)
                }
            }
        }
    })
}

fn validate_cuda_file_arena_descriptor(arena: &COrthorectCudaFileArenaV1) -> Result<()> {
    validate_v1_header(
        arena.abi_size,
        std::mem::size_of::<COrthorectCudaFileArenaV1>(),
        arena.flags,
        "orthorect_cuda_file_arena",
    )?;
    validate_zero_reserved(&arena.reserved, "orthorect_cuda_file_arena")?;
    let image_strides = [
        arena.image_row_stride_bytes,
        arena.image_pixel_stride_bytes,
        arena.image_band_stride_bytes,
    ];
    if image_strides.iter().any(|value| *value != 0)
        && image_strides.iter().any(|value| *value == 0)
    {
        return Err(Error::InvalidArgument(
            "CUDA file image strides must be all zero or all positive".into(),
        ));
    }
    Ok(())
}

/// Synchronous file-backed CUDA execution into a caller-owned device raster.
/// The arena and output remain borrowed until this call returns. All submitted
/// work is drained on `stream`; the function never performs a device-wide
/// synchronization.
#[no_mangle]
#[allow(clippy::needless_return, clippy::too_many_arguments)]
pub unsafe extern "C" fn cugeo_raster_orthorect_file_execute_cuda(
    plan: *const COrthorectFilePlan,
    context: usize,
    stream: usize,
    maximum_pixels: usize,
    arena: *const COrthorectCudaFileArenaV1,
    output: *const COrthorectFileOutputV1,
    cancellation: *const COrthorectCancellation,
    execution: *mut *mut COrthorectFileExecution,
    error: *mut CError,
) -> u32 {
    #[cfg(not(feature = "cuda"))]
    let _ = stream;
    call(error, || {
        if execution.is_null() {
            return Err(Error::InvalidArgument(
                "output CUDA file-execution pointer is null".into(),
            ));
        }
        *execution = ptr::null_mut();
        let plan = plan
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("orthorectification file plan is null".into()))?;
        let arena = arena.as_ref().ok_or_else(|| {
            Error::InvalidArgument("orthorectification CUDA file arena is null".into())
        })?;
        validate_cuda_file_arena_descriptor(arena)?;
        let output = output.as_ref().ok_or_else(|| {
            Error::InvalidArgument("orthorectification CUDA file output is null".into())
        })?;
        let pixels = validate_file_output_descriptor(output)?;
        if maximum_pixels == 0 {
            return Err(Error::InvalidArgument(
                "CUDA file maximum_pixels must be positive".into(),
            ));
        }
        #[cfg(not(all(feature = "cuda", feature = "orthorect")))]
        {
            let _ = (plan, context, stream, arena, cancellation, pixels);
            return Err(Error::CudaUnavailable(
                "library was built without CUDA orthorectification support".into(),
            ));
        }
        #[cfg(all(feature = "cuda", feature = "orthorect"))]
        {
            let mut prepared = plan
                .plan
                .prepare_cuda_file(context, stream, maximum_pixels)?;
            let mut cuda_arena = OrthorectifyCudaFileArena::from_raw(
                arena.terrain,
                arena.terrain_extent_bytes,
                arena.scratch,
                arena.scratch_extent_bytes,
                arena.image,
                arena.image_extent_bytes,
                arena.status,
                arena.status_extent_bytes,
                arena.validity,
                arena.validity_extent_bytes,
            )?;
            if arena.image_row_stride_bytes != 0 {
                cuda_arena = cuda_arena.with_image_strides(
                    arena.image_row_stride_bytes,
                    arena.image_pixel_stride_bytes,
                    arena.image_band_stride_bytes,
                )?;
            }
            let destination = OrthorectifyCudaFileOutput::from_raw(
                output.destination.data,
                output.destination.extent_bytes,
                output.destination.width,
                output.destination.height,
                output.destination.bands,
                output.destination.row_stride_bytes,
                output.destination.pixel_stride_bytes,
                output.destination.band_stride_bytes,
                DataType::from_u32(output.destination.dtype)?,
            )?;
            let cancellation = cancellation.as_ref().map(|value| &value.cancellation);
            output.status.write_bytes(PixelStatus::Valid as u8, pixels);
            let status = slice::from_raw_parts_mut(output.status.cast::<PixelStatus>(), pixels);
            let validity = optional_slice_mut(
                output.destination_validity,
                output.destination_validity_bytes,
                "CUDA file destination validity",
            )?;
            match prepared.execute_detailed(
                destination,
                validity,
                status,
                cancellation,
                &mut cuda_arena,
            ) {
                Ok(receipt) => {
                    *execution = Box::into_raw(Box::new(COrthorectFileExecution {
                        receipt: COrthorectFileExecutionReceipt::Device(receipt),
                    }));
                    Ok(())
                }
                Err(failure) => {
                    *execution = Box::into_raw(Box::new(COrthorectFileExecution {
                        receipt: COrthorectFileExecutionReceipt::Device(*failure.receipt),
                    }));
                    Err(failure.error)
                }
            }
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_orthorect_file_execution_receipt(
    execution: *const COrthorectFileExecution,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    initialize_string_output(buffer, capacity, required);
    call(error, || {
        if execution.is_null() {
            return Err(Error::InvalidArgument(
                "orthorectification file execution is null".into(),
            ));
        }
        #[cfg(not(feature = "orthorect"))]
        {
            let _ = (buffer, capacity, required);
            return Err(Error::Unsupported(
                "library was built without the orthorect feature".into(),
            ));
        }
        #[cfg(feature = "orthorect")]
        {
            let json = match &(*execution).receipt {
                COrthorectFileExecutionReceipt::Host(receipt) => file_receipt_json(receipt),
                #[cfg(feature = "cuda")]
                COrthorectFileExecutionReceipt::Device(receipt) => {
                    device_file_receipt_json(receipt)
                }
            }?;
            write_string(&json, buffer, capacity, required)
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_orthorect_file_execution_release(
    execution: *mut COrthorectFileExecution,
) {
    #[cfg(feature = "orthorect")]
    release_boxed(execution);
    #[cfg(not(feature = "orthorect"))]
    let _ = execution;
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_orthorect_file_execution_close_v1(
    execution: *mut *mut COrthorectFileExecution,
    error: *mut CError,
) -> u32 {
    if owner_slot_aliases_error(execution, error) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let slot = execution.as_mut().ok_or_else(|| {
            Error::InvalidArgument("orthorectification file execution owner slot is null".into())
        })?;
        if slot.is_null() {
            return Ok(());
        }
        #[cfg(not(feature = "orthorect"))]
        return Err(Error::Unsupported(
            "library was built without the orthorect feature".into(),
        ));
        #[cfg(feature = "orthorect")]
        {
            release_boxed(*slot);
            *slot = ptr::null_mut();
            Ok(())
        }
    })
}

#[cfg(feature = "npp")]
extern "C" {
    pub(super) fn cugeo_raster_npp_affine_u16_impl(
        source: *const u16,
        source_width: usize,
        source_height: usize,
        source_row_stride: usize,
        destination: *mut u16,
        destination_width: usize,
        destination_height: usize,
        destination_row_stride: usize,
        bands: usize,
        destination_to_source: *const f64,
        interpolation: u32,
        stream: usize,
    ) -> c_int;
}
