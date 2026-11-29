// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

const COMPOSITE_PRODUCT_SCENE_ID: u32 = 1 << 0;
const COMPOSITE_PRODUCT_TIMESTAMP: u32 = 1 << 1;
const COMPOSITE_PRODUCT_SCENE_ORDINAL: u32 = 1 << 2;
const COMPOSITE_PRODUCT_SELECTED_KEY: u32 = 1 << 3;
const COMPOSITE_PRODUCT_UNCERTAINTY: u32 = 1 << 4;
const COMPOSITE_PRODUCT_MASK: u32 = (1 << 5) - 1;
const COMPOSITE_FLOAT64: u32 = 4;

fn key_direction(value: u32, name: &str) -> Result<KeyDirection> {
    match value {
        1 => Ok(KeyDirection::Minimize),
        2 => Ok(KeyDirection::Maximize),
        _ => Err(Error::InvalidArgument(format!(
            "unknown {name} direction code {value}"
        ))),
    }
}

fn time_preference(value: u32) -> Result<TimePreference> {
    match value {
        1 => Ok(TimePreference::Earlier),
        2 => Ok(TimePreference::Later),
        3 => Ok(TimePreference::Ignore),
        _ => Err(Error::InvalidArgument(format!(
            "unknown time preference code {value}"
        ))),
    }
}

fn ordinal_preference(value: u32) -> Result<OrdinalPreference> {
    match value {
        1 => Ok(OrdinalPreference::Lower),
        2 => Ok(OrdinalPreference::Higher),
        _ => Err(Error::InvalidArgument(format!(
            "unknown ordinal preference code {value}"
        ))),
    }
}

fn accumulation_precision(value: u32) -> Result<AccumulationPrecision> {
    match value {
        1 => Ok(AccumulationPrecision::CheckedU64),
        2 => Ok(AccumulationPrecision::F64),
        _ => Err(Error::InvalidArgument(format!(
            "unknown accumulation precision code {value}"
        ))),
    }
}

fn output_precision(value: u32) -> Result<OutputPrecision> {
    match value {
        1 => Ok(OutputPrecision::Native),
        2 => Ok(OutputPrecision::F64),
        _ => Err(Error::InvalidArgument(format!(
            "unknown output precision code {value}"
        ))),
    }
}

fn variance_mode(value: u32) -> Result<VarianceMode> {
    match value {
        1 => Ok(VarianceMode::Population),
        2 => Ok(VarianceMode::Sample),
        _ => Err(Error::InvalidArgument(format!(
            "unknown variance mode code {value}"
        ))),
    }
}

fn reducer_output_is_f64(reducer: &Reducer) -> bool {
    match reducer.spec() {
        ReducerSpec::Sum { output, .. }
        | ReducerSpec::Count { output }
        | ReducerSpec::Mean { output, .. }
        | ReducerSpec::Variance { output, .. }
        | ReducerSpec::StandardDeviation { output, .. } => *output == OutputPrecision::F64,
        ReducerSpec::ExactQuantile(spec) => spec.output == OutputPrecision::F64,
        _ => false,
    }
}

fn reducer_from_options(options: &CReducerOptionsV1) -> Result<Reducer> {
    abi(
        options.abi_size,
        std::mem::size_of::<CReducerOptionsV1>(),
        "reducer_options",
    )?;
    validate_flags(options.flags, 0, "reducer_options")?;
    validate_zero_reserved(&options.reserved, "reducer_options")?;
    let bands = usize::try_from(options.bands)
        .map_err(|_| Error::InvalidArgument("reducer band count does not fit size_t".into()))?;
    let dtype = DataType::from_u32(options.dtype)?;
    let key_dtype = DataType::from_u32(options.key_dtype)?;
    let accumulation = accumulation_precision(options.accumulation_precision)?;
    let output = output_precision(options.output_precision)?;
    let mode = variance_mode(options.variance_mode)?;
    let ties = TiePolicy {
        time: time_preference(options.tie_time)?,
        ordinal: ordinal_preference(options.tie_ordinal)?,
    };
    let key = key_direction(options.key_direction, "key")?;
    let qa = key_direction(options.qa_direction, "QA")?;
    let score = key_direction(options.score_direction, "score")?;
    let metric = key_direction(options.metric_direction, "metric")?;
    if options.has_target_timestamp > 1 {
        return Err(Error::InvalidArgument(
            "has_target_timestamp must be zero or one".into(),
        ));
    }
    let spec = match options.kind {
        1 => ReducerSpec::FirstValid,
        2 => ReducerSpec::LastValid,
        3 => ReducerSpec::PerBandMin,
        4 => ReducerSpec::PerBandMax,
        5 => ReducerSpec::Sum {
            accumulation,
            output,
        },
        6 => ReducerSpec::Count { output },
        7 => ReducerSpec::Mean {
            accumulation,
            output,
        },
        8 => ReducerSpec::Variance { mode, output },
        9 => ReducerSpec::StandardDeviation { mode, output },
        10 => ReducerSpec::ArgMin { ties },
        11 => ReducerSpec::ArgMax { ties },
        12 => ReducerSpec::BestPixel(BestPixelSpec {
            qa_class: qa,
            score,
            metric,
            ties,
        }),
        13 => ReducerSpec::MaximumIndex { ties },
        14 => ReducerSpec::ExactQuantile(QuantileSpec {
            quantile: options.quantile,
            key_dtype,
            output,
        }),
        15 => ReducerSpec::Medoid { ties },
        16 => ReducerSpec::GapFill(GapFillSpec {
            class: key,
            target_timestamp: (options.has_target_timestamp == 1)
                .then_some(options.target_timestamp),
            ties,
        }),
        value => {
            return Err(Error::InvalidArgument(format!(
                "unknown reducer kind code {value}"
            )))
        }
    };
    Reducer::new(bands, dtype, options.fill, spec)
}

unsafe fn reducer_ref<'a>(reducer: *const Reducer) -> Result<&'a Reducer> {
    reducer
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("reducer is null".into()))
}

unsafe fn composite_plan_ref<'a>(plan: *const CompositePlan) -> Result<&'a CompositePlan> {
    plan.as_ref()
        .ok_or_else(|| Error::InvalidArgument("composite plan is null".into()))
}

unsafe fn composite_session_mut<'a>(
    session: *mut CCompositeHostSession,
) -> Result<&'a mut CCompositeHostSession> {
    session
        .as_mut()
        .ok_or_else(|| Error::InvalidArgument("composite host session is null".into()))
}

fn tile_from_descriptor(tile: &CCompositeTileV1) -> Result<CompositeTile> {
    abi(
        tile.abi_size,
        std::mem::size_of::<CCompositeTileV1>(),
        "composite_tile",
    )?;
    validate_flags(tile.flags, 0, "composite_tile")?;
    validate_zero_reserved(&tile.reserved, "composite_tile")?;
    Ok(CompositeTile::new(tile.x, tile.y, tile.width, tile.height))
}

fn products_from_bits(bits: u32) -> Result<OutputProducts> {
    if bits & !COMPOSITE_PRODUCT_MASK != 0 {
        return Err(Error::InvalidArgument(format!(
            "composite products contain unknown bits: 0x{bits:08x}"
        )));
    }
    Ok(OutputProducts {
        scene_id: bits & COMPOSITE_PRODUCT_SCENE_ID != 0,
        timestamp: bits & COMPOSITE_PRODUCT_TIMESTAMP != 0,
        scene_ordinal: bits & COMPOSITE_PRODUCT_SCENE_ORDINAL != 0,
        selected_key: bits & COMPOSITE_PRODUCT_SELECTED_KEY != 0,
        uncertainty: bits & COMPOSITE_PRODUCT_UNCERTAINTY != 0,
    })
}

fn optional_input_range<T>(
    pointer: *const T,
    bytes: usize,
    expected_elements: usize,
    name: &str,
) -> Result<Option<FfiByteSpan>> {
    if pointer.is_null() {
        return if bytes == 0 {
            Ok(None)
        } else {
            Err(Error::Buffer(format!("{name} is null with nonzero extent")))
        };
    }
    let expected = expected_elements
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| Error::Buffer(format!("{name} byte size overflows size_t")))?;
    if bytes != expected {
        return Err(Error::Buffer(format!(
            "{name} extent is {bytes}, expected exactly {expected} bytes"
        )));
    }
    if (pointer as usize) % std::mem::align_of::<T>() != 0 {
        return Err(Error::Buffer(format!("{name} pointer is misaligned")));
    }
    FfiByteSpan::from_raw(pointer.cast(), bytes, name).map(Some)
}

fn required_output_range<T>(
    pointer: *mut T,
    bytes: usize,
    expected_elements: usize,
    name: &str,
) -> Result<FfiByteSpan> {
    optional_output_range(pointer, bytes, expected_elements, true, name)?
        .ok_or_else(|| Error::Internal(format!("required {name} unexpectedly validated as absent")))
}

fn optional_output_range<T>(
    pointer: *mut T,
    bytes: usize,
    expected_elements: usize,
    required: bool,
    name: &str,
) -> Result<Option<FfiByteSpan>> {
    if pointer.is_null() {
        if bytes != 0 {
            return Err(Error::Buffer(format!("{name} is null with nonzero extent")));
        }
        return if required {
            Err(Error::Buffer(format!("{name} output is required")))
        } else {
            Ok(None)
        };
    }
    if !required {
        return Err(Error::InvalidArgument(format!(
            "composite plan did not request a {name} output"
        )));
    }
    let expected = expected_elements
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| Error::Buffer(format!("{name} byte size overflows size_t")))?;
    if bytes != expected {
        return Err(Error::Buffer(format!(
            "{name} extent is {bytes}, expected exactly {expected} bytes"
        )));
    }
    if (pointer as usize) % std::mem::align_of::<T>() != 0 {
        return Err(Error::Buffer(format!("{name} pointer is misaligned")));
    }
    FfiByteSpan::from_raw(pointer.cast(), bytes, name).map(Some)
}

unsafe fn exact_input_slice<'a, T>(
    pointer: *const T,
    bytes: usize,
    elements: usize,
    name: &str,
) -> Result<Option<&'a [T]>> {
    optional_input_range(pointer, bytes, elements, name)?;
    Ok((!pointer.is_null()).then(|| slice::from_raw_parts(pointer, elements)))
}

fn raw_layout_required_bytes(raster: &CRaster, element_bytes: usize, name: &str) -> Result<usize> {
    if raster.width == 0 || raster.height == 0 || raster.bands == 0 {
        return Err(Error::InvalidArgument(format!(
            "{name} dimensions and bands must be nonzero"
        )));
    }
    if raster.data.is_null() {
        return Err(Error::Buffer(format!("{name} pointer is null")));
    }
    if raster.row_stride_bytes < element_bytes
        || raster.pixel_stride_bytes < element_bytes
        || raster.band_stride_bytes < element_bytes
        || (raster.data as usize) % element_bytes != 0
        || raster.row_stride_bytes % element_bytes != 0
        || raster.pixel_stride_bytes % element_bytes != 0
        || raster.band_stride_bytes % element_bytes != 0
    {
        return Err(Error::Buffer(format!(
            "{name} pointer or positive strides are invalid for its element size"
        )));
    }
    let required = (raster.height - 1)
        .checked_mul(raster.row_stride_bytes)
        .and_then(|value| {
            value.checked_add((raster.width - 1).checked_mul(raster.pixel_stride_bytes)?)
        })
        .and_then(|value| {
            value.checked_add((raster.bands - 1).checked_mul(raster.band_stride_bytes)?)
        })
        .and_then(|value| value.checked_add(element_bytes))
        .ok_or_else(|| Error::Buffer(format!("{name} byte range overflows size_t")))?;
    if raster.extent_bytes < required {
        return Err(Error::Buffer(format!(
            "{name} needs {required} bytes but extent is {}",
            raster.extent_bytes
        )));
    }
    FfiByteSpan::from_raw(raster.data.cast_const(), raster.extent_bytes, name)?;
    Ok(required)
}

fn validate_output_raster(
    raster: &CRaster,
    width: usize,
    height: usize,
    bands: usize,
    dtype: u32,
    name: &str,
) -> Result<FfiByteSpan> {
    abi(raster.abi_size, std::mem::size_of::<CRaster>(), name)?;
    if (raster.width, raster.height, raster.bands) != (width, height, bands) {
        return Err(Error::InvalidArgument(format!(
            "{name} shape does not match the composite tile schema"
        )));
    }
    if raster.dtype != dtype {
        return Err(Error::InvalidArgument(format!(
            "{name} dtype does not match the reducer output precision"
        )));
    }
    let element = if dtype == COMPOSITE_FLOAT64 {
        std::mem::size_of::<f64>()
    } else {
        DataType::from_u32(dtype)?.size()
    };
    raw_layout_required_bytes(raster, element, name)?;
    FfiByteSpan::from_raw(raster.data.cast_const(), raster.extent_bytes, name)
}

fn raster_is_absent(raster: &CRaster) -> bool {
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

unsafe fn write_output_raster(raster: &CRaster, values: &[f64]) {
    let mut logical = 0;
    for row in 0..raster.height {
        for column in 0..raster.width {
            for band in 0..raster.bands {
                let offset = row * raster.row_stride_bytes
                    + column * raster.pixel_stride_bytes
                    + band * raster.band_stride_bytes;
                let pointer = raster.data.cast::<u8>().add(offset);
                let value = values[logical];
                match raster.dtype {
                    1 => *pointer = value as u8,
                    2 => ptr::write_unaligned(pointer.cast::<u16>(), value as u16),
                    3 => ptr::write_unaligned(pointer.cast::<f32>(), value as f32),
                    4 => ptr::write_unaligned(pointer.cast::<f64>(), value),
                    _ => unreachable!("validated composite output dtype"),
                }
                logical += 1;
            }
        }
    }
}

fn f64_output_layout_receipt(raster: &CRaster) -> Result<CompositeRasterLayoutReceipt> {
    layout_receipt_from_validated_strides(
        raster.width,
        raster.height,
        raster.bands,
        raster.row_stride_bytes,
        raster.pixel_stride_bytes,
        raster.band_stride_bytes,
        std::mem::size_of::<f64>(),
        CompositeDispatchRoute::HostF64Generic,
    )
}

fn is_tightly_packed_f64(raster: &CRaster) -> Result<bool> {
    let element = std::mem::size_of::<f64>();
    let pixel = raster.bands.checked_mul(element).ok_or_else(|| {
        Error::ResourceLimit("composite f64 pixel stride overflows size_t".into())
    })?;
    let row = raster
        .width
        .checked_mul(pixel)
        .ok_or_else(|| Error::ResourceLimit("composite f64 row stride overflows size_t".into()))?;
    Ok(raster.pixel_stride_bytes == pixel
        && raster.row_stride_bytes == row
        && (raster.bands == 1 || raster.band_stride_bytes == element))
}

fn receipt_json(receipt: &CompositeReceipt) -> String {
    format!(
        concat!(
            "{{\"schema_version\":1,\"lifecycle\":\"{:?}\",",
            "\"tile\":[{},{},{},{}],\"required_passes\":{},",
            "\"current_pass\":{},\"passes_completed\":{},",
            "\"candidate_submissions\":{},\"primary_candidates\":{},",
            "\"replay_candidates\":{},\"candidate_pixel_submissions\":{},",
            "\"accepted_candidate_pixels\":{},\"output_valid_pixels\":{},",
            "\"output_no_observations\":{},\"output_numerical_failures\":{},",
            "\"workspace_required_bytes\":{},\"workspace_extent_bytes\":{},",
            "\"rejections\":{{\"validity_mask\":{},\"masked_status\":{},",
            "\"outside_source\":{},\"source_nodata\":{},",
            "\"coordinate_failure\":{},\"terrain_failure\":{},",
            "\"sensor_failure\":{},\"source_failure\":{},",
            "\"collapsed_upstream_failure\":{}}}}}"
        ),
        receipt.lifecycle,
        receipt.tile.x,
        receipt.tile.y,
        receipt.tile.width,
        receipt.tile.height,
        receipt.required_passes,
        receipt.current_pass,
        receipt.passes_completed,
        receipt.candidate_submissions,
        receipt.primary_candidates,
        receipt.replay_candidates,
        receipt.candidate_pixel_submissions,
        receipt.accepted_candidate_pixels,
        receipt.output_valid_pixels,
        receipt.output_no_observations,
        receipt.output_numerical_failures,
        receipt.workspace_required_bytes,
        receipt.workspace_extent_bytes,
        receipt.rejections.validity_mask,
        receipt.rejections.masked_status,
        receipt.rejections.outside_source,
        receipt.rejections.source_nodata,
        receipt.rejections.coordinate_failure,
        receipt.rejections.terrain_failure,
        receipt.rejections.sensor_failure,
        receipt.rejections.source_failure,
        receipt.rejections.collapsed_upstream_failure,
    )
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_reducer_create(
    options: *const CReducerOptionsV1,
    output: *mut *mut Reducer,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "output reducer pointer is null".into(),
            ));
        }
        *output = ptr::null_mut();
        let options = options
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("reducer options are null".into()))?;
        *output = Box::into_raw(Box::new(reducer_from_options(options)?));
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_reducer_release(reducer: *mut Reducer) {
    release_boxed(reducer);
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_reducer_close_v1(
    reducer: *mut *mut Reducer,
    error: *mut CError,
) -> u32 {
    close_owned_ffi_slot(
        reducer,
        error,
        "reducer handle pointer is null",
        cugeo_raster_reducer_release,
    )
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_reducer_explain(
    reducer: *const Reducer,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    initialize_string_output(buffer, capacity, required);
    call(error, || {
        write_string(
            &reducer_ref(reducer)?.explain_json(),
            buffer,
            capacity,
            required,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_composite_plan_create(
    options: *const CCompositeOptionsV1,
    reducer: *const Reducer,
    output: *mut *mut CompositePlan,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "output composite-plan pointer is null".into(),
            ));
        }
        *output = ptr::null_mut();
        let options = options
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("composite options are null".into()))?;
        abi(
            options.abi_size,
            std::mem::size_of::<CCompositeOptionsV1>(),
            "composite_options",
        )?;
        validate_flags(options.flags, 0, "composite_options")?;
        validate_zero_reserved(&options.reserved, "composite_options")?;
        if options.has_output_epsg > 1 || options.has_max_workspace_bytes > 1 {
            return Err(Error::InvalidArgument(
                "composite presence fields must be zero or one".into(),
            ));
        }
        let output_dtype = DataType::from_u32(options.output_dtype)?;
        let candidate_dtype = DataType::from_u32(options.candidate_dtype)?;
        let products = products_from_bits(options.products)?;
        let policy = CompositePolicy {
            scene_order: match options.scene_order {
                1 => SceneOrderPolicy::CallerOrder,
                2 => SceneOrderPolicy::StrictlyIncreasingOrdinal,
                value => {
                    return Err(Error::InvalidArgument(format!(
                        "unknown scene order policy code {value}"
                    )))
                }
            },
            duplicate_scenes: match options.duplicate_scenes {
                1 => DuplicateScenePolicy::Allow,
                2 => DuplicateScenePolicy::Reject,
                value => {
                    return Err(Error::InvalidArgument(format!(
                        "unknown duplicate-scene policy code {value}"
                    )))
                }
            },
            upstream_failures: match options.upstream_failures {
                1 => UpstreamFailurePolicy::CollapseIntoInvalid,
                2 => UpstreamFailurePolicy::RetainInReceipt,
                value => {
                    return Err(Error::InvalidArgument(format!(
                        "unknown upstream-failure policy code {value}"
                    )))
                }
            },
            max_workspace_bytes: (options.has_max_workspace_bytes == 1)
                .then_some(options.max_workspace_bytes),
        };
        let output_schema = GridSchema::new(
            options.output_width,
            options.output_height,
            options.output_bands,
            output_dtype,
            options.output_transform,
            (options.has_output_epsg == 1).then_some(options.output_epsg),
        )?;
        let candidate_schema =
            CompositeRasterSchema::new(options.candidate_bands, candidate_dtype)?;
        let plan = CompositePlan::new(
            output_schema,
            candidate_schema,
            reducer_ref(reducer)?.clone(),
            policy,
            products,
        )?;
        *output = Box::into_raw(Box::new(plan));
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_composite_plan_release(plan: *mut CompositePlan) {
    release_boxed(plan);
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_composite_plan_close_v1(
    plan: *mut *mut CompositePlan,
    error: *mut CError,
) -> u32 {
    close_owned_ffi_slot(
        plan,
        error,
        "composite plan handle pointer is null",
        cugeo_raster_composite_plan_release,
    )
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_composite_plan_explain(
    plan: *const CompositePlan,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    initialize_string_output(buffer, capacity, required);
    call(error, || {
        write_string(
            &composite_plan_ref(plan)?.explain_json(),
            buffer,
            capacity,
            required,
        )
    })
}

/// Additive schema-v2 plan dispatch contract. Concrete source/destination
/// layouts remain deferred until their authoritative strides are validated.
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_composite_plan_receipt_v2(
    plan: *const CompositePlan,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    initialize_string_output(buffer, capacity, required);
    call(error, || {
        write_string(
            &composite_plan_ref(plan)?.dispatch_plan_json(),
            buffer,
            capacity,
            required,
        )
    })
}

/// Authoritative typed schema-v2 plan receipt. Source and destination layout
/// fields remain absent because no runtime descriptor has been validated yet.
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_composite_plan_compute_receipt_v2(
    plan: *const CompositePlan,
    receipt: *mut CCompositeComputeReceiptV2,
    error: *mut CError,
) -> u32 {
    call(error, || {
        write_composite_compute_receipt_v2(
            receipt,
            &crate::CompositeDispatchReceipt::plan(composite_plan_ref(plan)?),
            COMPOSITE_COMPUTE_PHASE_PLAN,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_composite_plan_state_bytes(
    plan: *const CompositePlan,
    tile: *const CCompositeTileV1,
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
                "state bytes and alignment output pointers must be non-null".into(),
            ));
        }
        let tile = tile
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("composite tile is null".into()))?;
        let layout = composite_plan_ref(plan)?.state_layout(tile_from_descriptor(tile)?)?;
        *bytes = layout.bytes;
        *alignment = layout.alignment;
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_composite_plan_tiles(
    plan: *const CompositePlan,
    preferred_width: usize,
    preferred_height: usize,
    memory_budget_bytes: usize,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    initialize_string_output(buffer, capacity, required);
    call(error, || {
        if preferred_width == 0 || preferred_height == 0 || memory_budget_bytes == 0 {
            return Err(Error::InvalidArgument(
                "preferred composite tile dimensions and memory budget must be nonzero".into(),
            ));
        }
        let plan = composite_plan_ref(plan)?;
        let mut width = preferred_width.min(plan.output().width);
        let mut height = preferred_height.min(plan.output().height);
        let layout = loop {
            let tile = CompositeTile::new(0, 0, width, height);
            match plan.state_layout(tile) {
                Ok(layout) if layout.bytes <= memory_budget_bytes => break layout,
                Ok(_) | Err(Error::ResourceLimit(_)) if width > 1 || height > 1 => {
                    if width >= height && width > 1 {
                        width = width.div_ceil(2);
                    } else {
                        height = height.div_ceil(2);
                    }
                }
                Ok(layout) => {
                    return Err(Error::ResourceLimit(format!(
                    "minimum 1x1 composite tile needs {} bytes but budget is {memory_budget_bytes}",
                    layout.bytes
                )))
                }
                Err(error) => return Err(error),
            }
        };
        let columns = plan.output().width.div_ceil(width);
        let rows = plan.output().height.div_ceil(height);
        let tile_count = columns
            .checked_mul(rows)
            .ok_or_else(|| Error::ResourceLimit("composite tile count overflows size_t".into()))?;
        let explanation = format!(
            concat!(
                "{{\"schema_version\":1,\"tile_width\":{},\"tile_height\":{},",
                "\"columns\":{},\"rows\":{},\"tile_count\":{},",
                "\"workspace_bytes\":{},\"workspace_alignment\":{},",
                "\"memory_budget_bytes\":{}}}"
            ),
            width,
            height,
            columns,
            rows,
            tile_count,
            layout.bytes,
            layout.alignment,
            memory_budget_bytes,
        );
        write_string(&explanation, buffer, capacity, required)
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_composite_host_begin(
    plan: *const CompositePlan,
    tile: *const CCompositeTileV1,
    workspace: *mut c_void,
    workspace_bytes: usize,
    output: *mut *mut CCompositeHostSession,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "output composite-session pointer is null".into(),
            ));
        }
        *output = ptr::null_mut();
        let plan = composite_plan_ref(plan)?;
        let tile = tile
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("composite tile is null".into()))?;
        let tile = tile_from_descriptor(tile)?;
        let layout = plan.state_layout(tile)?;
        if workspace.is_null() {
            return Err(Error::Buffer("composite workspace pointer is null".into()));
        }
        if workspace_bytes < layout.bytes {
            return Err(Error::Buffer(format!(
                "composite workspace extent is {workspace_bytes}, needs {} bytes",
                layout.bytes
            )));
        }
        if (workspace as usize) % layout.alignment != 0 {
            return Err(Error::Buffer(format!(
                "composite workspace must be aligned to {} bytes",
                layout.alignment
            )));
        }
        let _workspace_span = FfiByteSpan::from_raw(
            workspace.cast_const(),
            workspace_bytes,
            "composite workspace",
        )?;
        // The C contract requires this caller allocation to outlive the opaque
        // session. The release function drops the borrow before returning.
        let workspace_slice: &'static mut [u8] =
            slice::from_raw_parts_mut(workspace.cast(), workspace_bytes);
        let session = plan.begin_host_in(tile, workspace_slice)?;
        *output = Box::into_raw(Box::new(CCompositeHostSession {
            session,
            bands: plan.candidate().bands,
            dtype: plan.candidate().dtype,
            output_f64: reducer_output_is_f64(plan.reducer()),
            products: *plan.products(),
            f64_staging_receipt: CompositeF64StagingReceipt::default(),
        }));
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_composite_host_accumulate(
    session: *mut CCompositeHostSession,
    descriptor: *const CCompositeCandidateV1,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let session = composite_session_mut(session)?;
        let descriptor = descriptor
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("composite candidate is null".into()))?;
        abi(
            descriptor.abi_size,
            std::mem::size_of::<CCompositeCandidateV1>(),
            "composite_candidate",
        )?;
        validate_flags(descriptor.flags, 0, "composite_candidate")?;
        validate_zero_reserved(&descriptor.reserved, "composite_candidate")?;
        abi(
            descriptor.values.abi_size,
            std::mem::size_of::<CRaster>(),
            "candidate values",
        )?;
        let tile = session.session.tile();
        if (
            descriptor.values.width,
            descriptor.values.height,
            descriptor.values.bands,
        ) != (tile.width, tile.height, session.bands)
            || descriptor.values.dtype != session.dtype as u32
        {
            return Err(Error::InvalidArgument(
                "candidate raster shape or dtype does not match the composite session".into(),
            ));
        }
        validate_layout(
            descriptor.values.data as usize,
            descriptor.values.extent_bytes,
            descriptor.values.width,
            descriptor.values.height,
            descriptor.values.bands,
            descriptor.values.row_stride_bytes,
            descriptor.values.pixel_stride_bytes,
            descriptor.values.band_stride_bytes,
            session.dtype,
        )?;
        let pixels = tile.pixel_count()?;
        let mut input_ranges = vec![(
            FfiByteSpan::from_raw(
                descriptor.values.data.cast_const(),
                descriptor.values.extent_bytes,
                "candidate values",
            )?,
            "candidate values",
        )];
        for (range, name) in [
            (
                optional_input_range(
                    descriptor.validity,
                    descriptor.validity_bytes,
                    pixels.div_ceil(8),
                    "candidate validity",
                )?,
                "candidate validity",
            ),
            (
                optional_input_range(
                    descriptor.status,
                    descriptor.status_bytes,
                    pixels,
                    "candidate status",
                )?,
                "candidate status",
            ),
            (
                optional_input_range(
                    descriptor.key,
                    descriptor.key_bytes,
                    pixels,
                    "candidate key",
                )?,
                "candidate key",
            ),
            (
                optional_input_range(
                    descriptor.qa_class,
                    descriptor.qa_class_bytes,
                    pixels,
                    "candidate QA class",
                )?,
                "candidate QA class",
            ),
            (
                optional_input_range(
                    descriptor.score,
                    descriptor.score_bytes,
                    pixels,
                    "candidate score",
                )?,
                "candidate score",
            ),
            (
                optional_input_range(
                    descriptor.metric,
                    descriptor.metric_bytes,
                    pixels,
                    "candidate metric",
                )?,
                "candidate metric",
            ),
        ] {
            if let Some(range) = range {
                input_ranges.push((range, name));
            }
        }
        let values = raster_ref(&descriptor.values)?;
        let validity = exact_input_slice(
            descriptor.validity,
            descriptor.validity_bytes,
            pixels.div_ceil(8),
            "candidate validity",
        )?;
        let raw_status = exact_input_slice(
            descriptor.status,
            descriptor.status_bytes,
            pixels,
            "candidate status",
        )?;
        if let Some(values) = raw_status {
            if let Some(value) = values.iter().find(|value| **value > 7) {
                return Err(Error::InvalidArgument(format!(
                    "unknown candidate status code {value}"
                )));
            }
        }
        // CandidateStatus is repr(u8), align-1, and every byte was checked to
        // be a valid discriminant before constructing the borrowed enum view.
        let statuses = raw_status.map(|values| {
            slice::from_raw_parts(values.as_ptr().cast::<CandidateStatus>(), values.len())
        });
        let key = exact_input_slice(
            descriptor.key,
            descriptor.key_bytes,
            pixels,
            "candidate key",
        )?;
        let qa_class = exact_input_slice(
            descriptor.qa_class,
            descriptor.qa_class_bytes,
            pixels,
            "candidate QA class",
        )?;
        let score = exact_input_slice(
            descriptor.score,
            descriptor.score_bytes,
            pixels,
            "candidate score",
        )?;
        let metric = exact_input_slice(
            descriptor.metric,
            descriptor.metric_bytes,
            pixels,
            "candidate metric",
        )?;
        let mut candidate = CompositeCandidate::from_raster(
            values,
            Provenance::new(
                descriptor.scene_id,
                descriptor.timestamp,
                descriptor.scene_ordinal,
            ),
        );
        if let Some(validity) = validity {
            candidate = candidate.with_validity(validity);
        }
        if let Some(statuses) = statuses {
            candidate = candidate.with_status(statuses);
        }
        if let Some(key) = key {
            candidate = candidate.with_key(key);
        }
        if let Some(qa_class) = qa_class {
            candidate = candidate.with_qa_class(qa_class);
        }
        if let Some(score) = score {
            candidate = candidate.with_score(score);
        }
        if let Some(metric) = metric {
            candidate = candidate.with_metric(metric);
        }
        session.session.accumulate(&candidate)
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_composite_host_next_pass(
    session: *mut CCompositeHostSession,
    error: *mut CError,
) -> u32 {
    call(error, || {
        composite_session_mut(session)?.session.next_pass()
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_composite_host_finalize(
    session: *mut CCompositeHostSession,
    output: *const CCompositeOutputV1,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let session = composite_session_mut(session)?;
        let output = output
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("composite output is null".into()))?;
        abi(
            output.abi_size,
            std::mem::size_of::<CCompositeOutputV1>(),
            "composite_output",
        )?;
        validate_flags(output.flags, 0, "composite_output")?;
        validate_zero_reserved(&output.reserved, "composite_output")?;
        let tile = session.session.tile();
        let pixels = tile.pixel_count()?;
        let values = pixels.checked_mul(session.bands).ok_or_else(|| {
            Error::ResourceLimit("composite output length overflows size_t".into())
        })?;
        let output_dtype = if session.output_f64 {
            COMPOSITE_FLOAT64
        } else {
            session.dtype as u32
        };
        let mut ranges = vec![
            (
                validate_output_raster(
                    &output.destination,
                    tile.width,
                    tile.height,
                    session.bands,
                    output_dtype,
                    "composite destination",
                )?,
                "composite destination",
            ),
            (
                required_output_range(
                    output.validity,
                    output.validity_bytes,
                    pixels.div_ceil(8),
                    "composite validity",
                )?,
                "composite validity",
            ),
            (
                required_output_range(
                    output.status,
                    output.status_bytes,
                    pixels,
                    "composite status",
                )?,
                "composite status",
            ),
            (
                required_output_range(output.count, output.count_bytes, pixels, "composite count")?,
                "composite count",
            ),
        ];
        for (range, name) in [
            (
                optional_output_range(
                    output.scene_id,
                    output.scene_id_bytes,
                    pixels,
                    session.products.scene_id,
                    "selected scene ID",
                )?,
                "selected scene ID",
            ),
            (
                optional_output_range(
                    output.timestamp,
                    output.timestamp_bytes,
                    pixels,
                    session.products.timestamp,
                    "selected timestamp",
                )?,
                "selected timestamp",
            ),
            (
                optional_output_range(
                    output.scene_ordinal,
                    output.scene_ordinal_bytes,
                    pixels,
                    session.products.scene_ordinal,
                    "selected scene ordinal",
                )?,
                "selected scene ordinal",
            ),
            (
                optional_output_range(
                    output.selected_key,
                    output.selected_key_bytes,
                    pixels,
                    session.products.selected_key,
                    "selected key",
                )?,
                "selected key",
            ),
        ] {
            if let Some(range) = range {
                ranges.push((range, name));
            }
        }
        if session.products.uncertainty {
            ranges.push((
                validate_output_raster(
                    &output.uncertainty,
                    tile.width,
                    tile.height,
                    session.bands,
                    output_dtype,
                    "composite uncertainty",
                )?,
                "composite uncertainty",
            ));
        } else if !raster_is_absent(&output.uncertainty) {
            return Err(Error::InvalidArgument(
                "composite plan did not request an uncertainty output".into(),
            ));
        }

        if session.output_f64 {
            let destination_receipt = f64_output_layout_receipt(&output.destination)?;
            let value_bytes = values
                .checked_mul(std::mem::size_of::<f64>())
                .ok_or_else(|| {
                    Error::ResourceLimit("composite f64 output bytes overflow size_t".into())
                })?;
            let allocation_count = 1 + u64::from(session.products.uncertainty);
            let allocated_bytes = value_bytes
                .checked_mul(1 + usize::from(session.products.uncertainty))
                .ok_or_else(|| {
                    Error::ResourceLimit("composite f64 staging bytes overflow size_t".into())
                })?;
            let copy_bytes = u64::try_from(allocated_bytes).map_err(|_| {
                Error::ResourceLimit("composite f64 copy bytes exceed uint64".into())
            })?;
            let mut layout_conversion_bytes = if is_tightly_packed_f64(&output.destination)? {
                0
            } else {
                u64::try_from(value_bytes).map_err(|_| {
                    Error::ResourceLimit("composite f64 layout bytes exceed uint64".into())
                })?
            };
            if session.products.uncertainty && !is_tightly_packed_f64(&output.uncertainty)? {
                layout_conversion_bytes = layout_conversion_bytes
                    .checked_add(u64::try_from(value_bytes).map_err(|_| {
                        Error::ResourceLimit("composite f64 layout bytes exceed uint64".into())
                    })?)
                    .ok_or_else(|| {
                        Error::ResourceLimit("composite f64 layout bytes overflow uint64".into())
                    })?;
            }
            // Binary64-output reducers use the flat scalar core API. Keep this
            // values-only compatibility staging path so the C ABI can still
            // accept a positive-stride destination raster. Scalar products
            // are written directly into caller buffers.
            let mut staging_values = vec![0.0; values];
            let mut staging_uncertainty = session.products.uncertainty.then(|| vec![0.0; values]);
            let validity = slice::from_raw_parts_mut(output.validity, pixels.div_ceil(8));
            let status = slice::from_raw_parts_mut(output.status, pixels);
            let count = slice::from_raw_parts_mut(output.count, pixels);
            let mut native_output =
                CompositeOutputMut::new_raw(&mut staging_values, validity, status, count);
            native_output.scene_id = session
                .products
                .scene_id
                .then(|| slice::from_raw_parts_mut(output.scene_id, pixels));
            native_output.timestamp = session
                .products
                .timestamp
                .then(|| slice::from_raw_parts_mut(output.timestamp, pixels));
            native_output.scene_ordinal = session
                .products
                .scene_ordinal
                .then(|| slice::from_raw_parts_mut(output.scene_ordinal, pixels));
            native_output.selected_key = session
                .products
                .selected_key
                .then(|| slice::from_raw_parts_mut(output.selected_key, pixels));
            native_output.uncertainty = staging_uncertainty.as_deref_mut();
            session.session.finalize(&mut native_output)?;

            let scatter_started = std::time::Instant::now();
            write_output_raster(&output.destination, &staging_values);
            if let Some(values) = staging_uncertainty {
                write_output_raster(&output.uncertainty, &values);
            }
            session.f64_staging_receipt = CompositeF64StagingReceipt {
                destination: Some(destination_receipt),
                layout_conversion_bytes,
                copy_bytes,
                allocation_count,
                allocated_bytes,
                completion_time_ns: u64::try_from(scatter_started.elapsed().as_nanos())
                    .unwrap_or(u64::MAX),
            };
        } else {
            // The raw-status core adapter writes encoded discriminants without
            // creating enum references into caller storage. All native outputs
            // therefore rely on the caller's disjoint-output precondition.
            let destination = raster_mut(&output.destination)?;
            let validity = slice::from_raw_parts_mut(output.validity, pixels.div_ceil(8));
            let status = slice::from_raw_parts_mut(output.status, pixels);
            let count = slice::from_raw_parts_mut(output.count, pixels);
            let mut native_output =
                CompositeRasterOutputMut::new_raw(destination, validity, status, count);
            native_output.scene_id = session
                .products
                .scene_id
                .then(|| slice::from_raw_parts_mut(output.scene_id, pixels));
            native_output.timestamp = session
                .products
                .timestamp
                .then(|| slice::from_raw_parts_mut(output.timestamp, pixels));
            native_output.scene_ordinal = session
                .products
                .scene_ordinal
                .then(|| slice::from_raw_parts_mut(output.scene_ordinal, pixels));
            native_output.selected_key = session
                .products
                .selected_key
                .then(|| slice::from_raw_parts_mut(output.selected_key, pixels));
            native_output.uncertainty = session
                .products
                .uncertainty
                .then(|| raster_mut(&output.uncertainty))
                .transpose()?;
            session.session.finalize_into_raster(&mut native_output)?;
        }
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_composite_host_receipt(
    session: *const CCompositeHostSession,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    initialize_string_output(buffer, capacity, required);
    call(error, || {
        let session = session
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("composite host session is null".into()))?;
        write_string(
            &receipt_json(&session.session.receipt()),
            buffer,
            capacity,
            required,
        )
    })
}

/// Additive schema-v2 layout/route/resource receipt. The stable lifecycle
/// receipt returned by `cugeo_raster_composite_host_receipt` is unchanged.
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_composite_host_receipt_v2(
    session: *const CCompositeHostSession,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    initialize_string_output(buffer, capacity, required);
    call(error, || {
        let session = session
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("composite host session is null".into()))?;
        write_string(
            &composite_host_dispatch_receipt(session)?.explain_json(),
            buffer,
            capacity,
            required,
        )
    })
}

fn composite_host_dispatch_receipt(
    session: &CCompositeHostSession,
) -> Result<crate::CompositeDispatchReceipt> {
    let mut receipt = session.session.dispatch_receipt();
    let staging = session.f64_staging_receipt;
    if let Some(destination) = staging.destination {
        receipt.destination = Some(destination);
        receipt.layout_conversion_bytes = receipt
            .layout_conversion_bytes
            .checked_add(staging.layout_conversion_bytes)
            .ok_or_else(|| Error::ResourceLimit("composite layout bytes overflow uint64".into()))?;
        receipt.copy_bytes = receipt
            .copy_bytes
            .checked_add(staging.copy_bytes)
            .ok_or_else(|| Error::ResourceLimit("composite copy bytes overflow uint64".into()))?;
        receipt.library_allocation_count = receipt
            .library_allocation_count
            .checked_add(staging.allocation_count)
            .ok_or_else(|| {
                Error::ResourceLimit("composite allocation count overflows uint64".into())
            })?;
        receipt.library_allocated_bytes = receipt
            .library_allocated_bytes
            .checked_add(staging.allocated_bytes)
            .ok_or_else(|| {
                Error::ResourceLimit("composite allocation bytes overflow size_t".into())
            })?;
        receipt.active_memory_high_water_bytes = receipt
            .active_memory_high_water_bytes
            .checked_add(staging.allocated_bytes)
            .ok_or_else(|| Error::ResourceLimit("composite active bytes overflow size_t".into()))?;
        receipt.memory_accounting_scope = "pixel-state-and-f64-c-abi-staging";
        receipt.completion_time_ns = receipt
            .completion_time_ns
            .saturating_add(staging.completion_time_ns);
    }
    Ok(receipt)
}

/// Authoritative typed schema-v2 host-session receipt. The record is replaced
/// atomically only after its input header and all accounting conversions pass.
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_composite_host_compute_receipt_v2(
    session: *const CCompositeHostSession,
    receipt: *mut CCompositeComputeReceiptV2,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let session = session
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("composite host session is null".into()))?;
        write_composite_compute_receipt_v2(
            receipt,
            &composite_host_dispatch_receipt(session)?,
            COMPOSITE_COMPUTE_PHASE_SESSION,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_composite_host_session_release(
    session: *mut CCompositeHostSession,
) {
    release_boxed(session);
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_composite_host_session_close_v1(
    session: *mut *mut CCompositeHostSession,
    error: *mut CError,
) -> u32 {
    close_owned_ffi_slot(
        session,
        error,
        "composite host session handle pointer is null",
        cugeo_raster_composite_host_session_release,
    )
}
