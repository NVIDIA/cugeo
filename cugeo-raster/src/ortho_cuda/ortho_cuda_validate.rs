// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn validate_capacity(pixels: usize, maximum_pixels: usize) -> Result<()> {
    if pixels > maximum_pixels {
        return Err(Error::ResourceLimit(format!(
            "CUDA geometry tile has {pixels} pixels but prepared capacity is {maximum_pixels}"
        )));
    }
    Ok(())
}

fn coordinate_workspace_bytes_upper_bound(maximum_pixels: usize, stages: usize) -> Result<usize> {
    let per_stage = maximum_pixels
        .checked_mul(2 * size_of::<f64>() + size_of::<u8>())
        .and_then(|bytes| bytes.checked_add(maximum_pixels.div_ceil(8)))
        .ok_or_else(|| {
            Error::ResourceLimit("cugeo-proj workspace byte bound overflows size_t".into())
        })?;
    per_stage.checked_mul(stages).ok_or_else(|| {
        Error::ResourceLimit("cugeo-proj workspace byte bound overflows size_t".into())
    })
}

fn validate_enqueue_gate(context: usize, stream: usize, busy: &Cell<bool>) -> Result<()> {
    if busy.get() {
        return Err(Error::InvalidArgument(
            "orthorectification prepared object already has an active sequence".into(),
        ));
    }
    crate::cuda::require_stream(context, stream)
}

const SCRATCH_ALIGNMENT_OVERFLOW: &str = "scratch alignment overflows size_t";

fn scratch_layout_from_parts(
    pixels: usize,
    reduction_bytes: usize,
) -> Result<OrthorectifyCudaScratchLayout> {
    let ordinate_bytes = pixels
        .checked_mul(size_of::<f64>())
        .ok_or_else(|| Error::ResourceLimit("CUDA ordinate bytes overflow size_t".into()))?;
    let x_offset = 0;
    let y_offset = ordinate_bytes;
    let heights_offset = ordinate_bytes
        .checked_mul(2)
        .ok_or_else(|| Error::ResourceLimit("CUDA height offset overflows size_t".into()))?;
    let detailed_status_offset = ordinate_bytes
        .checked_mul(3)
        .ok_or_else(|| Error::ResourceLimit("CUDA status offset overflows size_t".into()))?;
    let geometry_bytes = detailed_status_offset
        .checked_add(pixels)
        .ok_or_else(|| Error::ResourceLimit("CUDA geometry bytes overflow size_t".into()))?;
    let reduction_offset = align_up(
        geometry_bytes,
        align_of::<f64>(),
        SCRATCH_ALIGNMENT_OVERFLOW,
    )?;
    let result_offset = align_up(
        reduction_offset
            .checked_add(reduction_bytes)
            .ok_or_else(|| Error::ResourceLimit("CUDA reduction end overflows size_t".into()))?,
        align_of::<BoundsResult>(),
        SCRATCH_ALIGNMENT_OVERFLOW,
    )?;
    let bytes = result_offset
        .checked_add(size_of::<BoundsResult>())
        .ok_or_else(|| Error::ResourceLimit("CUDA geometry scratch overflows size_t".into()))?;
    Ok(OrthorectifyCudaScratchLayout {
        pixels,
        x_offset,
        y_offset,
        heights_offset,
        detailed_status_offset,
        geometry_bytes,
        reduction_offset,
        reduction_bytes,
        result_offset,
        result_bytes: size_of::<BoundsResult>(),
        bytes,
        alignment: align_of::<f64>(),
    })
}

fn validate_tile(
    options: &crate::ortho::OrthorectifyOptions,
    tile: OrthorectifyTile,
) -> Result<()> {
    let window = PixelWindow::new(tile.x, tile.y, tile.width, tile.height)?;
    let destination = RasterExtent::new(
        options.destination().width(),
        options.destination().height(),
    )?;
    if !window.is_within(destination) {
        return Err(Error::InvalidArgument(
            "destination tile is outside the orthorectification grid".into(),
        ));
    }
    Ok(())
}

fn tile_pixels(tile: OrthorectifyTile) -> Result<usize> {
    tile.width
        .checked_mul(tile.height)
        .ok_or_else(|| Error::ResourceLimit("destination tile size overflows size_t".into()))
}

fn validate_terrain(
    plan: &crate::terrain::TerrainPlan,
    terrain: OrthorectifyCudaTerrain,
) -> Result<usize> {
    if terrain.dtype != plan.options().dtype {
        return Err(Error::InvalidArgument(
            "CUDA terrain dtype does not match the terrain plan".into(),
        ));
    }
    if terrain.width == 0 || terrain.height == 0 {
        return Err(Error::InvalidArgument(
            "CUDA terrain view dimensions must be nonzero".into(),
        ));
    }
    let item = terrain.dtype.size();
    if terrain.row_stride < item
        || terrain.pixel_stride < item
        || terrain.row_stride % item != 0
        || terrain.pixel_stride % item != 0
    {
        return Err(Error::Buffer(
            "CUDA terrain strides must be positive and element-aligned".into(),
        ));
    }
    let end_x = terrain
        .origin
        .0
        .checked_add(terrain.width)
        .ok_or_else(|| Error::Buffer("CUDA terrain x range overflows size_t".into()))?;
    let end_y = terrain
        .origin
        .1
        .checked_add(terrain.height)
        .ok_or_else(|| Error::Buffer("CUDA terrain y range overflows size_t".into()))?;
    if end_x > plan.grid().width || end_y > plan.grid().height {
        return Err(Error::InvalidArgument(
            "CUDA terrain view is outside the planned terrain grid".into(),
        ));
    }
    let required = (terrain.height - 1)
        .checked_mul(terrain.row_stride)
        .and_then(|bytes| bytes.checked_add((terrain.width - 1).checked_mul(terrain.pixel_stride)?))
        .and_then(|bytes| bytes.checked_add(item))
        .ok_or_else(|| Error::Buffer("CUDA terrain byte range overflows size_t".into()))?;
    validate_required_span(
        terrain.data.cast_mut(),
        terrain.extent_bytes,
        required,
        item,
        "CUDA terrain raster",
    )?;
    let validity_bytes = terrain
        .width
        .checked_mul(terrain.height)
        .ok_or_else(|| Error::Buffer("CUDA terrain validity size overflows size_t".into()))?
        .div_ceil(8);
    validate_optional_span(
        terrain.validity.cast_mut().cast(),
        terrain.validity_extent_bytes,
        validity_bytes,
        "CUDA terrain validity",
    )?;
    Ok(required)
}

fn validate_bounds_result(
    result: BoundsResult,
    pixels: usize,
    source_width: usize,
    source_height: usize,
    interpolation: Interpolation,
    tile: OrthorectifyTile,
) -> Result<OrthorectifyCudaGeometryResult> {
    if result.abi_size as usize != size_of::<BoundsResult>()
        || (result.flags & !ORTHO_BOUNDS_HAS_VALID) != 0
        || result.reserved != 0
    {
        return Err(Error::Internal(
            "CUDA orthorectification bounds result has an invalid ABI".into(),
        ));
    }
    let observed = result
        .valid_count
        .checked_add(result.invalid_count)
        .ok_or_else(|| Error::Internal("CUDA bounds counters overflowed".into()))?;
    if observed != pixels as u64 {
        return Err(Error::Internal(format!(
            "CUDA bounds counters cover {observed} pixels, expected {pixels}"
        )));
    }
    let detailed_failures = checked_counter_sum(&result.detailed_status_counts)?;
    if detailed_failures != result.invalid_count {
        return Err(Error::Internal(format!(
            "CUDA detailed failure counters cover {detailed_failures} pixels, expected {}",
            result.invalid_count
        )));
    }
    let failures = OrthorectifyFailureCounts {
        horizontal_coordinate: result.detailed_status_counts[7],
        terrain_coordinate: checked_counter_sum(&[
            result.detailed_status_counts[0],
            result.detailed_status_counts[6],
        ])?,
        terrain_coverage: result.detailed_status_counts[1],
        terrain_nodata: checked_counter_sum(&[
            result.detailed_status_counts[2],
            result.detailed_status_counts[3],
            result.detailed_status_counts[4],
        ])?,
        terrain_vertical: result.detailed_status_counts[5],
        sensor_footprint: result.detailed_status_counts[8],
        sensor_numerical: result.detailed_status_counts[9],
        source_coverage: result.detailed_status_counts[10],
        source_nodata: 0,
    };
    let source_window = if result.valid_count == 0 {
        if result.flags != 0
            || !result.min_x.is_nan()
            || !result.min_y.is_nan()
            || !result.max_x.is_nan()
            || !result.max_y.is_nan()
        {
            return Err(Error::Internal(
                "empty CUDA bounds result has inconsistent fields".into(),
            ));
        }
        None
    } else {
        if result.flags != ORTHO_BOUNDS_HAS_VALID
            || [result.min_x, result.min_y, result.max_x, result.max_y]
                .iter()
                .any(|value| !value.is_finite())
            || result.min_x > result.max_x
            || result.min_y > result.max_y
        {
            return Err(Error::Internal(
                "nonempty CUDA bounds result has inconsistent fields".into(),
            ));
        }
        exact_window_from_extrema(
            result.min_x,
            result.max_x,
            result.min_y,
            result.max_y,
            RasterExtent::new(source_width, source_height)?,
            match interpolation {
                Interpolation::Nearest => SamplingFootprint::Nearest,
                Interpolation::Bilinear => SamplingFootprint::Bilinear,
            },
        )?
    };
    if result.valid_count != 0 && source_window.is_none() {
        return Err(Error::Internal(
            "CUDA bounds retained coordinates but produced an empty source window".into(),
        ));
    }
    Ok(OrthorectifyCudaGeometryResult {
        tile,
        source_window,
        eligible_pixels: result.valid_count,
        rejected_pixels: result.invalid_count,
        detailed_status_counts: result.detailed_status_counts,
        failures,
    })
}

fn validate_sample_status_result(
    result: SampleStatusResult,
    geometry: &OrthorectifyCudaGeometryResult,
    pixels: usize,
) -> Result<OrthorectifyReceipt> {
    if result.abi_size as usize != size_of::<SampleStatusResult>()
        || result.flags != 0
        || result.reserved != 0
    {
        return Err(Error::Internal(
            "CUDA final status result has an invalid ABI".into(),
        ));
    }
    let observed = checked_counter_sum(&result.status_counts)?;
    if observed != pixels as u64 {
        return Err(Error::Internal(format!(
            "CUDA final status counters cover {observed} pixels, expected {pixels}"
        )));
    }
    let terrain = checked_counter_sum(&[
        geometry.failures.terrain_coordinate,
        geometry.failures.terrain_coverage,
        geometry.failures.terrain_nodata,
        geometry.failures.terrain_vertical,
    ])?;
    let sensor = checked_counter_sum(&[
        geometry.failures.sensor_footprint,
        geometry.failures.sensor_numerical,
    ])?;
    if result.status_counts[3] != geometry.failures.horizontal_coordinate
        || result.status_counts[4] != terrain
        || result.status_counts[5] != sensor
    {
        return Err(Error::Internal(
            "CUDA final status counters do not preserve geometry failures".into(),
        ));
    }
    let mut failures = geometry.failures;
    failures.source_coverage = result.status_counts[1];
    failures.source_nodata = result.status_counts[2];
    Ok(OrthorectifyReceipt {
        tile: geometry.tile,
        source_window: geometry.source_window,
        source_origin: geometry.source_window.map(|window| (window.x, window.y)),
        valid_pixels: result.status_counts[0],
        failures,
    })
}

fn checked_counter_sum(counters: &[u64]) -> Result<u64> {
    counters.iter().try_fold(0u64, |sum, value| {
        sum.checked_add(*value)
            .ok_or_else(|| Error::Internal("CUDA detailed failure counters overflowed".into()))
    })
}

fn exact_window_from_extrema(
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
    extent: RasterExtent,
    footprint: SamplingFootprint,
) -> Result<Option<PixelWindow>> {
    let (x0, x1) = exact_axis_extrema(min_x, max_x, footprint);
    let (y0, y1) = exact_axis_extrema(min_y, max_y, footprint);
    if x1 < 0.0 || y1 < 0.0 || x0 >= extent.width as f64 || y0 >= extent.height as f64 {
        return Ok(None);
    }
    let x0 = x0.max(0.0) as usize;
    let y0 = y0.max(0.0) as usize;
    let x1 = x1.min((extent.width - 1) as f64) as usize;
    let y1 = y1.min((extent.height - 1) as f64) as usize;
    PixelWindow::new(
        x0,
        y0,
        x1.checked_sub(x0)
            .and_then(|value| value.checked_add(1))
            .ok_or_else(|| Error::Internal("invalid CUDA source x bounds".into()))?,
        y1.checked_sub(y0)
            .and_then(|value| value.checked_add(1))
            .ok_or_else(|| Error::Internal("invalid CUDA source y bounds".into()))?,
    )
    .map(Some)
}

fn exact_axis_extrema(minimum: f64, maximum: f64, footprint: SamplingFootprint) -> (f64, f64) {
    match footprint {
        SamplingFootprint::Nearest => (minimum.floor(), maximum.floor()),
        SamplingFootprint::Bilinear => {
            let lower = (minimum - 0.5).floor();
            let upper_coordinate = maximum - 0.5;
            let upper_floor = upper_coordinate.floor();
            let upper = if upper_coordinate == upper_floor {
                upper_floor
            } else {
                upper_floor + 1.0
            };
            (lower, upper)
        }
    }
}

fn validate_required_span(
    pointer: *mut c_void,
    extent: usize,
    required: usize,
    alignment: usize,
    name: &str,
) -> Result<()> {
    if pointer.is_null() {
        return Err(Error::Buffer(format!("{name} pointer is null")));
    }
    if extent < required {
        return Err(Error::Buffer(format!(
            "{name} is too small: need {required} bytes, got {extent}"
        )));
    }
    let address = pointer as usize;
    if address % alignment != 0 {
        return Err(Error::Buffer(format!(
            "{name} is not aligned to {alignment} bytes"
        )));
    }
    address
        .checked_add(required)
        .ok_or_else(|| Error::Buffer(format!("{name} address range overflows size_t")))?;
    Ok(())
}

fn validate_optional_span(
    pointer: *mut c_void,
    extent: usize,
    required: usize,
    name: &str,
) -> Result<()> {
    if pointer.is_null() {
        if extent == 0 {
            return Ok(());
        }
        return Err(Error::Buffer(format!(
            "{name} pointer is null with a nonzero extent"
        )));
    }
    validate_required_span(pointer, extent, required, 1, name)
}

fn offset_pointer<T>(base: *mut c_void, offset: usize) -> Result<*mut T> {
    (base as usize)
        .checked_add(offset)
        .map(|address| address as *mut T)
        .ok_or_else(|| Error::Buffer("device scratch address overflows size_t".into()))
}

fn offset_const_pointer<T>(base: *mut c_void, offset: usize) -> Result<*const T> {
    offset_pointer::<T>(base, offset).map(|pointer| pointer.cast_const())
}

fn inverse_transform(transform: [f64; 6]) -> Result<[f64; 6]> {
    invert_affine_transform(transform, "terrain grid transform")
}

fn drain_failed_submission(
    event: &mut Event,
    executions: &mut [Option<CoordinateExecution>; 2],
    stream: usize,
) -> Result<()> {
    let event_drain = event.record(stream).and_then(|()| event.wait());
    if event_drain.is_err() {
        cuda::check(
            unsafe { cuda::synchronize(stream as *mut c_void) },
            "drain failed orthorectification submission",
        )?;
    }
    for execution in executions {
        if let Some(execution) = execution.as_mut() {
            execution.finish(true)?;
        }
        *execution = None;
    }
    Ok(())
}
