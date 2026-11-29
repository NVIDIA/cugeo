// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn json_usize_after(value: &str, marker: &str) -> Result<usize> {
    let start = value
        .find(marker)
        .ok_or_else(|| Error::Internal("RasterSource cache receipt field is missing".into()))?
        + marker.len();
    let digits = value[start..]
        .chars()
        .take_while(char::is_ascii_digit)
        .collect::<String>();
    digits
        .parse::<usize>()
        .map_err(|_| Error::Internal("RasterSource cache receipt field is invalid".into()))
}

fn validate_output(
    plan: &CompositePlan,
    tile: CompositeTile,
    output: &CompositeOutputMut<'_>,
) -> Result<()> {
    let pixels = tile.pixel_count()?;
    let values = pixels
        .checked_mul(plan.output().bands)
        .ok_or_else(|| Error::ResourceLimit("pipeline output values overflow".into()))?;
    require_extent(output.values.len(), values, "output values")?;
    require_extent(output.validity.len(), pixels.div_ceil(8), "output validity")?;
    require_extent(output.status.len(), pixels, "output status")?;
    require_extent(output.count.len(), pixels, "output count")?;
    validate_optional(
        output.scene_id.as_deref(),
        plan.products().scene_id,
        pixels,
        "scene ID",
    )?;
    validate_optional(
        output.timestamp.as_deref(),
        plan.products().timestamp,
        pixels,
        "timestamp",
    )?;
    validate_optional(
        output.scene_ordinal.as_deref(),
        plan.products().scene_ordinal,
        pixels,
        "scene ordinal",
    )?;
    validate_optional(
        output.selected_key.as_deref(),
        plan.products().selected_key,
        pixels,
        "selected key",
    )?;
    validate_optional(
        output.uncertainty.as_deref(),
        plan.products().uncertainty,
        values,
        "uncertainty",
    )
}

fn require_extent(actual: usize, required: usize, name: &str) -> Result<()> {
    if actual >= required {
        Ok(())
    } else {
        Err(Error::Buffer(format!(
            "pipeline {name} extent is {actual}, requires {required}"
        )))
    }
}

fn validate_optional<T>(
    values: Option<&[T]>,
    requested: bool,
    required: usize,
    name: &str,
) -> Result<()> {
    match (requested, values) {
        (true, Some(values)) => require_extent(values.len(), required, name),
        (true, None) => Err(Error::Buffer(format!(
            "pipeline requires the requested {name} output"
        ))),
        (false, Some(_)) => Err(Error::InvalidArgument(format!(
            "pipeline plan did not request a {name} output"
        ))),
        (false, None) => Ok(()),
    }
}

fn output_bytes(plan: &CompositePlan, tile: CompositeTile) -> Result<usize> {
    let pixels = tile.pixel_count()?;
    let values = pixels
        .checked_mul(plan.output().bands)
        .ok_or_else(|| Error::ResourceLimit("pipeline output sample count overflows".into()))?;
    let mut bytes = values
        .checked_mul(size_of::<f64>())
        .and_then(|value| value.checked_add(pixels.div_ceil(8)))
        .and_then(|value| value.checked_add(pixels.checked_mul(size_of::<ReducerStatus>())?))
        .and_then(|value| value.checked_add(pixels.checked_mul(size_of::<u64>())?))
        .ok_or_else(|| Error::ResourceLimit("pipeline core output bytes overflow".into()))?;
    for enabled in [
        plan.products().scene_id,
        plan.products().timestamp,
        plan.products().scene_ordinal,
        plan.products().selected_key,
    ] {
        if enabled {
            bytes = bytes
                .checked_add(pixels.checked_mul(size_of::<u64>()).ok_or_else(|| {
                    Error::ResourceLimit("pipeline auxiliary output overflows".into())
                })?)
                .ok_or_else(|| {
                    Error::ResourceLimit("pipeline auxiliary output bytes overflow".into())
                })?;
        }
    }
    if plan.products().uncertainty {
        bytes = bytes
            .checked_add(values.checked_mul(size_of::<f64>()).ok_or_else(|| {
                Error::ResourceLimit("pipeline uncertainty bytes overflow".into())
            })?)
            .ok_or_else(|| Error::ResourceLimit("pipeline output bytes overflow".into()))?;
    }
    Ok(bytes)
}

fn native_bytes(width: usize, height: usize, bands: usize, dtype: DataType) -> Result<usize> {
    width
        .checked_mul(height)
        .and_then(|value| value.checked_mul(bands))
        .and_then(|value| value.checked_mul(dtype.size()))
        .ok_or_else(|| Error::ResourceLimit("native raster byte size overflows".into()))
}

#[cfg(feature = "orthorect")]
fn native_sample_bytes(
    width: usize,
    height: usize,
    bands: usize,
    sample_type: NativeSampleType,
) -> Result<usize> {
    width
        .checked_mul(height)
        .and_then(|value| value.checked_mul(bands))
        .and_then(|value| value.checked_mul(sample_type.size()))
        .ok_or_else(|| Error::ResourceLimit("native sample raster byte size overflows".into()))
}

#[cfg(feature = "orthorect")]
fn dynamic_active_payload_bytes(
    memory: &PipelineMemoryReceipt,
    source_bytes: usize,
    source_validity_bytes: usize,
    auxiliary_source_bytes: usize,
    transient_bytes: usize,
) -> Result<usize> {
    let align = |bytes: usize, label: &str| {
        bytes
            .checked_add(PIPELINE_ALIGNMENT - 1)
            .map(|value| value & !(PIPELINE_ALIGNMENT - 1))
            .ok_or_else(|| Error::ResourceLimit(format!("dynamic {label} capacity overflows")))
    };
    let admitted_source = memory
        .reusable_source_bytes
        .max(align(source_bytes, "source")?);
    let admitted_validity = memory
        .reusable_source_validity_bytes
        .max(source_validity_bytes);
    let admitted_auxiliary = memory
        .reusable_auxiliary_source_bytes
        .max(align(auxiliary_source_bytes, "auxiliary source")?);
    let admitted_transient = memory
        .native_tiff_transient_bound_bytes
        .max(transient_bytes);
    memory
        .planned_peak_live_bytes
        .checked_sub(memory.reusable_source_bytes)
        .and_then(|value| value.checked_sub(memory.reusable_source_validity_bytes))
        .and_then(|value| value.checked_sub(memory.reusable_auxiliary_source_bytes))
        .and_then(|value| value.checked_sub(memory.native_tiff_transient_bound_bytes))
        .and_then(|value| value.checked_add(admitted_source))
        .and_then(|value| value.checked_add(admitted_validity))
        .and_then(|value| value.checked_add(admitted_auxiliary))
        .and_then(|value| value.checked_add(admitted_transient))
        .ok_or_else(|| Error::ResourceLimit("dynamic active-payload admission overflows".into()))
}

#[cfg(feature = "orthorect")]
fn split_orthorect_tile(
    tile: OrthorectifyTile,
    minimum: TileShape,
    pending: &mut VecDeque<OrthorectifyTile>,
) -> Result<bool> {
    let can_split_width = tile.width > minimum.width;
    let can_split_height = tile.height > minimum.height;
    if !can_split_width && !can_split_height {
        return Ok(false);
    }
    let split_width = can_split_width
        && (!can_split_height
            || (tile.width as u128) * (minimum.height as u128)
                >= (tile.height as u128) * (minimum.width as u128));
    if split_width {
        let left_width = minimum.width.max(tile.width / 2).min(tile.width - 1);
        let right_width = tile.width - left_width;
        let right = OrthorectifyTile::new(
            tile.x
                .checked_add(left_width)
                .ok_or_else(|| Error::ResourceLimit("split W1 tile x origin overflows".into()))?,
            tile.y,
            right_width,
            tile.height,
        )?;
        let left = OrthorectifyTile::new(tile.x, tile.y, left_width, tile.height)?;
        pending.push_front(right);
        pending.push_front(left);
    } else {
        let top_height = minimum.height.max(tile.height / 2).min(tile.height - 1);
        let bottom_height = tile.height - top_height;
        let bottom = OrthorectifyTile::new(
            tile.x,
            tile.y
                .checked_add(top_height)
                .ok_or_else(|| Error::ResourceLimit("split W1 tile y origin overflows".into()))?,
            tile.width,
            bottom_height,
        )?;
        let top = OrthorectifyTile::new(tile.x, tile.y, tile.width, top_height)?;
        pending.push_front(bottom);
        pending.push_front(top);
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
#[cfg(feature = "orthorect")]
fn dynamic_capacity_error(
    tile: OrthorectifyTile,
    peak: usize,
    memory: &PipelineMemoryReceipt,
    source_bytes: usize,
    source_validity_bytes: usize,
    auxiliary_source_bytes: usize,
    transient_bytes: usize,
) -> Error {
    Error::ResourceLimit(format!(
        "minimum W1 tile [{}, {}, {}, {}] needs {peak} active-payload bytes but the declared budget is {}; breakdown: reducer-state={}, source-roi={}, source-validity={}, auxiliary-source-roi={}, mapped-candidate={}, candidate-values={}, candidate-status={}, geometry-status={}, orthorect-geometry={}, native-tiff-transient={}, caller-output={}, source-cache={}, scene-control={}, allocator-slack={}",
        tile.x,
        tile.y,
        tile.width,
        tile.height,
        memory.budget_bytes,
        memory.reducer_state_bytes,
        source_bytes.max(memory.reusable_source_bytes),
        source_validity_bytes.max(memory.reusable_source_validity_bytes),
        auxiliary_source_bytes.max(memory.reusable_auxiliary_source_bytes),
        memory.reusable_mapped_native_bytes,
        memory.reusable_candidate_f64_bytes,
        memory.reusable_candidate_status_bytes,
        memory.reusable_geometry_status_bytes,
        memory.reusable_orthorect_geometry_bytes,
        transient_bytes.max(memory.native_tiff_transient_bound_bytes),
        memory.caller_output_bytes,
        memory.source_cache_capacity_bytes,
        memory.scene_control_allowance_bytes,
        memory.allocator_slack_bytes,
    ))
}

#[cfg(feature = "orthorect")]
fn admit_dynamic_source_capacity(
    source: &mut AlignedBuffer,
    source_validity: &mut Vec<u8>,
    memory: &mut PipelineMemoryReceipt,
    source_bytes: usize,
    source_validity_bytes: usize,
    transient_bytes: usize,
) -> Result<()> {
    let aligned_source = source_bytes
        .checked_add(PIPELINE_ALIGNMENT - 1)
        .map(|value| value & !(PIPELINE_ALIGNMENT - 1))
        .ok_or_else(|| Error::ResourceLimit("dynamic source capacity overflows".into()))?;
    let admitted_source = memory.reusable_source_bytes.max(aligned_source);
    let admitted_transient = memory
        .native_tiff_transient_bound_bytes
        .max(transient_bytes);
    let admitted_validity = memory
        .reusable_source_validity_bytes
        .max(source_validity_bytes);
    let active_payload = memory
        .planned_peak_live_bytes
        .checked_sub(memory.reusable_source_bytes)
        .and_then(|value| value.checked_sub(memory.native_tiff_transient_bound_bytes))
        .and_then(|value| value.checked_sub(memory.reusable_source_validity_bytes))
        .and_then(|value| value.checked_add(admitted_source))
        .and_then(|value| value.checked_add(admitted_validity))
        .and_then(|value| value.checked_add(admitted_transient))
        .ok_or_else(|| Error::ResourceLimit("dynamic active-payload admission overflows".into()))?;
    if active_payload > memory.budget_bytes {
        return Err(Error::ResourceLimit(format!(
            "exact geometry ROI needs {active_payload} active-payload bytes but the declared budget is {}",
            memory.budget_bytes
        )));
    }
    source.ensure(admitted_source)?;
    if source_validity.len() < admitted_validity {
        source_validity
            .try_reserve_exact(admitted_validity - source_validity.len())
            .map_err(|error| {
                Error::ResourceLimit(format!("source validity allocation failed: {error}"))
            })?;
        source_validity.resize(admitted_validity, 0);
    }
    memory.reusable_source_bytes = admitted_source;
    memory.reusable_source_validity_bytes = admitted_validity;
    memory.native_tiff_transient_bound_bytes = admitted_transient;
    memory.planned_peak_live_bytes = active_payload;
    Ok(())
}

#[cfg(feature = "orthorect")]
fn admit_dynamic_auxiliary_capacity(
    auxiliary_source: &mut AlignedBuffer,
    memory: &mut PipelineMemoryReceipt,
    source_bytes: usize,
    transient_bytes: usize,
) -> Result<()> {
    let aligned_source = source_bytes
        .checked_add(PIPELINE_ALIGNMENT - 1)
        .map(|value| value & !(PIPELINE_ALIGNMENT - 1))
        .ok_or_else(|| Error::ResourceLimit("dynamic auxiliary capacity overflows".into()))?;
    let admitted_source = memory.reusable_auxiliary_source_bytes.max(aligned_source);
    let admitted_transient = memory
        .native_tiff_transient_bound_bytes
        .max(transient_bytes);
    let active_payload = memory
        .planned_peak_live_bytes
        .checked_sub(memory.reusable_auxiliary_source_bytes)
        .and_then(|value| value.checked_sub(memory.native_tiff_transient_bound_bytes))
        .and_then(|value| value.checked_add(admitted_source))
        .and_then(|value| value.checked_add(admitted_transient))
        .ok_or_else(|| Error::ResourceLimit("dynamic auxiliary admission overflows".into()))?;
    if active_payload > memory.budget_bytes {
        return Err(Error::ResourceLimit(format!(
            "exact mapped scalar ROI needs {active_payload} active-payload bytes but the declared budget is {}",
            memory.budget_bytes
        )));
    }
    auxiliary_source.ensure(admitted_source)?;
    memory.reusable_auxiliary_source_bytes = admitted_source;
    memory.native_tiff_transient_bound_bytes = admitted_transient;
    memory.planned_peak_live_bytes = active_payload;
    Ok(())
}

fn aligned_native_bytes(
    width: usize,
    height: usize,
    bands: usize,
    dtype: DataType,
) -> Result<usize> {
    let bytes = native_bytes(width, height, bands, dtype)?;
    bytes
        .checked_add(PIPELINE_ALIGNMENT - 1)
        .map(|value| value & !(PIPELINE_ALIGNMENT - 1))
        .ok_or_else(|| Error::ResourceLimit("aligned native raster byte size overflows".into()))
}

fn pixel_bounds(region: TileRegion) -> Result<PixelBounds> {
    PixelBounds::new(region.x, region.y, region.width, region.height)
}

const fn composite_tile(region: TileRegion) -> CompositeTile {
    CompositeTile::new(region.x, region.y, region.width, region.height)
}

fn candidate_order_hash(scenes: &[&RegisteredScene]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for scene in scenes {
        for byte in scene.id().get().to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        for byte in scene.ordinal().get().to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

fn schedule_error(error: Error) -> ScheduleError {
    match error {
        Error::InvalidArgument(message) => ScheduleError::InvalidArgument(message),
        other => ScheduleError::Overflow(other.to_string()),
    }
}

fn try_filled_vec<T: Clone>(value: T, count: usize, label: &str) -> Result<Vec<T>> {
    let mut output = Vec::new();
    output.try_reserve_exact(count).map_err(|error| {
        Error::ResourceLimit(format!(
            "could not reserve {count} {label} elements: {error}"
        ))
    })?;
    output.resize(count, value);
    Ok(output)
}
