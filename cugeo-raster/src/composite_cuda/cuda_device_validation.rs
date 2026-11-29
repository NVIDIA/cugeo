// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn validate_state_allocation(
    state: *mut c_void,
    state_extent: usize,
    layout: &CompositeStateLayout,
) -> Result<()> {
    let start = state as usize;
    if start == 0 {
        return Err(Error::Buffer("composite CUDA state pointer is null".into()));
    }
    if start % layout.alignment != 0 {
        return Err(Error::Buffer(format!(
            "composite CUDA state must be aligned to {} bytes",
            layout.alignment
        )));
    }
    validate_address_extent(start, state_extent, "composite CUDA state")?;
    if state_extent < layout.bytes {
        return Err(Error::Buffer(format!(
            "composite CUDA state needs {} bytes but extent is {state_extent}",
            layout.bytes
        )));
    }
    Ok(())
}

fn validate_scratch_allocation(scratch: *mut c_void, scratch_extent: usize) -> Result<()> {
    let start = scratch as usize;
    if start == 0 {
        return Err(Error::Buffer(
            "composite CUDA status-validation scratch pointer is null".into(),
        ));
    }
    if start % STATUS_VALIDATION_SCRATCH_ALIGNMENT != 0 {
        return Err(Error::Buffer(format!(
            "composite CUDA status-validation scratch must be aligned to {} bytes",
            STATUS_VALIDATION_SCRATCH_ALIGNMENT
        )));
    }
    validate_address_extent(
        start,
        scratch_extent,
        "composite CUDA status-validation scratch",
    )?;
    if scratch_extent < STATUS_VALIDATION_SCRATCH_BYTES {
        return Err(Error::Buffer(format!(
            "composite CUDA status-validation scratch needs {} bytes but extent is {scratch_extent}",
            STATUS_VALIDATION_SCRATCH_BYTES
        )));
    }
    Ok(())
}

fn map_state(state: *mut c_void, layout: &CompositeStateLayout, bands: usize) -> Result<CudaState> {
    let base = state as usize;
    let dtype_size = layout
        .reducer
        .region(StateRegionKind::Values)
        .map_or(1, |region| region.element_bytes);
    let selected_pixel_stride_bytes = bands
        .checked_mul(dtype_size)
        .ok_or_else(|| Error::Buffer("selected state pixel stride overflows size_t".into()))?;
    Ok(CudaState {
        selected_values: region_pointer(base, layout, StateRegionKind::Values)?,
        selected_pixel_stride_bytes,
        selected_band_stride_bytes: dtype_size,
        validity: required_region_pointer(base, layout, StateRegionKind::Validity)?,
        selected: region_pointer(base, layout, StateRegionKind::Selected)?,
        numerical_failure: required_region_pointer(
            base,
            layout,
            StateRegionKind::NumericalFailure,
        )?,
        status: required_region_pointer(base, layout, StateRegionKind::Status)?,
        retained_upstream_status: region_pointer(
            base,
            layout,
            StateRegionKind::RetainedUpstreamStatus,
        )?,
        count: required_region_pointer(base, layout, StateRegionKind::ObservationCount)?,
        selected_ordinal: region_pointer(base, layout, StateRegionKind::SelectedSceneOrdinal)?,
        selected_scene_id: region_pointer(base, layout, StateRegionKind::SelectedSceneId)?,
        selected_timestamp: region_pointer(base, layout, StateRegionKind::SelectedTimestamp)?,
        best_key: region_pointer(base, layout, StateRegionKind::SelectedKey)?,
        integer_sum: region_pointer(base, layout, StateRegionKind::IntegerSum)?,
        sum: region_pointer(base, layout, StateRegionKind::Sum)?,
        mean: if layout.reducer.region(StateRegionKind::Mean).is_some() {
            region_pointer(base, layout, StateRegionKind::Mean)?
        } else {
            region_pointer(base, layout, StateRegionKind::MedoidCenter)?
        },
        m2: region_pointer(base, layout, StateRegionKind::M2)?,
        best_distance: region_pointer(base, layout, StateRegionKind::MedoidDistance)?,
        selected_qa_class: region_pointer(base, layout, StateRegionKind::SelectedQaClass)?,
        selected_score: region_pointer(base, layout, StateRegionKind::SelectedScore)?,
        selected_metric: region_pointer(base, layout, StateRegionKind::SelectedMetric)?,
        radix_counters: region_pointer(base, layout, StateRegionKind::RadixHistogram)?,
        radix_prefix: region_pointer(base, layout, StateRegionKind::RadixPrefix)?,
        radix_rank: region_pointer(base, layout, StateRegionKind::RadixRank)?,
        radix_zero_witness: region_pointer(base, layout, StateRegionKind::QuantileZeroWitness)?,
    })
}

fn validate_state_for_program(
    state: CudaState,
    program: Program,
    retain_upstream_status: bool,
) -> Result<()> {
    if state.validity.is_null()
        || state.numerical_failure.is_null()
        || state.status.is_null()
        || state.count.is_null()
    {
        return Err(Error::Internal(
            "CUDA composite state is missing required common regions".into(),
        ));
    }
    if retain_upstream_status && state.retained_upstream_status.is_null() {
        return Err(Error::Internal(
            "CUDA composite state is missing retained upstream-status storage".into(),
        ));
    }
    let require_selection = |name: &str| {
        if state.selected_values.is_null() || state.selected.is_null() {
            Err(Error::Internal(format!(
                "CUDA {name} state is missing selected-value storage"
            )))
        } else {
            Ok(())
        }
    };
    let require_provenance = || {
        if state.selected_ordinal.is_null()
            || state.selected_scene_id.is_null()
            || state.selected_timestamp.is_null()
        {
            Err(Error::Internal(
                "CUDA selection state is missing provenance storage".into(),
            ))
        } else {
            Ok(())
        }
    };
    match program {
        Program::Accumulate {
            reducer, result, ..
        } => match reducer {
            CUDA_REDUCER_FIRST | CUDA_REDUCER_LAST => {
                require_selection("first/last")?;
                require_provenance()
            }
            CUDA_REDUCER_MIN | CUDA_REDUCER_MAX => {
                require_pointer(state.selected_values, "min/max values")
            }
            CUDA_REDUCER_ARGBEST_MIN | CUDA_REDUCER_ARGBEST_MAX => {
                require_selection("argbest")?;
                require_provenance()?;
                require_pointer(state.best_key, "argbest key")
            }
            CUDA_REDUCER_BEST_PIXEL => {
                require_selection("best-pixel")?;
                require_provenance()?;
                require_pointer(state.best_key, "best-pixel selected key")?;
                require_pointer(state.selected_qa_class, "best-pixel QA class")?;
                require_pointer(state.selected_score, "best-pixel score")?;
                require_pointer(state.selected_metric, "best-pixel metric")
            }
            CUDA_REDUCER_GAP_FILL => {
                require_selection("gap-fill")?;
                require_provenance()?;
                require_pointer(state.best_key, "gap-fill selected key")?;
                require_pointer(state.selected_qa_class, "gap-fill class")
            }
            CUDA_REDUCER_MOMENTS => match result {
                CUDA_RESULT_SUM | CUDA_RESULT_MEAN
                    if state.sum.is_null() && state.integer_sum.is_null() =>
                {
                    Err(Error::Internal(
                        "CUDA moments state is missing sum storage".into(),
                    ))
                }
                CUDA_RESULT_VARIANCE
                | CUDA_RESULT_STDDEV
                | CUDA_RESULT_SAMPLE_VARIANCE
                | CUDA_RESULT_SAMPLE_STDDEV
                    if state.mean.is_null() || state.m2.is_null() =>
                {
                    Err(Error::Internal(
                        "CUDA variance state is missing mean/M2 storage".into(),
                    ))
                }
                _ => Ok(()),
            },
            _ => Err(Error::Internal(
                "unknown CUDA composite reducer program".into(),
            )),
        },
        Program::Radix { .. } => {
            require_pointer(state.radix_counters, "radix histogram")?;
            require_pointer(state.radix_prefix, "radix prefix")?;
            require_pointer(state.radix_rank, "radix rank")
        }
        Program::Medoid { .. } => {
            require_selection("medoid")?;
            require_provenance()?;
            require_pointer(state.sum, "medoid sum")?;
            require_pointer(state.mean, "medoid center")?;
            require_pointer(state.best_distance, "medoid distance")
        }
    }
}

fn require_pointer<T>(pointer: *mut T, name: &str) -> Result<()> {
    if pointer.is_null() {
        Err(Error::Internal(format!(
            "CUDA composite state is missing {name} storage"
        )))
    } else {
        Ok(())
    }
}

fn required_region_pointer<T>(
    base: usize,
    layout: &CompositeStateLayout,
    kind: StateRegionKind,
) -> Result<*mut T> {
    let pointer: *mut T = region_pointer(base, layout, kind)?;
    if pointer.is_null() {
        Err(Error::Internal(format!(
            "CUDA composite state is missing required {kind:?} storage"
        )))
    } else {
        Ok(pointer)
    }
}

fn region_pointer<T>(
    base: usize,
    layout: &CompositeStateLayout,
    kind: StateRegionKind,
) -> Result<*mut T> {
    let Some(region) = layout.reducer.region(kind) else {
        return Ok(ptr::null_mut());
    };
    let end = region
        .offset
        .checked_add(region.bytes)
        .ok_or_else(|| Error::Internal("state region extent overflows size_t".into()))?;
    if end > layout.reducer_bytes {
        return Err(Error::Internal(format!(
            "{kind:?} state region exceeds the reducer state layout"
        )));
    }
    let address = base
        .checked_add(region.offset)
        .ok_or_else(|| Error::Buffer("state region address overflows address space".into()))?;
    if address % std::mem::align_of::<T>() != 0 {
        return Err(Error::Buffer(format!(
            "{kind:?} CUDA state region is misaligned"
        )));
    }
    Ok(address as *mut T)
}

#[allow(clippy::too_many_arguments)]
fn validate_raster_range(
    address: usize,
    extent: usize,
    width: usize,
    height: usize,
    bands: usize,
    row_stride: usize,
    pixel_stride: usize,
    band_stride: usize,
    dtype: DataType,
    name: &'static str,
) -> Result<()> {
    validate_address_extent(address, extent, name)?;
    validate_layout(
        address,
        extent,
        width,
        height,
        bands,
        row_stride,
        pixel_stride,
        band_stride,
        dtype,
    )?;
    let _ = required_raster_bytes(
        width,
        height,
        bands,
        row_stride,
        pixel_stride,
        band_stride,
        dtype.size(),
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_raster_range_element(
    address: usize,
    extent: usize,
    width: usize,
    height: usize,
    bands: usize,
    row_stride: usize,
    pixel_stride: usize,
    band_stride: usize,
    element_bytes: usize,
    name: &'static str,
) -> Result<()> {
    validate_address_extent(address, extent, name)?;
    if width == 0 || height == 0 || bands == 0 {
        return Err(Error::InvalidArgument(format!(
            "{name} dimensions and bands must be nonzero"
        )));
    }
    if row_stride < element_bytes
        || pixel_stride < element_bytes
        || band_stride < element_bytes
        || address % element_bytes != 0
        || row_stride % element_bytes != 0
        || pixel_stride % element_bytes != 0
        || band_stride % element_bytes != 0
    {
        return Err(Error::Buffer(format!(
            "{name} pointer or stride is invalid or misaligned"
        )));
    }
    let required = required_raster_bytes(
        width,
        height,
        bands,
        row_stride,
        pixel_stride,
        band_stride,
        element_bytes,
    )?;
    if extent < required {
        return Err(Error::Buffer(format!(
            "{name} layout needs {required} bytes but extent is {extent}"
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_strided_scalar_range(
    address: usize,
    extent: usize,
    width: usize,
    height: usize,
    row_stride: usize,
    pixel_stride: usize,
    element_bytes: usize,
    name: &'static str,
) -> Result<()> {
    validate_address_extent(address, extent, name)?;
    if row_stride < element_bytes
        || pixel_stride < element_bytes
        || address % element_bytes != 0
        || row_stride % element_bytes != 0
        || pixel_stride % element_bytes != 0
    {
        return Err(Error::Buffer(format!(
            "{name} pointer or stride is invalid or misaligned"
        )));
    }
    let required = required_raster_bytes(
        width,
        height,
        1,
        row_stride,
        pixel_stride,
        element_bytes,
        element_bytes,
    )?;
    if extent < required {
        return Err(Error::Buffer(format!(
            "{name} layout needs {required} bytes but extent is {extent}"
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_optional_strided_scalar(
    address: usize,
    extent: usize,
    width: usize,
    height: usize,
    row_stride: usize,
    pixel_stride: usize,
    element_bytes: usize,
    name: &'static str,
) -> Result<()> {
    if address == 0 {
        if extent != 0 || row_stride != 0 || pixel_stride != 0 {
            return Err(Error::Buffer(format!(
                "null {name} pointer must have zero extent and strides"
            )));
        }
        Ok(())
    } else {
        validate_strided_scalar_range(
            address,
            extent,
            width,
            height,
            row_stride,
            pixel_stride,
            element_bytes,
            name,
        )
    }
}

fn required_raster_bytes(
    width: usize,
    height: usize,
    bands: usize,
    row_stride: usize,
    pixel_stride: usize,
    band_stride: usize,
    element: usize,
) -> Result<usize> {
    (height - 1)
        .checked_mul(row_stride)
        .and_then(|value| value.checked_add((width - 1).checked_mul(pixel_stride)?))
        .and_then(|value| value.checked_add((bands - 1).checked_mul(band_stride)?))
        .and_then(|value| value.checked_add(element))
        .ok_or_else(|| Error::Buffer("raster byte range overflows size_t".into()))
}

fn validate_required_linear(
    address: usize,
    extent: usize,
    elements: usize,
    element_bytes: usize,
    name: &'static str,
) -> Result<()> {
    if address == 0 {
        return Err(Error::Buffer(format!("{name} pointer is null")));
    }
    validate_address_extent(address, extent, name)?;
    if address % element_bytes != 0 {
        return Err(Error::Buffer(format!("{name} pointer is misaligned")));
    }
    let required = elements
        .checked_mul(element_bytes)
        .ok_or_else(|| Error::Buffer(format!("{name} byte size overflows size_t")))?;
    if extent < required {
        return Err(Error::Buffer(format!(
            "{name} needs {required} bytes but extent is {extent}"
        )));
    }
    Ok(())
}

fn validate_optional_linear(
    address: usize,
    extent: usize,
    elements: usize,
    element_bytes: usize,
    name: &'static str,
) -> Result<()> {
    if address == 0 {
        if extent != 0 {
            return Err(Error::Buffer(format!(
                "null {name} pointer must have zero extent"
            )));
        }
        Ok(())
    } else {
        validate_required_linear(address, extent, elements, element_bytes, name)
    }
}

fn validate_product(
    address: usize,
    extent: usize,
    requested: bool,
    elements: usize,
    element_bytes: usize,
    name: &'static str,
) -> Result<()> {
    match (requested, address == 0) {
        (true, true) => Err(Error::Buffer(format!(
            "composite plan requires a {name} CUDA output"
        ))),
        (false, false) => Err(Error::InvalidArgument(format!(
            "composite plan did not request a {name} CUDA output"
        ))),
        (false, true) if extent != 0 => Err(Error::Buffer(format!(
            "null {name} pointer must have zero extent"
        ))),
        (false, true) => Ok(()),
        (true, false) => {
            validate_required_linear(address, extent, elements, element_bytes, name)?;
            Ok(())
        }
    }
}

fn validate_address_extent(address: usize, extent: usize, name: &str) -> Result<()> {
    if address == 0 {
        return Err(Error::Buffer(format!("{name} pointer is null")));
    }
    address
        .checked_add(extent)
        .ok_or_else(|| Error::Buffer(format!("{name} extent overflows address space")))?;
    Ok(())
}

fn time_tie(value: TimePreference) -> u32 {
    match value {
        TimePreference::Ignore => 0,
        TimePreference::Earlier => 1,
        TimePreference::Later => 2,
    }
}

fn ordinal_tie(value: OrdinalPreference) -> u32 {
    match value {
        OrdinalPreference::Lower => 0,
        OrdinalPreference::Higher => 1,
    }
}

fn cuda_route_for_layout(layout: Layout, specialization_supported: bool) -> CompositeDispatchRoute {
    let specialized = specialization_supported;
    match layout {
        Layout::SingleBandPacked => CompositeDispatchRoute::CudaSingleBandGeneric,
        Layout::TightlyPackedBip | Layout::PitchedBip if specialized => {
            CompositeDispatchRoute::CudaBipSpecialized
        }
        Layout::TightlyPackedBip | Layout::PitchedBip => CompositeDispatchRoute::CudaBipGeneric,
        Layout::TightlyPackedBsq | Layout::PitchedBsq => CompositeDispatchRoute::CudaBsqGeneric,
        Layout::TightlyPackedBil | Layout::PitchedBil | Layout::GeneralStrided => {
            CompositeDispatchRoute::CudaGeneralGeneric
        }
    }
}

fn source_specialization_supported(program: Program, bands: usize) -> bool {
    match bands {
        // These routes predate the C8 milestone and remain direct template
        // dispatch for the reducers that already used them. One-band storage
        // is deliberately classified as single-band and stays generic.
        3 | 4 => !matches!(program, Program::Radix { .. }),
        // The new C8 route is enabled only for the exact first-valid
        // accumulation semantics measured by the differential benchmark.
        8 => matches!(
            program,
            Program::Accumulate {
                reducer: CUDA_REDUCER_FIRST,
                ..
            }
        ),
        _ => false,
    }
}

fn generic_cuda_route(layout: Layout) -> CompositeDispatchRoute {
    match layout {
        Layout::SingleBandPacked => CompositeDispatchRoute::CudaSingleBandGeneric,
        Layout::TightlyPackedBip | Layout::PitchedBip => CompositeDispatchRoute::CudaBipGeneric,
        Layout::TightlyPackedBsq | Layout::PitchedBsq => CompositeDispatchRoute::CudaBsqGeneric,
        Layout::TightlyPackedBil | Layout::PitchedBil | Layout::GeneralStrided => {
            CompositeDispatchRoute::CudaGeneralGeneric
        }
    }
}

fn kernel_dispatch(route: CompositeDispatchRoute) -> u32 {
    if matches!(route, CompositeDispatchRoute::CudaBipSpecialized) {
        CUDA_DISPATCH_BIP
    } else {
        CUDA_DISPATCH_GENERIC
    }
}

fn add_u64(left: u64, right: u64, name: &str) -> Result<u64> {
    left.checked_add(right)
        .ok_or_else(|| Error::Buffer(format!("{name} overflows uint64")))
}

fn duration_ns(value: Duration) -> u64 {
    u64::try_from(value.as_nanos()).unwrap_or(u64::MAX)
}

fn direction(value: KeyDirection) -> u32 {
    match value {
        KeyDirection::Minimize => 0,
        KeyDirection::Maximize => 1,
    }
}

fn empty_native_candidate() -> NativeCandidate {
    NativeCandidate {
        values: ptr::null(),
        validity: ptr::null(),
        status: ptr::null(),
        key: ptr::null(),
        qa_class: ptr::null(),
        score: ptr::null(),
        metric: ptr::null(),
        value_row_stride_bytes: 0,
        value_pixel_stride_bytes: 0,
        value_band_stride_bytes: 0,
        key_row_stride_bytes: 0,
        key_pixel_stride_bytes: 0,
        qa_row_stride_bytes: 0,
        qa_pixel_stride_bytes: 0,
        score_row_stride_bytes: 0,
        score_pixel_stride_bytes: 0,
        metric_row_stride_bytes: 0,
        metric_pixel_stride_bytes: 0,
        ordinal: 0,
        scene_id: 0,
        timestamp: 0,
    }
}

fn drain_and_complete(lease: &SessionLease) -> Result<()> {
    lease.prepared.require_context()?;
    cuda::check(
        unsafe { cuda::synchronize(lease.stream as *mut c_void) },
        "drain partially submitted composite CUDA session",
    )?;
    lease.complete();
    Ok(())
}
