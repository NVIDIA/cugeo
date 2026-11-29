// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const TILE: CompositeTile = CompositeTile::new(0, 0, 3, 2);

fn plan(reducer: Reducer, products: OutputProducts) -> Arc<CompositePlan> {
    let bands = reducer.bands();
    let dtype = reducer.dtype();
    Arc::new(
        CompositePlan::new(
            GridSchema::new(
                TILE.width,
                TILE.height,
                bands,
                dtype,
                [0.0, 1.0, 0.0, 0.0, 0.0, -1.0],
                Some(4326),
            )
            .unwrap(),
            RasterSchema::new(bands, dtype).unwrap(),
            reducer,
            CompositePolicy::default(),
            products,
        )
        .unwrap(),
    )
}

fn prepared_without_driver(plan: Arc<CompositePlan>) -> CompositePrepared {
    let program = Program::from_plan(&plan).unwrap();
    CompositePrepared {
        inner: Arc::new(PreparedInner {
            plan,
            context: 1,
            busy: OneInFlight::new(),
            program,
        }),
    }
}

struct SessionFixture {
    session: CudaSession,
    _state: Vec<u64>,
}

fn session_without_driver(plan: Arc<CompositePlan>) -> SessionFixture {
    let prepared = prepared_without_driver(plan);
    let layout = prepared.state_layout(TILE).unwrap();
    let mut state = vec![0_u64; layout.bytes.div_ceil(std::mem::size_of::<u64>())];
    let state_start = state.as_mut_ptr() as usize;
    let native_state = map_state(
        state_start as *mut c_void,
        &layout,
        prepared.plan().reducer().bands(),
    )
    .unwrap();
    validate_state_for_program(native_state, prepared.inner.program, true).unwrap();
    let lease = Arc::new(SessionLease {
        binding: Arc::new(crate::cuda::StreamBinding::without_driver(7)),
        prepared,
        tile: TILE,
        layout,
        state_extent: state.len() * std::mem::size_of::<u64>(),
        validation_error: 0,

        scratch_extent: 0,
        stream: 7,
        // Device-free fixtures must never enter a CUDA drop path.
        complete: AtomicBool::new(true),
    });
    let dispatch_receipt =
        CompositeDispatchReceipt::cuda(&lease.prepared.inner.plan, &lease.layout, 0, 0, 0, 0)
            .unwrap();
    SessionFixture {
        session: CudaSession {
            lease: Some(lease),
            state: native_state,
            lifecycle: CudaSessionState::Accumulating,
            current_pass: 0,
            candidates_this_pass: 0,
            first_pass_candidates: None,
            replay: Vec::new(),
            replay_cursor: 0,
            seen_scene_ids: HashSet::new(),
            last_ordinal: None,
            candidate_submissions: 0,
            dispatch_receipt,
        },
        _state: state,
    }
}

fn packed_u16_candidate(values: &[u16], provenance: Provenance) -> CudaCandidate {
    // SAFETY: Tests only exercise host-visible descriptor validation and
    // never submit these host pointers to CUDA.
    unsafe {
        CudaCandidate::from_raw(
            values.as_ptr().cast(),
            std::mem::size_of_val(values),
            TILE.width * 2 * std::mem::size_of::<u16>(),
            2 * std::mem::size_of::<u16>(),
            std::mem::size_of::<u16>(),
            provenance,
        )
    }
}

fn signature(candidate: &CudaCandidate) -> CandidateSignature {
    CandidateSignature {
        value_row_stride: candidate.value_row_stride,
        value_pixel_stride: candidate.value_pixel_stride,
        value_band_stride: candidate.value_band_stride,
        has_validity: !candidate.validity.is_null(),
        has_status: !candidate.status.is_null(),
        has_key: !candidate.key.is_null(),
        key_row_stride: candidate.key_row_stride,
        key_pixel_stride: candidate.key_pixel_stride,
        has_qa_class: !candidate.qa_class.is_null(),
        qa_row_stride: candidate.qa_row_stride,
        qa_pixel_stride: candidate.qa_pixel_stride,
        has_score: !candidate.score.is_null(),
        score_row_stride: candidate.score_row_stride,
        score_pixel_stride: candidate.score_pixel_stride,
        has_metric: !candidate.metric.is_null(),
        metric_row_stride: candidate.metric_row_stride,
        metric_pixel_stride: candidate.metric_pixel_stride,
    }
}

#[test]
fn program_mapping_covers_extended_reducer_abi() {
    let sum = plan(
        Reducer::sum(
            2,
            DataType::U16,
            0.0,
            AccumulationPrecision::CheckedU64,
            OutputPrecision::F64,
        )
        .unwrap(),
        OutputProducts::default(),
    );
    let sum_program = Program::from_plan(&sum).unwrap();
    assert!(matches!(
        sum_program,
        Program::Accumulate {
            reducer: CUDA_REDUCER_MOMENTS,
            result: CUDA_RESULT_SUM,
            ..
        }
    ));
    assert_eq!(sum_program.output_dtype(&sum), (CUDA_DTYPE_F64, 8));

    let best_spec = BestPixelSpec {
        qa_class: KeyDirection::Maximize,
        score: KeyDirection::Minimize,
        metric: KeyDirection::Maximize,
        ties: TiePolicy {
            time: TimePreference::Later,
            ordinal: OrdinalPreference::Higher,
        },
    };
    let best = plan(
        Reducer::best_pixel(2, DataType::U16, 0.0, best_spec).unwrap(),
        OutputProducts::default(),
    );
    assert!(matches!(
        Program::from_plan(&best).unwrap(),
        Program::Accumulate {
            reducer: CUDA_REDUCER_BEST_PIXEL,
            qa_direction: KeyDirection::Maximize,
            score_direction: KeyDirection::Minimize,
            metric_direction: KeyDirection::Maximize,
            target_timestamp: None,
            ..
        }
    ));

    let gap = plan(
        Reducer::gap_fill(
            2,
            DataType::U16,
            0.0,
            GapFillSpec {
                class: KeyDirection::Maximize,
                target_timestamp: Some(1234),
                ties: TiePolicy::default(),
            },
        )
        .unwrap(),
        OutputProducts::default(),
    );
    assert!(matches!(
        Program::from_plan(&gap).unwrap(),
        Program::Accumulate {
            reducer: CUDA_REDUCER_GAP_FILL,
            qa_direction: KeyDirection::Maximize,
            target_timestamp: Some(1234),
            ..
        }
    ));

    let quantile = plan(
        Reducer::exact_quantile(
            DataType::F32,
            f64::NAN,
            QuantileSpec {
                quantile: 0.75,
                key_dtype: DataType::F32,
                output: OutputPrecision::F64,
            },
        )
        .unwrap(),
        OutputProducts::default(),
    );
    assert!(matches!(
        Program::from_plan(&quantile).unwrap(),
        Program::Radix { quantile: 0.75, .. }
    ));
    assert_eq!(
        Program::from_plan(&quantile)
            .unwrap()
            .output_dtype(&quantile),
        (CUDA_DTYPE_F64, 8)
    );

    let medoid = plan(
        Reducer::medoid(2, DataType::U16, 0.0, TiePolicy::default()).unwrap(),
        OutputProducts::default(),
    );
    assert!(matches!(
        Program::from_plan(&medoid).unwrap(),
        Program::Medoid {
            result: CUDA_RESULT_SELECTED,
            ..
        }
    ));
}

#[test]
fn state_mapping_uses_exact_region_offsets_and_rejects_missing_regions() {
    let best = plan(
        Reducer::best_pixel(2, DataType::U16, 0.0, BestPixelSpec::default()).unwrap(),
        OutputProducts::default(),
    );
    let layout = best.state_layout(TILE).unwrap();
    let mut storage = vec![0_u64; layout.bytes.div_ceil(8)];
    let base = storage.as_mut_ptr() as usize;
    let state = map_state(storage.as_mut_ptr().cast(), &layout, 2).unwrap();
    validate_state_allocation(storage.as_mut_ptr().cast(), layout.bytes, &layout).unwrap();
    validate_state_for_program(state, Program::from_plan(&best).unwrap(), true).unwrap();

    for (kind, actual) in [
        (StateRegionKind::Validity, state.validity as usize),
        (StateRegionKind::Selected, state.selected as usize),
        (
            StateRegionKind::NumericalFailure,
            state.numerical_failure as usize,
        ),
        (StateRegionKind::Status, state.status as usize),
        (StateRegionKind::ObservationCount, state.count as usize),
        (StateRegionKind::Values, state.selected_values as usize),
        (StateRegionKind::SelectedKey, state.best_key as usize),
        (
            StateRegionKind::SelectedQaClass,
            state.selected_qa_class as usize,
        ),
        (
            StateRegionKind::SelectedScore,
            state.selected_score as usize,
        ),
        (
            StateRegionKind::SelectedMetric,
            state.selected_metric as usize,
        ),
        (
            StateRegionKind::SelectedSceneOrdinal,
            state.selected_ordinal as usize,
        ),
        (
            StateRegionKind::SelectedSceneId,
            state.selected_scene_id as usize,
        ),
        (
            StateRegionKind::SelectedTimestamp,
            state.selected_timestamp as usize,
        ),
    ] {
        assert_eq!(
            actual,
            base + layout.reducer.region(kind).unwrap().offset,
            "wrong pointer for {kind:?}"
        );
    }
    assert_eq!(state.selected_pixel_stride_bytes, 4);
    assert_eq!(state.selected_band_stride_bytes, 2);
    assert_eq!(
        state.retained_upstream_status as usize,
        base + layout
            .reducer
            .region(StateRegionKind::RetainedUpstreamStatus)
            .unwrap()
            .offset
    );
    assert!(state.integer_sum.is_null());

    let mut missing_qa = state;
    missing_qa.selected_qa_class = ptr::null_mut();
    assert!(
        validate_state_for_program(missing_qa, Program::from_plan(&best).unwrap(), true).is_err()
    );
    let mut missing_retained_status = state;
    missing_retained_status.retained_upstream_status = ptr::null_mut();
    assert!(validate_state_for_program(
        missing_retained_status,
        Program::from_plan(&best).unwrap(),
        true,
    )
    .is_err());
    validate_state_for_program(
        missing_retained_status,
        Program::from_plan(&best).unwrap(),
        false,
    )
    .unwrap();
    assert!(validate_state_allocation(ptr::null_mut(), layout.bytes, &layout).is_err());
    assert!(
        validate_state_allocation(storage.as_mut_ptr().cast(), layout.bytes - 1, &layout).is_err()
    );
    assert!(validate_state_allocation((base + 1) as *mut c_void, layout.bytes, &layout).is_err());

    let integer_sum = plan(
        Reducer::sum(
            2,
            DataType::U16,
            0.0,
            AccumulationPrecision::CheckedU64,
            OutputPrecision::Native,
        )
        .unwrap(),
        OutputProducts::default(),
    );
    let integer_layout = integer_sum.state_layout(TILE).unwrap();
    let mut integer_storage = vec![0_u64; integer_layout.bytes.div_ceil(8)];
    let integer_state = map_state(
        integer_storage.as_mut_ptr().cast(),
        &integer_layout,
        integer_sum.reducer().bands(),
    )
    .unwrap();
    assert_eq!(
        integer_state.integer_sum as usize,
        integer_storage.as_mut_ptr() as usize
            + integer_layout
                .reducer
                .region(StateRegionKind::IntegerSum)
                .unwrap()
                .offset
    );
    validate_state_for_program(
        integer_state,
        Program::from_plan(&integer_sum).unwrap(),
        true,
    )
    .unwrap();

    let minimum = plan(
        Reducer::per_band_min(2, DataType::U16, 0.0).unwrap(),
        OutputProducts::default(),
    );
    let minimum_layout = minimum.state_layout(TILE).unwrap();
    let mut minimum_storage = vec![0_u64; minimum_layout.bytes.div_ceil(8)];
    let minimum_state = map_state(
        minimum_storage.as_mut_ptr().cast(),
        &minimum_layout,
        minimum.reducer().bands(),
    )
    .unwrap();
    assert!(!minimum_state.selected_values.is_null());
    assert!(minimum_state.selected.is_null());
    validate_state_for_program(minimum_state, Program::from_plan(&minimum).unwrap(), true).unwrap();

    let collapse = Arc::new(
        CompositePlan::new(
            *best.output(),
            *best.candidate(),
            best.reducer().clone(),
            CompositePolicy {
                upstream_failures: UpstreamFailurePolicy::CollapseIntoInvalid,
                ..CompositePolicy::default()
            },
            *best.products(),
        )
        .unwrap(),
    );
    let collapse_layout = collapse.state_layout(TILE).unwrap();
    let mut collapse_storage = vec![0_u64; collapse_layout.bytes.div_ceil(8)];
    let collapse_state = map_state(
        collapse_storage.as_mut_ptr().cast(),
        &collapse_layout,
        collapse.reducer().bands(),
    )
    .unwrap();
    assert!(collapse_state.retained_upstream_status.is_null());
    validate_state_for_program(
        collapse_state,
        Program::from_plan(&collapse).unwrap(),
        false,
    )
    .unwrap();
}

#[test]
fn candidate_validation_checks_extent_strides_and_optional_fields() {
    let plan = plan(
        Reducer::first_valid(2, DataType::U16, 0.0).unwrap(),
        OutputProducts::default(),
    );
    let fixture = session_without_driver(plan);
    let values = vec![11_u16; TILE.width * TILE.height * 2];
    let candidate = packed_u16_candidate(&values, Provenance::new(10, 100, 0));
    fixture.session.validate_candidate(&candidate).unwrap();

    let mut short = candidate;
    short.values_extent -= 1;
    assert!(fixture.session.validate_candidate(&short).is_err());
    let mut zero_stride = candidate;
    zero_stride.value_pixel_stride = 0;
    assert!(fixture.session.validate_candidate(&zero_stride).is_err());
    let mut invalid_null_metadata = candidate;
    invalid_null_metadata.key_extent = 8;
    assert!(fixture
        .session
        .validate_candidate(&invalid_null_metadata)
        .is_err());
    let mut sentinel = candidate;
    sentinel.provenance.scene_id = NO_SCENE_ID;
    assert!(fixture.session.validate_candidate(&sentinel).is_err());
}

#[test]
fn best_pixel_requires_all_lexicographic_candidate_rasters() {
    let plan = plan(
        Reducer::best_pixel(2, DataType::U16, 0.0, BestPixelSpec::default()).unwrap(),
        OutputProducts::default(),
    );
    let fixture = session_without_driver(plan);
    let values = vec![0_u16; TILE.width * TILE.height * 2];
    let mut candidate = packed_u16_candidate(&values, Provenance::new(1, 2, 3));
    assert!(fixture.session.validate_candidate(&candidate).is_err());

    let qa = vec![0_u32; TILE.width * TILE.height];
    let score = vec![0.0_f64; TILE.width * TILE.height];
    let metric = vec![0.0_f64; TILE.width * TILE.height];
    candidate.qa_class = qa.as_ptr();
    candidate.qa_class_extent = std::mem::size_of_val(qa.as_slice());
    candidate.qa_row_stride = TILE.width * 4;
    candidate.qa_pixel_stride = 4;
    candidate.score = score.as_ptr();
    candidate.score_extent = std::mem::size_of_val(score.as_slice());
    candidate.score_row_stride = TILE.width * 8;
    candidate.score_pixel_stride = 8;
    candidate.metric = metric.as_ptr();
    candidate.metric_extent = std::mem::size_of_val(metric.as_slice());
    candidate.metric_row_stride = TILE.width * 8;
    candidate.metric_pixel_stride = 8;
    fixture.session.validate_candidate(&candidate).unwrap();
}

#[test]
fn output_validation_checks_f64_layout_and_requested_products() {
    let plan = plan(
        Reducer::sum(
            2,
            DataType::U16,
            0.0,
            AccumulationPrecision::CheckedU64,
            OutputPrecision::F64,
        )
        .unwrap(),
        OutputProducts::default(),
    );
    let fixture = session_without_driver(plan);
    let mut values = vec![0.0_f64; TILE.width * TILE.height * 2];
    let mut validity = vec![0_u8; 1];
    let mut status = vec![0_u8; TILE.width * TILE.height];
    let mut count = vec![0_u64; TILE.width * TILE.height];
    let mut output = CudaOutput {
        values: values.as_mut_ptr().cast(),
        values_extent: std::mem::size_of_val(values.as_slice()),
        value_row_stride: TILE.width * 2 * 8,
        value_pixel_stride: 2 * 8,
        value_band_stride: 8,
        validity: validity.as_mut_ptr(),
        validity_extent: validity.len(),
        status: status.as_mut_ptr(),
        status_extent: status.len(),
        count: count.as_mut_ptr(),
        count_extent: std::mem::size_of_val(count.as_slice()),
        scene_id: ptr::null_mut(),
        scene_id_extent: 0,
        timestamp: ptr::null_mut(),
        timestamp_extent: 0,
        scene_ordinal: ptr::null_mut(),
        scene_ordinal_extent: 0,
        selected_key: ptr::null_mut(),
        selected_key_extent: 0,
        uncertainty: ptr::null_mut(),
        uncertainty_extent: 0,
    };
    let _ = fixture.session.validate_output(&output).unwrap();

    output.value_band_stride = 4;
    assert!(fixture.session.validate_output(&output).is_err());
    output.value_band_stride = 8;
    output.status = status.as_mut_ptr();
    output.status_extent = status.len();
    output.selected_key = values.as_mut_ptr();
    output.selected_key_extent = 8;
    assert!(fixture.session.validate_output(&output).is_err());
}

#[test]
fn replay_order_and_session_state_fail_before_any_device_submission() {
    let plan = plan(
        Reducer::exact_quantile(
            DataType::U16,
            0.0,
            QuantileSpec {
                quantile: 0.5,
                key_dtype: DataType::U16,
                output: OutputPrecision::Native,
            },
        )
        .unwrap(),
        OutputProducts::default(),
    );
    let mut fixture = session_without_driver(plan);
    let values = vec![0_u16; TILE.width * TILE.height];
    let candidate = packed_u16_candidate(&values, Provenance::new(10, 100, 1));
    // Quantile has one band, so use packed one-band strides.
    let candidate = CudaCandidate {
        value_row_stride: TILE.width * 2,
        value_pixel_stride: 2,
        ..candidate
    };
    let token = ReplayToken {
        provenance: candidate.provenance,
        signature: signature(&candidate),
        digest: [1, 2, 3, 4],
    };
    fixture.session.validate_order(token.provenance).unwrap();
    fixture.session.validate_replay(token).unwrap();
    fixture.session.commit_order(token.provenance);
    fixture.session.commit_replay(token);
    fixture.session.candidates_this_pass = 1;
    assert!(fixture.session.validate_order(token.provenance).is_err());
    assert!(fixture
        .session
        .validate_order(Provenance::new(11, 101, 1))
        .is_err());

    fixture.session.first_pass_candidates = Some(1);
    fixture.session.current_pass = 1;
    fixture.session.candidates_this_pass = 0;
    fixture.session.replay_cursor = 0;
    fixture.session.seen_scene_ids.clear();
    fixture.session.last_ordinal = None;
    let wrong_identity = ReplayToken {
        provenance: Provenance::new(11, 100, 1),
        signature: token.signature,
        digest: token.digest,
    };
    assert!(fixture.session.validate_replay(wrong_identity).is_err());
    let mut wrong_signature = token;
    wrong_signature.signature.value_row_stride += 2;
    assert!(fixture.session.validate_replay(wrong_signature).is_err());
    let mut wrong_digest = token;
    wrong_digest.digest[0] ^= 1;
    assert!(fixture.session.validate_replay(wrong_digest).is_err());
    fixture.session.validate_replay(token).unwrap();
    fixture.session.commit_order(token.provenance);
    fixture.session.commit_replay(token);
    fixture.session.candidates_this_pass = 1;
    fixture.session.validate_pass_complete().unwrap();

    fixture.session.lifecycle = CudaSessionState::Finalized;
    assert_eq!(fixture.session.completed_passes(), 2);
    assert!(fixture.session.require_accumulating("accumulate").is_err());
    fixture.session.lifecycle = CudaSessionState::Cancelled;
    assert_eq!(fixture.session.completed_passes(), 1);
    assert!(fixture.session.require_accumulating("finalize").is_err());
    fixture.session.lifecycle = CudaSessionState::Released;
    assert!(fixture
        .session
        .require_accumulating("advance pass")
        .is_err());
}

#[test]
fn null_context_is_rejected_and_prepared_session_admission_is_exclusive() {
    let plan = plan(
        Reducer::first_valid(1, DataType::U8, 0.0).unwrap(),
        OutputProducts::default(),
    );
    assert!(CompositePrepared::new(Arc::clone(&plan), 0).is_err());

    let prepared = prepared_without_driver(plan);
    prepared.acquire_session().unwrap();
    assert!(prepared.acquire_session().is_err());
    prepared.inner.busy.release();
    prepared.acquire_session().unwrap();
}

#[test]
fn composite_specialized_receipts_map_only_to_the_bip_memory_kernel() {
    let first = Program::Accumulate {
        reducer: CUDA_REDUCER_FIRST,
        result: CUDA_RESULT_SELECTED,
        ties: TiePolicy::default(),
        qa_direction: KeyDirection::Minimize,
        score_direction: KeyDirection::Minimize,
        metric_direction: KeyDirection::Minimize,
        target_timestamp: None,
    };
    assert_eq!(
        cuda_route_for_layout(
            Layout::PitchedBip,
            source_specialization_supported(first, 3)
        ),
        CompositeDispatchRoute::CudaBipSpecialized
    );
    assert_eq!(
        kernel_dispatch(CompositeDispatchRoute::CudaBipSpecialized),
        CUDA_DISPATCH_BIP
    );
    for layout in [
        Layout::SingleBandPacked,
        Layout::PitchedBsq,
        Layout::PitchedBil,
        Layout::GeneralStrided,
    ] {
        let route = cuda_route_for_layout(layout, source_specialization_supported(first, 3));
        assert_ne!(kernel_dispatch(route), CUDA_DISPATCH_BIP);
        assert!(!matches!(
            route,
            CompositeDispatchRoute::CudaSingleBandSpecialized
                | CompositeDispatchRoute::CudaBsqSpecialized
        ));
    }
    assert_eq!(
        cuda_route_for_layout(
            Layout::PitchedBip,
            source_specialization_supported(first, 5)
        ),
        CompositeDispatchRoute::CudaBipGeneric
    );
}

#[test]
fn upstream_output_status_is_disjoint_from_reducer_numerical_failure() {
    assert_eq!(CandidateStatus::OutsideSource as u8, 2);
    assert_eq!(CompositePixelStatus::NumericalFailure as u8, 2);
    assert_eq!(
        CompositePixelStatus::from(CandidateStatus::OutsideSource),
        CompositePixelStatus::OutsideSource
    );
    assert_eq!(CompositePixelStatus::OutsideSource as u8, 17);
    assert_ne!(
        CompositePixelStatus::OutsideSource,
        CompositePixelStatus::NumericalFailure
    );

    for (candidate, output) in [
        (CandidateStatus::Masked, CompositePixelStatus::Masked),
        (
            CandidateStatus::OutsideSource,
            CompositePixelStatus::OutsideSource,
        ),
        (
            CandidateStatus::SourceNodata,
            CompositePixelStatus::SourceNodata,
        ),
        (
            CandidateStatus::CoordinateFailure,
            CompositePixelStatus::CoordinateFailure,
        ),
        (
            CandidateStatus::TerrainFailure,
            CompositePixelStatus::TerrainFailure,
        ),
        (
            CandidateStatus::SensorFailure,
            CompositePixelStatus::SensorFailure,
        ),
        (
            CandidateStatus::SourceFailure,
            CompositePixelStatus::SourceFailure,
        ),
    ] {
        assert_eq!(CompositePixelStatus::from(candidate), output);
        assert!((output as u8) >= 16);
    }
}
