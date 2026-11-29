// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[allow(clippy::too_many_arguments)]
fn raster_from_values<'a>(
    storage: &'a mut [u32],
    width: usize,
    height: usize,
    bands: usize,
    row_stride: usize,
    pixel_stride: usize,
    band_stride: usize,
    dtype: DataType,
    values: &[f64],
) -> Raster<'a> {
    let extent = std::mem::size_of_val(storage);
    let pointer = storage.as_mut_ptr().cast::<u8>();
    {
        let mut raster = unsafe {
            RasterMut::from_raw(
                pointer,
                extent,
                width,
                height,
                bands,
                row_stride,
                pixel_stride,
                band_stride,
                dtype,
            )
        }
        .unwrap();
        for pixel in 0..width * height {
            for band in 0..bands {
                unsafe {
                    raster.set(
                        pixel / width,
                        pixel % width,
                        band,
                        values[pixel * bands + band],
                    )
                };
            }
        }
    }
    unsafe {
        Raster::from_raw(
            pointer,
            extent,
            width,
            height,
            bands,
            row_stride,
            pixel_stride,
            band_stride,
            dtype,
        )
    }
    .unwrap()
}

fn grid(width: usize, height: usize, bands: usize) -> GridSchema {
    GridSchema::new(
        width,
        height,
        bands,
        DataType::U16,
        [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        Some(32618),
    )
    .unwrap()
}

fn plan(reducer: Reducer, width: usize, bands: usize) -> CompositePlan {
    CompositePlan::new(
        grid(width, 1, bands),
        RasterSchema::new(bands, DataType::U16).unwrap(),
        reducer,
        CompositePolicy::default(),
        OutputProducts::default(),
    )
    .unwrap()
}

fn provenance(scene_id: u64, ordinal: u64) -> Provenance {
    Provenance::new(scene_id, 1_700_000_000 + ordinal as i64, ordinal)
}

#[test]
fn validates_grid_plan_policy_and_tile_before_allocation() {
    assert!(GridSchema::new(0, 1, 1, DataType::U16, [0.0, 1.0, 0.0, 0.0, 0.0, 1.0], None).is_err());
    assert!(GridSchema::new(
        1,
        1,
        1,
        DataType::U16,
        [f64::NAN, 1.0, 0.0, 0.0, 0.0, 1.0],
        None
    )
    .is_err());

    let reducer = Reducer::first_valid(1, DataType::U16, 0.0).unwrap();
    let mismatch = CompositePlan::new(
        grid(2, 1, 2),
        RasterSchema::new(2, DataType::U16).unwrap(),
        reducer.clone(),
        CompositePolicy::default(),
        OutputProducts::default(),
    );
    assert!(mismatch.is_err());

    let unsupported_order = CompositePlan::new(
        grid(2, 1, 1),
        RasterSchema::new(1, DataType::U16).unwrap(),
        reducer,
        CompositePolicy {
            scene_order: SceneOrderPolicy::CallerOrder,
            ..CompositePolicy::default()
        },
        OutputProducts::default(),
    );
    assert!(matches!(unsupported_order, Err(Error::Unsupported(_))));

    let plan = plan(Reducer::first_valid(1, DataType::U16, 0.0).unwrap(), 2, 1);
    assert!(plan.state_layout(CompositeTile::new(2, 0, 1, 1)).is_err());
    assert!(plan
        .state_layout(CompositeTile::new(0, 0, usize::MAX, 1))
        .is_err());
}

#[test]
fn state_query_accounts_for_effective_validity_and_checks_extent_alignment_and_budget() {
    let reducer = Reducer::first_valid(2, DataType::U16, 0.0).unwrap();
    let plan = plan(reducer.clone(), 9, 2);
    let tile = CompositeTile::new(0, 0, 9, 1);
    let layout = plan.state_layout(tile).unwrap();
    assert_eq!(layout.reducer_core_bytes, reducer.state_bytes(9).unwrap());
    let retained = layout
        .reducer
        .region(crate::reducer::StateRegionKind::RetainedUpstreamStatus)
        .unwrap();
    assert_eq!(retained.offset, layout.reducer_core_bytes);
    assert_eq!(retained.bytes, 9);
    assert_eq!(retained.element_bytes, 1);
    assert_eq!(
        layout.retained_upstream_status_offset,
        Some(retained.offset)
    );
    assert_eq!(layout.retained_upstream_status_bytes, 9);
    assert!(layout.reducer_bytes >= layout.reducer_core_bytes + 9);
    assert_eq!(layout.effective_validity_offset, layout.reducer_bytes);
    assert_eq!(layout.effective_validity_bytes, 2);
    assert_eq!(layout.bytes, layout.reducer_bytes + 2);
    assert_eq!(layout.alignment, reducer.state_alignment());
    assert!(layout
        .explain_json()
        .contains("\"workspace_hidden_bytes\":0"));

    let collapsed = CompositePlan::new(
        grid(9, 1, 2),
        RasterSchema::new(2, DataType::U16).unwrap(),
        reducer.clone(),
        CompositePolicy {
            upstream_failures: UpstreamFailurePolicy::CollapseIntoInvalid,
            ..CompositePolicy::default()
        },
        OutputProducts::default(),
    )
    .unwrap()
    .state_layout(tile)
    .unwrap();
    assert_eq!(collapsed.reducer_bytes, collapsed.reducer_core_bytes);
    assert_eq!(collapsed.retained_upstream_status_offset, None);
    assert_eq!(collapsed.retained_upstream_status_bytes, 0);
    assert!(collapsed
        .reducer
        .region(crate::reducer::StateRegionKind::RetainedUpstreamStatus)
        .is_none());

    let mut words = vec![0xabab_abab_abab_ababu64; layout.bytes.div_ceil(8) + 1];
    let bytes =
        unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), words.len() * 8) };
    let before = bytes[..layout.bytes - 1].to_vec();
    assert!(matches!(
        plan.begin_host_in(tile, &mut bytes[..layout.bytes - 1]),
        Err(Error::Buffer(_))
    ));
    assert_eq!(&bytes[..layout.bytes - 1], before.as_slice());
    let session = plan
        .begin_host_in(tile, &mut bytes[..layout.bytes])
        .unwrap();
    assert_eq!(session.receipt().workspace_required_bytes, layout.bytes);
    drop(session);
    assert!(bytes[layout.bytes..].iter().all(|byte| *byte == 0xab));

    let limited = CompositePlan::new(
        grid(9, 1, 2),
        RasterSchema::new(2, DataType::U16).unwrap(),
        reducer.clone(),
        CompositePolicy {
            max_workspace_bytes: Some(layout.bytes - 1),
            ..CompositePolicy::default()
        },
        OutputProducts::default(),
    )
    .unwrap();
    assert!(matches!(
        limited.state_layout(tile),
        Err(Error::ResourceLimit(_))
    ));
    let exact = CompositePlan::new(
        *plan.output(),
        *plan.candidate(),
        reducer,
        CompositePolicy {
            max_workspace_bytes: Some(layout.bytes),
            ..CompositePolicy::default()
        },
        *plan.products(),
    )
    .unwrap();
    exact
        .begin_host_in(tile, &mut bytes[..layout.bytes])
        .unwrap();
}

#[test]
fn caller_workspace_misalignment_is_buffer_and_nonmutating() {
    let plan = plan(Reducer::first_valid(2, DataType::U16, 0.0).unwrap(), 9, 2);
    let tile = CompositeTile::new(0, 0, 9, 1);
    let layout = plan.state_layout(tile).unwrap();
    let mut words = vec![0xabab_abab_abab_ababu64; layout.bytes.div_ceil(8) + 1];
    let bytes =
        unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), words.len() * 8) };
    assert!(matches!(
        plan.begin_host_in(tile, &mut bytes[1..layout.bytes + 1]),
        Err(Error::Buffer(_))
    ));
    assert!(bytes.iter().all(|byte| *byte == 0xab));
}

#[test]
fn caller_workspace_size_overflow_is_resource_limit() {
    let plan = CompositePlan::new(
        grid(usize::MAX, 2, 1),
        RasterSchema::new(1, DataType::U16).unwrap(),
        Reducer::first_valid(1, DataType::U16, 0.0).unwrap(),
        CompositePolicy::default(),
        OutputProducts::default(),
    )
    .unwrap();
    assert!(matches!(
        plan.begin_host_in(CompositeTile::new(0, 0, usize::MAX, 2), &mut []),
        Err(Error::ResourceLimit(_))
    ));
}

#[test]
fn streams_candidates_combines_upstream_validity_and_preserves_bitmap_tail() {
    let reducer = Reducer::first_valid(2, DataType::U16, 999.0).unwrap();
    let products = OutputProducts {
        scene_id: true,
        timestamp: true,
        scene_ordinal: true,
        ..OutputProducts::default()
    };
    let plan = CompositePlan::new(
        grid(3, 1, 2),
        RasterSchema::new(2, DataType::U16).unwrap(),
        reducer,
        CompositePolicy::default(),
        products,
    )
    .unwrap();
    let mut session = plan.begin_host(CompositeTile::new(0, 0, 3, 1)).unwrap();
    let statuses = [
        CandidateStatus::Valid,
        CandidateStatus::CoordinateFailure,
        CandidateStatus::Valid,
    ];
    session
        .accumulate(
            &CompositeCandidate::new(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], provenance(10, 1))
                .with_validity(&[0b0000_0101, 0xaa])
                .with_status(&statuses),
        )
        .unwrap();
    session
        .accumulate(&CompositeCandidate::new(
            &[11.0, 12.0, 13.0, 14.0, 15.0, 16.0],
            provenance(20, 2),
        ))
        .unwrap();

    let mut values = vec![-1.0; 6];
    let mut validity = vec![0b1111_1000, 0xaa];
    let mut status = vec![ReducerStatus::NoObservations; 3];
    let mut count = vec![0; 3];
    let mut scene_id = vec![0; 3];
    let mut timestamp = vec![0; 3];
    let mut ordinal = vec![0; 3];
    let mut output = CompositeOutputMut::new(&mut values, &mut validity, &mut status, &mut count);
    output.scene_id = Some(&mut scene_id);
    output.timestamp = Some(&mut timestamp);
    output.scene_ordinal = Some(&mut ordinal);
    let receipt = session.finalize(&mut output).unwrap();

    assert_eq!(values, [1.0, 2.0, 13.0, 14.0, 5.0, 6.0]);
    assert_eq!(validity, [0xff, 0xaa]);
    assert_eq!(status, [ReducerStatus::Valid; 3]);
    assert_eq!(count, [2, 1, 2]);
    assert_eq!(scene_id, [10, 20, 10]);
    assert_eq!(ordinal, [1, 2, 1]);
    assert_eq!(receipt.candidate_submissions, 2);
    assert_eq!(receipt.primary_candidates, 2);
    assert_eq!(receipt.replay_candidates, 0);
    assert_eq!(receipt.candidate_pixel_submissions, 6);
    assert_eq!(receipt.accepted_candidate_pixels, 5);
    assert_eq!(receipt.rejections.coordinate_failure, 1);
    assert_eq!(receipt.output_valid_pixels, 3);
    assert_eq!(session.state(), HostSessionState::Finalized);
    assert!(session
        .accumulate(&CompositeCandidate::new(&[0.0; 6], provenance(30, 3)))
        .is_err());
}

#[test]
fn zero_candidates_finalize_to_fill_and_no_observations() {
    let plan = plan(Reducer::first_valid(1, DataType::U16, 99.0).unwrap(), 3, 1);
    let mut session = plan.begin_host(CompositeTile::new(0, 0, 3, 1)).unwrap();
    let mut values = [-1.0; 3];
    let mut validity = [0xff];
    let mut status = [ReducerStatus::Valid; 3];
    let mut count = [4; 3];
    let mut output = CompositeOutputMut::new(&mut values, &mut validity, &mut status, &mut count);
    let receipt = session.finalize(&mut output).unwrap();

    assert_eq!(values, [99.0; 3]);
    assert_eq!(validity, [0b1111_1000]);
    assert_eq!(status, [ReducerStatus::NoObservations; 3]);
    assert_eq!(count, [0; 3]);
    assert_eq!(receipt.output_no_observations, 3);
    assert_eq!(receipt.output_valid_pixels, 0);
    assert_eq!(receipt.candidate_submissions, 0);
}

#[test]
fn collapse_policy_keeps_one_upstream_rejection_counter() {
    let plan = CompositePlan::new(
        grid(2, 1, 1),
        RasterSchema::new(1, DataType::U16).unwrap(),
        Reducer::first_valid(1, DataType::U16, 0.0).unwrap(),
        CompositePolicy {
            upstream_failures: UpstreamFailurePolicy::CollapseIntoInvalid,
            ..CompositePolicy::default()
        },
        OutputProducts::default(),
    )
    .unwrap();
    let mut session = plan.begin_host(CompositeTile::new(0, 0, 2, 1)).unwrap();
    session
        .accumulate(
            &CompositeCandidate::new(&[1.0, 2.0], provenance(1, 1)).with_status(&[
                CandidateStatus::CoordinateFailure,
                CandidateStatus::TerrainFailure,
            ]),
        )
        .unwrap();
    let receipt = session.receipt();
    assert_eq!(receipt.rejections.collapsed_upstream_failure, 2);
    assert_eq!(receipt.rejections.coordinate_failure, 0);
    assert_eq!(receipt.rejections.terrain_failure, 0);
    assert_eq!(receipt.accepted_candidate_pixels, 0);
}

#[test]
fn retained_upstream_status_uses_queried_workspace_and_raw_output() {
    let plan = plan(Reducer::first_valid(1, DataType::U16, 99.0).unwrap(), 2, 1);
    let tile = CompositeTile::new(0, 0, 2, 1);
    let layout = plan.state_layout(tile).unwrap();
    let offset = layout.retained_upstream_status_offset.unwrap();
    let mut words = vec![0xabab_abab_abab_abab_u64; layout.bytes.div_ceil(8) + 1];
    let workspace =
        unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), words.len() * 8) };
    {
        let mut session = plan
            .begin_host_in(tile, &mut workspace[..layout.bytes])
            .unwrap();
        session
            .accumulate(
                &CompositeCandidate::new(&[1.0, 2.0], provenance(1, 1))
                    .with_status(&[CandidateStatus::CoordinateFailure, CandidateStatus::Valid]),
            )
            .unwrap();
        let mut values = [0.0; 2];
        let mut validity = [0xfcu8];
        let mut status = [0xff_u8; 2];
        let mut count = [0_u64; 2];
        let mut output =
            CompositeOutputMut::new_raw(&mut values, &mut validity, &mut status, &mut count);
        let receipt = session.finalize(&mut output).unwrap();
        assert_eq!(values, [99.0, 2.0]);
        assert_eq!(validity, [0xfe]);
        assert_eq!(status, [CompositePixelStatus::CoordinateFailure as u8, 0]);
        assert_eq!(receipt.output_no_observations, 1);
        session.release();
    }
    assert_eq!(
        &workspace[offset..offset + layout.retained_upstream_status_bytes],
        &[CompositePixelStatus::CoordinateFailure as u8, 0]
    );
    assert!(workspace[layout.bytes..].iter().all(|byte| *byte == 0xab));
}

#[test]
fn composite_status_distinguishes_upstream_rejection_from_numerical_failure() {
    let plan = plan(Reducer::first_valid(1, DataType::U16, 99.0).unwrap(), 2, 1);
    let mut session = plan.begin_host(CompositeTile::new(0, 0, 2, 1)).unwrap();
    session
        .accumulate(
            &CompositeCandidate::new(&[1.0, 70_000.0], provenance(1, 1))
                .with_status(&[CandidateStatus::OutsideSource, CandidateStatus::Valid]),
        )
        .unwrap();
    let mut values = [0.0; 2];
    let mut validity = [0xff_u8];
    let mut status = [CompositePixelStatus::Valid; 2];
    let mut count = [0_u64; 2];
    let mut output = CompositeOutputMut::new_with_composite_status(
        &mut values,
        &mut validity,
        &mut status,
        &mut count,
    );
    let receipt = session.finalize(&mut output).unwrap();
    assert_eq!(
        status,
        [
            CompositePixelStatus::OutsideSource,
            CompositePixelStatus::NumericalFailure,
        ]
    );
    assert_eq!(receipt.output_no_observations, 1);
    assert_eq!(receipt.output_numerical_failures, 1);
}

#[test]
fn bad_candidate_and_output_do_not_advance_or_close_the_session() {
    let plan = plan(Reducer::first_valid(1, DataType::U16, 0.0).unwrap(), 2, 1);
    let mut session = plan.begin_host(CompositeTile::new(0, 0, 2, 1)).unwrap();
    assert!(session
        .accumulate(&CompositeCandidate::new(&[1.0], provenance(1, 1)))
        .is_err());
    assert_eq!(session.receipt().candidate_submissions, 0);
    session
        .accumulate(&CompositeCandidate::new(&[1.0, 2.0], provenance(1, 1)))
        .unwrap();

    let mut short_values = [0.0];
    let mut validity = [0xfcu8];
    let mut status = [ReducerStatus::NoObservations; 2];
    let mut count = [0; 2];
    let mut bad =
        CompositeOutputMut::new(&mut short_values, &mut validity, &mut status, &mut count);
    assert!(session.finalize(&mut bad).is_err());
    assert_eq!(session.state(), HostSessionState::Accumulating);

    let mut values = [0.0; 2];
    let mut output = CompositeOutputMut::new(&mut values, &mut validity, &mut status, &mut count);
    assert!(session.finalize(&mut output).is_ok());
}

#[test]
fn rejects_duplicate_and_out_of_order_scenes_before_reducer_mutation() {
    let plan = plan(Reducer::first_valid(1, DataType::U16, 0.0).unwrap(), 1, 1);
    let mut session = plan.begin_host(CompositeTile::new(0, 0, 1, 1)).unwrap();
    session
        .accumulate(&CompositeCandidate::new(&[1.0], provenance(10, 10)))
        .unwrap();
    assert!(session
        .accumulate(&CompositeCandidate::new(&[2.0], provenance(10, 11)))
        .is_err());
    assert!(session
        .accumulate(&CompositeCandidate::new(&[2.0], provenance(20, 9)))
        .is_err());
    assert_eq!(session.receipt().candidate_submissions, 1);
}

#[test]
fn multipass_replay_requires_identical_complete_sequence() {
    let plan = plan(
        Reducer::medoid(2, DataType::U16, 0.0, TiePolicy::default()).unwrap(),
        1,
        2,
    );
    let mut session = plan.begin_host(CompositeTile::new(0, 0, 1, 1)).unwrap();
    let first = CompositeCandidate::new(&[2.0, 4.0], provenance(1, 1));
    let second = CompositeCandidate::new(&[8.0, 10.0], provenance(2, 2));
    session.accumulate(&first).unwrap();
    session.accumulate(&second).unwrap();
    session.next_pass().unwrap();
    assert_eq!(session.receipt().passes_completed, 1);

    let changed = CompositeCandidate::new(&[3.0, 4.0], provenance(1, 1));
    assert!(session.accumulate(&changed).is_err());
    assert_eq!(session.receipt().replay_candidates, 0);
    session.accumulate(&first).unwrap();

    let mut values = [0.0; 2];
    let mut validity = [0xfcu8];
    let mut status = [ReducerStatus::NoObservations];
    let mut count = [0];
    let mut output = CompositeOutputMut::new(&mut values, &mut validity, &mut status, &mut count);
    assert!(session.finalize(&mut output).is_err());
    assert_eq!(session.state(), HostSessionState::Accumulating);
    session.accumulate(&second).unwrap();
    let receipt = session.finalize(&mut output).unwrap();
    assert_eq!(receipt.passes_completed, 2);
    assert_eq!(receipt.primary_candidates, 2);
    assert_eq!(receipt.replay_candidates, 2);
}

#[test]
fn cancellation_and_release_never_finalize_partial_output() {
    let plan = plan(Reducer::first_valid(1, DataType::U16, 0.0).unwrap(), 1, 1);
    let mut session = plan.begin_host(CompositeTile::new(0, 0, 1, 1)).unwrap();
    session
        .accumulate(&CompositeCandidate::new(&[7.0], provenance(1, 1)))
        .unwrap();
    let cancelled = session.cancel().unwrap();
    assert_eq!(cancelled.lifecycle, HostSessionState::Cancelled);
    assert_eq!(cancelled.candidate_submissions, 1);
    assert!(session.cancel().is_err());

    let mut values = [123.0];
    let mut validity = [0xaau8];
    let mut status = [ReducerStatus::NumericalFailure];
    let mut count = [99];
    let mut output = CompositeOutputMut::new(&mut values, &mut validity, &mut status, &mut count);
    assert!(session.finalize(&mut output).is_err());
    assert_eq!(values, [123.0]);
    assert_eq!(validity, [0xaa]);

    let released = session.release();
    assert_eq!(released.lifecycle, HostSessionState::Released);
}

#[test]
fn native_planar_candidate_finalizes_directly_to_padded_interleaved_output() {
    let plan = CompositePlan::new(
        GridSchema::new(2, 2, 2, DataType::U16, [0.0, 1.0, 0.0, 0.0, 0.0, 1.0], None).unwrap(),
        RasterSchema::new(2, DataType::U16).unwrap(),
        Reducer::first_valid(2, DataType::U16, 99.0).unwrap(),
        CompositePolicy::default(),
        OutputProducts::default(),
    )
    .unwrap();
    let expected = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let mut input_storage = vec![0xcccc_cccc_u32; 8];
    let input = raster_from_values(
        &mut input_storage,
        2,
        2,
        2,
        4,
        2,
        12,
        DataType::U16,
        &expected,
    );
    let mut session = plan.begin_host(CompositeTile::new(0, 0, 2, 2)).unwrap();
    session
        .accumulate(&CompositeCandidate::from_raster(input, provenance(10, 1)))
        .unwrap();

    let mut output_storage = vec![0xcccc_cccc_u32; 10];
    let mut validity = [0b1111_0000];
    let mut status = [ReducerStatus::NoObservations; 4];
    let mut count = [0_u64; 4];
    {
        let values = unsafe {
            RasterMut::from_raw(
                output_storage.as_mut_ptr().cast(),
                output_storage.len() * 4,
                2,
                2,
                2,
                12,
                4,
                2,
                DataType::U16,
            )
        }
        .unwrap();
        let mut output =
            CompositeRasterOutputMut::new(values, &mut validity, &mut status, &mut count);
        let receipt = session.finalize_into_raster(&mut output).unwrap();
        assert_eq!(receipt.output_valid_pixels, 4);
    }
    let output = unsafe {
        Raster::from_raw(
            output_storage.as_ptr().cast(),
            output_storage.len() * 4,
            2,
            2,
            2,
            12,
            4,
            2,
            DataType::U16,
        )
    }
    .unwrap();
    let actual: Vec<_> = (0..4)
        .flat_map(|pixel| (0..2).map(move |band| unsafe { output.get(pixel / 2, pixel % 2, band) }))
        .collect();
    assert_eq!(actual, expected);
    assert_eq!(validity, [0xff]);
    assert_eq!(status, [ReducerStatus::Valid; 4]);
    assert_eq!(count, [1; 4]);
    let dispatch = session.dispatch_receipt();
    assert_eq!(dispatch.last_source.unwrap().layout, Layout::PitchedBsq);
    assert_eq!(dispatch.destination.unwrap().layout, Layout::PitchedBip);
    assert_eq!(dispatch.layout_conversion_bytes, 0);
    assert_eq!(dispatch.copy_bytes, 0);
}

#[test]
fn dispatch_receipt_covers_all_native_dtypes_band_counts_and_layout_classes() {
    let width = 3usize;
    let height = 2usize;
    for dtype in [DataType::U8, DataType::U16, DataType::F32] {
        let element = dtype.size();
        for bands in [1usize, 3, 4, 8, 5] {
            let values = (0..width * height * bands)
                .map(|index| (index % 127 + 1) as f64)
                .collect::<Vec<_>>();
            let bip_row = width * bands * element;
            let bsq_row = width * element;
            let cases = [
                (bip_row, bands * element, element),
                (bip_row + 5 * element, bands * element, element),
                (bsq_row, element, height * bsq_row),
                (
                    bsq_row + 2 * element,
                    element,
                    height * (bsq_row + 2 * element) + 3 * element,
                ),
                (bands * bsq_row, element, bsq_row),
                (
                    width * (bands + 2) * element + element,
                    (bands + 2) * element,
                    element,
                ),
            ];
            for (row_stride, pixel_stride, band_stride) in cases {
                let required = (height - 1) * row_stride
                    + (width - 1) * pixel_stride
                    + (bands - 1) * band_stride
                    + element;
                let mut source_storage = vec![0xcccc_cccc_u32; required.div_ceil(4)];
                let source = raster_from_values(
                    &mut source_storage,
                    width,
                    height,
                    bands,
                    row_stride,
                    pixel_stride,
                    band_stride,
                    dtype,
                    &values,
                );
                let source_layout = source.layout().unwrap();
                let plan = CompositePlan::new(
                    GridSchema::new(
                        width,
                        height,
                        bands,
                        dtype,
                        [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                        None,
                    )
                    .unwrap(),
                    RasterSchema::new(bands, dtype).unwrap(),
                    Reducer::first_valid(bands, dtype, 0.0).unwrap(),
                    CompositePolicy::default(),
                    OutputProducts::default(),
                )
                .unwrap();
                let mut session = plan
                    .begin_host(CompositeTile::new(0, 0, width, height))
                    .unwrap();
                session
                    .accumulate(&CompositeCandidate::from_raster(source, provenance(10, 1)))
                    .unwrap();

                let destination_row = width * element + 2 * element;
                let destination_band = height * destination_row + 3 * element;
                let destination_required = (height - 1) * destination_row
                    + (width - 1) * element
                    + (bands - 1) * destination_band
                    + element;
                let mut destination_storage =
                    vec![0xcccc_cccc_u32; destination_required.div_ceil(4)];
                let mut validity = [0b1100_0000_u8];
                let mut status = [ReducerStatus::NoObservations; 6];
                let mut count = [0_u64; 6];
                let output_values = unsafe {
                    RasterMut::from_raw(
                        destination_storage.as_mut_ptr().cast(),
                        destination_storage.len() * 4,
                        width,
                        height,
                        bands,
                        destination_row,
                        element,
                        destination_band,
                        dtype,
                    )
                }
                .unwrap();
                let mut output = CompositeRasterOutputMut::new(
                    output_values,
                    &mut validity,
                    &mut status,
                    &mut count,
                );
                session.finalize_into_raster(&mut output).unwrap();

                let destination = unsafe {
                    Raster::from_raw(
                        destination_storage.as_ptr().cast(),
                        destination_storage.len() * 4,
                        width,
                        height,
                        bands,
                        destination_row,
                        element,
                        destination_band,
                        dtype,
                    )
                }
                .unwrap();
                let actual = (0..width * height)
                    .flat_map(|pixel| {
                        (0..bands).map(move |band| unsafe {
                            destination.get(pixel / width, pixel % width, band)
                        })
                    })
                    .collect::<Vec<_>>();
                assert_eq!(actual, values);
                assert_eq!(validity, [0b1111_1111]);
                assert_eq!(status, [ReducerStatus::Valid; 6]);
                assert_eq!(count, [1; 6]);
                let mut logical = vec![false; destination_storage.len() * 4];
                for row in 0..height {
                    for column in 0..width {
                        for band in 0..bands {
                            let offset =
                                row * destination_row + column * element + band * destination_band;
                            logical[offset..offset + element].fill(true);
                        }
                    }
                }
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        destination_storage.as_ptr().cast::<u8>(),
                        destination_storage.len() * 4,
                    )
                };
                assert!(bytes
                    .iter()
                    .zip(logical)
                    .all(|(byte, logical)| logical || *byte == 0xcc));

                let receipt = session.dispatch_receipt();
                assert_eq!(receipt.backend, "host");
                assert_eq!(receipt.layout_conversion_bytes, 0);
                assert_eq!(receipt.copy_bytes, 0);
                assert_eq!(receipt.host_to_device_transfer_bytes, 0);
                assert_eq!(receipt.device_to_host_transfer_bytes, 0);
                assert!(receipt.completion_observed);
                assert_eq!(
                    receipt.semantic_conversion_bytes_exact,
                    dtype != DataType::F32
                );
                assert_eq!(receipt.last_source.unwrap().layout, source_layout);
                let destination = receipt.destination.unwrap();
                if bands == 1 {
                    assert_eq!(destination.layout, Layout::SingleBandPacked);
                    assert_eq!(
                        destination.route,
                        CompositeDispatchRoute::HostSingleBandGeneric
                    );
                } else {
                    assert_eq!(destination.layout, Layout::PitchedBsq);
                    assert_eq!(destination.route, CompositeDispatchRoute::HostBsqGeneric);
                }
                assert_eq!(receipt.layout_conversion_bytes, 0);
            }
        }
    }
}

#[test]
fn composite_native_replay_rejects_layout_change_before_state_mutation() {
    let plan = plan(
        Reducer::medoid(1, DataType::U16, 0.0, TiePolicy::default()).unwrap(),
        2,
        1,
    );
    let mut first_storage = vec![0_u32; 8];
    let first = raster_from_values(
        &mut first_storage,
        2,
        1,
        1,
        6,
        2,
        2,
        DataType::U16,
        &[3.0, 7.0],
    );
    let mut changed_storage = vec![0_u32; 8];
    let changed = raster_from_values(
        &mut changed_storage,
        2,
        1,
        1,
        8,
        4,
        2,
        DataType::U16,
        &[3.0, 7.0],
    );
    let provenance = provenance(1, 1);
    let mut session = plan.begin_host(CompositeTile::new(0, 0, 2, 1)).unwrap();
    session
        .accumulate(&CompositeCandidate::from_raster(first, provenance))
        .unwrap();
    session.next_pass().unwrap();
    assert!(session
        .accumulate(&CompositeCandidate::from_raster(changed, provenance))
        .is_err());
    assert_eq!(session.receipt().replay_candidates, 0);
    session
        .accumulate(&CompositeCandidate::from_raster(first, provenance))
        .unwrap();
    let mut values = [0.0; 2];
    let mut validity = [0xfcu8];
    let mut status = [ReducerStatus::NoObservations; 2];
    let mut count = [0_u64; 2];
    let mut output = CompositeOutputMut::new(&mut values, &mut validity, &mut status, &mut count);
    session.finalize(&mut output).unwrap();
    assert_eq!(values, [3.0, 7.0]);
}
