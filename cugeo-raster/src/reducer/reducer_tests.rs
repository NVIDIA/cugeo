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
    let bytes = std::mem::size_of_val(storage);
    let pointer = storage.as_mut_ptr().cast::<u8>();
    {
        let mut raster = unsafe {
            RasterMut::from_raw(
                pointer,
                bytes,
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
            bytes,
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

fn provenance(ordinal: u64, timestamp: i64) -> Provenance {
    Provenance::new(ordinal + 100, timestamp, ordinal)
}

fn valid(output: &ReducerOutput, pixel: usize) -> bool {
    bit_is_set(&output.validity, pixel)
}

#[test]
fn first_and_last_stream_without_a_scene_cube() {
    for (last, expected, expected_scene) in
        [(false, vec![1.0, 2.0], 100), (true, vec![3.0, 4.0], 101)]
    {
        let reducer = if last {
            Reducer::last_valid(2, DataType::U16, 999.0).unwrap()
        } else {
            Reducer::first_valid(2, DataType::U16, 999.0).unwrap()
        };
        let mut session = reducer.begin_host(1).unwrap();
        session
            .accumulate(&ReducerCandidate::new(&[1.0, 2.0], provenance(0, 10)))
            .unwrap();
        session
            .accumulate(&ReducerCandidate::new(&[3.0, 4.0], provenance(1, 20)))
            .unwrap();
        let output = session.finalize().unwrap();
        assert_eq!(output.values, expected);
        assert_eq!(output.scene_id.as_ref().unwrap()[0], expected_scene);
        assert_eq!(output.count, vec![2]);
    }
}

#[test]
fn extrema_are_per_band_and_zero_ties_are_stable() {
    let reducer = Reducer::per_band_min(2, DataType::F32, -99.0).unwrap();
    let mut session = reducer.begin_host(1).unwrap();
    session
        .accumulate(&ReducerCandidate::new(&[-0.0, 8.0], provenance(0, 0)))
        .unwrap();
    session
        .accumulate(&ReducerCandidate::new(&[0.0, 3.0], provenance(1, 1)))
        .unwrap();
    let output = session.finalize().unwrap();
    assert!(output.values[0].is_sign_negative());
    assert_eq!(output.values[1], 3.0);
    assert!(output.scene_id.is_none());
}

#[test]
fn moments_have_explicit_precision_rounding_and_population_semantics() {
    let mean = Reducer::mean(
        1,
        DataType::U8,
        255.0,
        AccumulationPrecision::CheckedU64,
        OutputPrecision::Native,
    )
    .unwrap();
    let mut session = mean.begin_host(1).unwrap();
    session
        .accumulate(&ReducerCandidate::new(&[2.0], provenance(0, 0)))
        .unwrap();
    session
        .accumulate(&ReducerCandidate::new(&[3.0], provenance(1, 1)))
        .unwrap();
    assert_eq!(session.finalize().unwrap().values, vec![2.0]);

    let variance = Reducer::variance(1, DataType::F32, -1.0, OutputPrecision::F64).unwrap();
    let mut session = variance.begin_host(1).unwrap();
    for (ordinal, value) in [1.0_f32, 2.0, 3.0].into_iter().enumerate() {
        session
            .accumulate(&ReducerCandidate::new(
                &[f64::from(value)],
                provenance(ordinal as u64, ordinal as i64),
            ))
            .unwrap();
    }
    let output = session.finalize().unwrap();
    assert!((output.values[0] - 2.0 / 3.0).abs() < 1e-15);
    assert_eq!(output.uncertainty.as_ref().unwrap(), &output.values);

    let one = Reducer::variance(1, DataType::F32, -1.0, OutputPrecision::F64).unwrap();
    let mut session = one.begin_host(1).unwrap();
    session
        .accumulate(&ReducerCandidate::new(&[5.0], provenance(0, 0)))
        .unwrap();
    assert_eq!(session.finalize().unwrap().values, vec![0.0]);
}

#[test]
fn nonfinite_valid_candidate_is_a_terminal_pixel_failure() {
    let reducer = Reducer::first_valid(1, DataType::F32, -7.0).unwrap();
    let mut session = reducer.begin_host(2).unwrap();
    session
        .accumulate(&ReducerCandidate::new(
            &[f64::NAN, f64::INFINITY],
            provenance(0, 0),
        ))
        .unwrap();
    session
        .accumulate(&ReducerCandidate::new(&[1.0, 2.0], provenance(1, 1)))
        .unwrap();
    let output = session.finalize().unwrap();
    assert_eq!(output.values, vec![-7.0, -7.0]);
    assert_eq!(
        output.status,
        vec![
            ReducerStatus::NumericalFailure,
            ReducerStatus::NumericalFailure
        ]
    );
    assert_eq!(output.count, vec![0, 0]);
    assert!(!valid(&output, 0) && !valid(&output, 1));
    assert_eq!(output.scene_id.as_ref().unwrap(), &[NO_SCENE_ID; 2]);
}

#[test]
fn argmax_uses_time_then_ordinal_for_numeric_and_zero_ties() {
    let ties = TiePolicy {
        time: TimePreference::Later,
        ordinal: OrdinalPreference::Lower,
    };
    let reducer = Reducer::argmax(1, DataType::F32, -1.0, ties).unwrap();
    let first_values = [-0.0];
    let second_values = [0.0];
    let first_key = [-0.0];
    let second_key = [0.0];
    let mut session = reducer.begin_host(1).unwrap();
    session
        .accumulate(&ReducerCandidate::new(&first_values, provenance(0, 10)).with_key(&first_key))
        .unwrap();
    session
        .accumulate(&ReducerCandidate::new(&second_values, provenance(1, 20)).with_key(&second_key))
        .unwrap();
    let output = session.finalize().unwrap();
    assert!(!output.values[0].is_sign_negative());
    assert_eq!(output.scene_ordinal.as_ref().unwrap()[0], 1);
}

#[test]
fn lexicographic_best_pixel_and_gap_fill_keep_complete_observations() {
    let reducer = Reducer::best_pixel(2, DataType::U16, 0.0, BestPixelSpec::default()).unwrap();
    let mut session = reducer.begin_host(1).unwrap();
    session
        .accumulate(
            &ReducerCandidate::new(&[10.0, 11.0], provenance(0, 0))
                .with_qa_class(&[2])
                .with_score(&[100.0])
                .with_metric(&[1.0]),
        )
        .unwrap();
    session
        .accumulate(
            &ReducerCandidate::new(&[20.0, 21.0], provenance(1, 1))
                .with_qa_class(&[1])
                .with_score(&[1.0])
                .with_metric(&[9.0]),
        )
        .unwrap();
    assert_eq!(session.finalize().unwrap().values, vec![20.0, 21.0]);

    let reducer = Reducer::gap_fill(
        1,
        DataType::U8,
        0.0,
        GapFillSpec {
            target_timestamp: Some(100),
            ..GapFillSpec::default()
        },
    )
    .unwrap();
    let mut session = reducer.begin_host(1).unwrap();
    session
        .accumulate(&ReducerCandidate::new(&[4.0], provenance(0, 70)).with_qa_class(&[1]))
        .unwrap();
    session
        .accumulate(&ReducerCandidate::new(&[5.0], provenance(1, 95)).with_qa_class(&[1]))
        .unwrap();
    assert_eq!(session.finalize().unwrap().values, vec![5.0]);
}

#[test]
fn radix_quantile_is_bounded_lower_rank_and_replay_checked() {
    let reducer = Reducer::exact_quantile(
        DataType::U8,
        255.0,
        QuantileSpec {
            quantile: 0.5,
            key_dtype: DataType::U8,
            output: OutputPrecision::F64,
        },
    )
    .unwrap();
    assert_eq!(reducer.pass_count(), 2);
    let scenes = [[9.0], [1.0], [5.0], [7.0]];
    let mut session = reducer.begin_host(1).unwrap();
    for (ordinal, values) in scenes.iter().enumerate() {
        session
            .accumulate(&ReducerCandidate::new(
                values,
                provenance(ordinal as u64, ordinal as i64),
            ))
            .unwrap();
    }
    session.next_pass().unwrap();
    for (ordinal, values) in scenes.iter().enumerate() {
        session
            .accumulate(&ReducerCandidate::new(
                values,
                provenance(ordinal as u64, ordinal as i64),
            ))
            .unwrap();
    }
    let output = session.finalize().unwrap();
    assert_eq!(output.values, vec![5.0]);
    assert_eq!(output.selected_key.as_ref().unwrap(), &[5.0]);
    assert_eq!(output.count, vec![4]);

    let mut session = reducer.begin_host(1).unwrap();
    session
        .accumulate(&ReducerCandidate::new(&[1.0], provenance(0, 0)))
        .unwrap();
    session.next_pass().unwrap();
    let before = session.workspace().to_vec();
    let error = session
        .accumulate(&ReducerCandidate::new(&[2.0], provenance(0, 0)))
        .unwrap_err();
    assert!(error.to_string().contains("content does not match"));
    assert_eq!(session.workspace(), before);
}

#[test]
fn float_quantile_treats_zeros_equal_and_preserves_first_observed_sign() {
    let reducer = Reducer::exact_quantile(
        DataType::F32,
        1.0,
        QuantileSpec {
            quantile: 0.0,
            key_dtype: DataType::F32,
            output: OutputPrecision::F64,
        },
    )
    .unwrap();
    let scenes = [[-0.0], [0.0]];
    let mut session = reducer.begin_host(1).unwrap();
    for pass in 0..reducer.pass_count() {
        for (ordinal, values) in scenes.iter().enumerate() {
            session
                .accumulate(&ReducerCandidate::new(
                    values,
                    provenance(ordinal as u64, ordinal as i64),
                ))
                .unwrap();
        }
        if pass + 1 < reducer.pass_count() {
            session.next_pass().unwrap();
        }
    }
    assert!(session.finalize().unwrap().values[0].is_sign_negative());
}

#[test]
fn medoid_replays_and_uses_complete_vector_distance() {
    let reducer = Reducer::medoid(2, DataType::F32, -1.0, TiePolicy::default()).unwrap();
    let scenes = [[0.0, 0.0], [2.0, 2.0], [9.0, 9.0]];
    let mut session = reducer.begin_host(1).unwrap();
    for (ordinal, values) in scenes.iter().enumerate() {
        session
            .accumulate(&ReducerCandidate::new(
                values,
                provenance(ordinal as u64, ordinal as i64),
            ))
            .unwrap();
    }
    session.next_pass().unwrap();
    for (ordinal, values) in scenes.iter().enumerate() {
        session
            .accumulate(&ReducerCandidate::new(
                values,
                provenance(ordinal as u64, ordinal as i64),
            ))
            .unwrap();
    }
    let output = session.finalize().unwrap();
    assert_eq!(output.values, vec![2.0, 2.0]);
    assert_eq!(output.scene_ordinal.as_ref().unwrap()[0], 1);
}

#[test]
fn caller_workspace_is_exact_and_trailing_extent_is_untouched() {
    let reducer = Reducer::first_valid(3, DataType::U16, 0.0).unwrap();
    let layout = reducer.state_layout(7).unwrap();
    assert_eq!(layout.bytes % REDUCER_STATE_ALIGNMENT, 0);
    for region in &layout.regions {
        assert_eq!(region.offset % region.element_bytes, 0);
    }
    let mut workspace = vec![0xaa; layout.bytes + 13];
    reducer
        .begin_host_in(7, &mut workspace[..layout.bytes])
        .unwrap();
    {
        let session = reducer.begin_host_in(7, &mut workspace).unwrap();
        assert_eq!(session.workspace().len(), layout.bytes);
    }
    assert!(workspace[layout.bytes..].iter().all(|byte| *byte == 0xaa));
}

#[test]
fn caller_workspace_short_extent_is_buffer_and_nonmutating() {
    let reducer = Reducer::first_valid(3, DataType::U16, 0.0).unwrap();
    let layout = reducer.state_layout(7).unwrap();
    let mut workspace = vec![0xaa; layout.bytes - 1];
    assert!(matches!(
        reducer.begin_host_in(7, &mut workspace),
        Err(Error::Buffer(_))
    ));
    assert!(workspace.iter().all(|byte| *byte == 0xaa));
}

#[test]
fn caller_workspace_size_overflow_is_resource_limit() {
    for (bands, pixels) in [(3, usize::MAX), (usize::MAX, 2)] {
        let reducer = Reducer::first_valid(bands, DataType::U16, 0.0).unwrap();
        assert!(matches!(
            reducer.begin_host_in(pixels, &mut []),
            Err(Error::ResourceLimit(_))
        ));
    }
}

#[test]
fn native_candidates_cover_interleaved_planar_and_padded_all_dtypes() {
    let cases = [
        (DataType::U8, 7, 2, 1),
        (DataType::U16, 4, 2, 12),
        (DataType::F32, 24, 8, 4),
    ];
    let expected = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    for (dtype, row_stride, pixel_stride, band_stride) in cases {
        let mut storage = vec![0xcccc_cccc; 16];
        let raster = raster_from_values(
            &mut storage,
            2,
            2,
            2,
            row_stride,
            pixel_stride,
            band_stride,
            dtype,
            &expected,
        );
        let reducer = Reducer::first_valid(2, dtype, 0.0).unwrap();
        let mut session = reducer.begin_host(4).unwrap();
        session
            .accumulate(&ReducerCandidate::from_raster(raster, provenance(0, 0)))
            .unwrap();
        assert_eq!(session.finalize().unwrap().values, expected);
    }
}

#[test]
fn native_replay_hash_includes_layout_and_exact_element_bits() {
    let reducer = Reducer::medoid(1, DataType::U16, 0.0, TiePolicy::default()).unwrap();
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
    let mut changed_layout_storage = vec![0_u32; 8];
    let changed_layout = raster_from_values(
        &mut changed_layout_storage,
        2,
        1,
        1,
        8,
        4,
        2,
        DataType::U16,
        &[3.0, 7.0],
    );
    let mut session = reducer.begin_host(2).unwrap();
    session
        .accumulate(&ReducerCandidate::from_raster(first, provenance(0, 0)))
        .unwrap();
    session.next_pass().unwrap();
    let before = session.workspace().to_vec();
    let error = session
        .accumulate(&ReducerCandidate::from_raster(
            changed_layout,
            provenance(0, 0),
        ))
        .unwrap_err();
    assert!(error.to_string().contains("content does not match"));
    assert_eq!(session.workspace(), before);
    session
        .accumulate(&ReducerCandidate::from_raster(first, provenance(0, 0)))
        .unwrap();
    assert_eq!(session.finalize().unwrap().values, [3.0, 7.0]);
}

#[test]
fn finalize_into_native_is_strided_and_preserves_padding_and_bitmap_tail() {
    let reducer = Reducer::first_valid(2, DataType::U16, 99.0).unwrap();
    let mut session = reducer.begin_host(3).unwrap();
    session
        .accumulate(&ReducerCandidate::new(
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            provenance(0, 0),
        ))
        .unwrap();

    let mut storage = vec![0xcccc_cccc_u32; 8];
    let mut validity = [0b1111_1000];
    let mut status = [ReducerStatus::NoObservations; 3];
    let mut count = [0_u64; 3];
    {
        let values = unsafe {
            RasterMut::from_raw(
                storage.as_mut_ptr().cast(),
                storage.len() * 4,
                3,
                1,
                2,
                20,
                6,
                2,
                DataType::U16,
            )
        }
        .unwrap();
        let mut output =
            ReducerRasterOutputMut::new(values, &mut validity, &mut status, &mut count);
        session.finalize_into_raster(&mut output).unwrap();
    }
    let view = unsafe {
        Raster::from_raw(
            storage.as_ptr().cast(),
            storage.len() * 4,
            3,
            1,
            2,
            20,
            6,
            2,
            DataType::U16,
        )
    }
    .unwrap();
    let actual: Vec<_> = (0..3)
        .flat_map(|pixel| (0..2).map(move |band| unsafe { view.get(0, pixel, band) }))
        .collect();
    assert_eq!(actual, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(validity, [0xff]);
    assert_eq!(status, [ReducerStatus::Valid; 3]);
    assert_eq!(count, [1; 3]);
    let raw =
        unsafe { std::slice::from_raw_parts(storage.as_ptr().cast::<u8>(), storage.len() * 4) };
    assert_eq!(&raw[4..6], &[0xcc, 0xcc]);
    assert_eq!(&raw[10..12], &[0xcc, 0xcc]);
}

#[test]
fn finalize_into_preserves_declared_f64_precision_without_owned_output() {
    let reducer = Reducer::variance(1, DataType::F32, -1.0, OutputPrecision::F64).unwrap();
    let mut session = reducer.begin_host(1).unwrap();
    for (ordinal, value) in [1.0, 2.0, 3.0].into_iter().enumerate() {
        session
            .accumulate(&ReducerCandidate::new(
                &[value],
                provenance(ordinal as u64, ordinal as i64),
            ))
            .unwrap();
    }
    let mut values = [-1.0];
    let mut validity = [0xfe_u8];
    let mut status = [ReducerStatus::NoObservations];
    let mut count = [0_u64];
    let mut uncertainty = [-1.0];
    let mut output = ReducerOutputMut::new(&mut values, &mut validity, &mut status, &mut count);
    output.uncertainty = Some(&mut uncertainty);
    session.finalize_into(&mut output).unwrap();
    assert!((values[0] - 2.0 / 3.0).abs() < 1e-15);
    assert_eq!(uncertainty, values);
    assert_eq!(validity, [0xff]);
    assert_eq!(status, [ReducerStatus::Valid]);
    assert_eq!(count, [3]);
}
