// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::common::cuda_runtime::{
    check_runtime, cudaSetDevice, current_context, DeviceBuffer, Stream,
};
use crate::scene::{plan, require_opt_in, DeviceScene, RuntimeOutputs, Scene, TILE};
use cugeo_raster::{
    CompositeCudaCandidate, CompositePrepared, DataType, OutputPrecision, OutputProducts,
    Provenance, QuantileSpec, Reducer,
};
use std::sync::Arc;

#[test]
#[ignore = "requires CUGEO_RASTER_RUN_CUDA_RUNTIME=1 and a CUDA device"]
fn replay_digest_and_candidate_status_fail_before_candidate_or_output_mutation() {
    if !require_opt_in() {
        return;
    }
    check_runtime(unsafe { cudaSetDevice(0) }, "select CUDA device 0");
    let context_probe = DeviceBuffer::zeroed(1);
    let context = current_context();
    let stream = Stream::non_blocking();

    let quantile_plan = plan(
        Reducer::exact_quantile(
            DataType::F32,
            0.0,
            QuantileSpec {
                quantile: 0.5,
                key_dtype: DataType::F32,
                output: OutputPrecision::Native,
            },
        )
        .unwrap(),
        OutputProducts::default(),
    );
    let prepared = CompositePrepared::new(Arc::clone(&quantile_plan), context).unwrap();
    let layout = prepared.state_layout(TILE).unwrap();
    let state = DeviceBuffer::new(layout.bytes);
    let scratch = DeviceBuffer::new(prepared.scratch_layout(TILE).unwrap().bytes);
    let original = Scene::values(&[1.0, 2.0], 0);
    let device = DeviceScene::upload(&original);
    let mut session = unsafe {
        prepared
            .begin_with_scratch(
                TILE,
                state.pointer,
                state.bytes,
                scratch.pointer,
                scratch.bytes,
                stream.raw(),
            )
            .unwrap()
    };
    unsafe {
        session
            .accumulate(&device.descriptor(&original, 1))
            .unwrap();
        session.next_pass().unwrap();
    }
    stream.synchronize();
    let mut state_before = vec![0_u8; layout.bytes];
    state.copy_to(&mut state_before);
    let mutated = Scene::values(&[9.0, 10.0], 0);
    device.values.copy_from(&mutated.values);
    let replay = device.descriptor(&mutated, 1);
    assert!(unsafe { session.accumulate(&replay) }.is_err());
    assert_eq!(session.candidate_submissions(), 1);
    stream.synchronize();
    let mut state_after = vec![0_u8; layout.bytes];
    state.copy_to(&mut state_after);
    assert_eq!(state_after, state_before, "replay rejection mutated state");
    unsafe { session.release().unwrap() };

    let first_plan = plan(
        Reducer::first_valid(1, DataType::F32, 0.0).unwrap(),
        OutputProducts::default(),
    );
    let prepared = CompositePrepared::new(Arc::clone(&first_plan), context).unwrap();
    let layout = prepared.state_layout(TILE).unwrap();
    let state = DeviceBuffer::new(layout.bytes);
    let scratch = DeviceBuffer::new(prepared.scratch_layout(TILE).unwrap().bytes);
    let mut invalid_session = unsafe {
        prepared
            .begin_with_scratch(
                TILE,
                state.pointer,
                state.bytes,
                scratch.pointer,
                scratch.bytes,
                stream.raw(),
            )
            .unwrap()
    };
    stream.synchronize();
    let mut initialized_state = vec![0_u8; layout.bytes];
    state.copy_to(&mut initialized_state);
    let values = DeviceBuffer::from_slice(&[3.0_f32, 4.0]);
    let invalid_status = DeviceBuffer::from_slice(&[8_u8, 0]);
    let mut candidate = unsafe {
        CompositeCudaCandidate::from_raw(
            values.pointer,
            values.bytes,
            TILE.width * std::mem::size_of::<f32>(),
            std::mem::size_of::<f32>(),
            std::mem::size_of::<f32>(),
            Provenance::new(11, 22, 0),
        )
    };
    candidate.status = invalid_status.pointer.cast();
    candidate.status_extent = invalid_status.bytes;
    unsafe { invalid_session.accumulate(&candidate).unwrap() };
    stream.synchronize();
    let mut gated_state = vec![0_u8; layout.bytes];
    state.copy_to(&mut gated_state);
    assert_eq!(
        gated_state, initialized_state,
        "invalid status mutated state"
    );

    let outputs = RuntimeOutputs::new();
    outputs.values.copy_from(&[91.0_f32, 92.0]);
    outputs.validity.copy_from(&[0xa5_u8]);
    outputs.status.copy_from(&[0xcc_u8, 0xdd]);
    outputs.count.copy_from(&[71_u64, 72]);
    assert!(unsafe { invalid_session.finalize(&outputs.descriptor()) }.is_err());
    assert_eq!(outputs.values(), [91.0, 92.0]);
    let mut validity = [0_u8; 1];
    let mut status = [0_u8; 2];
    let mut count = [0_u64; 2];
    outputs.validity.copy_to(&mut validity);
    outputs.status.copy_to(&mut status);
    outputs.count.copy_to(&mut count);
    assert_eq!(validity, [0xa5]);
    assert_eq!(status, [0xcc, 0xdd]);
    assert_eq!(count, [71, 72]);
    assert_eq!(
        invalid_session.state(),
        cugeo_raster::CompositeCudaSessionState::Failed
    );
    unsafe { invalid_session.release().unwrap() };
    drop(context_probe);
}
