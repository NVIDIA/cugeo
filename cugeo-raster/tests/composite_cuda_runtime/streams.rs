// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::common::cuda_runtime::{
    check_driver, check_runtime, cuCtxSetCurrent, cudaSetDevice, current_context, DeviceBuffer,
    Stream,
};
use crate::scene::{
    assert_parity, gpu_result, host_result, plan, require_opt_in, Completion, RuntimeOutputs,
    Scene, TILE,
};
use cugeo_raster::{
    AccumulationPrecision, BestPixelSpec, CandidateStatus, CompositeCudaCandidate,
    CompositePixelStatus, CompositePrepared, DataType, GapFillSpec, KeyDirection, OutputPrecision,
    OutputProducts, Provenance, QuantileSpec, Reducer, TiePolicy,
};
use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;

#[test]
#[ignore = "requires CUGEO_RASTER_RUN_CUDA_RUNTIME=1 and a CUDA device"]
fn reducer_parity_on_non_default_streams() {
    if !require_opt_in() {
        return;
    }
    check_runtime(unsafe { cudaSetDevice(0) }, "select CUDA device 0");
    let context_probe = DeviceBuffer::zeroed(1);
    let context = current_context();

    let provenance_products = OutputProducts {
        scene_id: true,
        timestamp: true,
        scene_ordinal: true,
        selected_key: false,
        uncertainty: false,
    };
    let first_plan = plan(
        Reducer::first_valid(3, DataType::F32, 0.0).unwrap(),
        provenance_products,
    );
    let mut first_scene = Scene::values(&[42.0, 43.0, 44.0, f32::NAN, 1.0, 2.0], 0);
    first_scene.status = Some(vec![CandidateStatus::SourceNodata, CandidateStatus::Valid]);
    let first_scenes = [first_scene];
    let host = host_result(&first_plan, &first_scenes);
    eprintln!("CUDA parity: first-valid");
    let gpu = gpu_result(
        Arc::clone(&first_plan),
        &first_scenes,
        context,
        Completion::ReleaseBeforeWait,
    );
    assert_parity("first-valid", &host, &gpu);
    assert_eq!(gpu.status[0], CompositePixelStatus::SourceNodata as u8);
    assert_eq!(gpu.status[1], CompositePixelStatus::NumericalFailure as u8);

    let mean_plan = plan(
        Reducer::mean(
            3,
            DataType::F32,
            0.0,
            AccumulationPrecision::F64,
            OutputPrecision::F64,
        )
        .unwrap(),
        OutputProducts::default(),
    );
    let mean_scenes = [
        Scene::values(&[1.0, 2.0, 3.0, 3.0, 4.0, 5.0], 0),
        Scene::values(&[5.0, 6.0, 7.0, 7.0, 8.0, 9.0], 1),
    ];
    eprintln!("CUDA parity: mean");
    assert_parity(
        "mean",
        &host_result(&mean_plan, &mean_scenes),
        &gpu_result(
            Arc::clone(&mean_plan),
            &mean_scenes,
            context,
            Completion::QueryThenWait,
        ),
    );

    let quantile_plan = plan(
        Reducer::exact_quantile(
            DataType::F32,
            0.0,
            QuantileSpec {
                quantile: 0.5,
                key_dtype: DataType::F32,
                output: OutputPrecision::F64,
            },
        )
        .unwrap(),
        OutputProducts {
            selected_key: true,
            ..OutputProducts::default()
        },
    );
    let quantile_scenes = [
        Scene::values(&[-2.0, 9.0], 0),
        Scene::values(&[4.0, -1.0], 1),
        Scene::values(&[8.0, 5.0], 2),
    ];
    eprintln!("CUDA parity: exact-quantile");
    assert_parity(
        "exact-quantile",
        &host_result(&quantile_plan, &quantile_scenes),
        &gpu_result(
            Arc::clone(&quantile_plan),
            &quantile_scenes,
            context,
            Completion::QueryThenWait,
        ),
    );

    let selection_products = OutputProducts {
        selected_key: true,
        ..provenance_products
    };
    let medoid_plan = plan(
        Reducer::medoid(3, DataType::F32, 0.0, TiePolicy::default()).unwrap(),
        selection_products,
    );
    let medoid_scenes = [
        Scene::values(&[0.0, 0.0, 0.0, 10.0, 10.0, 10.0], 0),
        Scene::values(&[1.0, 1.0, 1.0, 8.0, 8.0, 8.0], 1),
        Scene::values(&[4.0, 4.0, 4.0, 7.0, 7.0, 7.0], 2),
    ];
    eprintln!("CUDA parity: medoid");
    assert_parity(
        "medoid",
        &host_result(&medoid_plan, &medoid_scenes),
        &gpu_result(
            Arc::clone(&medoid_plan),
            &medoid_scenes,
            context,
            Completion::QueryThenWait,
        ),
    );

    let best_plan = plan(
        Reducer::best_pixel(
            3,
            DataType::F32,
            0.0,
            BestPixelSpec {
                qa_class: KeyDirection::Minimize,
                score: KeyDirection::Maximize,
                metric: KeyDirection::Minimize,
                ties: TiePolicy::default(),
            },
        )
        .unwrap(),
        selection_products,
    );
    let mut best_a = Scene::values(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 0);
    best_a.qa_class = Some(vec![2, 1]);
    best_a.score = Some(vec![10.0, 4.0]);
    best_a.metric = Some(vec![5.0, 9.0]);
    let mut best_b = Scene::values(&[7.0, 8.0, 9.0, 10.0, 11.0, 12.0], 1);
    best_b.qa_class = Some(vec![1, 1]);
    best_b.score = Some(vec![2.0, 8.0]);
    best_b.metric = Some(vec![1.0, 3.0]);
    let best_scenes = [best_a, best_b];
    eprintln!("CUDA parity: best-pixel");
    assert_parity(
        "best-pixel",
        &host_result(&best_plan, &best_scenes),
        &gpu_result(
            Arc::clone(&best_plan),
            &best_scenes,
            context,
            Completion::QueryThenWait,
        ),
    );

    let extrema_plan = plan(
        Reducer::per_band_min(3, DataType::F32, 0.0).unwrap(),
        OutputProducts::default(),
    );
    let extrema_scenes = [
        Scene::values(&[9.0, 2.0, 8.0, 4.0, 7.0, 6.0], 0),
        Scene::values(&[1.0, 5.0, 3.0, 8.0, 2.0, 9.0], 1),
    ];
    eprintln!("CUDA parity: per-band-min");
    assert_parity(
        "per-band-min",
        &host_result(&extrema_plan, &extrema_scenes),
        &gpu_result(
            Arc::clone(&extrema_plan),
            &extrema_scenes,
            context,
            Completion::QueryThenWait,
        ),
    );

    let argmax_plan = plan(
        Reducer::argmax(3, DataType::F32, 0.0, TiePolicy::default()).unwrap(),
        selection_products,
    );
    let mut argmax_a = Scene::values(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 0);
    argmax_a.key = Some(vec![7.0, 1.0]);
    let mut argmax_b = Scene::values(&[7.0, 8.0, 9.0, 10.0, 11.0, 12.0], 1);
    argmax_b.key = Some(vec![3.0, 9.0]);
    let argmax_scenes = [argmax_a, argmax_b];
    eprintln!("CUDA parity: argmax");
    assert_parity(
        "argmax",
        &host_result(&argmax_plan, &argmax_scenes),
        &gpu_result(
            Arc::clone(&argmax_plan),
            &argmax_scenes,
            context,
            Completion::QueryThenWait,
        ),
    );

    let gap_plan = plan(
        Reducer::gap_fill(3, DataType::F32, 0.0, GapFillSpec::default()).unwrap(),
        selection_products,
    );
    let mut gap_a = Scene::values(&[2.0, 3.0, 4.0, 5.0, 6.0, 7.0], 0);
    gap_a.qa_class = Some(vec![3, 1]);
    let mut gap_b = Scene::values(&[8.0, 9.0, 10.0, 11.0, 12.0, 13.0], 1);
    gap_b.qa_class = Some(vec![1, 2]);
    let gap_scenes = [gap_a, gap_b];
    eprintln!("CUDA parity: gap-fill");
    assert_parity(
        "gap-fill",
        &host_result(&gap_plan, &gap_scenes),
        &gpu_result(
            Arc::clone(&gap_plan),
            &gap_scenes,
            context,
            Completion::QueryThenWait,
        ),
    );

    drop(context_probe);
}

#[test]
#[ignore = "requires CUGEO_RASTER_RUN_CUDA_RUNTIME=1 and a CUDA device"]
fn concurrent_prepared_sessions_and_context_mismatch() {
    if !require_opt_in() {
        return;
    }
    check_runtime(unsafe { cudaSetDevice(0) }, "select CUDA device 0");
    let context_probe = DeviceBuffer::zeroed(1);
    let context = current_context();
    let plan = plan(
        Reducer::first_valid(1, DataType::F32, 0.0).unwrap(),
        OutputProducts::default(),
    );
    let prepared_a = CompositePrepared::new(Arc::clone(&plan), context).unwrap();
    let prepared_b = CompositePrepared::new(Arc::clone(&plan), context).unwrap();
    let layout = plan.state_layout(TILE).unwrap();
    let state_a = DeviceBuffer::new(layout.bytes);
    let state_b = DeviceBuffer::new(layout.bytes);
    let stream_a = Stream::non_blocking();
    let stream_b = Stream::non_blocking();

    check_driver(
        unsafe { cuCtxSetCurrent(ptr::null_mut()) },
        "detach current CUDA context",
    );
    let mismatch =
        unsafe { prepared_a.begin(TILE, state_a.pointer, state_a.bytes, stream_a.raw()) };
    check_driver(
        unsafe { cuCtxSetCurrent(context as *mut c_void) },
        "restore current CUDA context",
    );
    assert!(mismatch.is_err());

    let mut session_a = unsafe {
        prepared_a
            .begin(TILE, state_a.pointer, state_a.bytes, stream_a.raw())
            .unwrap()
    };
    let mut session_b = unsafe {
        prepared_b
            .begin(TILE, state_b.pointer, state_b.bytes, stream_b.raw())
            .unwrap()
    };
    let values_host = [3.0_f32, 4.0];
    let values = DeviceBuffer::from_slice(&values_host);
    let candidate = unsafe {
        CompositeCudaCandidate::from_raw(
            values.pointer,
            values.bytes,
            TILE.width * std::mem::size_of::<f32>(),
            std::mem::size_of::<f32>(),
            std::mem::size_of::<f32>(),
            Provenance::new(1, 2, 0),
        )
    };
    unsafe {
        session_a.accumulate(&candidate).unwrap();
        session_b.accumulate(&candidate).unwrap();
    }

    let outputs_a = RuntimeOutputs::new();
    let outputs_b = RuntimeOutputs::new();
    let mut execution_a = unsafe { session_a.finalize(&outputs_a.descriptor()).unwrap() };
    let mut execution_b = unsafe { session_b.finalize(&outputs_b.descriptor()).unwrap() };
    execution_a.release().unwrap();
    let _ = execution_b.query().unwrap();
    execution_b.wait().unwrap();
    execution_b.release().unwrap();
    assert_eq!(outputs_a.values(), values_host);
    assert_eq!(outputs_b.values(), values_host);
    unsafe {
        session_a.release().unwrap();
        session_b.release().unwrap();
    }

    let cancel_state = DeviceBuffer::new(layout.bytes);
    let cancel_stream = Stream::non_blocking();
    let cancel_prepared = CompositePrepared::new(Arc::clone(&plan), context).unwrap();
    let mut cancelled = unsafe {
        cancel_prepared
            .begin(
                TILE,
                cancel_state.pointer,
                cancel_state.bytes,
                cancel_stream.raw(),
            )
            .unwrap()
    };
    unsafe {
        cancelled.accumulate(&candidate).unwrap();
        cancelled.cancel().unwrap();
    }
    assert_eq!(
        cancelled.state(),
        cugeo_raster::CompositeCudaSessionState::Cancelled
    );
    assert_eq!(cancelled.candidate_submissions(), 1);
    assert_eq!(cancelled.completed_passes(), 0);
    unsafe { cancelled.release().unwrap() };
    assert_eq!(
        cancelled.state(),
        cugeo_raster::CompositeCudaSessionState::Released
    );

    // Cancellation drained this stream and released the prepared object's
    // in-flight lease, so the exact caller allocation can be reused.
    let mut reused = unsafe {
        cancel_prepared
            .begin(
                TILE,
                cancel_state.pointer,
                cancel_state.bytes,
                cancel_stream.raw(),
            )
            .unwrap()
    };
    unsafe {
        reused.cancel().unwrap();
        reused.release().unwrap();
    }

    // A release attempted under context drift must retain the lease and keep
    // the prepared object busy until the caller restores the context and
    // retries successfully.
    let mut drifted = unsafe {
        prepared_a
            .begin(TILE, state_a.pointer, state_a.bytes, stream_a.raw())
            .unwrap()
    };
    unsafe { drifted.accumulate(&candidate).unwrap() };
    check_driver(
        unsafe { cuCtxSetCurrent(ptr::null_mut()) },
        "detach context before session release",
    );
    assert!(unsafe { drifted.release() }.is_err());
    assert_eq!(
        drifted.state(),
        cugeo_raster::CompositeCudaSessionState::Failed
    );
    check_driver(
        unsafe { cuCtxSetCurrent(context as *mut c_void) },
        "restore context for session release retry",
    );
    unsafe { drifted.release().unwrap() };

    let mut execution_session = unsafe {
        prepared_a
            .begin(TILE, state_a.pointer, state_a.bytes, stream_a.raw())
            .unwrap()
    };
    unsafe { execution_session.accumulate(&candidate).unwrap() };
    let execution_outputs = RuntimeOutputs::new();
    let mut drifted_execution = unsafe {
        execution_session
            .finalize(&execution_outputs.descriptor())
            .unwrap()
    };
    check_driver(
        unsafe { cuCtxSetCurrent(ptr::null_mut()) },
        "detach context before execution release",
    );
    assert!(drifted_execution.release().is_err());
    check_driver(
        unsafe { cuCtxSetCurrent(context as *mut c_void) },
        "restore context for execution release retry",
    );
    drifted_execution.release().unwrap();
    unsafe { execution_session.release().unwrap() };

    // Drop has no retry channel. Under context drift it must fail closed and
    // leave the prepared object permanently busy rather than clear a lease
    // whose stream completion was not proven.
    let drop_prepared = CompositePrepared::new(Arc::clone(&plan), context).unwrap();
    let drop_state = DeviceBuffer::new(layout.bytes);
    let drop_stream = Stream::non_blocking();
    let mut dropped_session = unsafe {
        drop_prepared
            .begin(
                TILE,
                drop_state.pointer,
                drop_state.bytes,
                drop_stream.raw(),
            )
            .unwrap()
    };
    unsafe { dropped_session.accumulate(&candidate).unwrap() };
    check_driver(
        unsafe { cuCtxSetCurrent(ptr::null_mut()) },
        "detach context before session drop",
    );
    drop(dropped_session);
    check_driver(
        unsafe { cuCtxSetCurrent(context as *mut c_void) },
        "restore context after session drop",
    );
    assert!(unsafe {
        drop_prepared.begin(
            TILE,
            drop_state.pointer,
            drop_state.bytes,
            drop_stream.raw(),
        )
    }
    .is_err());

    let drop_execution_prepared = CompositePrepared::new(Arc::clone(&plan), context).unwrap();
    let drop_execution_state = DeviceBuffer::new(layout.bytes);
    let drop_execution_stream = Stream::non_blocking();
    let mut drop_execution_session = unsafe {
        drop_execution_prepared
            .begin(
                TILE,
                drop_execution_state.pointer,
                drop_execution_state.bytes,
                drop_execution_stream.raw(),
            )
            .unwrap()
    };
    unsafe { drop_execution_session.accumulate(&candidate).unwrap() };
    let drop_execution_outputs = RuntimeOutputs::new();
    let dropped_execution = unsafe {
        drop_execution_session
            .finalize(&drop_execution_outputs.descriptor())
            .unwrap()
    };
    check_driver(
        unsafe { cuCtxSetCurrent(ptr::null_mut()) },
        "detach context before execution drop",
    );
    drop(dropped_execution);
    check_driver(
        unsafe { cuCtxSetCurrent(context as *mut c_void) },
        "restore context after execution drop",
    );
    unsafe { drop_execution_session.release().unwrap() };
    assert!(unsafe {
        drop_execution_prepared.begin(
            TILE,
            drop_execution_state.pointer,
            drop_execution_state.bytes,
            drop_execution_stream.raw(),
        )
    }
    .is_err());
    drop(context_probe);
}
