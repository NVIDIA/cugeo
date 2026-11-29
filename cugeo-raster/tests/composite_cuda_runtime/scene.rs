// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::common::cuda_runtime::{DeviceBuffer, Stream};
use cugeo_raster::memory::Layout;
use cugeo_raster::{
    CandidateStatus, CompositeCandidate, CompositeCudaCandidate, CompositeCudaOutput,
    CompositeDispatchRoute, CompositeOutputMut, CompositePixelStatus, CompositePlan,
    CompositePolicy, CompositePrepared, CompositeTile, DataType, GridSchema, OutputPrecision,
    OutputProducts, Provenance, RasterSchema, Reducer, ReducerSpec,
};
use std::ptr;
use std::sync::Arc;

pub const TILE: CompositeTile = CompositeTile::new(0, 0, 2, 1);

#[derive(Clone)]
pub struct Scene {
    pub values: Vec<f32>,
    pub status: Option<Vec<CandidateStatus>>,
    pub key: Option<Vec<f64>>,
    pub qa_class: Option<Vec<u32>>,
    pub score: Option<Vec<f64>>,
    pub metric: Option<Vec<f64>>,
    pub provenance: Provenance,
}

impl Scene {
    pub fn values(values: &[f32], ordinal: u64) -> Self {
        Self {
            values: values.to_vec(),
            status: None,
            key: None,
            qa_class: None,
            score: None,
            metric: None,
            provenance: Provenance::new(100 + ordinal, 1_000 + ordinal as i64, ordinal),
        }
    }

    pub fn host_values(&self) -> Vec<f64> {
        self.values.iter().map(|value| f64::from(*value)).collect()
    }

    pub fn replay_digest(&self, bands: usize) -> [u64; 4] {
        // Test-only producer token. The public contract deliberately leaves
        // the attestation algorithm to the producer; it only requires a fresh
        // token over all exact logical content and layout after production.
        let mut digest = [
            0x243f_6a88_85a3_08d3,
            0x1319_8a2e_0370_7344,
            0xa409_3822_299f_31d0,
            0x082e_fa98_ec4e_6c89,
        ];
        let mut mix = |tag: u64, value: u64| {
            for (index, word) in digest.iter_mut().enumerate() {
                *word ^= value.wrapping_add(tag.rotate_left((index * 11) as u32));
                *word = word
                    .rotate_left(17 + index as u32)
                    .wrapping_mul(0x9e37_79b1_85eb_ca87_u64 ^ index as u64);
            }
        };
        mix(1, TILE.width as u64);
        mix(2, TILE.height as u64);
        mix(3, bands as u64);
        mix(4, std::mem::size_of::<f32>() as u64);
        for value in &self.values {
            mix(10, u64::from(value.to_bits()));
        }
        mix(11, self.status.is_some() as u64);
        if let Some(values) = &self.status {
            for value in values {
                mix(12, *value as u64);
            }
        }
        mix(13, self.key.is_some() as u64);
        if let Some(values) = &self.key {
            for value in values {
                mix(14, value.to_bits());
            }
        }
        mix(15, self.qa_class.is_some() as u64);
        if let Some(values) = &self.qa_class {
            for value in values {
                mix(16, u64::from(*value));
            }
        }
        mix(17, self.score.is_some() as u64);
        if let Some(values) = &self.score {
            for value in values {
                mix(18, value.to_bits());
            }
        }
        mix(19, self.metric.is_some() as u64);
        if let Some(values) = &self.metric {
            for value in values {
                mix(20, value.to_bits());
            }
        }
        digest
    }
}

pub struct DeviceScene {
    pub values: DeviceBuffer,
    pub status: Option<DeviceBuffer>,
    pub key: Option<DeviceBuffer>,
    pub qa_class: Option<DeviceBuffer>,
    pub score: Option<DeviceBuffer>,
    pub metric: Option<DeviceBuffer>,
}

impl DeviceScene {
    pub fn upload(scene: &Scene) -> Self {
        let statuses = scene.status.as_ref().map(|values| {
            values
                .iter()
                .map(|status| *status as u8)
                .collect::<Vec<_>>()
        });
        Self {
            values: DeviceBuffer::from_slice(&scene.values),
            status: statuses.as_deref().map(DeviceBuffer::from_slice),
            key: scene.key.as_deref().map(DeviceBuffer::from_slice),
            qa_class: scene.qa_class.as_deref().map(DeviceBuffer::from_slice),
            score: scene.score.as_deref().map(DeviceBuffer::from_slice),
            metric: scene.metric.as_deref().map(DeviceBuffer::from_slice),
        }
    }

    pub fn descriptor(&self, scene: &Scene, bands: usize) -> CompositeCudaCandidate {
        let element = std::mem::size_of::<f32>();
        let mut candidate = unsafe {
            CompositeCudaCandidate::from_raw(
                self.values.pointer,
                self.values.bytes,
                TILE.width * bands * element,
                bands * element,
                element,
                scene.provenance,
            )
        };
        if let Some(status) = &self.status {
            candidate.status = status.pointer.cast();
            candidate.status_extent = status.bytes;
        }
        if let Some(key) = &self.key {
            candidate.key = key.pointer.cast();
            candidate.key_extent = key.bytes;
            candidate.key_row_stride = TILE.width * std::mem::size_of::<f64>();
            candidate.key_pixel_stride = std::mem::size_of::<f64>();
        }
        if let Some(qa_class) = &self.qa_class {
            candidate.qa_class = qa_class.pointer.cast();
            candidate.qa_class_extent = qa_class.bytes;
            candidate.qa_row_stride = TILE.width * std::mem::size_of::<u32>();
            candidate.qa_pixel_stride = std::mem::size_of::<u32>();
        }
        if let Some(score) = &self.score {
            candidate.score = score.pointer.cast();
            candidate.score_extent = score.bytes;
            candidate.score_row_stride = TILE.width * std::mem::size_of::<f64>();
            candidate.score_pixel_stride = std::mem::size_of::<f64>();
        }
        if let Some(metric) = &self.metric {
            candidate.metric = metric.pointer.cast();
            candidate.metric_extent = metric.bytes;
            candidate.metric_row_stride = TILE.width * std::mem::size_of::<f64>();
            candidate.metric_pixel_stride = std::mem::size_of::<f64>();
        }
        candidate.with_replay_digest(scene.replay_digest(bands))
    }
}

pub struct ResultTile {
    pub values: Vec<f64>,
    pub validity: Vec<u8>,
    pub status: Vec<u8>,
    pub count: Vec<u64>,
    pub scene_id: Option<Vec<u64>>,
    pub timestamp: Option<Vec<i64>>,
    pub scene_ordinal: Option<Vec<u64>>,
    pub selected_key: Option<Vec<f64>>,
}

pub enum Completion {
    QueryThenWait,
    ReleaseBeforeWait,
}

pub fn plan(reducer: Reducer, products: OutputProducts) -> Arc<CompositePlan> {
    let bands = reducer.bands();
    Arc::new(
        CompositePlan::new(
            GridSchema::new(
                TILE.width,
                TILE.height,
                bands,
                DataType::F32,
                [0.0, 1.0, 0.0, 0.0, 0.0, -1.0],
                None,
            )
            .unwrap(),
            RasterSchema::new(bands, DataType::F32).unwrap(),
            reducer,
            CompositePolicy::default(),
            products,
        )
        .unwrap(),
    )
}

pub fn host_result(plan: &CompositePlan, scenes: &[Scene]) -> ResultTile {
    let pixels = TILE.pixel_count().unwrap();
    let bands = plan.output().bands;
    let mut session = plan.begin_host(TILE).unwrap();
    let host_values = scenes.iter().map(Scene::host_values).collect::<Vec<_>>();
    for pass in 0..plan.reducer().pass_count() {
        for (scene, values) in scenes.iter().zip(&host_values) {
            let mut candidate = CompositeCandidate::new(values, scene.provenance);
            if let Some(status) = &scene.status {
                candidate = candidate.with_status(status);
            }
            if let Some(key) = &scene.key {
                candidate = candidate.with_key(key);
            }
            if let Some(qa_class) = &scene.qa_class {
                candidate = candidate.with_qa_class(qa_class);
            }
            if let Some(score) = &scene.score {
                candidate = candidate.with_score(score);
            }
            if let Some(metric) = &scene.metric {
                candidate = candidate.with_metric(metric);
            }
            session.accumulate(&candidate).unwrap();
        }
        if pass + 1 < plan.reducer().pass_count() {
            session.next_pass().unwrap();
        }
    }

    let mut values = vec![0.0; pixels * bands];
    let mut validity = vec![0xfc; pixels.div_ceil(8)];
    let mut statuses = vec![CompositePixelStatus::Valid; pixels];
    let mut count = vec![0; pixels];
    let products = *plan.products();
    let mut scene_id = products.scene_id.then(|| vec![0; pixels]);
    let mut timestamp = products.timestamp.then(|| vec![0; pixels]);
    let mut scene_ordinal = products.scene_ordinal.then(|| vec![0; pixels]);
    let mut selected_key = products.selected_key.then(|| vec![0.0; pixels]);
    {
        let mut output = CompositeOutputMut::new_with_composite_status(
            &mut values,
            &mut validity,
            &mut statuses,
            &mut count,
        );
        output.scene_id = scene_id.as_deref_mut();
        output.timestamp = timestamp.as_deref_mut();
        output.scene_ordinal = scene_ordinal.as_deref_mut();
        output.selected_key = selected_key.as_deref_mut();
        session.finalize(&mut output).unwrap();
    }

    ResultTile {
        values,
        validity,
        status: statuses.iter().map(|status| *status as u8).collect(),
        count,
        scene_id,
        timestamp,
        scene_ordinal,
        selected_key,
    }
}

pub fn gpu_result(
    plan: Arc<CompositePlan>,
    scenes: &[Scene],
    context: usize,
    completion: Completion,
) -> ResultTile {
    let pixels = TILE.pixel_count().unwrap();
    let bands = plan.output().bands;
    let element = match plan.reducer().output_precision() {
        OutputPrecision::Native => std::mem::size_of::<f32>(),
        OutputPrecision::F64 => std::mem::size_of::<f64>(),
    };
    let prepared = CompositePrepared::new(Arc::clone(&plan), context).unwrap();
    let layout = prepared.state_layout(TILE).unwrap();
    let state = DeviceBuffer::new(layout.bytes);
    let scratch_layout = prepared.scratch_layout(TILE).unwrap();
    let scratch = DeviceBuffer::new(scratch_layout.bytes);
    let stream = Stream::non_blocking();
    let uploaded = scenes.iter().map(DeviceScene::upload).collect::<Vec<_>>();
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

    for pass in 0..plan.reducer().pass_count() {
        for (scene, device) in scenes.iter().zip(&uploaded) {
            let candidate = device.descriptor(scene, bands);
            unsafe { session.accumulate(&candidate).unwrap() };
        }
        if pass + 1 < plan.reducer().pass_count() {
            unsafe { session.next_pass().unwrap() };
        }
    }

    let output_values = DeviceBuffer::new(pixels * bands * element);
    let validity_seed = vec![0xfc_u8; pixels.div_ceil(8)];
    let output_validity = DeviceBuffer::from_slice(&validity_seed);
    let output_status = DeviceBuffer::new(pixels);
    let output_count = DeviceBuffer::new(pixels * std::mem::size_of::<u64>());
    let products = *plan.products();
    let scene_id = products
        .scene_id
        .then(|| DeviceBuffer::new(pixels * std::mem::size_of::<u64>()));
    let timestamp = products
        .timestamp
        .then(|| DeviceBuffer::new(pixels * std::mem::size_of::<i64>()));
    let scene_ordinal = products
        .scene_ordinal
        .then(|| DeviceBuffer::new(pixels * std::mem::size_of::<u64>()));
    let selected_key = products
        .selected_key
        .then(|| DeviceBuffer::new(pixels * std::mem::size_of::<f64>()));
    let output = CompositeCudaOutput {
        values: output_values.pointer,
        values_extent: output_values.bytes,
        value_row_stride: TILE.width * bands * element,
        value_pixel_stride: bands * element,
        value_band_stride: element,
        validity: output_validity.pointer.cast(),
        validity_extent: output_validity.bytes,
        status: output_status.pointer.cast(),
        status_extent: output_status.bytes,
        count: output_count.pointer.cast(),
        count_extent: output_count.bytes,
        scene_id: scene_id
            .as_ref()
            .map_or(ptr::null_mut(), |buffer| buffer.pointer.cast()),
        scene_id_extent: scene_id.as_ref().map_or(0, |buffer| buffer.bytes),
        timestamp: timestamp
            .as_ref()
            .map_or(ptr::null_mut(), |buffer| buffer.pointer.cast()),
        timestamp_extent: timestamp.as_ref().map_or(0, |buffer| buffer.bytes),
        scene_ordinal: scene_ordinal
            .as_ref()
            .map_or(ptr::null_mut(), |buffer| buffer.pointer.cast()),
        scene_ordinal_extent: scene_ordinal.as_ref().map_or(0, |buffer| buffer.bytes),
        selected_key: selected_key
            .as_ref()
            .map_or(ptr::null_mut(), |buffer| buffer.pointer.cast()),
        selected_key_extent: selected_key.as_ref().map_or(0, |buffer| buffer.bytes),
        uncertainty: ptr::null_mut(),
        uncertainty_extent: 0,
    };
    let mut execution = unsafe { session.finalize(&output).unwrap() };
    assert_eq!(session.completed_passes(), plan.reducer().pass_count());
    match completion {
        Completion::QueryThenWait => {
            let _ = execution.query().unwrap();
            execution.wait().unwrap();
            execution.release().unwrap();
        }
        Completion::ReleaseBeforeWait => execution.release().unwrap(),
    }
    let dispatch = execution.dispatch_receipt();
    assert!(dispatch.completion_observed);
    if matches!(bands, 3 | 4) && !matches!(plan.reducer().spec(), ReducerSpec::ExactQuantile(_)) {
        assert_eq!(
            dispatch.last_source.unwrap().route,
            CompositeDispatchRoute::CudaBipSpecialized
        );
        assert_eq!(
            dispatch.destination.unwrap().route,
            CompositeDispatchRoute::CudaBipSpecialized
        );
    }
    assert_eq!(dispatch.layout_conversion_bytes, 0);
    assert_eq!(dispatch.copy_bytes, 0);
    let converts_imagery_to_f64 = matches!(
        plan.reducer().spec(),
        ReducerSpec::Sum { .. }
            | ReducerSpec::Mean { .. }
            | ReducerSpec::Variance { .. }
            | ReducerSpec::StandardDeviation { .. }
            | ReducerSpec::Medoid { .. }
    );
    if converts_imagery_to_f64 {
        assert!(dispatch.native_to_f64_input_bytes > 0);
        assert!(dispatch.native_to_f64_output_bytes > 0);
    } else {
        assert_eq!(dispatch.native_to_f64_input_bytes, 0);
        assert_eq!(dispatch.native_to_f64_output_bytes, 0);
    }

    let mut values = vec![0.0; pixels * bands];
    match plan.reducer().output_precision() {
        OutputPrecision::Native => {
            let mut native = vec![0.0_f32; pixels * bands];
            output_values.copy_to(&mut native);
            values = native.into_iter().map(f64::from).collect();
        }
        OutputPrecision::F64 => output_values.copy_to(&mut values),
    }
    let mut validity = vec![0; pixels.div_ceil(8)];
    output_validity.copy_to(&mut validity);
    let mut status = vec![0; pixels];
    output_status.copy_to(&mut status);
    let mut count = vec![0; pixels];
    output_count.copy_to(&mut count);
    let scene_id = scene_id.map(|buffer| {
        let mut values = vec![0; pixels];
        buffer.copy_to(&mut values);
        values
    });
    let timestamp = timestamp.map(|buffer| {
        let mut values = vec![0; pixels];
        buffer.copy_to(&mut values);
        values
    });
    let scene_ordinal = scene_ordinal.map(|buffer| {
        let mut values = vec![0; pixels];
        buffer.copy_to(&mut values);
        values
    });
    let selected_key = selected_key.map(|buffer| {
        let mut values = vec![0.0; pixels];
        buffer.copy_to(&mut values);
        values
    });
    unsafe { session.release().unwrap() };

    ResultTile {
        values,
        validity,
        status,
        count,
        scene_id,
        timestamp,
        scene_ordinal,
        selected_key,
    }
}

pub fn assert_parity(label: &str, host: &ResultTile, gpu: &ResultTile) {
    assert_eq!(gpu.validity, host.validity, "{label} validity");
    assert_eq!(gpu.status, host.status, "{label} status");
    assert_eq!(gpu.count, host.count, "{label} count");
    assert_eq!(gpu.scene_id, host.scene_id, "{label} scene ID");
    assert_eq!(gpu.timestamp, host.timestamp, "{label} timestamp");
    assert_eq!(
        gpu.scene_ordinal, host.scene_ordinal,
        "{label} scene ordinal"
    );
    assert_f64_slice(label, &gpu.values, &host.values);
    if let (Some(gpu), Some(host)) = (&gpu.selected_key, &host.selected_key) {
        assert_f64_slice(&format!("{label} selected key"), gpu, host);
    } else {
        assert_eq!(gpu.selected_key, host.selected_key, "{label} selected key");
    }
}

pub fn assert_f64_slice(label: &str, actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        if actual.is_nan() && expected.is_nan() {
            continue;
        }
        let tolerance = 1e-12 * expected.abs().max(1.0);
        assert!(
            (actual - expected).abs() <= tolerance,
            "{label}[{index}]: {actual} != {expected}"
        );
    }
}

pub fn require_opt_in() -> bool {
    if std::env::var_os("CUGEO_RASTER_RUN_CUDA_RUNTIME").is_some() {
        true
    } else {
        eprintln!("set CUGEO_RASTER_RUN_CUDA_RUNTIME=1 to run CUDA runtime qualification");
        false
    }
}

pub fn native_sample_bytes(dtype: DataType, value: usize) -> Vec<u8> {
    match dtype {
        DataType::U8 => vec![u8::try_from(value).unwrap()],
        DataType::U16 => u16::try_from(value).unwrap().to_ne_bytes().to_vec(),
        DataType::F32 => (value as f32).to_ne_bytes().to_vec(),
    }
}

pub fn read_native_sample(dtype: DataType, bytes: &[u8]) -> f64 {
    match dtype {
        DataType::U8 => f64::from(bytes[0]),
        DataType::U16 => f64::from(u16::from_ne_bytes(bytes.try_into().unwrap())),
        DataType::F32 => f64::from(f32::from_ne_bytes(bytes.try_into().unwrap())),
    }
}

pub fn expected_cuda_route(
    layout: Layout,
    bands: usize,
    c8_specialization_qualified: bool,
) -> CompositeDispatchRoute {
    let specialized = matches!(bands, 1 | 3 | 4) || (bands == 8 && c8_specialization_qualified);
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

pub struct RuntimeOutputs {
    pub values: DeviceBuffer,
    pub validity: DeviceBuffer,
    pub status: DeviceBuffer,
    pub count: DeviceBuffer,
}

impl RuntimeOutputs {
    pub fn new() -> Self {
        Self {
            values: DeviceBuffer::new(TILE.width * std::mem::size_of::<f32>()),
            validity: DeviceBuffer::from_slice(&[0xfc_u8]),
            status: DeviceBuffer::new(TILE.width),
            count: DeviceBuffer::new(TILE.width * std::mem::size_of::<u64>()),
        }
    }

    pub fn descriptor(&self) -> CompositeCudaOutput {
        CompositeCudaOutput {
            values: self.values.pointer,
            values_extent: self.values.bytes,
            value_row_stride: TILE.width * std::mem::size_of::<f32>(),
            value_pixel_stride: std::mem::size_of::<f32>(),
            value_band_stride: std::mem::size_of::<f32>(),
            validity: self.validity.pointer.cast(),
            validity_extent: self.validity.bytes,
            status: self.status.pointer.cast(),
            status_extent: self.status.bytes,
            count: self.count.pointer.cast(),
            count_extent: self.count.bytes,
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
        }
    }

    pub fn values(&self) -> [f32; 2] {
        let mut values = [0.0; 2];
        self.values.copy_to(&mut values);
        values
    }
}
