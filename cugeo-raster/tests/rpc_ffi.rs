// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod common;

use common::rpc::normalized_identity_rpc_values;
use cugeo_raster::{RpcFootprint, RpcModel, SensorModelHandle};
use std::ffi::c_char;
use std::ptr;

const SUCCESS: u32 = 0;
const INVALID_ARGUMENT: u32 = 1;
const SENSOR_SUCCESS: u32 = 0;
const SENSOR_OUTSIDE_FOOTPRINT: u32 = 1;
const SENSOR_NUMERICAL_FAILURE: u32 = 2;

#[repr(C)]
struct CError {
    abi_size: u32,
    code: u32,
    message: [c_char; 512],
}

impl CError {
    fn new() -> Self {
        Self {
            abi_size: std::mem::size_of::<Self>() as u32,
            code: 0,
            message: [0; 512],
        }
    }

    fn message(&self) -> String {
        let bytes = self
            .message
            .iter()
            .map(|value| value.to_ne_bytes()[0])
            .take_while(|value| *value != 0)
            .collect::<Vec<_>>();
        String::from_utf8(bytes).unwrap()
    }
}

#[repr(C)]
#[derive(Clone)]
struct CRpcModelV1 {
    abi_size: u32,
    flags: u32,
    values: [f64; 92],
    reserved: [u64; 4],
}

#[repr(C)]
struct CSensorModel {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn cugeo_raster_sensor_model_create_rpc(
        descriptor: *const CRpcModelV1,
        correction: *const f64,
        output: *mut *mut CSensorModel,
        error: *mut CError,
    ) -> u32;
    fn cugeo_raster_sensor_model_release(model: *mut CSensorModel);
    fn cugeo_raster_sensor_model_explain(
        model: *const CSensorModel,
        buffer: *mut c_char,
        capacity: usize,
        required: *mut usize,
        error: *mut CError,
    ) -> u32;
    fn cugeo_raster_sensor_model_ground_to_pixel(
        model: *const CSensorModel,
        longitude: f64,
        latitude: f64,
        height: f64,
        sample: *mut f64,
        line: *mut f64,
        result: *mut u32,
        error: *mut CError,
    ) -> u32;
}

fn descriptor() -> CRpcModelV1 {
    CRpcModelV1 {
        abi_size: std::mem::size_of::<CRpcModelV1>() as u32,
        flags: 0,
        values: normalized_identity_rpc_values(),
        reserved: [0; 4],
    }
}

unsafe fn create(descriptor: &CRpcModelV1) -> (*mut CSensorModel, CError, u32) {
    let mut model = ptr::null_mut();
    let mut error = CError::new();
    let code =
        cugeo_raster_sensor_model_create_rpc(descriptor, ptr::null(), &mut model, &mut error);
    (model, error, code)
}

#[test]
fn rpc_v1_descriptor_has_a_frozen_size_and_strict_validation() {
    assert_eq!(std::mem::size_of::<CRpcModelV1>(), 776);

    unsafe {
        let mut output = 1usize as *mut CSensorModel;
        let mut error = CError::new();
        assert_eq!(
            cugeo_raster_sensor_model_create_rpc(ptr::null(), ptr::null(), &mut output, &mut error),
            INVALID_ARGUMENT
        );
        assert!(output.is_null());
        assert!(error.message().contains("descriptor is null"));

        let mut invalid = descriptor();
        invalid.abi_size -= 1;
        let (model, error, code) = create(&invalid);
        assert_eq!(code, INVALID_ARGUMENT);
        assert!(model.is_null());
        assert!(error.message().contains("abi_size"));

        invalid = descriptor();
        invalid.flags = 2;
        let (model, error, code) = create(&invalid);
        assert_eq!(code, INVALID_ARGUMENT);
        assert!(model.is_null());
        assert!(error.message().contains("unknown bits"));

        invalid = descriptor();
        invalid.reserved[3] = 1;
        let (model, error, code) = create(&invalid);
        assert_eq!(code, INVALID_ARGUMENT);
        assert!(model.is_null());
        assert!(error.message().contains("reserved"));

        invalid = descriptor();
        invalid.values[52] = f64::NAN;
        let (model, error, code) = create(&invalid);
        assert_eq!(code, INVALID_ARGUMENT);
        assert!(model.is_null());
        assert!(error.message().contains("finite"));

        let mut error = CError::new();
        assert_eq!(
            cugeo_raster_sensor_model_create_rpc(
                &descriptor(),
                ptr::null(),
                ptr::null_mut(),
                &mut error
            ),
            INVALID_ARGUMENT
        );
        assert!(error
            .message()
            .contains("output sensor-model pointer is null"));
    }
}

#[test]
fn c_and_rust_rpc_evaluation_and_receipts_agree() {
    let values = normalized_identity_rpc_values();
    let rust_pixel = RpcModel::from_geotiff_tag(&values)
        .unwrap()
        .ground_to_pixel(10.05, 20.1, 350.0)
        .unwrap();

    unsafe {
        let (model, error, code) = create(&descriptor());
        assert_eq!(code, SUCCESS, "{}", error.message());
        assert!(!model.is_null());

        let mut sample = 0.0;
        let mut line = 0.0;
        let mut result = SENSOR_NUMERICAL_FAILURE;
        let mut error = CError::new();
        assert_eq!(
            cugeo_raster_sensor_model_ground_to_pixel(
                model,
                10.05,
                20.1,
                350.0,
                &mut sample,
                &mut line,
                &mut result,
                &mut error,
            ),
            SUCCESS,
            "{}",
            error.message()
        );
        assert_eq!(result, SENSOR_SUCCESS);
        assert_eq!((sample, line), rust_pixel);

        let mut required = 0;
        assert_eq!(
            cugeo_raster_sensor_model_explain(model, ptr::null_mut(), 0, &mut required, &mut error,),
            SUCCESS
        );
        let mut json = vec![0u8; required];
        assert_eq!(
            cugeo_raster_sensor_model_explain(
                model,
                json.as_mut_ptr().cast(),
                json.len(),
                &mut required,
                &mut error,
            ),
            SUCCESS
        );
        let explanation = std::str::from_utf8(&json[..json.len() - 1]).unwrap();
        assert!(explanation.contains("\"kind\":\"rpc00b\""));
        assert!(explanation.contains("\"coefficient_count\":92"));
        assert!(explanation.contains("\"has_explicit_footprint\":false"));

        cugeo_raster_sensor_model_release(model);
        cugeo_raster_sensor_model_release(ptr::null_mut());
    }
}

#[test]
fn evaluation_separates_numerical_status_from_abi_errors_and_initializes_outputs() {
    unsafe {
        let (model, error, code) = create(&descriptor());
        assert_eq!(code, SUCCESS, "{}", error.message());

        let mut sample = 123.0;
        let mut line = 456.0;
        let mut result = SENSOR_SUCCESS;
        let mut error = CError::new();
        assert_eq!(
            cugeo_raster_sensor_model_ground_to_pixel(
                model,
                f64::NAN,
                20.0,
                100.0,
                &mut sample,
                &mut line,
                &mut result,
                &mut error,
            ),
            SUCCESS
        );
        assert_eq!(result, SENSOR_NUMERICAL_FAILURE);
        assert!(sample.is_nan());
        assert!(line.is_nan());

        sample = 123.0;
        line = 456.0;
        result = SENSOR_SUCCESS;
        assert_eq!(
            cugeo_raster_sensor_model_ground_to_pixel(
                ptr::null(),
                10.0,
                20.0,
                100.0,
                &mut sample,
                &mut line,
                &mut result,
                &mut error,
            ),
            INVALID_ARGUMENT
        );
        assert_eq!(result, SENSOR_NUMERICAL_FAILURE);
        assert!(sample.is_nan());
        assert!(line.is_nan());

        line = 456.0;
        result = SENSOR_SUCCESS;
        assert_eq!(
            cugeo_raster_sensor_model_ground_to_pixel(
                model,
                10.0,
                20.0,
                100.0,
                ptr::null_mut(),
                &mut line,
                &mut result,
                &mut error,
            ),
            INVALID_ARGUMENT
        );
        assert_eq!(result, SENSOR_NUMERICAL_FAILURE);
        assert!(line.is_nan());

        let mut required = 99;
        let mut buffer = [b'x' as c_char; 2];
        assert_eq!(
            cugeo_raster_sensor_model_explain(
                ptr::null(),
                buffer.as_mut_ptr(),
                buffer.len(),
                &mut required,
                &mut error,
            ),
            INVALID_ARGUMENT
        );
        assert_eq!(required, 0);
        assert_eq!(buffer[0], 0);

        cugeo_raster_sensor_model_release(model);
    }
}

#[test]
fn c_surface_preserves_rust_footprint_status() {
    let model = RpcModel::from_geotiff_tag(&normalized_identity_rpc_values())
        .unwrap()
        .with_footprint(RpcFootprint::new(9.9, 19.9, 10.1, 20.1).unwrap());
    let model = Box::into_raw(Box::new(SensorModelHandle::rpc(model))).cast::<CSensorModel>();
    unsafe {
        let mut sample = 123.0;
        let mut line = 456.0;
        let mut result = SENSOR_SUCCESS;
        let mut error = CError::new();
        assert_eq!(
            cugeo_raster_sensor_model_ground_to_pixel(
                model,
                10.2,
                20.0,
                100.0,
                &mut sample,
                &mut line,
                &mut result,
                &mut error,
            ),
            SUCCESS,
            "{}",
            error.message()
        );
        assert_eq!(result, SENSOR_OUTSIDE_FOOTPRINT);
        assert!(sample.is_nan());
        assert!(line.is_nan());
        cugeo_raster_sensor_model_release(model);
    }
}

#[test]
fn detached_metadata_model_gaps_are_unsupported_and_outputs_are_cleared() {
    unsafe {
        let mut value = descriptor();
        value.flags = 1;
        let (model, _, code) = create(&value);
        assert_eq!(code, SUCCESS);
        assert!(!model.is_null());
        cugeo_raster_sensor_model_release(model);
        value.values[11] = 0.;
        let (model, error, code) = create(&value);
        assert_eq!(code, 2);
        assert_eq!(error.code, 2);
        assert!(model.is_null());
        value.flags = 0;
        let (model, error, code) = create(&value);
        assert_eq!(code, INVALID_ARGUMENT);
        assert_eq!(error.code, INVALID_ARGUMENT);
        assert!(model.is_null());
    }
}
