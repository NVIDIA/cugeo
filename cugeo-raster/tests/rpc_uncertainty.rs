// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_raster::{RpcImageCorrection, RpcModel, RpcUncertaintyOptions, SensorModelHandle};
use serde_json::Value;

mod common;

fn footprint_sensor(west: f64) -> SensorModelHandle {
    let mut v = [0.; 92];
    v[0] = -1.;
    v[1] = -1.;
    v[7..12].fill(1.);
    for i in [14, 32, 53, 72] {
        v[i] = 1.;
    }
    SensorModelHandle::rpc(
        RpcModel::from_geotiff_tag(&v)
            .unwrap()
            .with_footprint(cugeo_raster::RpcFootprint::new(west, -1., 1., 1.).unwrap()),
    )
}

#[test]
fn footprint_stencil_and_unrepresentable_step_are_typed() {
    let options = RpcUncertaintyOptions::new([0.; 3], 2026., 0.125).unwrap();
    let points = [
        [6378137., 0., 0.],
        [0., 6378137., 0.],
        [0., 0., 6378137.],
        [f64::NAN, 0., 0.],
    ];
    for (west, expected) in [(-1., [0, 6, 3, 7]), (0., [4, 6, 3, 7])] {
        let rows = footprint_sensor(west)
            .uncertainty_host(&options, &points, &[[0.; 41]; 4], &[7; 4])
            .unwrap();
        assert_eq!(
            rows.iter()
                .map(|r| r.derivative_status as u32)
                .collect::<Vec<_>>(),
            expected
        );
        assert_eq!(
            rows.iter()
                .map(|r| r.uncertainty_status as u32)
                .collect::<Vec<_>>(),
            expected
        );
        assert_eq!(
            rows.iter().map(|r| r.cause as u32).collect::<Vec<_>>(),
            if west == 0. {
                [2, 5, 7, 5]
            } else {
                [0, 5, 7, 5]
            }
        );
    }
    let tiny = RpcUncertaintyOptions::new([0.; 3], 2026., f64::from_bits(1)).unwrap();
    let row = footprint_sensor(-1.)
        .uncertainty_host(&tiny, &points[..1], &[[0.; 41]], &[7])
        .unwrap();
    assert_eq!(row[0].derivative_status as u32, 4);
    assert_eq!(row[0].uncertainty_status as u32, 4);
    assert_eq!(row[0].cause as u32, 2);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "on-demand CUDA specialist qualifier"]
fn device_footprint_stencil_and_owned_completion() {
    use common::cuda_runtime::{
        check_runtime, cudaMemcpyAsync, DeviceBuffer, PrimaryContext, Stream,
        CUDA_MEMCPY_HOST_TO_DEVICE,
    };
    let _context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let points = [
        [6378137., 0., 0.],
        [0., 6378137., 0.],
        [0., 0., 6378137.],
        [f64::NAN, 0., 0.],
    ];
    let noise = [[0.0_f64; 41]; 4];
    let known = [7u8; 4];
    let p = DeviceBuffer::new(std::mem::size_of_val(&points));
    let q = DeviceBuffer::new(std::mem::size_of_val(&noise));
    let k = DeviceBuffer::new(known.len());
    let values = DeviceBuffer::new(4 * 37 * 8);
    let statuses = DeviceBuffer::new(4 * 3 * 4);
    for (device, host, bytes) in [
        (&p, points.as_ptr().cast(), p.bytes),
        (&q, noise.as_ptr().cast(), q.bytes),
        (&k, known.as_ptr().cast(), k.bytes),
    ] {
        check_runtime(
            unsafe {
                cudaMemcpyAsync(
                    device.pointer,
                    host,
                    bytes,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    stream.as_ptr(),
                )
            },
            "publish uncertainty inputs",
        );
    }
    let options = RpcUncertaintyOptions::new([0.; 3], 2026., 0.125).unwrap();
    for (west, expected) in [
        (-1., [[0, 0, 0], [6, 6, 5], [3, 3, 7], [7, 7, 5]]),
        (0., [[4, 4, 2], [6, 6, 5], [3, 3, 7], [7, 7, 5]]),
    ] {
        let sensor = footprint_sensor(west);
        let mut execution = unsafe {
            sensor.enqueue_uncertainty_cuda(
                &options,
                4,
                p.pointer.cast(),
                q.pointer.cast(),
                k.pointer.cast(),
                values.pointer.cast(),
                statuses.pointer.cast(),
                stream.raw(),
                64 * 1024 * 1024,
            )
        }
        .unwrap();
        drop(sensor);
        execution.wait().unwrap();
        assert!(execution.query().unwrap());
        execution.close().unwrap();
        let mut observed = [[99u32; 3]; 4];
        statuses.copy_to(&mut observed);
        assert_eq!(observed, expected);
        if west < 0. {
            let mut payload = [[0.0_f64; 37]; 4];
            values.copy_to(&mut payload);
            assert_eq!(&payload[0][..2], &[0.5, 0.5]);
            let pi = std::f64::consts::PI;
            let f = 1. / 298.257223563;
            let east = 180. / (pi * 6378137.);
            let north = 180. / (pi * 6378137. * (1. - f * (2. - f)));
            let expected = [0., east, 0., 0., 0., north, east, 0., 0., 0., north, 0.];
            for (value, expected) in payload[0][2..14].iter().zip(expected) {
                assert!(value.is_finite() && (value - expected).abs() < 1e-12);
            }
            assert_eq!(
                &payload[0][14..26],
                &[0., 0., 0., 1., 0., 0., 1., 0., 0., 0., 0., 0.]
            );
            assert_eq!(&payload[0][26..], &[0.; 11]);
        }
    }
}

fn numbers<const N: usize>(v: &Value) -> [f64; N] {
    v.as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .unwrap()
}

fn binary64<const N: usize>(v: &Value) -> [f64; N] {
    v.as_array()
        .unwrap()
        .iter()
        .map(|v| f64::from_bits(u64::from_str_radix(v.as_str().unwrap(), 16).unwrap()))
        .collect::<Vec<_>>()
        .try_into()
        .unwrap()
}

#[test]
fn independent_derivatives_covariance_summaries_and_statuses() {
    let document: Value = serde_json::from_str(include_str!("data/rpc_uncertainty.json")).unwrap();
    let data = &document["payload"];
    let cases = data["cases"].as_array().unwrap();
    let tolerance = &data["tolerance"];
    assert!(!cases.is_empty());
    for case in cases {
        let input = &case["binary64_inputs"];
        let model = RpcModel::from_geotiff_tag(&binary64::<92>(&input["values"])).unwrap();
        let sensor = SensorModelHandle::corrected_rpc(
            model,
            RpcImageCorrection::new(binary64(&input["correction"])).unwrap(),
        );
        let anchor = binary64(&input["frame_anchor"]);
        let epoch = data["observation_epoch"].as_f64().unwrap();
        let step = data["step_metres"].as_f64().unwrap();
        let options = RpcUncertaintyOptions::new(anchor, epoch, step).unwrap();
        assert_eq!(options.anchor(), anchor);
        assert_eq!(options.observation_epoch(), epoch);
        assert_eq!(options.step_metres(), step);
        let rows = sensor
            .uncertainty_host(
                &options,
                &[binary64(&input["ecef"])],
                &[binary64(&input["noise"])],
                &[case["known"].as_u64().unwrap() as u8],
            )
            .unwrap();
        assert_eq!(rows.len(), 1);
        let actual = &rows[0];
        assert_eq!(
            [
                actual.derivative_status as u32,
                actual.uncertainty_status as u32,
                actual.cause as u32
            ],
            numbers::<3>(&case["statuses"]).map(|v| v as u32),
            "{}",
            case["name"]
        );
        let propagation_success = actual.uncertainty_status as u32 == 0;
        for (i, expected) in case["expected"].as_array().unwrap().iter().enumerate() {
            let expected = expected.as_f64().unwrap();
            let actual = actual.values[i];
            let (absolute, relative) = match i {
                0..=1 | 14..=25 => (tolerance["pixels_atol"].as_f64().unwrap(), 0.),
                2..=13 => {
                    let correction = binary64::<6>(&input["correction"]);
                    let row = ((i - 2) / 3) % 2;
                    let slope = if row == 0 { 4 } else { 1 };
                    let scale = correction[slope].abs() + correction[slope + 1].abs();
                    (
                        tolerance["partials_atol"].as_f64().unwrap() * scale,
                        tolerance["partials_rtol"].as_f64().unwrap(),
                    )
                }
                26..=34 => (
                    tolerance["covariance_atol"].as_f64().unwrap(),
                    tolerance["covariance_rtol"].as_f64().unwrap(),
                ),
                _ => (
                    tolerance["summary_atol"].as_f64().unwrap(),
                    tolerance["summary_rtol"].as_f64().unwrap(),
                ),
            };
            let arithmetic = absolute + relative * expected.abs();
            let (lower, upper) = if (26..=34).contains(&i) && propagation_success {
                let bounds = numbers::<2>(&case["propagation_envelope"]["covariance"][i - 26]);
                (bounds[0] - arithmetic, bounds[1] + arithmetic)
            } else {
                (expected - arithmetic, expected + arithmetic)
            };
            assert!(
                actual.is_finite() && actual >= lower && actual <= upper,
                "{} field {i}: {actual} != {expected}",
                case["name"]
            );
        }
        if propagation_success {
            assert_eq!(actual.values[34], binary64::<41>(&input["noise"])[40]);
            for (left, right) in [(27, 29), (28, 32), (31, 33)] {
                assert_eq!(actual.values[left], actual.values[right]);
            }
        }
        let empty = sensor.uncertainty_host(&options, &[], &[], &[]).unwrap();
        assert!(empty.is_empty());
        let mut supplied = rows;
        assert!(sensor
            .uncertainty_host_into(&options, &[[0.; 3]], &[], &[7], &mut supplied)
            .is_err());
    }
}
