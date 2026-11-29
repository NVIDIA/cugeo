// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_raster::{
    Error, RpcImageCorrection, RpcInversePolicy, RpcModel, RpcTransformer, SensorModelHandle,
};
use serde_json::Value;

fn corpus() -> Value {
    serde_json::from_str(include_str!("data/rpc_corrections.json")).unwrap()
}
fn numbers<const N: usize>(value: &Value) -> [f64; N] {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .unwrap()
}

#[test]
fn exact_equations_corrected_points_inverse_and_serialization() {
    let identity = [0., 1., 0., 0., 0., 1.];
    assert_eq!(*RpcImageCorrection::IDENTITY.parameters(), identity);
    assert_eq!(*RpcImageCorrection::default().parameters(), identity);
    let corpus = corpus();
    let data = &corpus["payload"];
    let model = RpcModel::from_geotiff_tag(&numbers::<92>(&data["values"])).unwrap();
    let pairs: Vec<_> = data["metadata"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str().unwrap()))
        .collect();
    let mut checked = 0;
    for case in data["cases"].as_array().unwrap() {
        let correction = RpcImageCorrection::new(numbers(&case["correction"])).unwrap();
        let is_identity = numbers::<6>(&case["correction"]) == identity;
        assert_eq!(correction.is_identity(), is_identity);
        let owner = RpcTransformer::from_gdal_corrected(
            &pairs,
            &[
                ("RPC_PIXEL_ERROR_THRESHOLD", "1e-10"),
                ("RPC_MAX_ITERATIONS", "100"),
            ],
            correction,
            cugeo_raster::RpcPreparation::PointSnapshot,
        )
        .unwrap();
        let sensor = SensorModelHandle::corrected_rpc(model.clone(), correction);
        assert_eq!(sensor.rpc_geotiff_tag().is_ok(), is_identity);
        assert_eq!(owner.model().is_ok(), is_identity);
        for (i, point) in data["points"].as_array().unwrap().iter().enumerate() {
            let [x, y, z] = numbers(point);
            let [ex, ey] = numbers(&case["expected"][i]);
            let expected = (ex, ey);
            for result in [
                model
                    .ground_to_pixel_corrected(x, y, z, correction)
                    .unwrap(),
                owner.forward(x, y, z).unwrap().unwrap(),
                sensor.ground_to_pixel(x, y, z).pixel().unwrap(),
            ] {
                assert!(
                    (result.0 - expected.0).abs() <= 1e-10
                        && (result.1 - expected.1).abs() <= 1e-10,
                    "{case:?}: {result:?} != {expected:?}"
                );
            }
            for policy in [RpcInversePolicy::Reference, RpcInversePolicy::Grid] {
                let inverse = owner.inverse(ex, ey, z, policy);
                if case["inverse"] == true {
                    let actual = inverse.unwrap().unwrap();
                    assert!(
                        (actual.0 - x).abs() <= 1e-9 && (actual.1 - y).abs() <= 1e-9,
                        "{case:?}: {actual:?} != {x},{y}"
                    );
                } else {
                    assert!(matches!(inverse, Err(Error::Unsupported(_))));
                }
            }
            checked += 1;
        }
    }
    assert!(checked > 0);
}

#[test]
fn exact_inverse_linear_admission_without_a_condition_cutoff() {
    let corpus = corpus();
    for case in corpus["payload"]["linear_inverses"].as_array().unwrap() {
        let correction = RpcImageCorrection::new(numbers(&case["parameters"])).unwrap();
        let inverse = correction.inverse_linear();
        if case["expected"].is_null() {
            assert!(
                matches!(inverse, Err(Error::Unsupported(_))),
                "{case:?}: {inverse:?}"
            );
        } else {
            for (a, b) in inverse.unwrap().iter().zip(numbers::<4>(&case["expected"])) {
                assert!(
                    (*a - b).abs() <= b.abs() * 2e-15 || *a == b,
                    "{case:?}: {a} != {b}"
                );
            }
        }
    }
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for i in 0..6 {
            let mut parameters = *RpcImageCorrection::IDENTITY.parameters();
            parameters[i] = value;
            assert!(matches!(
                RpcImageCorrection::new(parameters),
                Err(Error::InvalidArgument(_))
            ));
        }
    }
}
