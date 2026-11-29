// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::Registry;
use crate::{capabilities_json, Plan};
use serde_json::{json, Value};

fn canonical() -> Value {
    serde_json::from_str(include_str!("../../registry/operations.json")).unwrap()
}

fn valid(value: Value) -> bool {
    serde_json::from_value::<Registry>(value)
        .map_err(|error| error.to_string())
        .and_then(|registry| registry.validate())
        .is_ok()
}

#[test]
fn canonical_registry_satisfies_coordinate_contract() {
    assert!(valid(canonical()));
}

#[test]
fn public_contract_separates_reference_authority_from_implementation_limits() {
    let catalog: Value = serde_json::from_str(&capabilities_json()).unwrap();
    assert_eq!(
        catalog["coordinate_contract"]["maximum_horizontal_error_metres"],
        json!(1e-6)
    );
    assert_eq!(
        catalog["coordinate_contract"]["computational_domain_authority"],
        "selected-runtime-proj-algorithm"
    );
    let profile = catalog["operations"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|operation| operation["profiles"].as_array().unwrap())
        .find(|profile| profile["id"] == "wgs84-utm")
        .expect("WGS84 UTM profile must be present in the public catalog");
    assert!(profile.get("domains").is_none());
    assert!(profile.get("qualified_geographic_domain").is_none());
    assert!(profile["implementation_limits"].is_null());
    assert!(profile["validation_sample_bounds"].is_object());
    let plan = Plan::from_epsg(4326, 32617, None).unwrap();
    let explain = serde_json::to_value(plan.explain()).unwrap();
    assert_eq!(explain["method_profile"], profile["id"]);
    assert_eq!(
        explain["coordinate_contract"],
        catalog["coordinate_contract"]
    );
    assert_eq!(explain["numerical_tolerance_metres"], json!(1e-6));
    assert!(explain.get("qualified_domain").is_none());
    assert!(explain["implementation_limits"].is_null());
    assert_eq!(
        explain["stage_implementation_limits"][0],
        explain["implementation_limits"]
    );
}

#[test]
fn shared_malformed_contracts_are_rejected() {
    let cases: Vec<Value> = serde_json::from_str(include_str!(
        "../../tests/fixtures/coordinate-contract-controls.json"
    ))
    .unwrap();
    for case in cases {
        let mut value = canonical();
        let path = case["path"].as_str().unwrap();
        if case["remove"] == true {
            let (parent, key) = path.rsplit_once('/').unwrap();
            value
                .pointer_mut(parent)
                .unwrap()
                .as_object_mut()
                .unwrap()
                .remove(key);
        } else {
            let replacement = if case.get("raw_number").is_some() {
                json!("__RAW_NUMBER__")
            } else {
                case["value"].clone()
            };
            let (parent, key) = path.rsplit_once('/').unwrap();
            let owner = value.pointer_mut(parent).unwrap();
            if owner.is_array() {
                owner[key.parse::<usize>().unwrap()] = replacement;
            } else {
                owner[key] = replacement;
            }
        }
        let text = serde_json::to_string(&value).unwrap().replace(
            "\"__RAW_NUMBER__\"",
            case["raw_number"].as_str().unwrap_or("null"),
        );
        let accepted = serde_json::from_str::<Registry>(&text)
            .map_err(|e| e.to_string())
            .and_then(|r| r.validate());
        assert_eq!(
            accepted.is_ok(),
            case["valid"] == true,
            "{}: {:?}",
            case["id"],
            accepted
        );
    }
}

#[test]
fn area_metadata_is_separate_in_real_plan_explanation() {
    let plan = Plan::from_epsg(4326, 3994, None).unwrap();
    let (x, y, status, _) = plan.transform_slices(&[0.0], &[0.0], None).unwrap();
    assert_eq!(status, [crate::RowStatus::Ok]);
    assert!(x[0].is_finite() && y[0].is_finite());
    let explain = serde_json::to_value(plan.explain()).unwrap();
    let catalog: Value = serde_json::from_str(&capabilities_json()).unwrap();
    let area = catalog["operations"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|o| o["profiles"].as_array().unwrap())
        .find(|p| p["target"] == "EPSG:3994")
        .unwrap()["area_of_use"]
        .clone();
    assert_eq!(explain["area_of_use"], area);
    assert!(explain["implementation_limits"]["parameters"]
        .as_object()
        .unwrap()
        .keys()
        .all(|key| !key.starts_with("authority_")));
}

#[test]
fn coordinate_profile_limits_have_explicit_provenance() {
    let catalog: Value = serde_json::from_str(&capabilities_json()).unwrap();
    for op in catalog["coordinate_operations"].as_array().unwrap() {
        for profile in op["profiles"].as_array().unwrap() {
            assert!(profile.get("domain").is_none(), "{}", profile["id"]);
            assert_eq!(
                profile["implementation_limits"]["reference_equivalence"],
                "not-established"
            );
            assert!(profile["implementation_limits"]["bounds"].is_object());
        }
    }
}

#[test]
fn exported_field_schema_matches_typed_serde_source() {
    let expected: Value =
        serde_json::from_str(include_str!("../../registry/contract-fields.json")).unwrap();
    assert_eq!(super::field_schema::contract_fields(), expected);
}

#[test]
fn public_coordinate_conventions_preserve_canonical_metadata() {
    let source = canonical();
    let catalog: Value = serde_json::from_str(&capabilities_json()).unwrap();
    let mut compared = 0;
    for expected in source["operations"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|operation| operation["profiles"].as_array().unwrap())
    {
        let actual = catalog["operations"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|operation| operation["profiles"].as_array().unwrap())
            .find(|profile| profile["id"] == expected["id"])
            .unwrap();
        assert_eq!(
            actual.get("user_coordinate_convention"),
            expected.get("user_coordinate_convention")
        );
        if expected.get("user_coordinate_convention").is_some() {
            compared += 1;
        }
    }
    assert!(compared > 0);

    let mut optional = source;
    let profile = optional["operations"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .flat_map(|operation| operation["profiles"].as_array_mut().unwrap())
        .find(|profile| profile["id"] == "custom-aea-spherical-north")
        .unwrap();
    profile["user_coordinate_convention"] = Value::Null;
    let decoded: Registry = serde_json::from_value(optional).unwrap();
    decoded.validate().unwrap();
    let roundtrip = serde_json::to_value(decoded).unwrap();
    let profile = roundtrip["operations"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|operation| operation["profiles"].as_array().unwrap())
        .find(|profile| profile["id"] == "custom-aea-spherical-north")
        .unwrap();
    assert!(profile.get("user_coordinate_convention").is_none());
}
