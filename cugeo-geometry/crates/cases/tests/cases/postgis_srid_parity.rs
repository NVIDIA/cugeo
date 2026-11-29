// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_cases::native_postgis_srid;
use cugeo_geometry_plan::functions::postgis_srid;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

#[test]
fn stored_srid_matches_complete_postgis_corpus_and_native_sweep() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/srid-label/manifest.json"
    ))
    .unwrap();
    let mut inputs = json!({});
    for key in ["cases", "invalid"] {
        inputs[key] = fixture[key]
            .as_array()
            .expect("captured input list")
            .iter()
            .map(|case| {
                assert!(case["name"].is_string() && case["sql"].is_string());
                json!({"name": case["name"], "sql": case["sql"]})
            })
            .collect();
    }
    let canonical = format!("{}\n", serde_json::to_string_pretty(&inputs).unwrap());
    assert_eq!(
        fixture["inputs_sha256"].as_str().unwrap(),
        format!("{:x}", Sha256::digest(canonical.as_bytes())),
        "complete input set from tools/srid_label_fixture.py::corpus"
    );
    let mut labels = BTreeSet::new();
    let mut compared = 0;
    for case in fixture["cases"].as_array().unwrap() {
        let sql = case["sql"].as_str().unwrap();
        if !sql.starts_with("ST_SetSRID(") {
            continue;
        }
        let label = sql.rsplit_once(", ").unwrap().1.trim_end_matches(')');
        if label == "NULL::int4" || sql.contains("NULL::geometry") {
            assert_eq!(case["answer"]["srid"], Value::Null);
            continue;
        }
        let label = label.parse::<i32>().expect("captured int4 label");
        let expected =
            i32::try_from(case["answer"]["srid"].as_i64().expect("captured SRID")).unwrap();
        assert_eq!(postgis_srid(label), expected, "Rust: {sql}");
        assert_eq!(native_postgis_srid(label), expected, "native: {sql}");
        labels.insert(label);
        compared += 1;
    }
    assert!(compared > 0, "nonempty reference comparisons");
    for required in [
        i32::MIN,
        0,
        999999,
        1000000,
        1000997,
        1000998,
        1001998,
        i32::MAX,
    ] {
        assert!(
            labels.contains(&required),
            "missing captured boundary {required}"
        );
    }
    let mut swept = 0;
    for label in (-2..=1_002_000)
        .map(i64::from)
        .chain((i64::from(i32::MIN)..=i64::from(i32::MAX)).step_by(1_000_003))
    {
        let label = i32::try_from(label).unwrap();
        assert_eq!(
            native_postgis_srid(label),
            postgis_srid(label),
            "label {label}"
        );
        swept += 1;
    }
    println!(
        "compared {compared} oracle rows at {} labels; {swept} sweep values",
        labels.len()
    );
}
