// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, BTreeSet};

use serde_json::Value;

const CORPUS: &str = include_str!("../fixtures/postgis-query-corpus.json");

#[test]
fn target_postgis_query_corpus_is_well_formed_and_broad() {
    let document: Value = serde_json::from_str(CORPUS).expect("corpus must be valid JSON");
    assert_eq!(document["schema_version"], 1);
    assert_eq!(document["corpus_version"], "postgis-query-corpus");

    let cases = document["cases"]
        .as_array()
        .expect("cases must be an array");
    assert!(cases.len() >= 75, "target corpus unexpectedly shrank");

    let mut ids = BTreeSet::new();
    let mut categories = BTreeMap::<&str, usize>::new();
    for case in cases {
        let id = case["id"].as_str().expect("case id must be text");
        assert!(ids.insert(id), "duplicate corpus id: {id}");
        assert!(
            id.bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-'),
            "case id must be lowercase kebab-case: {id}"
        );

        let category = case["category"]
            .as_str()
            .expect("case category must be text");
        *categories.entry(category).or_default() += 1;
        assert!(
            matches!(
                case["priority"].as_str(),
                Some("core" | "broad" | "advanced")
            ),
            "invalid priority for {id}"
        );

        let sql = case["sql"].as_str().expect("case SQL must be text");
        assert!(
            sql.starts_with("SELECT ") || sql.starts_with("WITH "),
            "{id}"
        );
        assert!(
            !sql.ends_with(';'),
            "store one delimiter-free statement: {id}"
        );
        assert!(!sql.contains("\0"), "NUL in SQL: {id}");

        let focus = case["focus"].as_array().expect("focus must be an array");
        assert!(
            !focus.is_empty(),
            "case must state its semantic focus: {id}"
        );
        assert!(
            focus.iter().all(Value::is_string),
            "focus entries must be text: {id}"
        );
    }

    for required in [
        "inspection",
        "interchange",
        "predicates",
        "spatial-joins",
        "distance-and-nearest",
        "measurement",
        "derived-geometry",
        "constructive",
        "overlay",
        "spatial-aggregation",
        "quality-and-repair",
        "decomposition",
        "crs",
        "geography",
        "clustering",
        "query-composition",
        "edge-semantics",
        "resource-shapes",
    ] {
        assert!(
            categories.contains_key(required),
            "missing category: {required}"
        );
    }
}

#[test]
fn target_corpus_excludes_declared_out_of_scope_families() {
    let document: Value = serde_json::from_str(CORPUS).unwrap();
    for case in document["cases"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap();
        let sql = case["sql"].as_str().unwrap().to_ascii_uppercase();
        for excluded in [
            "ST_3D",
            "ST_Z(",
            "ST_M(",
            "CIRCULARSTRING",
            "COMPOUNDCURVE",
            "CURVEPOLYGON",
            "MULTICURVE",
            "MULTISURFACE",
            "POLYHEDRALSURFACE",
            " TIN(",
        ] {
            assert!(
                !sql.contains(excluded),
                "{id} contains out-of-scope {excluded}"
            );
        }
    }
}
