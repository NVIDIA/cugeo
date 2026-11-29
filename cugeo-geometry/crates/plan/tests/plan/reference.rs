// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::common;
use common::*;
use cugeo_geometry_plan::*;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

#[test]
fn frozen_postgis_results_compose_through_the_bound_graph() {
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/reference-environment.json"
    ))
    .unwrap();
    let matrix = cugeo_geometry_plan::catalog::support_matrix();
    let profile = cugeo_geometry_plan::catalog::Profile::Postgis.definition();
    for component in ["postgresql", "postgis", "geos"] {
        assert_eq!(reference[component], profile[component]);
    }
    let intersects = &matrix["operations"][0];
    assert!(intersects["boundary"]
        .as_str()
        .unwrap()
        .contains("hole interiors do not"));
    assert!(intersects["dimensions"]
        .as_str()
        .unwrap()
        .contains("stored Z/M"));
    assert_eq!(matrix["aggregates"]["overflow"], "error before wraparound");
    assert_eq!(
        intersects["signatures"],
        serde_json::json!(["Geometry × Geometry -> nullable Boolean"])
    );
    let grouped = bound(&joined(JoinKind::Inner, true), &schema(Shape::Relation));
    let pairs = bound(
        &paired(PairPolicy::ScalarBroadcast {
            scalar: Side::Right,
        }),
        &{
            let mut s = schema(Shape::Vector);
            s.inputs[1].shape = Shape::Scalar;
            s
        },
    );
    let corpora = [
        include_str!("../../../../tests/fixtures/numerical-corpus.json"),
        include_str!("../../../../tests/fixtures/numerical-extension.json"),
        include_str!("../../../../tests/fixtures/profile-bounds.json"),
    ];
    let mut cases = 0;
    let mut predicates = 0;
    for raw in corpora {
        let corpus: serde_json::Value = serde_json::from_str(raw).unwrap();
        for case in corpus["cases"].as_array().unwrap() {
            if !case["valid"].as_bool().unwrap() {
                continue;
            }
            let expected: Vec<_> = case["postgis_intersects"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_bool().unwrap())
                .collect();
            let points: Vec<_> = (0..expected.len())
                .map(|i| Value::Geometry(format!("point:{i}")))
                .collect();
            let mut eval = Evaluator::new(
                points,
                vec![(Value::Geometry("zone".into()), Value::Null)],
                &[],
            );
            eval.predicate = expected
                .iter()
                .enumerate()
                .map(|(i, b)| ((format!("point:{i}"), "zone".into()), *b))
                .collect();
            assert_eq!(
                eval.values(&pairs),
                expected
                    .iter()
                    .copied()
                    .map(Value::Bool)
                    .collect::<Vec<_>>(),
                "{}",
                case["name"]
            );
            let count = expected.iter().filter(|v| **v).count() as i64;
            let expected_rows = if count == 0 {
                vec![]
            } else {
                vec![BTreeMap::from([
                    (FieldId(30), Value::Null),
                    (FieldId(31), Value::Int(count)),
                    (FieldId(32), Value::Int(0)),
                ])]
            };
            assert_eq!(eval.relations(&grouped), expected_rows, "{}", case["name"]);
            predicates += expected.len();
            cases += 1;
        }
    }
    assert_eq!(cases, 29);
    assert!(predicates > 100);
}

#[test]
fn frozen_point_zone_predicates_keep_scalar_and_join_meanings_separate() {
    let corpus: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/point-zone-intersects.json"
    ))
    .unwrap();
    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/reference-environment.json"
    ))
    .unwrap();
    for component in ["postgresql", "postgis", "geos", "proj"] {
        assert_eq!(corpus["reference"][component], pin[component]);
    }
    let scalar = bound(&paired(PairPolicy::ScalarScalar), &schema(Shape::Scalar));
    let join = bound(&joined(JoinKind::Inner, false), &schema(Shape::Relation));
    let cases = corpus["cases"].as_array().unwrap();
    assert!(!cases.is_empty(), "the corpus holds no case");
    for c in cases {
        let expected = c["postgis_intersects"].as_bool().unwrap();
        let preimage = format!(
            "{}\n{}\n{expected}",
            c["point_wkt"].as_str().unwrap(),
            c["zone_wkt"].as_str().unwrap()
        );
        assert_eq!(
            c["sha256"].as_str().unwrap(),
            format!("{:x}", Sha256::digest(preimage.as_bytes())),
            "{}",
            c["id"]
        );
        let eval = Evaluator::new(
            vec![Value::Geometry("point".into())],
            vec![(Value::Geometry("zone".into()), Value::Null)],
            &[(("point", "zone"), expected)],
        );
        assert_eq!(
            eval.values(&scalar),
            vec![Value::Bool(expected)],
            "{}",
            c["id"]
        );
        assert_eq!(
            eval.relations(&join).len(),
            usize::from(expected),
            "{}",
            c["id"]
        );
    }
}

#[test]
fn boolean_truth_tables_use_three_valued_semantics() {
    use Value::*;
    for op in ["core:and", "core:or", "core:equal"] {
        let p = NormalizedPlan {
            schema_digest: cugeo_geometry_plan::plan_schema_digest(),
            relations: vec![],
            expressions: vec![
                expression(0, ExprKind::Parameter { name: "a".into() }),
                expression(1, ExprKind::Parameter { name: "b".into() }),
                call(2, op, &[0, 1]),
            ],
            root: Root::Evaluate {
                left: None,
                right: None,
                expression: ExprId(2),
                policy: PairPolicy::ScalarScalar,
                nulls: NullConversion::Preserve,
            },
        };
        let mut s = SchemaSnapshot::default();
        s.parameters.insert("a".into(), ValueType::boolean(true));
        s.parameters.insert("b".into(), ValueType::boolean(true));
        let p = bound(&p, &s);
        let expected = match op {
            "core:and" => vec![
                Null,
                Bool(false),
                Null,
                Bool(false),
                Bool(false),
                Bool(false),
                Null,
                Bool(false),
                Bool(true),
            ],
            "core:or" => vec![
                Null,
                Null,
                Bool(true),
                Null,
                Bool(false),
                Bool(true),
                Bool(true),
                Bool(true),
                Bool(true),
            ],
            _ => vec![
                Null,
                Null,
                Null,
                Null,
                Bool(true),
                Bool(false),
                Null,
                Bool(false),
                Bool(true),
            ],
        };
        let mut actual = vec![];
        for a in [Null, Bool(false), Bool(true)] {
            for b in [Null, Bool(false), Bool(true)] {
                let mut eval = Evaluator::new(vec![], vec![], &[]);
                eval.parameters = BTreeMap::from([("a".into(), a.clone()), ("b".into(), b)]);
                actual.extend(eval.values(&p));
            }
        }
        assert_eq!(actual, expected, "{op}");
    }
}

#[test]
fn boolean_not_uses_three_valued_semantics() {
    use Value::*;
    let plan = NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![],
        expressions: vec![
            expression(
                0,
                ExprKind::Parameter {
                    name: "value".into(),
                },
            ),
            call(1, "core:not", &[0]),
        ],
        root: Root::Evaluate {
            left: None,
            right: None,
            expression: ExprId(1),
            policy: PairPolicy::ScalarScalar,
            nulls: NullConversion::Preserve,
        },
    };
    let mut schema = SchemaSnapshot::default();
    schema
        .parameters
        .insert("value".into(), ValueType::boolean(true));
    let plan = bound(&plan, &schema);
    let actual = [Null, Bool(false), Bool(true)]
        .into_iter()
        .flat_map(|value| {
            let mut evaluator = Evaluator::new(vec![], vec![], &[]);
            evaluator.parameters.insert("value".into(), value);
            evaluator.values(&plan)
        })
        .collect::<Vec<_>>();
    assert_eq!(actual, [Null, Bool(true), Bool(false)]);
}
