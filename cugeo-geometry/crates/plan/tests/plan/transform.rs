// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::common::*;
use cugeo_geometry_plan::{srid_catalog::*, *};
use sha2::{Digest, Sha256};

fn intent(target: Literal, ty: ValueType) -> (NormalizedPlan, SchemaSnapshot) {
    let mut schema = SchemaSnapshot::default();
    schema.parameters.insert("g".into(), ty);
    (
        NormalizedPlan {
            schema_digest: cugeo_geometry_plan::plan_schema_digest(),
            relations: vec![
                relation(0, RelationKind::Unit),
                relation(
                    1,
                    RelationKind::Project {
                        input: RelationId(0),
                        expressions: vec![named(0, "g", 2)],
                    },
                ),
            ],
            expressions: vec![
                expression(0, ExprKind::Parameter { name: "g".into() }),
                expression(
                    1,
                    ExprKind::Literal {
                        value_type: ValueType::int32(target == Literal::Null),
                        value: target,
                    },
                ),
                call(2, "spatial:transform", &[0, 1]),
            ],
            root: Root::Relation {
                relation: RelationId(1),
            },
        },
        schema,
    )
}

#[test]
fn transform_literal_matrix_preserves_full_geometry_and_guarded_meaning() {
    for axes in Axes::all() {
        for family in Family::all() {
            for empty in [false, true] {
                for nullable in [false, true] {
                    for target in [
                        i32::MIN,
                        -1,
                        0,
                        4326,
                        3857,
                        123456,
                        999000,
                        999999,
                        i32::MAX,
                    ] {
                        let mut ty = ValueType::geometry([family], nullable);
                        let DataType::Geometry(g) = &mut ty.data else {
                            unreachable!()
                        };
                        g.axes = [axes].into();
                        g.may_be_empty = empty;
                        let (input, schema) = intent(Literal::Int32(target), ty.clone());
                        let plan = bound(&input, &schema);
                        let result = &plan.graph().result.fields[0].value_type;
                        let mut expected = ty;
                        let DataType::Geometry(g) = &mut expected.data else {
                            unreachable!()
                        };
                        g.properties
                            .iter_mut()
                            .find(|p| p.id == "spatial:crs")
                            .unwrap()
                            .value = if target == 0 {
                            PropertyState::Absent
                        } else {
                            PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Opaque {
                                producer: "postgis:srid".into(),
                                identity: target.to_string(),
                            })))
                        };
                        assert_eq!(result, &expected);
                        let body = plan
                            .graph()
                            .expressions
                            .iter()
                            .find(|e| {
                                matches!(
                                    e.kind,
                                    BoundExprKind::Call {
                                        operation: catalog::Operation::Transform,
                                        ..
                                    }
                                )
                            })
                            .unwrap();
                        let BoundExprKind::Call { arguments, .. } = &body.kind else {
                            unreachable!()
                        };
                        assert!(!plan.requirements().is_empty());
                        for requirement in plan.requirements() {
                            assert_ne!(requirement.kind, RequirementKind::CompatibleCrs);
                            assert_eq!(requirement.occurrence, Some(body.id));
                            assert_eq!(requirement.domain, body.domain);
                            assert_eq!(
                                requirement.guard,
                                Guard::OperandsNonNull {
                                    operands: arguments.clone()
                                }
                            );
                            assert_eq!(requirement.error_phase, ErrorPhase::OperationBody);
                        }
                        let BindingOutcome::Bound { plan: restored, .. } = restore(
                            &plan.to_wire(),
                            &schema,
                            &SemanticEnvironment::default(),
                            &CompilerLimits::default(),
                        ) else {
                            panic!("restore")
                        };
                        assert_eq!(restored.graph(), plan.graph());
                    }
                }
            }
        }
    }
}

#[test]
fn transform_null_and_wrong_type_controls() {
    let (input, schema) = intent(Literal::Null, ValueType::geometry(Family::all(), false));
    let plan = bound(&input, &schema);
    assert!(plan.graph().result.fields[0].value_type.nullable);
    assert!(plan.requirements().is_empty());
    assert!(plan.graph().expressions.iter().any(|e| matches!(
        e.kind,
        BoundExprKind::Literal {
            value: Literal::Null
        }
    )));
    let (mut input, schema) = intent(Literal::Int32(0), ValueType::geometry(Family::all(), true));
    input.expressions[0] = expression(
        0,
        ExprKind::Literal {
            value: Literal::Null,
            value_type: ValueType::geometry(Family::all(), true),
        },
    );
    assert!(bound(&input, &schema).requirements().is_empty());
    let (mut input, mut schema) = intent(Literal::Int32(0), ValueType::int32(false));
    assert_eq!(reject(&input, &schema), DiagnosticCode::TypeMismatch);
    schema
        .parameters
        .insert("g".into(), ValueType::geometry(Family::all(), true));
    input.expressions[1] = expression(1, ExprKind::Parameter { name: "s".into() });
    schema
        .parameters
        .insert("s".into(), ValueType::int32(false));
    assert_eq!(reject(&input, &schema), DiagnosticCode::TypeMismatch);
}

const ORACLE: &str = include_str!("../fixtures/transform-srid-oracle/oracle.json");

#[test]
fn transform_srids_match_independent_reference_records() {
    let oracle: serde_json::Value = serde_json::from_str(ORACLE).unwrap();
    let catalog = catalog().unwrap();
    let cases = oracle["transform"].as_array().unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let input = &oracle["inputs"][case["input"].as_str().unwrap()];
        let source = input["stored"]["srid"].as_i64().map(|n| n as i32);
        let target = case["target"].as_i64().map(|n| n as i32);
        let outcome = &case["outcome"];
        let expected = if let Some(error) = outcome.get("error") {
            assert_eq!(error["sqlstate"], "XX000");
            if error["error_kind"]["kind"] == "point_transform" {
                serde_json::json!({"kind": "resolved"})
            } else {
                error["error_kind"].clone()
            }
        } else if outcome["rows"][0]["is_null"] == true {
            serde_json::json!({"kind": "null"})
        } else if outcome["rows"][0]["verbatim_ewkb"] == true {
            serde_json::json!({"kind": "identity"})
        } else {
            serde_json::json!({"kind": "resolved"})
        };
        let actual = transform_srids(source, target, |id| {
            assert!(id < 999000, "reserved SRIDs do not read the catalog");
            catalog.get(id).is_some()
        });
        let observed = match actual {
            Ok(TransformSrids::Null) => serde_json::json!({"kind": "null"}),
            Ok(TransformSrids::Identity) => serde_json::json!({"kind": "identity"}),
            Ok(TransformSrids::Resolved {
                source: s,
                target: t,
            }) => {
                assert_eq!((Some(s), Some(t)), (source, target));
                if outcome.get("error").is_none() {
                    assert_eq!(outcome["rows"][0]["srid"].as_i64(), Some(i64::from(t)));
                }
                serde_json::json!({"kind": "resolved"})
            }
            Err(error) => {
                assert_eq!(error.sqlstate(), "XX000");
                match error {
                    TransformSridError::TargetZero => serde_json::json!({"kind": "target_zero"}),
                    TransformSridError::SourceZero => serde_json::json!({"kind": "source_zero"}),
                    TransformSridError::MissingSrid(s) => {
                        serde_json::json!({"kind": "catalog_missing", "srid": s})
                    }
                    TransformSridError::InvalidReservedSrid(s) => {
                        serde_json::json!({"kind": "reserved_invalid", "srid": s})
                    }
                    TransformSridError::ReservedLaeaBand => {
                        serde_json::json!({"kind": "reserved_laea_band"})
                    }
                }
            }
        };
        assert_eq!(observed, expected, "{}", case["id"]);
        if matches!(actual, Ok(TransformSrids::Null | TransformSrids::Identity)) {
            assert_eq!(
                transform_srids(source, target, |_| panic!("undemanded catalog")),
                actual
            );
        }
    }
    for input in oracle["inputs"].as_object().unwrap().values() {
        let Some(requested) = input["requested_srid"].as_i64() else {
            assert_eq!(input["stored"]["is_null"], true);
            continue;
        };
        let (mut plan, schema) = intent(
            Literal::Int32(requested as i32),
            ValueType::geometry(Family::all(), false),
        );
        plan.expressions[2] = call(2, "spatial:set_srid", &[0, 1]);
        let plan = bound(&plan, &schema);
        let DataType::Geometry(g) = &plan.graph().result.fields[0].value_type.data else {
            panic!("geometry")
        };
        let expected = input["stored"]["srid"].as_i64().unwrap();
        let crs = &g
            .properties
            .iter()
            .find(|p| p.id == "spatial:crs")
            .unwrap()
            .value;
        if expected == 0 {
            assert_eq!(crs, &PropertyState::Absent);
        } else {
            assert_eq!(
                crs,
                &PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Opaque {
                    producer: "postgis:srid".into(),
                    identity: expected.to_string(),
                })))
            );
        }
    }
}

const PAYLOAD: &str = include_str!("../fixtures/srid-authority-catalog/catalog.json");
const MANIFEST: &str = include_str!("../fixtures/srid-authority-catalog/manifest.json");
fn parse(value: &serde_json::Value) -> Result<SridCatalog, CatalogError> {
    let payload = serde_json::to_string(value).unwrap();
    let manifest = serde_json::json!({"row_count": value["rows"].as_array().map(Vec::len),
        "sha256": {"catalog.json": format!("{:x}", Sha256::digest(&payload))}});
    SridCatalog::from_json(&payload, &manifest.to_string())
}
#[test]
fn complete_catalog_resolves_stored_identity_and_nullable_authorities() {
    let source: serde_json::Value = serde_json::from_str(PAYLOAD).unwrap();
    let catalog = catalog().unwrap();
    let rows = source["rows"].as_array().unwrap();
    assert!(!rows.is_empty());
    assert_eq!(catalog.rows().len(), rows.len());
    for row in rows {
        let id = row["srid"].as_i64().unwrap() as i32;
        let actual = catalog.get(id).unwrap();
        assert_eq!(actual.auth_name.as_deref(), row["auth_name"].as_str());
        assert_eq!(actual.auth_srid.map(i64::from), row["auth_srid"].as_i64());
    }
    let mut synthetic = source.clone();
    synthetic["rows"] = serde_json::json!([
        {"srid": 7, "auth_name": null, "auth_srid": 9},
        {"srid": 9, "auth_name": "custom", "auth_srid": null},
        {"srid": 11, "auth_name": "ESRI", "auth_srid": 7}]);
    let parsed = parse(&synthetic).unwrap();
    assert_eq!(parsed.get(7).unwrap().auth_name, None);
    assert_eq!(parsed.get(9).unwrap().auth_srid, None);
    assert_eq!(parsed.get(11).unwrap().auth_srid, Some(7));
    assert!(parsed.get(1).is_none());
}
#[test]
fn catalog_integrity_schema_order_duplicates_and_absence_fail_closed() {
    assert_eq!(
        SridCatalog::from_json("", MANIFEST).unwrap_err(),
        CatalogError::Json
    );
    assert_eq!(
        SridCatalog::from_json(PAYLOAD, "").unwrap_err(),
        CatalogError::Json
    );
    let source: serde_json::Value = serde_json::from_str(PAYLOAD).unwrap();
    assert!(parse(&source).is_ok());
    let mut value = source.clone();
    value["rows"] = serde_json::json!([]);
    assert_eq!(parse(&value).unwrap_err(), CatalogError::Empty);
    value = source.clone();
    value["schema"][1]["nullable"] = false.into();
    assert_eq!(parse(&value).unwrap_err(), CatalogError::Schema);
    value = source.clone();
    value["rows"][1] = value["rows"][0].clone();
    assert_eq!(parse(&value).unwrap_err(), CatalogError::OrderOrDuplicate);
    value = source.clone();
    value["rows"].as_array_mut().unwrap().swap(0, 1);
    assert_eq!(parse(&value).unwrap_err(), CatalogError::OrderOrDuplicate);
    value = source.clone();
    value["rows"][0]
        .as_object_mut()
        .unwrap()
        .remove("auth_name");
    assert_eq!(parse(&value).unwrap_err(), CatalogError::Json);
    value = source.clone();
    value["rows"][0]["auth_srid"] = "7".into();
    assert_eq!(parse(&value).unwrap_err(), CatalogError::Json);
    assert_eq!(
        SridCatalog::from_json(&PAYLOAD.replace("EPSG", "WRONG"), MANIFEST).unwrap_err(),
        CatalogError::Integrity
    );
}
