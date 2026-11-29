// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::common::*;
use cugeo_geometry_plan::*;

fn literal(id: u32, value: Literal, value_type: ValueType) -> Expression {
    expression(id, ExprKind::Literal { value, value_type })
}

fn labeling(geometry: Expression, srid: Literal) -> NormalizedPlan {
    let nullable = srid == Literal::Null;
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
            geometry,
            literal(1, srid, ValueType::int32(nullable)),
            call(2, "spatial:set_srid", &[0, 1]),
        ],
        root: Root::Relation {
            relation: RelationId(1),
        },
    }
}

fn crs(srid: i64) -> PropertyState {
    if srid == 0 {
        PropertyState::Absent
    } else {
        PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Opaque {
            producer: "postgis:srid".into(),
            identity: srid.to_string(),
        })))
    }
}

fn operations(plan: &CanonicalPlan) -> Vec<catalog::Operation> {
    plan.graph()
        .expressions
        .iter()
        .filter_map(|expression| match &expression.kind {
            BoundExprKind::Call { operation, .. } => Some(*operation),
            _ => None,
        })
        .collect()
}

fn checked(intent: &NormalizedPlan, schema: &SchemaSnapshot) -> CanonicalPlan {
    let plan = bound(intent, schema);
    let restore = |wire: &CachedPlan| {
        cugeo_geometry_plan::restore(
            wire,
            schema,
            &SemanticEnvironment::default(),
            &CompilerLimits::default(),
        )
    };
    let BindingOutcome::Bound { plan: restored, .. } = restore(&plan.to_wire()) else {
        panic!("bound cache must restore")
    };
    assert_eq!(restored.graph(), plan.graph());
    let mut wire = plan.to_wire();
    wire.graph.result.fields[0].value_type.nullable ^= true;
    assert!(
        matches!(restore(&wire), BindingOutcome::Invalid { diagnostics }
        if diagnostics[0].code == DiagnosticCode::CachedPlanMismatch)
    );
    wire = plan.to_wire();
    wire.catalog_digest = cugeo_geometry_plan::ContentDigest::of(&"changed catalog");
    assert!(
        matches!(restore(&wire), BindingOutcome::Invalid { diagnostics }
        if diagnostics[0].code == DiagnosticCode::UnsupportedVersion)
    );
    plan
}

#[test]
fn binary_decode_labels_match_retained_srid_facts_and_keep_explicit_zero() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/srid-label/manifest.json"
    ))
    .unwrap();
    for (name, label) in [
        ("encoded_override_zero", 0),
        ("encoded_override_3857", 3857),
        ("set_point_epsg_4326", 4326),
    ] {
        let expected = fixture["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|case| case["name"] == name)
            .unwrap()["answer"]["srid"]
            .as_i64()
            .unwrap();
        for nullable in [false, true] {
            let mut schema = SchemaSnapshot::default();
            schema
                .parameters
                .insert("bytes".into(), ValueType::binary(nullable));
            let mut intent = NormalizedPlan {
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
                    expression(
                        0,
                        ExprKind::Parameter {
                            name: "bytes".into(),
                        },
                    ),
                    literal(1, Literal::Int32(label), ValueType::int32(false)),
                    call(2, "spatial:geom_from_wkb", &[0, 1]),
                ],
                root: Root::Relation {
                    relation: RelationId(1),
                },
            };
            let plan = checked(&intent, &schema);
            let result = &plan.graph().result.fields[0].value_type;
            assert_eq!(result.nullable, nullable);
            let DataType::Geometry(geometry) = &result.data else {
                panic!("geometry")
            };
            assert_eq!(
                geometry
                    .properties
                    .iter()
                    .find(|p| p.id == "spatial:crs")
                    .unwrap()
                    .value,
                crs(expected)
            );
            let policy = plan
                .graph()
                .expressions
                .iter()
                .find_map(|e| functions::wkb_decode(e, &plan.graph().expressions))
                .unwrap()
                .1;
            assert_eq!(policy, functions::WkbDecodePolicy::Explicit { srid: label });
            if label == 0 {
                intent.expressions[2] = call(2, "spatial:geom_from_wkb", &[0]);
                intent.expressions.remove(1);
                let unary = checked(&intent, &schema);
                assert_eq!(
                    unary.graph().result.fields[0].value_type,
                    ValueType {
                        data: DataType::Geometry(
                            GeometryType::planar(Family::all()).with_crs(PropertyState::Unknown),
                        ),
                        nullable,
                    }
                );
                assert_ne!(unary.graph(), plan.graph());
            }
        }
    }
}

#[test]
fn srid_label_matches_pinned_point_empty_z_m_and_null_controls() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/srid-label/manifest.json"
    ))
    .unwrap();
    let cases: Vec<_> = fixture["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["sql"].as_str().unwrap().starts_with("ST_SetSRID("))
        .collect();
    assert!(!cases.is_empty(), "captured SRID labels must be compared");
    for case in cases {
        let sql = case["sql"].as_str().unwrap();
        let srid = sql.rsplit_once(", ").unwrap().1.trim_end_matches(')');
        let srid = if srid == "NULL::int4" {
            Literal::Null
        } else {
            Literal::Int32(srid.parse::<i32>().expect("captured int4 label"))
        };
        let axis = if sql.contains("POINT Z") {
            Axes::XYZ
        } else if sql.contains("POINT M") {
            Axes::XYM
        } else {
            Axes::XY
        };
        let null_geometry = sql.contains("NULL::geometry");
        for (nullable, label_nullable) in
            [(false, false), (false, true), (true, false), (true, true)]
        {
            let mut ty = geometry_wkt_literal_type("POINT(1 2)").unwrap();
            let DataType::Geometry(g) = &mut ty.data else {
                unreachable!()
            };
            g.axes = [axis].into();
            g.may_be_empty = sql.contains("EMPTY");
            ty.nullable = nullable || null_geometry;
            let operand = if null_geometry {
                literal(0, Literal::Null, ty.clone())
            } else if axis == Axes::XY && !g.may_be_empty && !nullable {
                literal(
                    0,
                    Literal::GeometryWkt {
                        text: "POINT(1 2)".into(),
                    },
                    geometry_wkt_literal_type("POINT(1 2)").unwrap(),
                )
            } else {
                expression(0, ExprKind::Parameter { name: "g".into() })
            };
            let mut schema = SchemaSnapshot::default();
            schema.parameters.insert("g".into(), ty.clone());
            let mut intent = labeling(operand, srid.clone());
            let ExprKind::Literal {
                value_type: label_type,
                ..
            } = &mut intent.expressions[1].kind
            else {
                unreachable!()
            };
            label_type.nullable |= label_nullable;
            let label_type = label_type.clone();
            let plan = checked(&intent, &schema);
            let result = &plan.graph().result.fields[0].value_type;
            let mut expected = ty;
            let DataType::Geometry(g) = &mut expected.data else {
                unreachable!()
            };
            g.properties
                .iter_mut()
                .find(|p| p.id == "spatial:crs")
                .unwrap()
                .value = crs(case["answer"]["srid"].as_i64().unwrap_or_else(|| {
                assert!(case["answer"]["srid"].is_null());
                if null_geometry {
                    let Literal::Int32(label) = srid else {
                        panic!("captured NULL geometry label")
                    };
                    assert!((1..=999999).contains(&label));
                    i64::from(label)
                } else {
                    assert_eq!(srid, Literal::Null);
                    0
                }
            }));
            expected.nullable |= label_type.nullable;
            assert_eq!(
                functions::set_srid_signature(&[&schema.parameters["g"], &label_type], &srid)
                    .unwrap()
                    .1,
                expected,
                "shared inference: {sql}"
            );
            if !nullable
                && !null_geometry
                && axis == Axes::XY
                && !sql.contains("EMPTY")
                && case["answer"]["srid"].as_i64() == Some(0)
            {
                expected.nullable = false;
            }
            assert_eq!(result, &expected, "{sql}");
            if case["answer"]["srid"].as_i64().is_some_and(|s| s != 0) {
                assert!(
                    operations(&plan).contains(&catalog::Operation::SetSrid),
                    "{sql}"
                );
            }
            for expression in &plan.graph().expressions {
                if let BoundExprKind::Literal {
                    value: Literal::GeometryWkt { text },
                } = &expression.kind
                {
                    assert_eq!(text, "POINT(1 2)", "coordinates: {sql}");
                }
            }
            if null_geometry || srid == Literal::Null && !nullable && axis == Axes::XY {
                assert!(
                    plan.graph().expressions.iter().any(|e| matches!(
                        e.kind,
                        BoundExprKind::Literal {
                            value: Literal::Null
                        }
                    )),
                    "{sql}"
                );
                assert!(
                    !operations(&plan).contains(&catalog::Operation::SetSrid),
                    "{sql}"
                );
            }
        }
    }
}

#[test]
fn srid_label_nested_column_computed_and_null_preserve_type() {
    for kind in ["column", "computed", "literal", "null"] {
        let mut ty = geometry_wkt_literal_type("POINT(1 2)").unwrap();
        ty.nullable = kind == "null";
        if kind == "column" {
            ty = ValueType::geometry([Family::Polygon, Family::MultiPolygon], true);
        }
        let operand = if kind == "literal" {
            literal(
                0,
                Literal::GeometryWkt {
                    text: "POINT(1 2)".into(),
                },
                geometry_wkt_literal_type("POINT(1 2)").unwrap(),
            )
        } else if kind == "null" {
            literal(0, Literal::Null, ty.clone())
        } else {
            expression(0, ExprKind::Parameter { name: "g".into() })
        };
        let mut schema = SchemaSnapshot::default();
        schema.parameters.insert("g".into(), ty.clone());
        for outer in [Literal::Int32(0), Literal::Int32(123456), Literal::Null] {
            let mut intent = labeling(operand.clone(), Literal::Int32(4326));
            if kind == "column" {
                schema.inputs = vec![InputSchema {
                    name: "input".into(),
                    fields: vec![field(0, "g", ty.clone())],
                    shape: Shape::Relation,
                    row_domain: "rows".into(),
                    active_geometry: None,
                    host: None,
                }];
                intent.relations[0] = read(0, "input", &[(0, 10)]);
                intent.expressions[0] = reference(0, 10);
            }
            if kind == "computed" {
                intent.expressions[0] = call(0, "spatial:make_point", &[8, 9]);
                schema
                    .parameters
                    .insert("x".into(), ValueType::float64(false));
                intent.expressions.extend([
                    expression(8, ExprKind::Parameter { name: "x".into() }),
                    literal(
                        9,
                        Literal::Float64(2.0f64.to_bits()),
                        ValueType::float64(false),
                    ),
                ]);
            }
            intent.expressions.extend([
                literal(3, outer.clone(), ValueType::int32(outer == Literal::Null)),
                call(4, "spatial:set_srid", &[2, 3]),
            ]);
            let RelationKind::Project { expressions, .. } = &mut intent.relations[1].kind else {
                unreachable!()
            };
            expressions[0].expression = ExprId(4);
            let plan = checked(&intent, &schema);
            let mut expected = if kind == "computed" {
                ValueType::geometry([Family::Point], false)
            } else {
                ty.clone()
            };
            let DataType::Geometry(g) = &mut expected.data else {
                unreachable!()
            };
            g.properties
                .iter_mut()
                .find(|p| p.id == "spatial:crs")
                .unwrap()
                .value = crs(if outer == Literal::Int32(123456) {
                123456
            } else {
                0
            });
            expected.nullable |= outer == Literal::Null;
            assert_eq!(plan.graph().result.fields[0].value_type, expected);
            if kind == "computed" {
                assert!(operations(&plan).contains(&catalog::Operation::MakePoint));
                assert!(operations(&plan).contains(&catalog::Operation::SetSrid));
            }
        }
    }
}

#[test]
fn srid_label_guards_and_literal_representation_remain_strict() {
    let wkt = || {
        literal(
            0,
            Literal::GeometryWkt {
                text: "POINT(1 2)".into(),
            },
            geometry_wkt_literal_type("POINT(1 2)").unwrap(),
        )
    };
    for other_srid in [0, 4326] {
        let mut intent = labeling(wkt(), Literal::Int32(4326));
        let mut other = wkt();
        other.id = ExprId(3);
        intent.expressions.extend([
            other,
            literal(4, Literal::Int32(other_srid), ValueType::int32(false)),
            call(5, "spatial:set_srid", &[3, 4]),
            call(6, "spatial:intersects", &[2, 5]),
            literal(7, Literal::Boolean(false), ValueType::boolean(false)),
            call(8, "core:and", &[7, 6]),
        ]);
        let RelationKind::Project { expressions, .. } = &mut intent.relations[1].kind else {
            unreachable!()
        };
        expressions[0].expression = ExprId(8);
        let plan = checked(&intent, &SchemaSnapshot::default());
        assert!(operations(&plan).contains(&catalog::Operation::And));
        let requirements = &plan.graph().requirements;
        assert!(requirements
            .iter()
            .any(|r| r.kind == RequirementKind::ProfileEvaluation));
        assert_eq!(
            requirements
                .iter()
                .any(|r| r.kind == RequirementKind::CompatibleCrs),
            other_srid == 0
        );
        for requirement in requirements {
            assert_eq!(requirement.error_phase, ErrorPhase::OperationBody);
            let predicate = plan
                .graph()
                .expressions
                .iter()
                .find(|e| {
                    matches!(
                        e.kind,
                        BoundExprKind::Call {
                            operation: catalog::Operation::Intersects,
                            ..
                        }
                    )
                })
                .unwrap();
            let BoundExprKind::Call { arguments, .. } = &predicate.kind else {
                unreachable!()
            };
            assert_eq!(requirement.occurrence, Some(predicate.id));
            assert_eq!(
                requirement.guard,
                Guard::OperandsNonNull {
                    operands: arguments.clone()
                }
            );
            assert_eq!(requirement.domain, predicate.domain);
        }
    }
    let mut intent = labeling(wkt(), Literal::Int32(4326));
    let ExprKind::Literal { value_type, .. } = &mut intent.expressions[0].kind else {
        unreachable!()
    };
    let DataType::Geometry(g) = &mut value_type.data else {
        unreachable!()
    };
    g.properties
        .iter_mut()
        .find(|p| p.id == "spatial:crs")
        .unwrap()
        .value = crs(4326);
    assert_eq!(
        reject(&intent, &SchemaSnapshot::default()),
        DiagnosticCode::TypeMismatch
    );
    intent.expressions[0] = literal(0, Literal::Int32(42), ValueType::int32(false));
    assert_eq!(
        reject(&intent, &SchemaSnapshot::default()),
        DiagnosticCode::TypeMismatch
    );
    intent.expressions[0] = wkt();
    intent.expressions[1] = expression(1, ExprKind::Parameter { name: "s".into() });
    let mut schema = SchemaSnapshot::default();
    schema
        .parameters
        .insert("s".into(), ValueType::int32(false));
    assert_eq!(reject(&intent, &schema), DiagnosticCode::TypeMismatch);
}
