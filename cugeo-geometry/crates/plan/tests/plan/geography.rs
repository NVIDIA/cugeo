// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::common::*;
use cugeo_geometry_plan::{catalog::Operation, *};

fn point(srid: i32, axes: Axes, nullable: bool, geography: bool) -> ValueType {
    let mut ty = ValueType::geometry([Family::Point], nullable);
    let DataType::Geometry(mut g) = ty.data else {
        unreachable!()
    };
    g.axes = [axes].into();
    g.properties[0].value = if srid == 0 {
        PropertyState::Absent
    } else {
        PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Opaque {
            producer: "postgis:srid".into(),
            identity: srid.to_string(),
        })))
    };
    ty.data = if geography {
        DataType::Geography(g)
    } else {
        DataType::Geometry(g)
    };
    ty
}

fn query(types: Vec<ValueType>, operation: Operation) -> (NormalizedPlan, SchemaSnapshot) {
    let count = types.len() as u32;
    let mut schema = SchemaSnapshot::default();
    let mut expressions = vec![];
    for (i, ty) in types.into_iter().enumerate() {
        schema.parameters.insert(i.to_string(), ty);
        expressions.push(expression(
            i as u32,
            ExprKind::Parameter {
                name: i.to_string(),
            },
        ));
    }
    expressions.push(call(count, operation.id(), &(0..count).collect::<Vec<_>>()));
    (
        NormalizedPlan {
            schema_digest: plan_schema_digest(),
            relations: vec![
                relation(0, RelationKind::Unit),
                relation(
                    1,
                    RelationKind::Project {
                        input: RelationId(0),
                        expressions: vec![named(0, "answer", count)],
                    },
                ),
            ],
            expressions,
            root: Root::Relation {
                relation: RelationId(1),
            },
        },
        schema,
    )
}

#[test]
fn geography_construction_keeps_stored_shape_and_frozen_srid_rules() {
    // The frozen cast rows define labels independently of the binder.
    let rows: Vec<serde_json::Value> =
        include_str!("../../../../tests/fixtures/geography-point/base.jsonl")
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
    for (source, case) in [(0, "cast/0"), (4326, "cast/2"), (4269, "cast/11")] {
        let srid = rows.iter().find(|r| r["id"] == case).unwrap()["row"]["srid"]
            .as_i64()
            .unwrap() as i32;
        for axes in Axes::all() {
            for nullable in [false, true] {
                let (intent, schema) = query(
                    vec![point(source, axes, nullable, false)],
                    Operation::ToGeography,
                );
                let plan = bound(&intent, &schema);
                assert_eq!(
                    plan.graph().result.fields[0].value_type,
                    point(srid, axes, nullable, true)
                );
                assert!(plan.graph().expressions.iter().any(|e| matches!(
                    e.kind,
                    BoundExprKind::Call {
                        operation: Operation::ToGeography,
                        ..
                    }
                )));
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
    // Projected labels remain demanded body errors, including in guarded arms.
    let (intent, schema) = query(
        vec![point(3857, Axes::XY, true, false)],
        Operation::ToGeography,
    );
    bound(&intent, &schema);
}

#[test]
fn geography_distance_retains_mode_null_guards_and_exact_stored_srid_obligation() {
    for srid in [4326, 4269] {
        for mode in [
            None,
            Some(ValueType::boolean(false)),
            Some(ValueType::boolean(true)),
        ] {
            let mut args = vec![
                point(4326, Axes::XYZM, true, true),
                point(srid, Axes::XYM, false, true),
            ];
            args.extend(mode);
            let arity = args.len();
            let (intent, schema) = query(args, Operation::Distance);
            let plan = bound(&intent, &schema);
            assert_eq!(
                plan.graph().result.fields[0].value_type,
                ValueType::float64(true)
            );
            let distance = plan
                .graph()
                .expressions
                .iter()
                .find(|e| {
                    matches!(
                        e.kind,
                        BoundExprKind::Call {
                            operation: Operation::Distance,
                            ..
                        }
                    )
                })
                .unwrap();
            let BoundExprKind::Call {
                arguments,
                overload,
                ..
            } = &distance.kind
            else {
                unreachable!()
            };
            assert_eq!(
                overload,
                if arity == 3 {
                    "geography_geography_boolean"
                } else {
                    "geography_geography"
                }
            );
            assert!(plan
                .requirements()
                .iter()
                .any(|r| r.kind == RequirementKind::CompatibleCrs));
            for requirement in plan.requirements() {
                assert_eq!(
                    requirement.guard,
                    Guard::OperandsNonNull {
                        operands: arguments.clone()
                    }
                );
                assert_eq!(requirement.error_phase, ErrorPhase::OperationBody);
                assert_eq!(requirement.domain, distance.domain);
            }
        }
    }
}

#[test]
fn canonical_geography_overloads_do_not_reinterpret_geometry_or_wrong_modes() {
    let geometry = point(4326, Axes::XY, false, false);
    let geography = point(4326, Axes::XY, false, true);
    for types in [
        vec![geometry.clone(), geography.clone()],
        vec![
            geometry.clone(),
            geometry.clone(),
            ValueType::boolean(false),
        ],
        vec![geography.clone(), geography, ValueType::float64(false)],
    ] {
        let (intent, schema) = query(types, Operation::Distance);
        assert!(
            matches!(bind(&intent, &schema, &SemanticEnvironment::default(), &CompilerLimits::default()),
            BindingOutcome::Invalid { diagnostics } if diagnostics[0].code == DiagnosticCode::TypeMismatch)
        );
    }
    let (intent, schema) = query(vec![geometry.clone(), geometry], Operation::Distance);
    let plan = bound(&intent, &schema);
    assert!(plan.graph().expressions.iter().any(|e| matches!(&e.kind,
        BoundExprKind::Call { operation: Operation::Distance, overload, .. } if overload == "geometry_geometry")));
}

#[test]
fn geography_dwithin_binds_families_and_round_trips_strict_radius_and_mode() {
    for left in Family::all() {
        for right in Family::all() {
            for mode in [
                None,
                Some(ValueType::boolean(false)),
                Some(ValueType::boolean(true)),
            ] {
                let mut a = point(4326, Axes::XYZM, false, true);
                let mut b = point(4326, Axes::XYM, false, true);
                let DataType::Geography(shape) = &mut a.data else {
                    unreachable!()
                };
                shape.families = [left].into();
                let DataType::Geography(shape) = &mut b.data else {
                    unreachable!()
                };
                shape.families = [right].into();
                let mut types = vec![a, b, ValueType::float64(false)];
                types.extend(mode);
                let nullable = types.iter().any(|ty| ty.nullable);
                let (intent, schema) = query(types, Operation::DWithin);
                let plan = bound(&intent, &schema);
                assert_eq!(
                    plan.graph().result.fields[0].value_type,
                    ValueType::boolean(nullable)
                );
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
    for arity in [3, 4] {
        for nullable_operand in 0..arity {
            let mut types = vec![
                point(4326, Axes::XY, false, true),
                point(4269, Axes::XY, false, true),
                ValueType::float64(false),
            ];
            if arity == 4 {
                types.push(ValueType::boolean(false));
            }
            types[nullable_operand].nullable = true;
            let (intent, schema) = query(types, Operation::DWithin);
            let plan = bound(&intent, &schema);
            assert_eq!(
                plan.graph().result.fields[0].value_type,
                ValueType::boolean(true)
            );
            let predicate = plan
                .graph()
                .expressions
                .iter()
                .find(|e| {
                    matches!(
                        e.kind,
                        BoundExprKind::Call {
                            operation: Operation::DWithin,
                            ..
                        }
                    )
                })
                .unwrap();
            let BoundExprKind::Call {
                arguments,
                overload,
                ..
            } = &predicate.kind
            else {
                unreachable!()
            };
            assert_eq!(
                overload,
                if arity == 4 {
                    "geography_geography_float64_boolean"
                } else {
                    "geography_geography_float64"
                }
            );
            assert!(plan
                .requirements()
                .iter()
                .any(|r| r.kind == RequirementKind::CompatibleCrs));
            for requirement in plan.requirements() {
                assert_eq!(
                    requirement.guard,
                    Guard::OperandsNonNull {
                        operands: arguments.clone()
                    }
                );
                assert_eq!(requirement.error_phase, ErrorPhase::OperationBody);
                assert_eq!(requirement.domain, predicate.domain);
            }
        }
    }
}

#[test]
fn canonical_dwithin_requires_same_spatial_types_float64_radius_and_geography_mode() {
    let geometry = point(4326, Axes::XY, false, false);
    let geography = point(4326, Axes::XY, false, true);
    for types in [
        vec![
            geometry.clone(),
            geography.clone(),
            ValueType::float64(false),
        ],
        vec![
            geography.clone(),
            geometry.clone(),
            ValueType::float64(false),
        ],
        vec![
            geometry.clone(),
            geometry.clone(),
            ValueType::float64(false),
            ValueType::boolean(false),
        ],
        vec![
            geography.clone(),
            geography.clone(),
            ValueType::int64(false),
        ],
        vec![
            geography.clone(),
            geography.clone(),
            ValueType::float64(false),
            ValueType::float64(false),
        ],
    ] {
        let (intent, schema) = query(types, Operation::DWithin);
        assert!(
            matches!(bind(&intent, &schema, &SemanticEnvironment::default(), &CompilerLimits::default()),
            BindingOutcome::Invalid { diagnostics } if diagnostics[0].code == DiagnosticCode::TypeMismatch)
        );
    }
    let (intent, schema) = query(
        vec![geometry.clone(), geometry, ValueType::float64(false)],
        Operation::DWithin,
    );
    let plan = bound(&intent, &schema);
    assert!(plan.graph().expressions.iter().any(|e| matches!(&e.kind,
        BoundExprKind::Call { operation: Operation::DWithin, overload, .. } if overload == "geometry_geometry_float64")));
}

#[test]
fn geography_construction_does_not_reuse_unconverted_per_row_srid_metadata() {
    let mut ty = point(0, Axes::XY, true, false);
    let DataType::Geometry(g) = &mut ty.data else {
        unreachable!()
    };
    g.properties[0].value = PropertyState::PerValue(FieldId(1));
    let mut schema = SchemaSnapshot::default();
    schema.inputs.push(InputSchema {
        name: "points".into(),
        fields: vec![field(0, "g", ty), field(1, "srid", ValueType::int32(true))],
        shape: Shape::Relation,
        row_domain: "points".into(),
        active_geometry: Some(FieldId(0)),
        host: None,
    });
    let input = NormalizedPlan {
        schema_digest: plan_schema_digest(),
        relations: vec![
            read(0, "points", &[(0, 10), (1, 11)]),
            relation(
                1,
                RelationKind::Project {
                    input: RelationId(0),
                    expressions: vec![named(20, "g", 1)],
                },
            ),
        ],
        expressions: vec![reference(0, 10), call(1, Operation::ToGeography.id(), &[0])],
        root: Root::Relation {
            relation: RelationId(1),
        },
    };
    let plan = bound(&input, &schema);
    let DataType::Geography(g) = &plan.graph().result.fields[0].value_type.data else {
        panic!("geography")
    };
    assert_eq!(
        g.properties
            .iter()
            .find(|p| p.id == "spatial:crs")
            .unwrap()
            .value,
        PropertyState::Unknown
    );
}
