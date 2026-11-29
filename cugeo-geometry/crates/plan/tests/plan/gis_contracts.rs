// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::common;
use common::*;
use cugeo_geometry_plan::{catalog::Operation, *};

fn unary_geometry_intent(operation: Operation) -> NormalizedPlan {
    NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![
            read(0, "zones", &[(0, 20), (1, 21)]),
            relation(
                1,
                RelationKind::Project {
                    input: RelationId(0),
                    expressions: vec![named(30, "result", 1)],
                },
            ),
        ],
        expressions: vec![reference(0, 20), call(1, operation.id(), &[0])],
        root: Root::Relation {
            relation: RelationId(1),
        },
    }
}

#[test]
fn geometry_window_values_are_missing_capabilities() {
    for data in [
        DataType::Geometry(GeometryType::planar([Family::Point])),
        DataType::Geography(GeometryType::planar([Family::Point])),
    ] {
        let mut declarations = schema(Shape::Relation);
        declarations.inputs[0].fields[0].value_type.data = data.clone();
        declarations.inputs[0].active_geometry = None;
        for function in [
            WindowFunction::Lag {
                expression: ExprId(0),
                offset: 1,
                default: None,
            },
            WindowFunction::Lead {
                expression: ExprId(0),
                offset: 1,
                default: None,
            },
            WindowFunction::FirstValue {
                expression: ExprId(0),
            },
            WindowFunction::LastValue {
                expression: ExprId(0),
            },
        ] {
            let intent = NormalizedPlan {
                schema_digest: plan_schema_digest(),
                relations: vec![
                    read(0, "points", &[(0, 10)]),
                    relation(
                        1,
                        RelationKind::Window {
                            input: RelationId(0),
                            partition: vec![],
                            order: vec![],
                            functions: vec![WindowExpr {
                                output: FieldId(20),
                                name: "value".into(),
                                function,
                                frame: WindowFrame::default(),
                            }],
                        },
                    ),
                ],
                expressions: vec![reference(0, 10)],
                root: Root::Relation {
                    relation: RelationId(1),
                },
            };
            assert_eq!(
                reject(&intent, &declarations),
                DiagnosticCode::UnsupportedOperation,
                "{data:?}"
            );
        }
    }
}

#[test]
fn overlay_invalid_operand_types_precede_axis_refusals() {
    for axes in [
        vec![Axes::XY],
        vec![Axes::XYZ],
        vec![Axes::XY, Axes::XYZ],
        vec![Axes::XYM],
        vec![Axes::XYZM],
    ] {
        for operation in [
            Operation::Difference,
            Operation::Union,
            Operation::SymDifference,
        ] {
            for reverse in [false, true] {
                let mut intent = unary_geometry_intent(operation);
                intent.expressions.push(reference(2, 21));
                intent.expressions[1] =
                    call(1, operation.id(), if reverse { &[2, 0] } else { &[0, 2] });
                let mut declarations = schema(Shape::Relation);
                geometry(&mut declarations, 1).axes = axes.iter().copied().collect();
                assert_eq!(
                    reject(&intent, &declarations),
                    DiagnosticCode::TypeMismatch,
                    "{operation:?} {axes:?} reverse={reverse}"
                );
            }
        }
    }
}

#[test]
fn overlay_non_xy_geometry_pairs_are_capability_refusals() {
    for axes in [Axes::XYZ, Axes::XYM, Axes::XYZM] {
        for operation in [
            Operation::Difference,
            Operation::Union,
            Operation::SymDifference,
        ] {
            let mut intent = unary_geometry_intent(operation);
            intent.expressions[1] = call(1, operation.id(), &[0, 0]);
            let mut declarations = schema(Shape::Relation);
            geometry(&mut declarations, 1).axes = [axes].into();
            assert_eq!(
                reject(&intent, &declarations),
                DiagnosticCode::UnsupportedConstruct,
                "{operation:?} {axes:?}"
            );
        }
    }
}

#[test]
fn xy_profile_results_accept_broader_declared_axes() {
    for operation in [
        Operation::Area,
        Operation::Length,
        Operation::Perimeter,
        Operation::ConvexHull,
    ] {
        let intent = unary_geometry_intent(operation);
        let mut declarations = schema(Shape::Relation);
        geometry(&mut declarations, 1).axes = Axes::all();
        let plan = bound(&intent, &declarations);
        let output = &plan.graph().result.fields[0].value_type;
        if operation == Operation::ConvexHull {
            let DataType::Geometry(result) = &output.data else {
                panic!("Geometry result")
            };
            assert_eq!(result.axes, [Axes::XY].into());
            assert_eq!(result.properties, geometry(&mut declarations, 1).properties);
        } else {
            assert_eq!(output.data, DataType::Float64);
        }
        assert_eq!(geometry(&mut declarations, 1).axes, Axes::all());
    }
}

#[test]
fn area_and_convex_hull_non_xy_axes_are_unsupported() {
    for operation in [Operation::Area, Operation::ConvexHull] {
        let intent = unary_geometry_intent(operation);
        for axes in [Axes::XYZ, Axes::XYM, Axes::XYZM] {
            let mut declarations = schema(Shape::Relation);
            geometry(&mut declarations, 1).axes = [axes].into();
            assert_eq!(
                reject(&intent, &declarations),
                DiagnosticCode::UnsupportedSemanticProperty,
                "{operation:?} {axes:?}"
            );
        }
        let declarations = schema(Shape::Relation);
        bound(&intent, &declarations);
    }
}

#[test]
fn area_and_convex_hull_non_geometry_operands_are_type_mismatches() {
    let declarations = schema(Shape::Relation);
    for operation in [Operation::Area, Operation::ConvexHull] {
        let mut intent = unary_geometry_intent(operation);
        intent.expressions[0] = reference(0, 21);
        assert_eq!(
            reject(&intent, &declarations),
            DiagnosticCode::TypeMismatch,
            "{operation:?} integer operand"
        );
    }
}

#[test]
fn spatial_catalog_is_distinct_versioned_and_preserves_operand_occurrences() {
    let schema = schema(Shape::Relation);
    for op in [Operation::Contains, Operation::Covers, Operation::CoveredBy] {
        let mut intent = joined(JoinKind::Left, false);
        intent.expressions[2] = call(2, op.id(), &[0, 1]);
        let plan = bound(&intent, &schema);
        let expression = plan
            .graph()
            .expressions
            .iter()
            .find(|e| matches!(e.kind,BoundExprKind::Call {operation,..} if operation==op))
            .unwrap();
        assert_eq!(expression.value_type, ValueType::boolean(true));
        assert!(matches!(
            expression.domain,
            EvaluationDomain::JoinPairs { .. }
        ));
        let mut reverse = intent.clone();
        reverse.expressions[2] = call(2, op.id(), &[1, 0]);
        assert!(!plan.semantically_equivalent(&bound(&reverse, &schema)));
        let mut old = plan.to_wire();
        old.catalog_digest = cugeo_geometry_plan::ContentDigest::of(&"changed catalog");
        assert!(matches!(
            restore(
                &old,
                &schema,
                &SemanticEnvironment::default(),
                &CompilerLimits::default()
            ),
            BindingOutcome::Invalid { .. }
        ));
    }
    assert_eq!(
        catalog::operations()
            .iter()
            .find(|c| c.operation == Operation::DWithin)
            .unwrap()
            .signatures,
        vec![
            "Geometry × Geometry × Float64 -> nullable Boolean",
            "Geography × Geography × Float64 -> nullable Boolean",
            "Geography × Geography × Float64 × Boolean -> nullable Boolean",
        ]
    );
}
#[test]
fn dwithin_float_signature_and_strict_three_operand_requirements() {
    let mut declaration = schema(Shape::Relation);
    if let DataType::Geometry(geom) = &mut declaration.inputs[1].fields[0].value_type.data {
        geom.properties[0].value = PropertyState::Unknown;
    }
    let mut intent = joined(JoinKind::Inner, false);
    intent.expressions.push(expression(
        3,
        ExprKind::Literal {
            value: Literal::Float64((-1.0_f64).to_bits()),
            value_type: ValueType::float64(false),
        },
    ));
    intent.expressions[2] = call(2, "spatial:dwithin", &[0, 1, 3]);
    let plan = bound(&intent, &declaration);
    let occurrence = plan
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
    let BoundExprKind::Call { arguments, .. } = &occurrence.kind else {
        unreachable!()
    };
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
    }
    // Negative distance remains legal intent with an operation-body obligation.
    // It cannot become a planner precondition because NULL skips the function.
    for value in [
        Literal::Null,
        Literal::Float64(f64::NAN.to_bits()),
        Literal::Float64(f64::INFINITY.to_bits()),
    ] {
        intent.expressions[3] = expression(
            3,
            ExprKind::Literal {
                value,
                value_type: ValueType::float64(true),
            },
        );
        bound(&intent, &declaration);
    }
    intent.expressions[3] = expression(
        3,
        ExprKind::Literal {
            value: Literal::Int64(1),
            value_type: ValueType::int64(false),
        },
    );
    assert_eq!(reject(&intent, &declaration), DiagnosticCode::TypeMismatch);
    intent.expressions[2] = call(2, "spatial:dwithin", &[0, 1]);
    intent.expressions.pop();
    assert_eq!(reject(&intent, &declaration), DiagnosticCode::TypeMismatch);
}

#[test]
fn distance_and_point_ordinates_have_distinct_nullable_error_contracts() {
    let contracts = catalog::operations();
    let distance = contracts
        .iter()
        .find(|contract| contract.operation == Operation::Distance)
        .unwrap();
    assert_eq!(
        distance.signatures,
        vec![
            "Geometry × Geometry -> nullable Float64",
            "Geography × Geography -> nullable Float64",
            "Geography × Geography × Boolean -> nullable Float64"
        ]
    );
    assert!(distance.empties.contains("NULL"));
    assert!(distance.errors.contains("mixed present SRIDs"));
    assert!(distance
        .algebra
        .iter()
        .any(|value| value.contains("DWithin")));
    for operation in [Operation::X, Operation::Y] {
        let contract = contracts
            .iter()
            .find(|contract| contract.operation == operation)
            .unwrap();
        assert_eq!(contract.signatures, vec!["Geometry -> nullable Float64"]);
        assert!(contract.empties.contains("NULL"));
        assert!(contract.errors.contains("non-Point"));
        assert!(contract.errors.contains("SRID identity is not inspected"));
    }

    let mut declarations = schema(Shape::Vector);
    for (input, srid) in declarations.inputs.iter_mut().zip([4326, 3857]) {
        let DataType::Geometry(geometry) = &mut input.fields[0].value_type.data else {
            unreachable!()
        };
        geometry.properties[0].value =
            PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Opaque {
                producer: "postgis:srid".into(),
                identity: srid.to_string(),
            })));
    }
    let mut intent = paired(PairPolicy::Positional);
    intent.expressions[2] = call(2, Operation::Distance.id(), &[0, 1]);
    let distance_plan = bound(&intent, &declarations);
    let occurrence = distance_plan
        .graph()
        .expressions
        .iter()
        .find(|expression| {
            matches!(
                expression.kind,
                BoundExprKind::Call {
                    operation: Operation::Distance,
                    ..
                }
            )
        })
        .unwrap();
    assert_eq!(occurrence.value_type, ValueType::float64(true));
    assert!(distance_plan.requirements().iter().any(|requirement| {
        requirement.occurrence == Some(occurrence.id)
            && requirement.kind == RequirementKind::CompatibleCrs
            && requirement.guard
                == Guard::OperandsNonNull {
                    operands: match &occurrence.kind {
                        BoundExprKind::Call { arguments, .. } => arguments.clone(),
                        _ => unreachable!(),
                    },
                }
    }));

    for operation in [Operation::X, Operation::Y] {
        let mut ordinate = paired(PairPolicy::Positional);
        ordinate.expressions[2] = call(2, operation.id(), &[0]);
        ordinate.expressions.remove(1);
        let plan = bound(&ordinate, &declarations);
        let occurrence = plan
            .graph()
            .expressions
            .iter()
            .find(|expression| {
                matches!(
                    expression.kind,
                    BoundExprKind::Call { operation: found, .. } if found == operation
                )
            })
            .unwrap();
        assert_eq!(occurrence.value_type, ValueType::float64(true));
        assert!(plan.requirements().iter().any(|requirement| {
            requirement.occurrence == Some(occurrence.id)
                && requirement.kind == RequirementKind::ProfileEvaluation
        }));
        assert!(!plan.requirements().iter().any(|requirement| {
            requirement.occurrence == Some(occurrence.id)
                && requirement.kind == RequirementKind::CompatibleCrs
        }));
    }

    // The SQL oracle resolves ST_X on the geometry type alone: a statically
    // non-Point family binds, and ProfileEvaluation guards the operation-body
    // error each present row raises.
    let mut polygonal = paired(PairPolicy::Positional);
    polygonal.expressions[2] = call(2, Operation::X.id(), &[1]);
    polygonal.expressions.remove(0);
    let plan = bound(&polygonal, &declarations);
    let occurrence = plan
        .graph()
        .expressions
        .iter()
        .find(|expression| {
            matches!(
                expression.kind,
                BoundExprKind::Call {
                    operation: Operation::X,
                    ..
                }
            )
        })
        .unwrap();
    let BoundExprKind::Call { arguments, .. } = &occurrence.kind else {
        unreachable!()
    };
    let DataType::Geometry(operand) = &plan.graph().expressions[arguments[0].0 as usize]
        .value_type
        .data
    else {
        unreachable!()
    };
    assert!(!operand.families.contains(&Family::Point));
    assert!(plan.requirements().iter().any(|requirement| {
        requirement.occurrence == Some(occurrence.id)
            && requirement.kind == RequirementKind::ProfileEvaluation
    }));
}
#[test]
fn float_bits_are_losslessly_cached_and_payload_type_checked() {
    for bits in [
        (-0.0_f64).to_bits(),
        f64::NAN.to_bits(),
        f64::INFINITY.to_bits(),
        f64::NEG_INFINITY.to_bits(),
        1,
    ] {
        let mut p = NormalizedPlan {
            schema_digest: cugeo_geometry_plan::plan_schema_digest(),
            relations: vec![
                relation(0, RelationKind::Unit),
                relation(
                    1,
                    RelationKind::Project {
                        input: RelationId(0),
                        expressions: vec![named(10, "float", 0)],
                    },
                ),
            ],
            expressions: vec![expression(
                0,
                ExprKind::Literal {
                    value: Literal::Float64(bits),
                    value_type: ValueType::float64(false),
                },
            )],
            root: Root::Relation {
                relation: RelationId(1),
            },
        };
        let s = SchemaSnapshot::default();
        let plan = bound(&p, &s);
        let bytes = serde_json::to_vec(&plan.to_wire()).unwrap();
        let BindingOutcome::Bound { plan: restored, .. } = restore_json(
            &bytes,
            &s,
            &SemanticEnvironment::default(),
            &CompilerLimits::default(),
        ) else {
            panic!("roundtrip")
        };
        assert_eq!(restored.graph(), plan.graph());
        p.expressions[0] = expression(
            0,
            ExprKind::Literal {
                value: Literal::Float64(bits),
                value_type: ValueType::int64(false),
            },
        );
        assert_eq!(reject(&p, &s), DiagnosticCode::TypeMismatch);
    }
}

#[test]
fn covers_keeps_its_empty_before_crs_check_inside_profile_evaluation() {
    for known_mismatch in [false, true] {
        let mut declarations = schema(Shape::Relation);
        for (input, srid) in declarations.inputs.iter_mut().zip([4326, 3857]) {
            let DataType::Geometry(geometry) = &mut input.fields[0].value_type.data else {
                unreachable!()
            };
            geometry.may_be_empty = true;
            geometry.properties[0].value = if known_mismatch {
                PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Opaque {
                    producer: "postgis:srid".into(),
                    identity: srid.to_string(),
                })))
            } else {
                PropertyState::Unknown
            };
        }
        for operation in [
            Operation::Intersects,
            Operation::Contains,
            Operation::Covers,
            Operation::CoveredBy,
        ] {
            for arguments in [[0, 1], [1, 0]] {
                let mut intent = joined(JoinKind::Left, false);
                intent.expressions[2] = call(2, operation.id(), &arguments);
                let plan = bound(&intent, &declarations);
                let occurrence = plan.graph().expressions.iter().find(|e| matches!(e.kind, BoundExprKind::Call {operation:op,..} if op==operation)).unwrap();
                let BoundExprKind::Call { arguments, .. } = &occurrence.kind else {
                    unreachable!()
                };
                let profile = plan
                    .requirements()
                    .iter()
                    .find(|r| r.kind == RequirementKind::ProfileEvaluation)
                    .unwrap();
                assert_eq!(profile.occurrence, Some(occurrence.id));
                assert_eq!(
                    profile.guard,
                    Guard::OperandsNonNull {
                        operands: arguments.clone()
                    }
                );
                assert_eq!(profile.error_phase, ErrorPhase::OperationBody);
                assert_eq!(profile.domain, occurrence.domain);
                assert_eq!(
                    plan.requirements()
                        .iter()
                        .any(|r| r.kind == RequirementKind::CompatibleCrs),
                    operation != Operation::Covers
                );
            }
        }
    }
    let contracts = catalog::operations();
    let covers = contracts
        .iter()
        .find(|c| c.operation == Operation::Covers)
        .unwrap();
    assert!(covers.empties.contains("before CRS"));
    assert!(covers.errors.contains("ProfileEvaluation"));
    assert!(contracts
        .iter()
        .find(|c| c.operation == Operation::CoveredBy)
        .unwrap()
        .empties
        .contains("CRS compatibility checks"));
}

/// Binary/per-value CRS has no local sort contract even though SQL orders it:
/// refusal is a missing capability (UnsupportedConstruct), not a type error.
#[test]
fn unordered_sort_keys_are_missing_capabilities() {
    let mut s = schema(Shape::Relation);
    s.inputs[0].fields.push(field(
        1,
        "row_crs",
        ValueType {
            data: DataType::Opaque {
                namespace: "crs".into(),
                name: "reference".into(),
                version: 1,
            },
            nullable: true,
        },
    ));
    s.inputs[0].fields.push(field(
        2,
        "wkb",
        ValueType {
            data: DataType::Binary,
            nullable: true,
        },
    ));
    let key = SortExpr {
        expression: ExprId(0),
        direction: SortDirection::Ascending,
        nulls: NullPlacement::Last,
    };
    let plan = |field: u32, window: bool| NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![
            read(0, "points", &[(0, 10), (1, 11), (2, 12)]),
            relation(
                1,
                if window {
                    RelationKind::Window {
                        input: RelationId(0),
                        partition: vec![],
                        order: vec![key],
                        functions: vec![WindowExpr {
                            output: FieldId(20),
                            name: "n".into(),
                            function: WindowFunction::RowNumber,
                            frame: WindowFrame::default(),
                        }],
                    }
                } else {
                    RelationKind::Sort {
                        input: RelationId(0),
                        keys: vec![key],
                    }
                },
            ),
        ],
        expressions: vec![reference(0, field)],
        root: Root::Relation {
            relation: RelationId(1),
        },
    };
    for window in [false, true] {
        bound(&plan(10, window), &s);
        assert_eq!(
            reject(&plan(12, window), &s),
            DiagnosticCode::UnsupportedConstruct
        );
    }
    property(
        &mut s,
        0,
        "spatial:crs",
        PropertyState::PerValue(FieldId(1)),
    );
    for window in [false, true] {
        assert_eq!(
            reject(&plan(10, window), &s),
            DiagnosticCode::UnsupportedConstruct
        );
    }
}

fn property_intent(operation: Operation) -> NormalizedPlan {
    let mut intent = paired(PairPolicy::Positional);
    if operation == Operation::Intersects {
        return intent;
    }
    intent.expressions[2] = call(2, operation.id(), &[0]);
    intent.expressions.remove(1);
    intent
}

#[test]
fn registered_property_interpretation_keeps_operation_applicability() {
    for (operation, consumed) in [
        (
            Operation::Intersects,
            vec![
                "spatial:crs",
                "spatial:axis",
                "spatial:storage",
                "spatial:units",
                "spatial:precision",
                "spatial:edges",
            ],
        ),
        (
            Operation::X,
            vec!["spatial:axis", "spatial:storage", "spatial:precision"],
        ),
        (
            Operation::Length,
            vec![
                "spatial:axis",
                "spatial:storage",
                "spatial:units",
                "spatial:precision",
                "spatial:edges",
            ],
        ),
    ] {
        let intent = property_intent(operation);
        let mut declarations = schema(Shape::Vector);
        if operation == Operation::Length {
            geometry(&mut declarations, 0).families = [Family::LineString].into();
        }
        let properties = geometry(&mut declarations.clone(), 0).properties.clone();
        for declaration in properties {
            for affects_meaning in [false, true] {
                let mut changed = declarations.clone();
                let property = geometry(&mut changed, 0)
                    .properties
                    .iter_mut()
                    .find(|p| p.id == declaration.id)
                    .unwrap();
                property.definition_digest =
                    cugeo_geometry_plan::ContentDigest::of(&"changed definition");
                property.affects_meaning = affects_meaning;
                if consumed.contains(&declaration.id.as_str()) {
                    assert_eq!(
                        reject(&intent, &changed),
                        DiagnosticCode::UnsupportedSemanticProperty,
                        "{operation:?} {}",
                        declaration.id
                    );
                } else {
                    bound(&intent, &changed);
                }
                let mut changed = declarations.clone();
                geometry(&mut changed, 0)
                    .properties
                    .retain(|p| p.id != declaration.id);
                if consumed.contains(&declaration.id.as_str()) {
                    let BindingOutcome::NeedsBindings {
                        missing,
                        diagnostics,
                    } = bind(
                        &intent,
                        &changed,
                        &SemanticEnvironment::default(),
                        &CompilerLimits::default(),
                    )
                    else {
                        panic!("missing interpretation declaration must request bindings");
                    };
                    assert!(!missing.is_empty());
                    assert_eq!(diagnostics[0].code, DiagnosticCode::MissingDeclaration);
                    assert!(diagnostics[0].detail.contains(&declaration.id));
                } else {
                    bound(&intent, &changed);
                }
                if declaration.id == "spatial:crs" {
                    continue;
                }
                for value in [
                    PropertyValue::Text("unsupported".into()),
                    PropertyValue::Integer(7),
                    PropertyValue::Float64(f64::NAN.to_bits()),
                ] {
                    let mut changed = declarations.clone();
                    let property = geometry(&mut changed, 0)
                        .properties
                        .iter_mut()
                        .find(|p| p.id == declaration.id)
                        .unwrap();
                    property.value = PropertyState::Uniform(Some(value));
                    property.affects_meaning = affects_meaning;
                    if consumed.contains(&declaration.id.as_str()) {
                        assert_eq!(
                            reject(&intent, &changed),
                            DiagnosticCode::UnsupportedSemanticProperty
                        );
                    } else {
                        bound(&intent, &changed);
                    }
                }
            }
        }
        for affects_meaning in [false, true] {
            let mut changed = declarations.clone();
            geometry(&mut changed, 0).properties.push(SemanticProperty {
                id: "extension:meaning".into(),
                definition_digest: cugeo_geometry_plan::ContentDigest::of(
                    &"custom property definition",
                ),
                value: PropertyState::Uniform(Some(PropertyValue::Opaque {
                    type_id: "external".into(),
                    payload: "opaque".into(),
                })),
                affects_meaning,
            });
            if affects_meaning {
                assert_eq!(
                    reject(&intent, &changed),
                    DiagnosticCode::UnsupportedSemanticProperty
                );
            } else {
                bound(&intent, &changed);
            }
        }
    }
    for operation in [
        Operation::IsEmpty,
        Operation::NPoints,
        Operation::GeometryType,
        Operation::StGeometryType,
    ] {
        let mut declarations = schema(Shape::Vector);
        geometry(&mut declarations, 0).properties = vec![SemanticProperty {
            id: "extension:meaning".into(),
            definition_digest: cugeo_geometry_plan::ContentDigest::of(
                &"custom property definition",
            ),
            value: PropertyState::Unknown,
            affects_meaning: true,
        }];
        bound(&property_intent(operation), &declarations);
    }
}

#[test]
fn registered_property_unresolved_requirements_preserve_order_and_demand() {
    // The canonical wire and restore contract in crates/plan/README.md
    // makes ordered requirements, occurrence domains, guards and error phases
    // observable through the complete derived graph.
    for (operation, expected) in [
        (
            Operation::Intersects,
            vec![
                "spatial:axis",
                "spatial:edges",
                "spatial:precision",
                "spatial:storage",
                "spatial:units",
            ],
        ),
        (
            Operation::X,
            vec!["spatial:axis", "spatial:storage", "spatial:precision"],
        ),
        (
            Operation::Length,
            vec![
                "spatial:axis",
                "spatial:storage",
                "spatial:units",
                "spatial:precision",
                "spatial:edges",
            ],
        ),
    ] {
        let intent = property_intent(operation);
        for state in [
            PropertyState::Uniform(None),
            PropertyState::Unknown,
            PropertyState::PerValue(FieldId(0)),
        ] {
            let mut declarations = schema(Shape::Vector);
            if operation == Operation::Length {
                geometry(&mut declarations, 0).families = [Family::LineString].into();
            }
            for input in 0..2 {
                for property in &mut geometry(&mut declarations, input).properties {
                    property.value = state.clone();
                }
            }
            let plan = bound(&intent, &declarations);
            let occurrence = plan
                .graph()
                .expressions
                .iter()
                .find(|e| e.origin == ExprId(2))
                .unwrap();
            let BoundExprKind::Call { arguments, .. } = &occurrence.kind else {
                panic!("call")
            };
            let interpretations: Vec<_> = plan
                .requirements()
                .iter()
                .filter_map(|r| {
                    if let RequirementKind::Interpretation { property } = &r.kind {
                        assert_eq!(r.occurrence, Some(occurrence.id));
                        assert_eq!(r.domain, occurrence.domain);
                        assert_eq!(
                            r.guard,
                            Guard::OperandsNonNull {
                                operands: arguments.clone()
                            }
                        );
                        assert_eq!(r.error_phase, ErrorPhase::OperationBody);
                        Some(property.as_str())
                    } else {
                        None
                    }
                })
                .collect();
            assert_eq!(interpretations, expected, "{operation:?} {state:?}");
        }
        let mut declarations = schema(Shape::Vector);
        if operation == Operation::Length {
            geometry(&mut declarations, 0).families = [Family::LineString].into();
        }
        for property in &mut geometry(&mut declarations, 0).properties {
            property.definition_digest =
                cugeo_geometry_plan::ContentDigest::of(&"changed definition");
        }
        let BindingOutcome::Invalid { diagnostics } = bind(
            &intent,
            &declarations,
            &SemanticEnvironment::default(),
            &CompilerLimits::default(),
        ) else {
            panic!("invalid versions")
        };
        assert_eq!(
            diagnostics[0].code,
            DiagnosticCode::UnsupportedSemanticProperty
        );
        assert!(matches!(
            diagnostics[0].subject,
            DiagnosticSubject::Occurrence(_)
        ));
        let first = if operation == Operation::Intersects {
            "spatial:crs"
        } else {
            "spatial:axis"
        };
        assert!(diagnostics[0].detail.contains(first));
    }
}

#[test]
fn registered_property_first_failure_follows_interpretation_order() {
    for (operation, properties) in [
        (
            Operation::Intersects,
            vec![
                "spatial:axis",
                "spatial:storage",
                "spatial:units",
                "spatial:precision",
                "spatial:edges",
            ],
        ),
        (
            Operation::X,
            vec!["spatial:axis", "spatial:storage", "spatial:precision"],
        ),
        (
            Operation::Length,
            vec![
                "spatial:axis",
                "spatial:storage",
                "spatial:units",
                "spatial:precision",
                "spatial:edges",
            ],
        ),
    ] {
        let intent = property_intent(operation);
        let mut declarations = schema(Shape::Vector);
        if operation == Operation::Length {
            geometry(&mut declarations, 0).families = [Family::LineString].into();
        }
        let control = bound(&intent, &declarations);
        let occurrence = control
            .graph()
            .expressions
            .iter()
            .find(|expression| expression.origin == ExprId(2))
            .unwrap()
            .id;
        for pair in properties.windows(2) {
            for reversed in [false, true] {
                for invalid_version in [false, true] {
                    let mut changed = declarations.clone();
                    let geometry = geometry(&mut changed, 0);
                    for property in &mut geometry.properties {
                        if pair.contains(&property.id.as_str()) {
                            if invalid_version {
                                property.definition_digest =
                                    cugeo_geometry_plan::ContentDigest::of(&"changed definition");
                            } else {
                                property.value = PropertyState::Uniform(Some(PropertyValue::Text(
                                    "unsupported".into(),
                                )));
                            }
                        }
                    }
                    if reversed {
                        geometry.properties.reverse();
                    }
                    let BindingOutcome::Invalid { diagnostics } = bind(
                        &intent,
                        &changed,
                        &SemanticEnvironment::default(),
                        &CompilerLimits::default(),
                    ) else {
                        panic!("invalid interpretation pair accepted: {operation:?} {pair:?}");
                    };
                    let diagnostic = diagnostics.first().unwrap();
                    assert_eq!(diagnostic.code, DiagnosticCode::UnsupportedSemanticProperty);
                    assert_eq!(
                        diagnostic.subject,
                        DiagnosticSubject::Occurrence(occurrence)
                    );
                    assert!(diagnostic.detail.contains(pair[0]), "{operation:?} {pair:?} reversed={reversed} invalid_version={invalid_version}: {diagnostic:?}");
                }
            }
        }
    }
}
