// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

fn schema() -> SchemaSnapshot {
    SchemaSnapshot {
        version: "inspection-declarations".into(),
        inputs: [
            ("left", Family::Polygon, true),
            ("right", Family::Point, false),
        ]
        .into_iter()
        .map(|(name, family, nullable)| InputSchema {
            name: name.into(),
            fields: vec![Field {
                id: FieldId(71),
                name: "geometry".into(),
                value_type: ValueType::geometry([family], nullable),
            }],
            shape: Shape::Relation,
            row_domain: format!("{name}-rows"),
            active_geometry: Some(FieldId(71)),
            host: None,
        })
        .collect(),
        ..Default::default()
    }
}

fn relation(id: u32, kind: RelationKind) -> Relation {
    Relation {
        literal_boundary: false,
        id: RelationId(id),
        kind,
        presentation: Presentation::default(),
    }
}
fn read(id: u32, input: &str, output: u32) -> Relation {
    relation(
        id,
        RelationKind::Read {
            input: input.into(),
            fields: vec![ReadField {
                source: FieldId(71),
                output: FieldId(output),
            }],
        },
    )
}
fn expression(id: u32, kind: ExprKind) -> Expression {
    Expression {
        id: ExprId(id),
        kind,
        presentation: Presentation::default(),
    }
}
fn field(id: u32, output: u32) -> Expression {
    expression(
        id,
        ExprKind::Field {
            reference: FieldRef::Id {
                field: FieldId(output),
            },
        },
    )
}
fn call(id: u32, operation: Operation, arguments: &[u32]) -> Expression {
    expression(
        id,
        ExprKind::Call {
            operation: operation.id().into(),
            arguments: arguments.iter().copied().map(ExprId).collect(),
        },
    )
}
fn project(id: u32, input: u32, columns: &[(u32, &str, u32)]) -> Relation {
    relation(
        id,
        RelationKind::Project {
            input: RelationId(input),
            expressions: columns
                .iter()
                .map(|(output, name, expression)| NamedExpr {
                    output: FieldId(*output),
                    name: (*name).into(),
                    expression: ExprId(*expression),
                })
                .collect(),
        },
    )
}
fn intent(relations: Vec<Relation>, expressions: Vec<Expression>, root: u32) -> NormalizedPlan {
    NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations,
        expressions,
        root: Root::Relation {
            relation: RelationId(root),
        },
    }
}
fn presentation() -> Presentation {
    Presentation {
        alias: Some("measured".into()),
        source: Some(Source {
            adapter: "host".into(),
            location: Location::Byte(17),
        }),
        annotations: [("label".into(), "geometry".into())].into(),
    }
}
fn same_outcome(actual: BindingOutcome, expected: BindingOutcome) {
    match (actual, expected) {
        (BindingOutcome::Bound { plan: a, .. }, BindingOutcome::Bound { plan: e, .. }) => {
            assert_eq!(a.to_wire(), e.to_wire());
        }
        (
            BindingOutcome::Invalid { diagnostics: a },
            BindingOutcome::Invalid { diagnostics: e },
        ) => {
            assert!(!e.is_empty());
            assert_eq!(a, e);
        }
        (
            BindingOutcome::NeedsBindings {
                missing: a,
                diagnostics: ad,
            },
            BindingOutcome::NeedsBindings {
                missing: e,
                diagnostics: ed,
            },
        ) => {
            assert!(!e.is_empty());
            assert_eq!(a, e);
            assert_eq!(ad, ed);
        }
        (a, e) => panic!("inspection: {a:#?}\nisolated canonical binding: {e:#?}"),
    }
}
fn assert_invalid(outcome: &BindingOutcome, code: DiagnosticCode) {
    let BindingOutcome::Invalid { diagnostics } = outcome else {
        panic!("{outcome:#?}")
    };
    assert_eq!(diagnostics[0].code, code);
}

#[test]
fn scalar_facts_keep_literal_context_scope_ownership_and_failure_isolation() {
    let schema = schema();
    let env = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut builder = EngineBuilder::new(&schema, &env, &limits);
    let left = builder.read("left").unwrap();
    let mut types = builder
        .scalar_types(&left)
        .unwrap()
        .unwrap_or_else(|o| panic!("{o:?}"));
    let field = builder
        .field(&builder.output_field(&left, 0).unwrap())
        .unwrap();
    let area = builder.call(Operation::Area, &[&field]).unwrap();
    let null = builder
        .literal(&Literal::Null, &ValueType::float64(true))
        .unwrap();
    let absent = builder.call(Operation::IsNull, &[&area]).unwrap();
    for (expression, expected) in [
        (&area, ValueType::float64(true)),
        (&null, ValueType::float64(true)),
        (&absent, ValueType::boolean(false)),
    ] {
        assert_eq!(
            builder
                .expression_type(expression, &mut types)
                .unwrap()
                .unwrap(),
            expected
        );
    }
    let missing = builder.parameter("missing").unwrap();
    builder.expressions[missing.id.0 as usize].presentation = presentation();
    let diagnostic = builder
        .expression_type(&missing, &mut types)
        .unwrap()
        .unwrap_err();
    assert_eq!(diagnostic.code, DiagnosticCode::MissingDeclaration);
    assert_eq!(diagnostic.source, presentation().source);
    assert_eq!(
        builder.expression_type(&area, &mut types).unwrap().unwrap(),
        ValueType::float64(true)
    );
    let right = builder.read("right").unwrap();
    let foreign_scope = builder
        .field(&builder.output_field(&right, 0).unwrap())
        .unwrap();
    assert_eq!(
        builder
            .expression_type(&foreign_scope, &mut types)
            .unwrap()
            .unwrap_err()
            .code,
        DiagnosticCode::InvalidScope
    );
    let mut other = EngineBuilder::new(&schema, &env, &limits);
    assert_eq!(
        other.expression_type(&area, &mut types).unwrap_err(),
        EngineError::ForeignHandle
    );
    let other_root = other.unit().unwrap();
    let mut other_types = other
        .scalar_types(&other_root)
        .unwrap()
        .unwrap_or_else(|o| panic!("{o:?}"));
    assert_eq!(
        builder
            .expression_type(&area, &mut other_types)
            .unwrap_err(),
        EngineError::ForeignHandle
    );
    let fresh = builder
        .literal(&Literal::Boolean(true), &ValueType::boolean(false))
        .unwrap();
    assert_eq!(
        builder
            .expression_type(&fresh, &mut types)
            .unwrap()
            .unwrap(),
        ValueType::boolean(false)
    );
    let root = builder
        .project(&left, &[("area", &area), ("absent", &absent)])
        .unwrap();
    let BindingOutcome::Bound { plan, .. } = builder.inspect(&root).unwrap() else {
        panic!("valid root after metadata failure")
    };
    assert_eq!(
        plan.graph()
            .result
            .fields
            .iter()
            .map(|f| f.value_type.clone())
            .collect::<Vec<_>>(),
        [ValueType::float64(true), ValueType::boolean(false)]
    );
}

#[test]
fn independent_sparse_roots_keep_nested_demand_and_ignore_unused_expressions() {
    let schema = schema();
    let env = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut b = EngineBuilder::new(&schema, &env, &limits);
    let left = b.read("left").unwrap();
    let lg = b
        .field(&b.source_field(&left, FieldId(71)).unwrap())
        .unwrap();
    let right = b.read("right").unwrap();
    let unused = b.parameter("unrelated-missing").unwrap();
    let area = b.call(Operation::Area, &[&lg]).unwrap();
    let rg = b
        .field(&b.source_field(&right, FieldId(71)).unwrap())
        .unwrap();
    let null = b.call(Operation::IsNull, &[&area]).unwrap();
    let _unused_invalid = b.call(Operation::Area, &[&unused, &unused]).unwrap();
    let lp = b
        .project(&left, &[("area", &area), ("absent", &null)])
        .unwrap();
    let rp = b.project(&right, &[("kept", &rg)]).unwrap();
    let root = b.limit(&lp, 3).unwrap();
    b.expressions[2].presentation = presentation();
    b.relations[2].presentation = presentation();

    let mut measured = call(2, Operation::Area, &[0]);
    measured.presentation = presentation();
    let mut projected = project(2, 0, &[(2, "area", 2), (3, "absent", 4)]);
    projected.presentation = presentation();
    let isolated = intent(
        vec![
            read(0, "left", 0),
            projected,
            relation(
                4,
                RelationKind::Limit {
                    input: RelationId(2),
                    count: 3,
                },
            ),
        ],
        vec![field(0, 0), measured, call(4, Operation::IsNull, &[2])],
        4,
    );
    let expected = cugeo_geometry_plan::bind(&isolated, &schema, &env, &limits);
    assert!(matches!(expected, BindingOutcome::Bound { .. }));
    same_outcome(b.inspect(&root).unwrap(), expected);
    let isolated = intent(
        vec![read(1, "right", 1), project(3, 1, &[(4, "kept", 3)])],
        vec![field(3, 1)],
        3,
    );
    let expected = cugeo_geometry_plan::bind(&isolated, &schema, &env, &limits);
    assert!(matches!(expected, BindingOutcome::Bound { .. }));
    same_outcome(b.inspect(&rp).unwrap(), expected);
}

#[test]
fn inspections_leave_handles_live_for_multi_input_inspection_and_complete_bind() {
    let schema = schema();
    let env = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut b = EngineBuilder::new(&schema, &env, &limits);
    let left = b.read("left").unwrap();
    let right = b.read("right").unwrap();
    for (root, isolated) in [
        (&left, intent(vec![read(0, "left", 0)], vec![], 0)),
        (&right, intent(vec![read(1, "right", 1)], vec![], 1)),
    ] {
        same_outcome(
            b.inspect(root).unwrap(),
            cugeo_geometry_plan::bind(&isolated, &schema, &env, &limits),
        );
    }
    let lg = b
        .field(&b.source_field(&left, FieldId(71)).unwrap())
        .unwrap();
    let rg = b
        .field(&b.source_field(&right, FieldId(71)).unwrap())
        .unwrap();
    let condition = b.call(Operation::Intersects, &[&lg, &rg]).unwrap();
    let join = b.join(&left, &right, EngineJoin::Left, &condition).unwrap();
    let join_intent = intent(
        vec![
            read(0, "left", 0),
            read(1, "right", 1),
            relation(
                2,
                RelationKind::Join {
                    left: RelationId(0),
                    right: RelationId(1),
                    join: JoinKind::Left,
                    condition: ExprId(2),
                },
            ),
        ],
        vec![
            field(0, 0),
            field(1, 1),
            call(2, Operation::Intersects, &[0, 1]),
        ],
        2,
    );
    let expected = cugeo_geometry_plan::bind(&join_intent, &schema, &env, &limits);
    let BindingOutcome::Bound { plan, .. } = &expected else {
        panic!("{expected:#?}")
    };
    assert!(!plan.requirements().is_empty());
    same_outcome(b.inspect(&join).unwrap(), expected);
    let right_output = b.field(&b.output_field(&join, 1).unwrap()).unwrap();
    let root = b
        .project(&join, &[("nullable-right", &right_output)])
        .unwrap();
    let mut isolated = join_intent;
    isolated
        .relations
        .push(project(3, 2, &[(2, "nullable-right", 3)]));
    isolated.expressions.push(field(3, 1));
    isolated.root = Root::Relation {
        relation: RelationId(3),
    };
    let expected = cugeo_geometry_plan::bind(&isolated, &schema, &env, &limits);
    let BindingOutcome::Bound { plan, .. } = &expected else {
        panic!("{expected:#?}")
    };
    assert!(plan.graph().result.fields[0].value_type.nullable);
    same_outcome(b.inspect(&root).unwrap(), expected.clone());
    same_outcome(b.bind(&root).unwrap(), expected);
}

#[test]
fn reachable_cross_domain_field_is_invalid_without_importing_its_relation() {
    let schema = schema();
    let env = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut b = EngineBuilder::new(&schema, &env, &limits);
    let left = b.read("left").unwrap();
    let right = b.read("right").unwrap();
    let foreign_domain = b
        .field(&b.source_field(&right, FieldId(71)).unwrap())
        .unwrap();
    let root = b.project(&left, &[("outside", &foreign_domain)]).unwrap();
    b.expressions[0].presentation = presentation();
    let mut outside = field(0, 1);
    outside.presentation = presentation();
    let isolated = intent(
        vec![read(0, "left", 0), project(2, 0, &[(2, "outside", 0)])],
        vec![outside],
        2,
    );
    let expected = cugeo_geometry_plan::bind(&isolated, &schema, &env, &limits);
    assert_invalid(&expected, DiagnosticCode::InvalidScope);
    same_outcome(b.inspect(&root).unwrap(), expected);
    same_outcome(
        b.inspect(&right).unwrap(),
        cugeo_geometry_plan::bind(
            &intent(vec![read(1, "right", 1)], vec![], 1),
            &schema,
            &env,
            &limits,
        ),
    );
}

#[test]
fn reachable_invalid_and_missing_bindings_keep_complete_diagnostics() {
    let schema = schema();
    let env = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    for missing in [false, true] {
        let mut b = EngineBuilder::new(&schema, &env, &limits);
        let _unrelated = b.read("right").unwrap();
        let unit = b.unit().unwrap();
        let value = if missing {
            b.parameter("threshold").unwrap()
        } else {
            b.call(Operation::Area, &[]).unwrap()
        };
        b.expressions[0].presentation = presentation();
        let root = b.project(&unit, &[("value", &value)]).unwrap();
        let mut value = if missing {
            expression(
                0,
                ExprKind::Parameter {
                    name: "threshold".into(),
                },
            )
        } else {
            call(0, Operation::Area, &[])
        };
        value.presentation = presentation();
        let isolated = intent(
            vec![
                relation(1, RelationKind::Unit),
                project(2, 1, &[(1, "value", 0)]),
            ],
            vec![value],
            2,
        );
        let expected = cugeo_geometry_plan::bind(&isolated, &schema, &env, &limits);
        if missing {
            assert!(matches!(expected, BindingOutcome::NeedsBindings { .. }));
        } else {
            assert_invalid(&expected, DiagnosticCode::TypeMismatch);
        }
        same_outcome(b.inspect(&root).unwrap(), expected);
    }
}

#[test]
fn snapshot_keeps_declarations_and_environment_validation() {
    let base = schema();
    let default_env = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut invalid_schema = base.clone();
    invalid_schema.inputs[1].row_domain.clear();
    let mut invalid_env = default_env.clone();
    invalid_env.profile = "unsupported-profile".into();
    for (schema, env, code) in [
        (
            &invalid_schema,
            &default_env,
            DiagnosticCode::InvalidProperty,
        ),
        (&base, &invalid_env, DiagnosticCode::UnsupportedProfile),
    ] {
        let mut b = EngineBuilder::new(schema, env, &limits);
        let root = b.read("left").unwrap();
        let isolated = intent(vec![read(0, "left", 0)], vec![], 0);
        let expected = cugeo_geometry_plan::bind(&isolated, schema, env, &limits);
        assert_invalid(&expected, code);
        same_outcome(b.inspect(&root).unwrap(), expected);
    }
}

#[test]
fn foreign_handles_and_whole_plan_disconnected_declarations_still_reject() {
    let schema = schema();
    let env = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut a = EngineBuilder::new(&schema, &env, &limits);
    let foreign = a.read("left").unwrap();
    let mut b = EngineBuilder::new(&schema, &env, &limits);
    let root = b.read("right").unwrap();
    assert_eq!(b.inspect(&foreign).unwrap_err(), EngineError::ForeignHandle);
    same_outcome(
        b.inspect(&root).unwrap(),
        cugeo_geometry_plan::bind(
            &intent(vec![read(0, "right", 0)], vec![], 0),
            &schema,
            &env,
            &limits,
        ),
    );
    let _disconnected = b.read("left").unwrap();
    let whole = intent(vec![read(0, "right", 0), read(1, "left", 1)], vec![], 0);
    let expected = cugeo_geometry_plan::bind(&whole, &schema, &env, &limits);
    assert_invalid(&expected, DiagnosticCode::InvalidScope);
    same_outcome(b.bind(&root).unwrap(), expected);

    let mut schema = schema.clone();
    for input in &mut schema.inputs {
        input.shape = Shape::Vector;
    }
    let mut b = EngineBuilder::new(&schema, &env, &limits);
    let left = b.read("left").unwrap();
    let right = b.read("right").unwrap();
    let _disconnected = b.unit().unwrap();
    let value = b
        .literal(&Literal::Boolean(true), &ValueType::boolean(false))
        .unwrap();
    let mut whole = intent(
        vec![
            read(0, "left", 0),
            read(1, "right", 1),
            relation(2, RelationKind::Unit),
        ],
        vec![expression(
            0,
            ExprKind::Literal {
                value: Literal::Boolean(true),
                value_type: ValueType::boolean(false),
            },
        )],
        0,
    );
    whole.root = Root::Evaluate {
        left: Some(RelationId(0)),
        right: Some(RelationId(1)),
        expression: ExprId(0),
        policy: PairPolicy::Positional,
        nulls: NullConversion::Preserve,
    };
    let expected = cugeo_geometry_plan::bind(&whole, &schema, &env, &limits);
    assert_invalid(&expected, DiagnosticCode::InvalidScope);
    same_outcome(
        b.bind_pairs(
            &left,
            &right,
            &value,
            PairPolicy::Positional,
            NullConversion::Preserve,
        )
        .unwrap(),
        expected,
    );
}

#[test]
fn inspection_does_not_reset_incremental_allocation_budgets() {
    let schema = SchemaSnapshot::default();
    let env = SemanticEnvironment::default();
    for (limits, charge) in [
        (
            CompilerLimits {
                nodes: 2,
                ..Default::default()
            },
            "nodes",
        ),
        (
            CompilerLimits {
                fields: 1,
                ..Default::default()
            },
            "fields",
        ),
        (
            CompilerLimits {
                payload_bytes: 1,
                ..Default::default()
            },
            "payload",
        ),
    ] {
        let mut b = EngineBuilder::new(&schema, &env, &limits);
        let unit = b.unit().unwrap();
        let parameter = b.parameter("p").unwrap();
        let root = if charge == "fields" {
            b.project(&unit, &[("", &parameter)]).unwrap()
        } else {
            unit
        };
        let isolated = if charge == "fields" {
            intent(
                vec![
                    relation(0, RelationKind::Unit),
                    project(1, 0, &[(0, "", 0)]),
                ],
                vec![expression(0, ExprKind::Parameter { name: "p".into() })],
                1,
            )
        } else {
            intent(vec![relation(0, RelationKind::Unit)], vec![], 0)
        };
        for _ in 0..2 {
            same_outcome(
                b.inspect(&root).unwrap(),
                cugeo_geometry_plan::bind(&isolated, &schema, &env, &limits),
            );
        }
        let result = match charge {
            "nodes" => b.unit(),
            "fields" => b.project(&root, &[("", &parameter)]),
            _ => {
                assert_eq!(
                    b.parameter("q").unwrap_err(),
                    EngineError::LimitExceeded("payload")
                );
                continue;
            }
        };
        assert_eq!(result.unwrap_err(), EngineError::LimitExceeded(charge));
    }
}

#[test]
fn inspection_retains_canonical_depth_node_field_payload_and_declaration_guards() {
    let schema = schema();
    let mut env = SemanticEnvironment::default();
    env.symbols
        .insert("host-area".into(), Operation::Area.id().into());
    for limits in [
        CompilerLimits {
            depth: 1,
            ..Default::default()
        },
        CompilerLimits {
            nodes: 8,
            ..Default::default()
        },
        CompilerLimits {
            fields: 1,
            ..Default::default()
        },
        CompilerLimits {
            payload_bytes: 100,
            ..Default::default()
        },
        CompilerLimits {
            wire_bytes: 100,
            ..Default::default()
        },
        CompilerLimits {
            environment_entries: 0,
            ..Default::default()
        },
        CompilerLimits {
            diagnostics: 0,
            ..Default::default()
        },
    ] {
        let mut b = EngineBuilder::new(&schema, &env, &limits);
        let read = b.read("left").unwrap();
        let root = b.limit(&read, 1);
        let (root, isolated) = if limits.fields == 1 {
            assert_eq!(root.unwrap_err(), EngineError::LimitExceeded("fields"));
            (read, intent(vec![self::read(0, "left", 0)], vec![], 0))
        } else {
            (
                root.unwrap(),
                intent(
                    vec![
                        self::read(0, "left", 0),
                        relation(
                            1,
                            RelationKind::Limit {
                                input: RelationId(0),
                                count: 1,
                            },
                        ),
                    ],
                    vec![],
                    1,
                ),
            )
        };
        let expected = cugeo_geometry_plan::bind(&isolated, &schema, &env, &limits);
        assert_invalid(&expected, DiagnosticCode::LimitExceeded);
        same_outcome(b.inspect(&root).unwrap(), expected);
    }
}

#[test]
fn typed_buffer_preserves_polygonal_result_metadata_for_null_distance() {
    for family in [Family::Point, Family::Polygon, Family::MultiPolygon] {
        for nullable in [false, true] {
            for distance in [Some(1.0), Some(-0.5), None] {
                let mut schema = schema();
                schema.inputs[0].fields[0].value_type = ValueType::geometry([family], nullable);
                let outcome = geometry::compile(
                    &geometry::GeometryRequest::Buffer {
                        column: "geometry".into(),
                        distance,
                        resolution: 16,
                    },
                    "left",
                    "unused",
                    &Default::default(),
                    &schema,
                    &SemanticEnvironment::default(),
                    &CompilerLimits::default(),
                )
                .unwrap();
                let BindingOutcome::Bound { plan, .. } = outcome else {
                    panic!("{outcome:?}")
                };
                let mut expected = ValueType::geometry(
                    if family == Family::Point {
                        vec![Family::Polygon]
                    } else {
                        vec![Family::Polygon, Family::MultiPolygon]
                    },
                    nullable || distance.is_none(),
                );
                if let DataType::Geometry(ref mut detail) = expected.data {
                    detail.may_be_empty = true;
                }
                assert_eq!(plan.graph().result.fields.len(), 1);
                assert_eq!(plan.graph().result.fields[0].name, "0");
                assert_eq!(
                    plan.graph().result.fields[0].value_type,
                    expected,
                    "{family:?} nullable={nullable} distance={distance:?}"
                );
            }
        }
    }
}
