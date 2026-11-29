// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::common::*;
use cugeo_geometry_plan::*;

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

#[test]
fn read_project_filter_and_count_keep_declared_fields_and_empty_reads() {
    let mut s = schema(Shape::Relation);
    s.inputs[0].fields.extend([
        field(7, "payload", ValueType::text(true)),
        field(2, "keep", ValueType::boolean(true)),
    ]);
    let read_plan = intent(
        vec![read(0, "points", &[(2, 12), (7, 17), (0, 10)])],
        vec![],
        0,
    );
    let requirements = {
        let plan = bound(&read_plan, &s);
        let before = plan.to_wire();
        let requirements =
            derive_input_requirements(&plan, &s, &SemanticEnvironment::default()).unwrap();
        assert_eq!(before, plan.to_wire());
        requirements
    };
    assert_eq!(
        requirements,
        [InputRequirement {
            input: "points".into(),
            read: RelationId(0),
            row_domain: "point-rows".into(),
            fields: s.inputs[0].fields.clone(),
            active_geometry: Some(FieldId(0)),
            wkb_decodes: vec![],
            raw_wkb: vec![],
        }]
    );

    let projected = intent(
        vec![
            read_plan.relations[0].clone(),
            relation(
                1,
                RelationKind::Filter {
                    input: RelationId(0),
                    condition: ExprId(0),
                },
            ),
            relation(
                2,
                RelationKind::Project {
                    input: RelationId(1),
                    expressions: vec![named(30, "alias", 1)],
                },
            ),
        ],
        vec![reference(0, 12), reference(1, 17)],
        2,
    );
    let plan = bound(&projected, &s);
    let inputs = derive_input_requirements(&plan, &s, &SemanticEnvironment::default()).unwrap();
    assert_eq!(inputs[0].fields, s.inputs[0].fields[1..]);
    assert_eq!(inputs[0].active_geometry, None);

    let counted = intent(
        vec![
            read_plan.relations[0].clone(),
            relation(
                1,
                RelationKind::Aggregate {
                    input: RelationId(0),
                    keys: vec![],
                    aggregates: vec![count(30, None)],
                },
            ),
        ],
        vec![],
        1,
    );
    let plan = bound(&counted, &s);
    let inputs = derive_input_requirements(&plan, &s, &SemanticEnvironment::default()).unwrap();
    assert_eq!(
        inputs,
        [InputRequirement {
            fields: vec![],
            active_geometry: None,
            ..requirements[0].clone()
        }]
    );
}

#[test]
fn declaration_order_host_reads_and_per_value_geometry_remain_logical_metadata() {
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
    property(
        &mut s,
        0,
        "spatial:crs",
        PropertyState::PerValue(FieldId(1)),
    );
    s.inputs[0].host = Some(host("transform", Cardinality::Preserved));
    s.inputs.push(InputSchema {
        name: "unused".into(),
        ..s.inputs[1].clone()
    });
    let p = intent(
        vec![
            read(0, "zones", &[(1, 21)]),
            read(1, "points", &[(0, 10), (1, 11)]),
            relation(
                2,
                RelationKind::Join {
                    left: RelationId(0),
                    right: RelationId(1),
                    join: JoinKind::Inner,
                    condition: ExprId(0),
                },
            ),
        ],
        vec![expression(
            0,
            ExprKind::Literal {
                value: Literal::Boolean(true),
                value_type: ValueType::boolean(false),
            },
        )],
        2,
    );
    let plan = bound(&p, &s);
    let inputs = derive_input_requirements(&plan, &s, &SemanticEnvironment::default()).unwrap();
    assert_eq!(
        inputs
            .iter()
            .map(|i| (i.input.as_str(), i.read))
            .collect::<Vec<_>>(),
        [("points", RelationId(1)), ("zones", RelationId(0))]
    );
    assert_eq!(inputs[0].fields, s.inputs[0].fields);
    assert_eq!(inputs[0].active_geometry, Some(FieldId(0)));
    assert!(inputs.iter().all(|i| i.wkb_decodes.is_empty()));
    assert_eq!(inputs[1].fields, [s.inputs[1].fields[1].clone()]);
    assert!(matches!(
        plan.graph().relations[1].kind,
        BoundRelationKind::Read { host: Some(_), .. }
    ));
}

#[test]
fn geometry_call_keeps_its_dependency_only_property_carrier() {
    let mut s = schema(Shape::Relation);
    s.inputs[0].fields.extend([
        field(7, "row_crs", ValueType::int32(false)),
        field(2, "unused", ValueType::text(true)),
    ]);
    property(
        &mut s,
        0,
        "spatial:crs",
        PropertyState::PerValue(FieldId(7)),
    );
    let p = intent(
        vec![
            read(0, "points", &[(7, 17), (2, 12), (0, 10)]),
            relation(
                1,
                RelationKind::Project {
                    input: RelationId(0),
                    expressions: vec![named(30, "x", 1)],
                },
            ),
        ],
        vec![reference(0, 10), call(1, "spatial:x", &[0])],
        1,
    );
    let plan = bound(&p, &s);
    assert_eq!(
        plan.graph().result.fields,
        [field(30, "x", ValueType::float64(true))]
    );
    let inputs = derive_input_requirements(&plan, &s, &SemanticEnvironment::default()).unwrap();
    assert_eq!(
        inputs,
        [InputRequirement {
            input: "points".into(),
            read: RelationId(0),
            row_domain: "point-rows".into(),
            fields: s.inputs[0].fields[..2].to_vec(),
            active_geometry: Some(FieldId(0)),
            wkb_decodes: vec![],
            raw_wkb: vec![],
        }]
    );
}

#[test]
fn self_join_aliases_keep_per_read_needs_and_physical_decode_nullability_in_both_orders() {
    let mut s = schema(Shape::Relation);
    s.inputs[0].fields = vec![
        field(7, "wkb", ValueType::binary(false)),
        field(2, "id", ValueType::int64(false)),
    ];
    s.inputs[0].active_geometry = None;
    for reverse in [false, true] {
        let mut output = vec![
            named(40, "left_geom", 3),
            named(41, "right_geom", 4),
            named(42, "raw_alias", 5),
        ];
        if reverse {
            output.reverse();
        }
        let p = intent(
            vec![
                read(0, "points", &[(7, 10), (2, 11)]),
                read(1, "points", &[(7, 20), (2, 21)]),
                relation(
                    2,
                    RelationKind::Join {
                        left: RelationId(0),
                        right: RelationId(1),
                        join: JoinKind::Left,
                        condition: ExprId(0),
                    },
                ),
                relation(
                    3,
                    RelationKind::Project {
                        input: RelationId(2),
                        expressions: vec![named(30, "left_wkb", 1), named(31, "right_wkb", 2)],
                    },
                ),
                relation(
                    4,
                    RelationKind::Project {
                        input: RelationId(3),
                        expressions: output,
                    },
                ),
            ],
            vec![
                expression(
                    0,
                    ExprKind::Literal {
                        value: Literal::Boolean(true),
                        value_type: ValueType::boolean(false),
                    },
                ),
                reference(1, 10),
                reference(2, 20),
                call(3, "spatial:geom_from_wkb", &[6]),
                call(4, "spatial:geom_from_wkb", &[7]),
                reference(5, 30),
                reference(6, 30),
                reference(7, 31),
            ],
            4,
        );
        let plan = bound(&p, &s);
        let identities: Vec<_> = plan.graph().relations[..2]
            .iter()
            .map(|r| r.row_identity.clone())
            .collect();
        assert_ne!(identities[0], identities[1]);
        let inputs = derive_input_requirements(&plan, &s, &SemanticEnvironment::default()).unwrap();
        assert_eq!(inputs.len(), 2);
        for (i, input) in inputs.iter().enumerate() {
            assert_eq!(input.read, RelationId(i as u32));
            assert_eq!(input.fields, [s.inputs[0].fields[0].clone()]);
            assert_eq!(
                input.wkb_decodes,
                [WkbDecode {
                    source_field: FieldId(7),
                    policy: functions::WkbDecodePolicy::Unary,
                    target_type: wkb_decoded(false)
                }]
            );
            assert_eq!(
                input.raw_wkb,
                if i == 0 { vec![FieldId(7)] } else { vec![] }
            );
        }
        for (id, nullable) in [(40, false), (41, true), (42, false)] {
            assert_eq!(
                plan.graph()
                    .result
                    .fields
                    .iter()
                    .find(|f| f.id == FieldId(id))
                    .unwrap()
                    .value_type
                    .nullable,
                nullable
            );
        }
    }
}

/// What a consumer adds above the join of `partner_reads`: relations,
/// expressions and the root relation.
type Above = (Vec<Relation>, Vec<Expression>, u32);

/// Two Reads of one table joined by `ST_Within`: Read 0 decodes `pt` and Read 1
/// decodes `area`, and Read 1 also binds `pt` as field 20 for `above`, which
/// receives the join's ID. Returns each Read's `raw_wkb`.
fn partner_reads(above: impl FnOnce(RelationId) -> Above) -> Vec<Vec<FieldId>> {
    let mut s = schema(Shape::Relation);
    s.inputs[0].fields = vec![
        field(7, "pt", ValueType::binary(true)),
        field(8, "area", ValueType::binary(true)),
    ];
    s.inputs[0].active_geometry = None;
    let mut relations = vec![
        read(0, "points", &[(7, 10)]),
        read(1, "points", &[(8, 21), (7, 20)]),
        relation(
            2,
            RelationKind::Join {
                left: RelationId(0),
                right: RelationId(1),
                join: JoinKind::Inner,
                condition: ExprId(0),
            },
        ),
    ];
    let mut expressions = vec![
        call(0, "spatial:within", &[1, 2]),
        call(1, "spatial:geom_from_wkb", &[3]),
        call(2, "spatial:geom_from_wkb", &[4]),
        reference(3, 10),
        reference(4, 21),
    ];
    let (more_relations, more_expressions, root) = above(RelationId(2));
    relations.extend(more_relations);
    expressions.extend(more_expressions);
    let plan = bound(&intent(relations, expressions, root), &s);
    let inputs = derive_input_requirements(&plan, &s, &SemanticEnvironment::default()).unwrap();
    let decoded: Vec<_> = inputs
        .iter()
        .map(|input| {
            input
                .wkb_decodes
                .iter()
                .map(|d| d.source_field)
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(decoded, [[FieldId(7)], [FieldId(8)]]);
    inputs.into_iter().map(|input| input.raw_wkb).collect()
}

fn aggregate_over(aggregate: AggregateKind) -> impl FnOnce(RelationId) -> Above {
    move |join| {
        (
            vec![relation(
                3,
                RelationKind::Aggregate {
                    input: join,
                    keys: vec![],
                    aggregates: vec![AggregateExpr {
                        output: FieldId(30),
                        name: "value".into(),
                        aggregate,
                        distinct: false,
                        filter: None,
                        order: vec![],
                    }],
                },
            )],
            vec![reference(5, 20)],
            3,
        )
    }
}

fn kept_by_read_1() -> Vec<Vec<FieldId>> {
    vec![vec![], vec![FieldId(7)]]
}

#[test]
fn a_field_an_aggregate_reads_raw_is_raw_when_a_partner_read_decodes_it() {
    for aggregate in [
        AggregateKind::Min {
            expression: ExprId(5),
        },
        AggregateKind::Max {
            expression: ExprId(5),
        },
        AggregateKind::CountValid {
            expression: ExprId(5),
        },
    ] {
        assert_eq!(
            partner_reads(aggregate_over(aggregate.clone())),
            kept_by_read_1(),
            "{aggregate:?}"
        );
    }
}

#[test]
fn a_field_a_window_function_reads_raw_is_raw_when_a_partner_read_decodes_it() {
    for function in [
        WindowFunction::FirstValue {
            expression: ExprId(5),
        },
        WindowFunction::Lag {
            expression: ExprId(5),
            offset: 1,
            default: None,
        },
        WindowFunction::Aggregate {
            aggregate: AggregateKind::CountValid {
                expression: ExprId(5),
            },
        },
    ] {
        let raw = partner_reads(|join| {
            (
                vec![
                    relation(
                        3,
                        RelationKind::Window {
                            input: join,
                            partition: vec![],
                            order: vec![],
                            functions: vec![WindowExpr {
                                output: FieldId(30),
                                name: "value".into(),
                                function: function.clone(),
                                frame: WindowFrame::default(),
                            }],
                        },
                    ),
                    relation(
                        4,
                        RelationKind::Project {
                            input: RelationId(3),
                            expressions: vec![named(40, "value", 6)],
                        },
                    ),
                ],
                vec![reference(5, 20), reference(6, 30)],
                4,
            )
        });
        assert_eq!(raw, kept_by_read_1(), "{function:?}");
    }
}

#[test]
fn a_field_only_a_null_test_reads_is_answered_by_the_partner_read_decode() {
    let raw = partner_reads(|join| {
        (
            vec![relation(
                3,
                RelationKind::Project {
                    input: join,
                    expressions: vec![named(30, "missing", 6)],
                },
            )],
            vec![reference(5, 20), call(6, "core:is_null", &[5])],
            3,
        )
    });
    assert_eq!(raw, vec![vec![], vec![]]);
}

#[test]
fn an_aggregate_that_reads_no_field_keeps_no_raw_wkb_beside_a_decode() {
    let raw = partner_reads(|join| {
        (
            vec![relation(
                3,
                RelationKind::Aggregate {
                    input: join,
                    keys: vec![],
                    aggregates: vec![count(30, None)],
                },
            )],
            vec![],
            3,
        )
    });
    assert_eq!(raw, vec![vec![], vec![]]);
}

#[test]
fn typed_geometry_identity_and_binary_decode_have_distinct_input_requirements() {
    for nullable in [false, true] {
        for source_type in [
            ValueType::binary(nullable),
            ValueType::geometry([Family::Point], nullable),
        ] {
            let mut s = schema(Shape::Relation);
            s.inputs[0].fields = vec![field(7, "geometry", source_type.clone())];
            s.inputs[0].active_geometry = None;
            let p = intent(
                vec![
                    read(0, "points", &[(7, 10)]),
                    relation(
                        1,
                        RelationKind::Project {
                            input: RelationId(0),
                            expressions: vec![named(20, "decoded", 1)],
                        },
                    ),
                ],
                vec![reference(0, 10), call(1, "spatial:geom_from_wkb", &[0])],
                1,
            );
            let plan = bound(&p, &s);
            let inputs =
                derive_input_requirements(&plan, &s, &SemanticEnvironment::default()).unwrap();
            let expected = if source_type.data == DataType::Binary {
                vec![WkbDecode {
                    source_field: FieldId(7),
                    policy: functions::WkbDecodePolicy::Unary,
                    target_type: wkb_decoded(nullable),
                }]
            } else {
                vec![]
            };
            assert_eq!(inputs.len(), 1);
            assert_eq!(inputs[0].fields, s.inputs[0].fields);
            assert_eq!(inputs[0].wkb_decodes, expected);
            assert!(inputs[0].raw_wkb.is_empty());
        }
    }
}

#[test]
fn mismatched_declarations_and_semantics_return_the_typed_diagnostic() {
    let s = schema(Shape::Relation);
    let p = intent(vec![read(0, "points", &[(0, 10)])], vec![], 0);
    let plan = bound(&p, &s);
    let mut other = s.clone();
    other.inputs[0].fields[0].value_type.nullable = false;
    assert_eq!(
        derive_input_requirements(&plan, &other, &SemanticEnvironment::default())
            .unwrap_err()
            .code,
        DiagnosticCode::CachedPlanMismatch
    );
    let mut semantics = SemanticEnvironment::default();
    semantics.symbols.insert("caller".into(), "other".into());
    assert_eq!(
        derive_input_requirements(&plan, &s, &semantics)
            .unwrap_err()
            .code,
        DiagnosticCode::CachedPlanMismatch
    );
}

/// The type `spatial:geom_from_wkb` gives a Binary operand: every family,
/// with the CRS its records carry (Unknown to the plan).
fn wkb_decoded(nullable: bool) -> ValueType {
    ValueType {
        data: DataType::Geometry(
            GeometryType::planar(Family::all()).with_crs(PropertyState::Unknown),
        ),
        nullable,
    }
}
