// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_plan::*;
#[path = "../support/payload.rs"]
mod payload;

const TEXT: &str = "\"\\/\n\t\r\u{0008}\u{000c}\u{0001}\u{001f}é雪🦀";
fn input() -> NormalizedPlan {
    NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![],
        expressions: vec![Expression {
            id: ExprId(0),
            kind: ExprKind::Literal {
                value: Literal::Boolean(true),
                value_type: ValueType::boolean(false),
            },
            presentation: Presentation {
                source: Some(Source {
                    adapter: TEXT.into(),
                    location: Location::Byte(-29),
                }),
                alias: Some(TEXT.into()),
                annotations: [(TEXT.into(), TEXT.into()), (String::new(), String::new())].into(),
            },
        }],
        root: Root::Evaluate {
            left: None,
            right: None,
            expression: ExprId(0),
            policy: PairPolicy::ScalarScalar,
            nulls: NullConversion::Preserve,
        },
    }
}
fn diagnostic(outcome: BindingOutcome) -> Diagnostic {
    let BindingOutcome::Invalid { diagnostics } = outcome else {
        panic!("expected invalid")
    };
    assert_eq!(diagnostics.len(), 1);
    diagnostics.into_iter().next().unwrap()
}
fn bound(outcome: BindingOutcome) -> CanonicalPlan {
    let BindingOutcome::Bound { plan, .. } = outcome else {
        panic!("expected bound: {outcome:?}")
    };
    plan
}
fn expected(subject: &str, detail: &str) -> Diagnostic {
    Diagnostic {
        code: DiagnosticCode::LimitExceeded,
        subject: subject.into(),
        source: None,
        detail: detail.into(),
    }
}
fn payload_error() -> Diagnostic {
    expected("payload", "literal/property/provenance bytes")
}
fn check_boundary(p: &NormalizedPlan, s: &SchemaSnapshot, e: &SemanticEnvironment) {
    let count = payload::oracle(&(p, s, e));
    let limits = CompilerLimits {
        payload_bytes: count,
        ..Default::default()
    };
    let result = bound(bind(p, s, e, &limits));
    let cached = result.to_wire();
    assert_eq!(bound(restore(&cached, s, e, &limits)).to_wire(), cached);
    let short = CompilerLimits {
        payload_bytes: count - 1,
        ..limits
    };
    assert_eq!(diagnostic(bind(p, s, e, &short)), payload_error());
    assert_eq!(diagnostic(restore(&cached, s, e, &short)), payload_error());
    let bytes = serde_json::to_vec(p).unwrap();
    assert_eq!(
        bound(bind_json(&bytes, s, e, &CompilerLimits::default())).to_wire(),
        cached
    );
}
#[test]
fn payload_budget_exact_and_one_short_include_unused_declarations() {
    for size in [0, 1, 129, 2303] {
        let mut s = SchemaSnapshot::default();
        s.inputs.push(InputSchema {
            name: "unused".into(),
            row_domain: TEXT.into(),
            shape: Shape::Relation,
            active_geometry: None,
            host: None,
            fields: (0..size)
                .map(|i| Field {
                    id: FieldId(i),
                    name: format!("{TEXT}{i}"),
                    value_type: ValueType::text(true),
                })
                .collect(),
        });
        s.parameters.insert(TEXT.into(), ValueType::int64(true));
        check_boundary(&input(), &s, &SemanticEnvironment::default());
    }
}
#[test]
fn payload_budget_all_literal_representations() {
    let mut cases = vec![
        (Literal::Null, ValueType::boolean(true)),
        (Literal::Boolean(false), ValueType::boolean(false)),
        (Literal::Int32(i32::MIN), ValueType::int32(false)),
        (Literal::Int64(i64::MIN), ValueType::int64(false)),
        (Literal::Text(TEXT.into()), ValueType::text(false)),
        (Literal::Text(String::new()), ValueType::text(false)),
        (
            Literal::Decimal("-99999999999999999999999999999999999999".into()),
            ValueType::decimal(38, 3, false),
        ),
        (
            Literal::Timestamp(-17),
            ValueType::timestamp(TimeUnit::Microsecond, false),
        ),
        (Literal::Date(-1), ValueType::date(false)),
        (
            Literal::Duration(-1),
            ValueType::duration(TimeUnit::Millisecond, false),
        ),
        (
            Literal::GeometryWkt {
                text: "POINT(1 2)".into(),
            },
            geometry_wkt_literal_type("POINT(1 2)").unwrap(),
        ),
    ];
    cases.extend(
        [f64::NAN, -0., f64::INFINITY, f64::NEG_INFINITY]
            .map(|f| (Literal::Float64(f.to_bits()), ValueType::float64(false))),
    );
    for (value, value_type) in cases {
        let mut p = input();
        p.expressions[0].kind = ExprKind::Literal { value, value_type };
        p.relations = vec![
            Relation {
                literal_boundary: false,
                id: RelationId(0),
                kind: RelationKind::Unit,
                presentation: Presentation::default(),
            },
            Relation {
                literal_boundary: false,
                id: RelationId(1),
                kind: RelationKind::Project {
                    input: RelationId(0),
                    expressions: vec![NamedExpr {
                        output: FieldId(0),
                        name: TEXT.into(),
                        expression: ExprId(0),
                    }],
                },
                presentation: Presentation::default(),
            },
        ];
        p.root = Root::Relation {
            relation: RelationId(1),
        };
        check_boundary(
            &p,
            &SchemaSnapshot::default(),
            &SemanticEnvironment::default(),
        );
    }
}
#[test]
fn payload_budget_keeps_complete_failure_precedence() {
    let p = input();
    let mut s = SchemaSnapshot::default();
    s.inputs.push(InputSchema {
        name: "unused".into(),
        row_domain: "rows".into(),
        fields: vec![Field {
            id: FieldId(0),
            name: TEXT.into(),
            value_type: ValueType::int64(false),
        }],
        shape: Shape::Relation,
        active_geometry: None,
        host: None,
    });
    let mut e = SemanticEnvironment::default();
    e.required_properties.insert(
        "spatial:crs".into(),
        cugeo_geometry_plan::property_digest("spatial:crs").unwrap(),
    );
    let short = CompilerLimits {
        payload_bytes: payload::oracle(&(&p, &s, &e)) - 1,
        ..Default::default()
    };
    for (limits, expected) in [
        (
            CompilerLimits {
                wire_bytes: 0,
                ..short.clone()
            },
            expected("wire", "serialized declaration bytes"),
        ),
        (
            CompilerLimits {
                fields: 0,
                ..short.clone()
            },
            expected("schema", "declared fields"),
        ),
        (
            CompilerLimits {
                environment_entries: 0,
                ..short.clone()
            },
            expected("environment", "entries"),
        ),
        (
            CompilerLimits {
                nodes: 1,
                ..short.clone()
            },
            payload_error(),
        ),
    ] {
        assert_eq!(diagnostic(bind(&p, &s, &e, &limits)), expected);
    }
    let mut wrong = p.clone();
    wrong.schema_digest = cugeo_geometry_plan::ContentDigest::of(&"changed schema");
    assert_eq!(
        diagnostic(bind(
            &wrong,
            &s,
            &e,
            &CompilerLimits {
                payload_bytes: 0,
                ..Default::default()
            }
        )),
        payload_error()
    );
}

#[test]
fn payload_budget_includes_geometry_properties_pairings_and_environment() {
    let mut s = SchemaSnapshot::default();
    let values = vec![
        PropertyState::Absent,
        PropertyState::Unknown,
        PropertyState::PerValue(FieldId(0)),
        PropertyState::Uniform(None),
        PropertyState::Uniform(Some(PropertyValue::Text(TEXT.into()))),
        PropertyState::Uniform(Some(PropertyValue::Integer(i64::MIN))),
        PropertyState::Uniform(Some(PropertyValue::Boolean(false))),
        PropertyState::Uniform(Some(PropertyValue::Float64(f64::NAN.to_bits()))),
        PropertyState::Uniform(Some(PropertyValue::Opaque {
            type_id: TEXT.into(),
            payload: TEXT.into(),
        })),
        PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Definition {
            format: TEXT.into(),
            version: TEXT.into(),
            text: TEXT.into(),
        }))),
    ];
    let mut ty = ValueType::geometry(Family::all(), true);
    let DataType::Geometry(g) = &mut ty.data else {
        unreachable!()
    };
    g.axes = Axes::all();
    g.properties.extend(
        values
            .into_iter()
            .enumerate()
            .map(|(i, value)| SemanticProperty {
                id: format!("host:{i}{TEXT}"),
                definition_digest: ContentDigest::of(&"opaque property definition"),
                value,
                affects_meaning: false,
            }),
    );
    let fields = vec![Field {
        id: FieldId(0),
        name: TEXT.into(),
        value_type: ty,
    }];
    s.inputs.push(InputSchema {
        name: "unused".into(),
        fields: fields.clone(),
        shape: Shape::Vector,
        row_domain: TEXT.into(),
        active_geometry: Some(FieldId(0)),
        host: Some(HostBoundary {
            token: TEXT.into(),
            operation: TEXT.into(),
            dependencies: vec![TEXT.into()],
            effects: Effects::Opaque,
            evaluation_scope: TEXT.into(),
            cardinality: Cardinality::Preserved,
            parent_row_domains: vec![TEXT.into()],
            preservation: None,
            fresh_version_domain: TEXT.into(),
        }),
    });
    s.pairing_relations.push(PairingRelation {
        name: TEXT.into(),
        contract: TEXT.into(),
        contract_version: 1,
        left_row_domain: TEXT.into(),
        right_row_domain: TEXT.into(),
        missing_rows: true,
        duplicates: TEXT.into(),
        order: TEXT.into(),
        restoration: TEXT.into(),
        attributes: fields,
    });
    let mut env = SemanticEnvironment::default();
    env.required_properties.insert(
        "spatial:crs".into(),
        cugeo_geometry_plan::property_digest("spatial:crs").unwrap(),
    );
    env.crs_equivalences.push((
        Crs::Authority {
            authority: TEXT.into(),
            code: TEXT.into(),
            definition_version: TEXT.into(),
        },
        Crs::Opaque {
            producer: TEXT.into(),
            identity: TEXT.into(),
        },
    ));
    let mut p = input();
    p.expressions[0]
        .presentation
        .source
        .as_mut()
        .unwrap()
        .location = Location::Other(TEXT.into());
    check_boundary(&p, &s, &env);
}

#[test]
fn payload_budget_is_rechecked_when_aggregate_filter_rewrite_grows_intent() {
    let mut p = input();
    p.relations = vec![
        Relation {
            literal_boundary: false,
            id: RelationId(0),
            kind: RelationKind::Unit,
            presentation: Presentation::default(),
        },
        Relation {
            literal_boundary: false,
            id: RelationId(1),
            kind: RelationKind::Aggregate {
                input: RelationId(0),
                keys: vec![],
                aggregates: vec![AggregateExpr {
                    output: FieldId(0),
                    name: "count".into(),
                    aggregate: AggregateKind::CountRows,
                    distinct: false,
                    filter: Some(ExprId(0)),
                    order: vec![],
                }],
            },
            presentation: Presentation::default(),
        },
    ];
    p.root = Root::Relation {
        relation: RelationId(1),
    };
    let s = SchemaSnapshot::default();
    let e = SemanticEnvironment::default();
    let cached = bound(bind(&p, &s, &e, &CompilerLimits::default())).to_wire();
    let limits = CompilerLimits {
        payload_bytes: payload::oracle(&(&p, &s, &e)),
        ..Default::default()
    };
    assert_eq!(diagnostic(bind(&p, &s, &e, &limits)), payload_error());
    assert_eq!(
        diagnostic(restore(&cached, &s, &e, &limits)),
        payload_error()
    );
}
