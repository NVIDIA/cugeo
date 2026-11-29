// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::common;
use common::*;
use cugeo_geometry_plan::{catalog, evidence::*, *};
use std::collections::BTreeMap;

#[test]
fn b01_two_adapters_and_semantic_comparison() {
    let s = schema(Shape::Relation);
    let sql = bound(&joined(JoinKind::Inner, true), &s);
    // A second mock adapter uses named references, different graph/storage order,
    // binding IDs, aliases and a qualified source symbol.
    let p = NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![
            relation(
                1,
                RelationKind::Aggregate {
                    input: RelationId(11),
                    keys: vec![named(99, "zone", 8)],
                    aggregates: vec![count(98, None), count(97, Some(8))],
                },
            ),
            read(7, "points", &[(0, 100)]),
            read(5, "zones", &[(0, 200), (1, 201)]),
            relation(
                11,
                RelationKind::Join {
                    left: RelationId(7),
                    right: RelationId(5),
                    join: JoinKind::Inner,
                    condition: ExprId(3),
                },
            ),
        ],
        expressions: vec![
            expression(
                8,
                ExprKind::Field {
                    reference: FieldRef::Name {
                        relation: Some(RelationId(11)),
                        name: "id".into(),
                    },
                },
            ),
            expression(
                30,
                ExprKind::Field {
                    reference: FieldRef::Name {
                        relation: Some(RelationId(5)),
                        name: "geom".into(),
                    },
                },
            ),
            expression(
                33,
                ExprKind::Field {
                    reference: FieldRef::Name {
                        relation: Some(RelationId(7)),
                        name: "geom".into(),
                    },
                },
            ),
            call(3, "postgis.ST_Intersects", &[33, 30]),
        ],
        root: Root::Relation {
            relation: RelationId(1),
        },
    };
    let mut env = SemanticEnvironment::default();
    env.symbols
        .insert("postgis.ST_Intersects".into(), "spatial:intersects".into());
    let frame = bound_env(&p, &s, &env);
    assert!(sql.semantically_equivalent(&frame));
    assert_ne!(sql.explain(), frame.explain());
    let mut changed = s.clone();
    geometry(&mut changed, 0).may_be_empty = false;
    assert!(!sql.semantically_equivalent(&bound(&joined(JoinKind::Inner, true), &changed)));
    env.profile = "unregistered-profile".into();
    assert_eq!(
        code(bind(&p, &s, &env, &CompilerLimits::default())),
        DiagnosticCode::UnsupportedProfile
    );
}

#[test]
fn b02_null_empty_truth_retention_and_body_guards() {
    use Value::*;
    let s = schema(Shape::Vector);
    let p = bound(&paired(PairPolicy::Positional), &s);
    let eval = Evaluator::new(
        vec![Null, Empty, Geometry("p".into())],
        vec![(Geometry("z".into()), Int(1)); 3],
        &[(("p", "z"), true)],
    );
    assert_eq!(eval.values(&p), vec![Null, Bool(false), Bool(true)]);
    assert!(p.graph().result.scalar_type.as_ref().unwrap().nullable);
    let spatial: Vec<_> = p
        .requirements()
        .iter()
        .filter(|r| r.occurrence.is_some())
        .collect();
    assert!(!spatial.is_empty());
    assert!(spatial
        .iter()
        .all(|r| matches!(r.guard, Guard::OperandsNonNull { .. })
            && r.error_phase == ErrorPhase::OperationBody));
    assert!(!p.explain().contains("cuda"));
    assert!(!p.explain().contains("validity_assurance"));
    let j = bound(&joined(JoinKind::Inner, false), &schema(Shape::Relation));
    assert_eq!(eval.relations(&j).len(), 3); // only the present matching point, once per zone occurrence
    let mut f = joined(JoinKind::Inner, false);
    f.relations.push(relation(
        3,
        RelationKind::Filter {
            input: RelationId(2),
            condition: ExprId(2),
        },
    ));
    f.root = Root::Relation {
        relation: RelationId(3),
    };
    assert_eq!(
        eval.relations(&bound(&f, &schema(Shape::Relation))).len(),
        3
    );
}

#[test]
fn b03_operand_reversal_preserves_order_and_signature() {
    let s = schema(Shape::Vector);
    let a = bound(&paired(PairPolicy::Positional), &s);
    let mut p = paired(PairPolicy::Positional);
    p.expressions[2] = call(2, "spatial:intersects", &[1, 0]);
    let b = bound(&p, &s);
    assert!(!a.semantically_equivalent(&b));
    for p in [&a, &b] {
        assert!(p.graph().expressions.iter().any(|e| matches!(&e.kind,BoundExprKind::Call { overload, .. } if overload=="geometry_geometry")));
    }
    let eval = Evaluator::new(
        vec![Value::Geometry("p".into())],
        vec![(Value::Geometry("z".into()), Value::Null)],
        &[(("p", "z"), true)],
    );
    assert_eq!(eval.values(&a), eval.values(&b));
}

#[test]
fn b04_duplicate_null_groups_count_rows_vs_valid() {
    use Value::*;
    let p = bound(&joined(JoinKind::Inner, true), &schema(Shape::Relation));
    let eval = Evaluator::new(
        vec![Geometry("p".into()); 2],
        vec![
            (Geometry("z".into()), Null),
            (Geometry("z".into()), Int(7)),
            (Geometry("z".into()), Int(7)),
        ],
        &[(("p", "z"), true)],
    );
    let rows = eval.relations(&p);
    assert_eq!(
        rows,
        vec![
            BTreeMap::from([
                (FieldId(30), Null),
                (FieldId(31), Int(2)),
                (FieldId(32), Int(0))
            ]),
            BTreeMap::from([
                (FieldId(30), Int(7)),
                (FieldId(31), Int(4)),
                (FieldId(32), Int(4))
            ])
        ]
    );
}

#[test]
fn b05_empty_keyed_global_and_overflow_contract() {
    let s = schema(Shape::Relation);
    let mut p = joined(JoinKind::Inner, true);
    let eval = Evaluator::new(vec![], vec![], &[]);
    assert!(eval.relations(&bound(&p, &s)).is_empty());
    if let RelationKind::Aggregate { keys, .. } = &mut p.relations[3].kind {
        keys.clear();
    }
    let rows = eval.relations(&bound(&p, &s));
    assert_eq!(
        rows,
        vec![BTreeMap::from([
            (FieldId(31), Value::Int(0)),
            (FieldId(32), Value::Int(0))
        ])]
    );
    assert_eq!(
        catalog::support_matrix()["aggregates"]["overflow"],
        "error before wraparound"
    );
    assert_eq!(
        catalog::support_matrix()["aggregates"]["accumulator"],
        "signed int64"
    );
}

#[test]
fn b06_missing_declaration_typed_missing_value_and_invalid() {
    let mut s = SchemaSnapshot::default();
    let p = NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![],
        expressions: vec![
            expression(0, ExprKind::Parameter { name: "x".into() }),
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
    match bind(
        &p,
        &s,
        &SemanticEnvironment::default(),
        &CompilerLimits::default(),
    ) {
        BindingOutcome::NeedsBindings {
            missing,
            diagnostics,
        } => {
            assert_eq!(missing[0].name, "x");
            assert_eq!(
                diagnostics[0].source.as_ref().unwrap().location,
                Location::Other("expression:0".into())
            );
        }
        o => panic!("{o:?}"),
    }
    s.parameters.insert("x".into(), ValueType::boolean(true));
    bound(&p, &s);
    s.parameters.insert("x".into(), ValueType::int64(false));
    assert_eq!(reject(&p, &s), DiagnosticCode::TypeMismatch);
}

#[test]
fn b07_broad_axes_and_crs_states_remain_distinct() {
    let mut s = schema(Shape::Vector);
    geometry(&mut s, 0).families = Family::all();
    geometry(&mut s, 0).axes = Axes::all();
    let p = paired(PairPolicy::Positional);
    let absent = bound(&p, &s);
    assert_eq!(
        absent.graph().relations[0].fields[0].field.value_type,
        s.inputs[0].fields[0].value_type
    );
    property(&mut s, 0, "spatial:crs", PropertyState::Uniform(None));
    let unbound = bound(&p, &s);
    assert!(unbound
        .requirements()
        .iter()
        .any(|r| r.kind == RequirementKind::CompatibleCrs));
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
    let mut pp = p.clone();
    if let RelationKind::Read { fields, .. } = &mut pp.relations[0].kind {
        fields.push(ReadField {
            source: FieldId(1),
            output: FieldId(11),
        });
    }
    let per_value = bound(&pp, &s);
    assert!(!unbound.semantically_equivalent(&absent));
    assert!(!per_value.semantically_equivalent(&unbound));
    assert!(catalog::operations()[0].dimensions.contains("XY topology"));
}

#[test]
fn b08_conditionals_require_calls_and_reject_wire_guards() {
    let mut p = paired(PairPolicy::Positional);
    p.expressions[2].kind = ExprKind::Unsupported {
        construct: "CASE".into(),
    };
    // Keep unused argument nodes out so the diagnostic is about the supplied CASE.
    p.expressions.drain(0..2);
    assert_eq!(
        reject(&p, &schema(Shape::Vector)),
        DiagnosticCode::UnsupportedConstruct
    );
    let mut wire = serde_json::to_value(paired(PairPolicy::Positional)).unwrap();
    wire["expressions"][2]["guard"] = serde_json::json!({"skip_if_false":0});
    assert_eq!(
        code(bind_json(
            &serde_json::to_vec(&wire).unwrap(),
            &schema(Shape::Vector),
            &SemanticEnvironment::default(),
            &CompilerLimits::default()
        )),
        DiagnosticCode::InvalidWire
    );
}

#[test]
fn b09_hostile_graphs_and_bounded_decoding() {
    let base = joined(JoinKind::Inner, true);
    let s = schema(Shape::Relation);
    let mut p = base.clone();
    p.expressions.push(p.expressions[0].clone());
    assert_eq!(reject(&p, &s), DiagnosticCode::DuplicateId);
    let mut p = base.clone();
    p.expressions[2] = call(2, "spatial:intersects", &[0, 90]);
    assert_eq!(reject(&p, &s), DiagnosticCode::DanglingReference);
    let mut p = base.clone();
    p.expressions[2] = call(2, "core:not", &[2]);
    assert_eq!(reject(&p, &s), DiagnosticCode::Cycle);
    let mut p = base.clone();
    p.relations[0] = relation(
        0,
        RelationKind::Filter {
            input: RelationId(2),
            condition: ExprId(2),
        },
    );
    assert_eq!(reject(&p, &s), DiagnosticCode::Cycle);
    let mut p = base.clone();
    p.expressions[0] = reference(0, 999);
    assert_eq!(reject(&p, &s), DiagnosticCode::InvalidScope);
    let mut p = base.clone();
    p.expressions[2] = call(2, "core:equal", &[0, 1]);
    assert_eq!(reject(&p, &s), DiagnosticCode::TypeMismatch);
    let mut p = base.clone();
    if let RelationKind::Aggregate { aggregates, .. } = &mut p.relations[3].kind {
        aggregates[0].order = vec![ExprId(0)];
    }
    assert_eq!(reject(&p, &s), DiagnosticCode::UnsupportedConstruct);
    let mut wire = bound(&base, &s).to_wire();
    wire.graph.expressions[0].value_type = ValueType::int64(false);
    assert_eq!(
        code(restore(
            &wire,
            &s,
            &SemanticEnvironment::default(),
            &CompilerLimits::default()
        )),
        DiagnosticCode::CachedPlanMismatch
    );
    for limits in [
        CompilerLimits {
            nodes: 4,
            ..Default::default()
        },
        CompilerLimits {
            depth: 2,
            ..Default::default()
        },
        CompilerLimits {
            wire_bytes: 10,
            ..Default::default()
        },
        CompilerLimits {
            fields: 1,
            ..Default::default()
        },
        CompilerLimits {
            payload_bytes: 10,
            ..Default::default()
        },
    ] {
        assert_eq!(
            code(bind(&base, &s, &SemanticEnvironment::default(), &limits)),
            DiagnosticCode::LimitExceeded
        );
    }
    let mut p = base.clone();
    p.expressions[0].presentation.annotations =
        (0..10001).map(|i| (i.to_string(), String::new())).collect();
    assert_eq!(reject(&p, &s), DiagnosticCode::LimitExceeded);
    let mut p = base;
    p.expressions[2] = call(2, "core:and", &vec![0; 10001]);
    assert_eq!(reject(&p, &s), DiagnosticCode::LimitExceeded);
    let bytes = format!("{}0{}", "[".repeat(1000), "]".repeat(1000));
    assert_eq!(
        code(bind_json(
            bytes.as_bytes(),
            &s,
            &SemanticEnvironment::default(),
            &CompilerLimits::default()
        )),
        DiagnosticCode::LimitExceeded
    );
}

/// `AggregateExpr::order` names valid meaning the aggregate contract has no
/// ordered form for, so binding refuses it as an unsupported construct at
/// the aggregate's output field, for order-insensitive and ordered
/// aggregates alike; the same aggregates without order keys bind.
#[test]
fn aggregate_order_is_an_unsupported_construct() {
    let s = schema(Shape::Relation);
    let collect = AggregateExpr {
        output: FieldId(33),
        name: "collect_33".into(),
        aggregate: AggregateKind::CollectGeometry {
            expression: ExprId(0),
        },
        distinct: false,
        filter: None,
        order: vec![],
    };
    let mut base = joined(JoinKind::Inner, true);
    if let RelationKind::Aggregate { aggregates, .. } = &mut base.relations[3].kind {
        aggregates.push(collect);
    }
    bound(&base, &s);
    for (index, order) in [
        (0, vec![ExprId(3)]),
        (1, vec![ExprId(0)]),
        (2, vec![ExprId(3), ExprId(0)]),
    ] {
        let mut p = base.clone();
        let RelationKind::Aggregate { aggregates, .. } = &mut p.relations[3].kind else {
            unreachable!()
        };
        aggregates[index].order = order;
        let output = aggregates[index].output;
        match bind(
            &p,
            &s,
            &SemanticEnvironment::default(),
            &CompilerLimits::default(),
        ) {
            BindingOutcome::Invalid { diagnostics } => {
                assert_eq!(diagnostics[0].code, DiagnosticCode::UnsupportedConstruct);
                assert_eq!(diagnostics[0].subject, DiagnosticSubject::Field(output));
            }
            outcome => panic!("expected Invalid: {outcome:#?}"),
        }
    }
}

#[test]
fn b10_evidence_replacement_dependencies() {
    let dependencies = vec![
        Dependency::Input {
            name: "points".into(),
        },
        Dependency::Field { field: FieldId(21) },
        Dependency::Interpretation {
            field: FieldId(10),
            property: "spatial:crs".into(),
        },
        Dependency::Pairing { name: "map".into() },
    ];
    let evidence = BindingEvidence {
        subject: Subject::Field { field: FieldId(10) },
        fact: "valid".into(),
        contract: catalog::Profile::Postgis.id().into(),
        contract_version: 1,
        domain: EvaluationDomain::Rows {
            relation: RelationId(0),
        },
        provenance: "explicit verifier".into(),
        dependencies: dependencies
            .iter()
            .cloned()
            .map(|dependency| VersionDependency {
                dependency,
                version: "v1".into(),
            })
            .collect(),
    };
    let original: BTreeMap<_, _> = dependencies
        .iter()
        .cloned()
        .map(|d| (d, "v1".into()))
        .collect();
    assert!(evidence.versions_match(&original));
    for d in &dependencies {
        let mut replaced = original.clone();
        replaced.insert(d.clone(), "v2".into());
        assert!(!evidence.versions_match(&replaced));
    }
    let mut unrelated = original;
    unrelated.insert(
        Dependency::Input {
            name: "unrelated".into(),
        },
        "v2".into(),
    );
    assert!(evidence.versions_match(&unrelated));
    let p = bound(&paired(PairPolicy::Positional), &schema(Shape::Vector));
    assert!(!serde_json::to_string(&p.to_wire())
        .unwrap()
        .contains("explicit verifier"));
}

#[test]
fn b11_declaration_boundary_and_data_independent_wire() {
    let manifest = include_str!("../../Cargo.toml");
    for forbidden in ["cugeo-geometry-execution", "pyo3", "cuda", "arrow", "geos"] {
        assert!(!manifest.contains(forbidden));
    }
    let p = paired(PairPolicy::Positional);
    let s = schema(Shape::Vector);
    let a = bound(&p, &s).to_wire();
    let coordinates = vec![(1.0f64, 2.0f64); 1_000_000]; // inaccessible to binder: no such API argument
    assert_eq!(coordinates.len(), 1_000_000);
    assert_eq!(a, bound(&p, &s).to_wire());
    let mut wire = serde_json::to_value(p).unwrap();
    wire["coordinates"] = serde_json::json!([[1, 2]]);
    assert_eq!(
        code(bind_json(
            &serde_json::to_vec(&wire).unwrap(),
            &s,
            &SemanticEnvironment::default(),
            &CompilerLimits::default()
        )),
        DiagnosticCode::InvalidWire
    );
}

#[test]
fn b12_cardinality_and_scalar_vector_distinctions() {
    let s = schema(Shape::Vector);
    let positional = bound(&paired(PairPolicy::Positional), &s);
    assert!(positional
        .requirements()
        .iter()
        .any(|r| r.kind == RequirementKind::EqualLength
            && r.error_phase == ErrorPhase::DescriptorBinding));
    let single = bound(
        &paired(PairPolicy::SingletonBroadcast {
            singleton: Side::Left,
        }),
        &s,
    );
    assert!(single
        .requirements()
        .iter()
        .any(|r| r.kind == RequirementKind::LengthOne { side: Side::Left }));
    assert_eq!(single.graph().result.shape, Shape::Vector);
    let scalar = bound(&paired(PairPolicy::ScalarScalar), &schema(Shape::Scalar));
    assert_eq!(scalar.graph().result.shape, Shape::Scalar);
    assert!(!scalar.semantically_equivalent(&single));
    assert_eq!(
        reject(&paired(PairPolicy::ScalarScalar), &s),
        DiagnosticCode::InvalidResult
    );
}

#[test]
fn b13_external_maps_do_not_claim_declarative_alignment() {
    use Value::*;
    let mut s = schema(Shape::Vector);
    external(&mut s, "duplicates");
    let p = bound(
        &paired(PairPolicy::External {
            pairing: "duplicates".into(),
        }),
        &s,
    );
    let before = serde_json::to_vec(&p.to_wire()).unwrap();
    let mut eval = Evaluator::new(
        vec![Geometry("p".into()); 2],
        vec![(Geometry("z".into()), Null); 2],
        &[(("p", "z"), true)],
    );
    eval.pairings.insert(
        "duplicates".into(),
        vec![(Some(0), Some(0)), (Some(1), Some(1))],
    );
    assert_eq!(eval.values(&p).len(), 2);
    eval.pairings.insert(
        "duplicates".into(),
        vec![
            (Some(0), Some(0)),
            (Some(0), Some(1)),
            (Some(1), Some(0)),
            (Some(1), Some(1)),
        ],
    );
    assert_eq!(eval.values(&p).len(), 4);
    assert_eq!(before, serde_json::to_vec(&p.to_wire()).unwrap());
    assert_eq!(
        reject(
            &paired(PairPolicy::Declarative {
                policy: "geopandas.align".into(),
                version: 1
            }),
            &s
        ),
        DiagnosticCode::UnsupportedPairingPolicy
    );
}

#[test]
fn b14_missing_row_null_label_geometry_and_empty() {
    use Value::*;
    let mut s = schema(Shape::Vector);
    external(&mut s, "unequal");
    let p = bound(
        &paired(PairPolicy::External {
            pairing: "unequal".into(),
        }),
        &s,
    );
    let mut eval = Evaluator::new(
        vec![Geometry("p".into()), Null, Empty],
        vec![(Geometry("z".into()), Null)],
        &[(("p", "z"), true)],
    );
    eval.pairings.insert(
        "unequal".into(),
        vec![
            (Some(0), Some(0)),
            (Some(1), Some(0)),
            (Some(2), Some(0)),
            (None, Some(0)),
            (Some(0), None),
        ],
    );
    // A present row with a NULL label is still a present geometry row.
    let restored_labels = [
        Some(None::<String>),
        Some(Some("duplicate".into())),
        Some(Some("duplicate".into())),
        None,
        Some(Some("left-only".into())),
    ];
    assert_ne!(restored_labels[0], restored_labels[3]);
    assert_eq!(
        eval.values(&p),
        vec![Bool(true), Null, Bool(false), Null, Null]
    );
    assert_eq!(
        p.graph().result.restoration.as_deref(),
        Some("restore:unequal")
    );
    assert_eq!(p.graph().result.order, "supplied map order");
    assert!(!p.explain().contains("left-only"));
}

#[test]
fn b15_host_repair_explode_and_occurrence_lineage() {
    let mut s = schema(Shape::Vector);
    s.inputs[1].host = Some(host("repair", Cardinality::Preserved));
    geometry(&mut s, 1).families = Family::all();
    let p = paired(PairPolicy::Positional);
    let repair = bound(&p, &s);
    assert_eq!(
        repair.graph().relations[1].fields[0].field.value_type,
        s.inputs[1].fields[0].value_type
    );
    s.inputs[1].host = Some(host("explode", Cardinality::Expanded));
    s.inputs[1].row_domain = "exploded-occurrences".into();
    let exploded = bound(&p, &s);
    assert!(!repair.semantically_equivalent(&exploded));
    assert!(
        matches!(&exploded.graph().relations[1].row_identity,RowIdentity::Source { domain,.. } if domain=="exploded-occurrences")
    );
    s.inputs[1].row_domain = "parent-rows".into();
    assert_eq!(reject(&p, &s), DiagnosticCode::InvalidProperty);
    s.inputs[1].row_domain = "exploded-occurrences".into();
    s.inputs[1].host.as_mut().unwrap().preservation = Some("trust-old-bounds".into());
    assert_eq!(reject(&p, &s), DiagnosticCode::UnsupportedConstruct);
}

#[test]
fn b16_multiple_geometry_fields_opaque_attributes_and_grouping() {
    let mut s = schema(Shape::Relation);
    let mut g = s.inputs[0].fields[0].clone();
    g.id = FieldId(2);
    g.name = "alternate_geometry".into();
    if let DataType::Geometry(ty) = &mut g.value_type.data {
        ty.properties[0].value = PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Opaque {
            producer: "host".into(),
            identity: "other-crs".into(),
        })));
    }
    s.inputs[0].fields.push(g);
    for (id, name) in [(3, "string"), (4, "timestamp")] {
        s.inputs[0].fields.push(field(
            id,
            name,
            ValueType {
                data: DataType::Opaque {
                    namespace: "host".into(),
                    name: name.into(),
                    version: 1,
                },
                nullable: true,
            },
        ));
    }
    s.inputs[0].active_geometry = Some(FieldId(2));
    let mut p = joined(JoinKind::Inner, false);
    p.relations[0] = read(0, "points", &[(0, 10), (2, 12), (3, 13), (4, 14)]);
    p.expressions
        .extend([reference(4, 12), reference(5, 13), reference(6, 14)]);
    p.relations.push(relation(
        3,
        RelationKind::Project {
            input: RelationId(2),
            expressions: vec![named(40, "g", 4), named(41, "s", 5), named(42, "t", 6)],
        },
    ));
    p.root = Root::Relation {
        relation: RelationId(3),
    };
    let b = bound(&p, &s);
    assert_eq!(b.graph().relations[0].active_geometry, Some(FieldId(12)));
    assert_eq!(b.graph().result.fields.len(), 3);
    p.relations[3] = relation(
        3,
        RelationKind::Aggregate {
            input: RelationId(2),
            keys: vec![named(40, "s", 5)],
            aggregates: vec![count(41, None)],
        },
    );
    p.expressions.retain(|e| ![4, 6].contains(&e.id.0));
    // Valid SQL over a key type the grouping contract does not define yet.
    assert_eq!(reject(&p, &s), DiagnosticCode::UnsupportedConstruct);
}

#[test]
fn b17_property_meaning_and_opaque_passthrough() {
    let mut s = schema(Shape::Vector);
    let eval = paired(PairPolicy::Positional);
    let pass = NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![read(0, "points", &[(0, 10)])],
        expressions: vec![],
        root: Root::Relation {
            relation: RelationId(0),
        },
    };
    let original = bound(&pass, &s);
    for (id, value) in [
        ("spatial:precision", "grid:0.01"),
        ("spatial:edges", "geodesic"),
        ("spatial:axis", "yx"),
    ] {
        let mut changed = s.clone();
        property(
            &mut changed,
            0,
            id,
            PropertyState::Uniform(Some(PropertyValue::Text(value.into()))),
        );
        let preserved = bound(&pass, &changed);
        assert!(!original.semantically_equivalent(&preserved));
        assert_ne!(
            original.declaration_fingerprint(),
            preserved.declaration_fingerprint()
        );
        assert_eq!(
            reject(&eval, &changed),
            DiagnosticCode::UnsupportedSemanticProperty
        );
    }
    geometry(&mut s, 0).properties.push(SemanticProperty {
        id: "extension:precision".into(),
        definition_digest: cugeo_geometry_plan::ContentDigest::of(&"custom property definition"),
        value: PropertyState::Uniform(Some(PropertyValue::Opaque {
            type_id: "grid".into(),
            payload: "0.01".into(),
        })),
        affects_meaning: true,
    });
    bound(&pass, &s);
    assert_eq!(
        reject(&eval, &s),
        DiagnosticCode::UnsupportedSemanticProperty
    );
}

#[test]
fn b18_crs_assignment_and_transform_host_boundaries() {
    let mut s = schema(Shape::Vector);
    s.inputs[0].host = Some(host("assign-crs", Cardinality::Preserved));
    let p = paired(PairPolicy::Positional);
    let assign = bound(&p, &s);
    s.inputs[0].host = Some(host("transform-coordinates", Cardinality::Preserved));
    property(
        &mut s,
        0,
        "spatial:crs",
        PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Authority {
            authority: "EPSG".into(),
            code: "3857".into(),
            definition_version: "supplied-v1".into(),
        }))),
    );
    let transform = bound(&p, &s);
    assert!(!assign.semantically_equivalent(&transform));
    assert!(transform
        .requirements()
        .iter()
        .any(|r| r.kind == RequirementKind::CompatibleCrs));
    assert_ne!(
        assign.declaration_fingerprint(),
        transform.declaration_fingerprint()
    );
}

#[test]
fn b19_multipart_original_pairs_duplicate_rows_and_keys() {
    // Bag semantics count each original zone once per point, even when both
    // polygon parts match. Duplicate point and zone occurrences stay separate.
    use Value::*;
    let p = bound(&joined(JoinKind::Inner, true), &schema(Shape::Relation));
    let keys = [Int(i64::MIN), Null, Int(0), Int(i64::MAX)];
    let eval = Evaluator::new(
        vec![Geometry("shared-corner-or-interior".into()); 5],
        keys.iter()
            .cloned()
            .map(|key| (Geometry("two-part-zone".into()), key))
            .collect(),
        &[(("shared-corner-or-interior", "two-part-zone"), true)],
    );
    let rows = eval.relations(&p);
    assert_eq!(rows.len(), 4);
    for row in rows {
        assert_eq!(row[&FieldId(31)], Int(5));
        assert_eq!(
            row[&FieldId(32)],
            if row[&FieldId(30)] == Null {
                Int(0)
            } else {
                Int(5)
            }
        );
    }
    let raw = bound(&joined(JoinKind::Inner, false), &schema(Shape::Relation));
    assert_eq!(eval.relations(&raw).len(), 20);
    for forbidden in ["lane", "tile", "partition_id", "component_id"] {
        assert!(!raw.explain().contains(forbidden));
    }
}

#[test]
fn b20_uncontracted_numeric_aggregates_rejected() {
    let mut p = joined(JoinKind::Inner, true);
    if let RelationKind::Aggregate { aggregates, .. } = &mut p.relations[3].kind {
        aggregates[0].aggregate = AggregateKind::Unsupported {
            operation: "SUM(float64)".into(),
        };
    }
    assert_eq!(
        reject(&p, &schema(Shape::Relation)),
        DiagnosticCode::UnsupportedOperation
    );
    assert!(catalog::support_matrix()["aggregates"]["reordering"]
        .as_str()
        .unwrap()
        .contains("no permission"));
}

#[test]
fn b21_left_join_on_vs_where_null_extension_and_occurrences() {
    use Value::*;
    let s = schema(Shape::Relation);
    let on = joined(JoinKind::Left, false);
    let on_plan = bound(&on, &s);
    let mut where_plan = on.clone();
    where_plan.relations.push(relation(
        3,
        RelationKind::Filter {
            input: RelationId(2),
            condition: ExprId(2),
        },
    ));
    where_plan.root = Root::Relation {
        relation: RelationId(3),
    };
    let after = bound(&where_plan, &s);
    assert!(!on_plan.semantically_equivalent(&after));
    let eval = Evaluator::new(
        vec![Geometry("miss".into()), Geometry("hit".into())],
        vec![(Geometry("z".into()), Int(7))],
        &[(("miss", "z"), false), (("hit", "z"), true)],
    );
    assert_eq!(eval.relations(&on_plan).len(), 2);
    assert_eq!(eval.relations(&after).len(), 1);
    assert!(
        on_plan
            .graph()
            .result
            .fields
            .iter()
            .find(|f| f.id == FieldId(21))
            .unwrap()
            .value_type
            .nullable
    );
    let occurrences: Vec<_> = after
        .graph()
        .expressions
        .iter()
        .filter(|e| e.origin == ExprId(2))
        .collect();
    assert_eq!(occurrences.len(), 2);
    assert_ne!(occurrences[0].domain, occurrences[1].domain);
    assert!(after.requirements().iter().any(|r| matches!(
        r.domain,
        EvaluationDomain::Rows {
            relation: RelationId(2)
        }
    )));
    assert!(after
        .requirements()
        .iter()
        .any(|r| matches!(r.domain, EvaluationDomain::JoinPairs { .. })));
}

#[test]
fn b22_wire_versions_roundtrip_and_cache_verification() {
    let mut s = schema(Shape::Vector);
    let p = paired(PairPolicy::Positional);
    let original = bound(&p, &s);
    let wire = original.to_wire();
    match restore_json(
        &serde_json::to_vec(&wire).unwrap(),
        &s,
        &SemanticEnvironment::default(),
        &CompilerLimits::default(),
    ) {
        BindingOutcome::Bound { plan, .. } => {
            assert!(plan.semantically_equivalent(&original));
            assert_eq!(plan.explain(), original.explain());
        }
        o => panic!("{o:?}"),
    }
    let mut changed = wire.clone();
    changed.schema_digest = cugeo_geometry_plan::ContentDigest::of(&"changed schema");
    assert_eq!(
        code(restore(
            &changed,
            &s,
            &SemanticEnvironment::default(),
            &CompilerLimits::default()
        )),
        DiagnosticCode::UnsupportedVersion
    );
    let mut changed = wire.clone();
    changed.graph.requirements.clear();
    assert_eq!(
        code(restore(
            &changed,
            &s,
            &SemanticEnvironment::default(),
            &CompilerLimits::default()
        )),
        DiagnosticCode::CachedPlanMismatch
    );
    s.version = "schema-v2".into();
    assert_eq!(
        code(restore(
            &wire,
            &s,
            &SemanticEnvironment::default(),
            &CompilerLimits::default()
        )),
        DiagnosticCode::CachedPlanMismatch
    );
    let mut value = serde_json::to_value(p).unwrap();
    value["expressions"][2]["kind"]["kind"] = serde_json::json!("UnknownSemanticNode");
    assert_eq!(
        code(bind_json(
            &serde_json::to_vec(&value).unwrap(),
            &s,
            &SemanticEnvironment::default(),
            &CompilerLimits::default()
        )),
        DiagnosticCode::InvalidWire
    );
    geometry(&mut s, 0).properties.push(SemanticProperty {
        id: "host:opaque".into(),
        definition_digest: cugeo_geometry_plan::ContentDigest::of(&"custom property definition"),
        value: PropertyState::Uniform(Some(PropertyValue::Opaque {
            type_id: "label-style".into(),
            payload: "lossless".into(),
        })),
        affects_meaning: false,
    });
    let p = bound(&paired(PairPolicy::Positional), &s);
    let text = serde_json::to_string(&p.to_wire()).unwrap();
    assert!(text.contains("lossless"));
    assert!(matches!(
        restore_json(
            text.as_bytes(),
            &s,
            &SemanticEnvironment::default(),
            &CompilerLimits::default()
        ),
        BindingOutcome::Bound { .. }
    ));
}

#[test]
fn b23_effectful_host_work_is_a_typed_read() {
    let mut s = schema(Shape::Vector);
    s.inputs[0].host = Some(host("host-user-expression", Cardinality::Unknown));
    let p = paired(PairPolicy::Positional);
    let b = bound(&p, &s);
    assert!(
        matches!(&b.graph().relations[0].kind,BoundRelationKind::Read { host:Some(h),.. } if h.effects==Effects::Effectful && h.evaluation_scope=="host-statement-occurrence:1")
    );
    let mut p = p;
    p.expressions[2] = call(2, "host:execute-user-expression", &[0, 1]);
    assert_eq!(reject(&p, &s), DiagnosticCode::UnsupportedOperation);
}

#[test]
fn b24_scalar_meaning_composes_across_contexts() {
    let mut domains = vec![];
    for (policy, left, right) in [
        (PairPolicy::ScalarScalar, Shape::Scalar, Shape::Scalar),
        (PairPolicy::Positional, Shape::Vector, Shape::Vector),
        (
            PairPolicy::ScalarBroadcast { scalar: Side::Left },
            Shape::Scalar,
            Shape::Vector,
        ),
        (
            PairPolicy::SingletonBroadcast {
                singleton: Side::Right,
            },
            Shape::Vector,
            Shape::Vector,
        ),
        (
            PairPolicy::External {
                pairing: "map".into(),
            },
            Shape::Vector,
            Shape::Vector,
        ),
    ] {
        let mut s = schema(left);
        s.inputs[1].shape = right;
        external(&mut s, "map");
        let p = bound(&paired(policy), &s);
        let e = p
            .graph()
            .expressions
            .iter()
            .find(|e| {
                matches!(
                    &e.kind,
                    BoundExprKind::Call {
                        operation: catalog::Operation::Intersects,
                        ..
                    }
                )
            })
            .unwrap();
        assert!(
            matches!(&e.kind,BoundExprKind::Call { overload,.. } if overload=="geometry_geometry")
        );
        domains.push(e.domain.clone());
    }
    assert!(domains.windows(2).all(|w| w[0] != w[1]));
    let mut p = paired(PairPolicy::Positional);
    if let Root::Evaluate { nulls, .. } = &mut p.root {
        *nulls = NullConversion::False;
    }
    let b = bound(&p, &schema(Shape::Vector));
    assert!(!b.graph().result.scalar_type.as_ref().unwrap().nullable);
    assert!(b.graph().expressions.last().unwrap().value_type.nullable);
}

/// The semantic view holds each read input's declaration narrowed to the
/// fields its Reads bind: an unread column is not part of the plan's meaning,
/// and a read input's declared layout is.
#[test]
fn read_input_declarations_are_semantic_and_unread_columns_are_not() {
    let p = joined(JoinKind::Inner, false);
    let s = schema(Shape::Relation);
    let base = bound(&p, &s);

    let mut unread = s.clone();
    unread.inputs[0]
        .fields
        .push(field(7, "unread", ValueType::int64(true)));
    let unread = bound(&p, &unread);
    assert!(base.semantically_equivalent(&unread));
    assert_eq!(base.plan_fingerprint(), unread.plan_fingerprint());

    let mut reordered = s.clone();
    reordered.inputs[1].fields.swap(0, 1);
    let reordered = bound(&p, &reordered);
    assert!(!base.semantically_equivalent(&reordered));
    assert_ne!(base.plan_fingerprint(), reordered.plan_fingerprint());
}
