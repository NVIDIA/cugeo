// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A diagnostic carries its subject, detail and source location as typed
//! fields, and its rendered text and serialized form are the strings callers
//! saw before they were typed.
//!
//! Owns: `Diagnostic`, `DiagnosticSubject`, `DiagnosticCode` rendering,
//! `Location` and `MissingBinding`. Does not own: which plans are refused
//! (`tests/plan/acceptance.rs`).

use crate::common;
use common::*;
use cugeo_geometry_plan::diagnostic::Node;
use cugeo_geometry_plan::*;

fn bind_default(plan: &NormalizedPlan, schema: &SchemaSnapshot) -> BindingOutcome {
    bind(
        plan,
        schema,
        &SemanticEnvironment::default(),
        &CompilerLimits::default(),
    )
}

fn invalid(plan: &NormalizedPlan) -> Diagnostic {
    match bind_default(plan, &schema(Shape::Relation)) {
        BindingOutcome::Invalid { mut diagnostics } => diagnostics.remove(0),
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_cycle_names_the_node_and_takes_that_nodes_source() {
    let mut plan = joined(JoinKind::Inner, true);
    plan.expressions[2] = call(2, "core:not", &[2]);
    let diagnostic = invalid(&plan);
    assert_eq!(diagnostic.code, DiagnosticCode::Cycle);
    assert_eq!(
        diagnostic.subject,
        DiagnosticSubject::Node(Node::Expression(ExprId(2)))
    );
    assert_eq!(
        diagnostic.source,
        Some(Source {
            adapter: "fixture".into(),
            location: Location::Other("expression:2".into()),
        })
    );

    let mut plan = joined(JoinKind::Inner, true);
    let at = Some(Source {
        adapter: "fixture".into(),
        location: Location::Byte(41),
    });
    plan.relations[0] = relation(
        0,
        RelationKind::Filter {
            input: RelationId(2),
            condition: ExprId(2),
        },
    );
    for relation in &mut plan.relations {
        relation.presentation.source = at.clone();
    }
    plan.expressions[2].presentation.source = None;
    let diagnostic = invalid(&plan);
    assert_eq!(diagnostic.code, DiagnosticCode::Cycle);
    let DiagnosticSubject::Node(Node::Relation(_)) = diagnostic.subject else {
        panic!("{:?}", diagnostic.subject)
    };
    assert_eq!(diagnostic.source, at);
    assert_eq!(
        format!("{diagnostic:?}"),
        r#"Diagnostic { code: Cycle, subject: "relation:2", source: Some(Source { adapter: "fixture", location: "byte:41" }), arguments: {"detail": "graph cycle"} }"#
    );
    assert_eq!(
        serde_json::to_string(&diagnostic).unwrap(),
        r#"{"code":"Cycle","subject":"relation:2","source":{"adapter":"fixture","location":"byte:41"},"arguments":{"detail":"graph cycle"}}"#
    );
}

#[test]
fn an_id_subject_names_its_kind_and_renders_the_bare_id() {
    let mut plan = joined(JoinKind::Inner, true);
    plan.expressions.push(plan.expressions[0].clone());
    let diagnostic = invalid(&plan);
    assert_eq!(diagnostic.code, DiagnosticCode::DuplicateId);
    assert_eq!(diagnostic.subject, DiagnosticSubject::Expression(ExprId(0)));
    assert_eq!(diagnostic.subject.to_string(), "0");

    let mut plan = joined(JoinKind::Inner, true);
    plan.relations.push(plan.relations[0].clone());
    let diagnostic = invalid(&plan);
    assert_eq!(diagnostic.code, DiagnosticCode::DuplicateId);
    assert_eq!(
        diagnostic.subject,
        DiagnosticSubject::Relation(plan.relations[0].id)
    );
    assert_eq!(
        diagnostic.subject.to_string(),
        plan.relations[0].id.to_string()
    );
}

#[test]
fn a_missing_declaration_becomes_a_missing_binding_of_its_subject_and_detail() {
    let plan = NormalizedPlan {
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
    let BindingOutcome::NeedsBindings {
        missing,
        diagnostics,
    } = bind_default(&plan, &SchemaSnapshot::default())
    else {
        panic!("expected NeedsBindings")
    };
    assert_eq!(diagnostics[0].code, DiagnosticCode::MissingDeclaration);
    assert_eq!(missing.len(), 1);
    assert_eq!(missing[0].name, "x");
    assert!(!diagnostics[0].detail.is_empty());
    assert_eq!(missing[0].constraint, diagnostics[0].detail);
    assert_eq!(missing[0].source, diagnostics[0].source);
}

#[test]
fn a_diagnostic_serializes_and_debug_prints_in_its_wire_shape() {
    let mut plan = joined(JoinKind::Inner, true);
    plan.expressions[2] = call(2, "core:not", &[2]);
    let diagnostic = invalid(&plan);
    assert_eq!(
        serde_json::to_string(&diagnostic).unwrap(),
        r#"{"code":"Cycle","subject":"expression:2","source":{"adapter":"fixture","location":"expression:2"},"arguments":{"detail":"graph cycle"}}"#
    );
    assert_eq!(
        format!("{diagnostic:?}"),
        r#"Diagnostic { code: Cycle, subject: "expression:2", source: Some(Source { adapter: "fixture", location: "expression:2" }), arguments: {"detail": "graph cycle"} }"#
    );
}

#[test]
fn a_location_is_one_string_on_the_wire() {
    for (text, location) in [
        ("byte:12", Location::Byte(12)),
        ("byte:0", Location::Byte(0)),
        ("byte:-1", Location::Byte(-1)),
        ("expression:0", Location::Other("expression:0".into())),
        ("", Location::Other(String::new())),
    ] {
        let json = serde_json::to_string(text).unwrap();
        assert_eq!(serde_json::from_str::<Location>(&json).unwrap(), location);
        assert_eq!(serde_json::to_string(&location).unwrap(), json);
        assert_eq!(location.to_string(), text);
    }
}

#[test]
fn a_noncanonical_byte_offset_is_kept_as_written() {
    for text in [
        "byte:007",
        "byte:+5",
        "byte:",
        "byte:-0",
        "byte:99999999999",
        "byte: 5",
    ] {
        let json = serde_json::to_string(text).unwrap();
        let location = serde_json::from_str::<Location>(&json).unwrap();
        assert_eq!(location, Location::Other(text.into()), "{text}");
        assert_eq!(serde_json::to_string(&location).unwrap(), json, "{text}");
    }
}

#[test]
fn arithmetic_faults_remain_calls_and_error_codes_serialize() {
    for (operation, a, b, code, name) in [
        (
            "core:add",
            1.7e308_f64,
            1.7e308_f64,
            DiagnosticCode::NumericValueOutOfRange,
            "NumericValueOutOfRange",
        ),
        (
            "core:divide",
            1e-300_f64,
            1e300_f64,
            DiagnosticCode::NumericValueOutOfRange,
            "NumericValueOutOfRange",
        ),
        (
            "core:divide",
            1.0,
            0.0,
            DiagnosticCode::DivisionByZero,
            "DivisionByZero",
        ),
    ] {
        let literals = [a, b].into_iter().enumerate().map(|(id, value)| {
            expression(
                id as u32,
                ExprKind::Literal {
                    value: Literal::Float64(value.to_bits()),
                    value_type: ValueType::float64(false),
                },
            )
        });
        let plan = NormalizedPlan {
            schema_digest: cugeo_geometry_plan::plan_schema_digest(),
            relations: vec![
                relation(0, RelationKind::Unit),
                relation(
                    1,
                    RelationKind::Project {
                        input: RelationId(0),
                        expressions: vec![named(0, "value", 2)],
                    },
                ),
            ],
            expressions: literals.chain([call(2, operation, &[0, 1])]).collect(),
            root: Root::Relation {
                relation: RelationId(1),
            },
        };
        let compiled = bound(&plan, &schema(Shape::Relation));
        assert!(compiled.graph().expressions.iter().any(|expression| {
            matches!(&expression.kind, BoundExprKind::Call { operation: actual, .. }
                if actual.id() == operation)
        }));
        assert_eq!(serde_json::to_value(code).unwrap(), name);
    }
}
