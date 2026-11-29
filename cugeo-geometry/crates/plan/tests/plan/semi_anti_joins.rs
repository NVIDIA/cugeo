// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Binding of SEMI and ANTI joins.
//!
//! Owns: their output fields (the left input's only), active geometry and
//! row identity, their meaning under the test reference interpreter (each
//! left row kept at most once, never expanded), the right fields' absence
//! above them, and the refusal of FULL joins. Does not own: the SQL
//! spellings that decorrelate into them (`cugeo-geometry-sql` tests) or physical
//! selection.
use crate::common;
use common::*;
use cugeo_geometry_plan::*;

fn join_relation(plan: &CanonicalPlan) -> &BoundRelation {
    plan.graph()
        .relations
        .iter()
        .find(|r| matches!(r.kind, BoundRelationKind::Join { .. }))
        .unwrap()
}

#[test]
fn semi_and_anti_joins_output_the_left_fields() {
    let s = schema(Shape::Relation);
    for join in [JoinKind::Semi, JoinKind::Anti] {
        let plan = bound(&joined(join, false), &s);
        let relation = join_relation(&plan);
        let BoundRelationKind::Join { left, .. } = relation.kind else {
            unreachable!()
        };
        let left = plan
            .graph()
            .relations
            .iter()
            .find(|r| r.id == left)
            .unwrap();
        let ids = |r: &BoundRelation| r.fields.iter().map(|f| f.field.id).collect::<Vec<_>>();
        assert_eq!(ids(relation), ids(left), "{join:?}");
        assert!(relation.active_geometry.is_some());
        assert_eq!(relation.active_geometry, left.active_geometry, "{join:?}");
        assert!(matches!(
            relation.row_identity,
            RowIdentity::Join {
                null_extended: false,
                ..
            }
        ));
        assert_eq!(plan.graph().result.fields.len(), 1, "{join:?}");
    }
    // An inner join outputs both sides' fields.
    let inner = bound(&joined(JoinKind::Inner, false), &s);
    assert_eq!(join_relation(&inner).fields.len(), 3);
}

#[test]
fn semi_and_anti_joins_keep_each_left_row_at_most_once() {
    use Value::*;
    let s = schema(Shape::Relation);
    // Three matching zones for `p` (twice) and none for `q`, NULL or EMPTY.
    let eval = Evaluator::new(
        vec![
            Null,
            Empty,
            Geometry("p".into()),
            Geometry("p".into()),
            Geometry("q".into()),
        ],
        vec![(Geometry("z".into()), Int(1)); 3],
        &[(("p", "z"), true), (("q", "z"), false)],
    );
    let rows = |join| eval.relations(&bound(&joined(join, false), &s));
    assert_eq!(rows(JoinKind::Inner).len(), 6);
    let semi = rows(JoinKind::Semi);
    assert_eq!(semi.len(), 2);
    assert!(semi.iter().all(|row| row.len() == 1));
    let anti = rows(JoinKind::Anti);
    assert_eq!(anti.len(), 3);
    assert_eq!(semi.len() + anti.len(), 5);
}

#[test]
fn right_fields_are_out_of_scope_above_a_semi_join() {
    let s = schema(Shape::Relation);
    // The fixture's aggregate groups by a zone field.
    bound(&joined(JoinKind::Inner, true), &s);
    for join in [JoinKind::Semi, JoinKind::Anti] {
        let outcome = bind(
            &joined(join, true),
            &s,
            &SemanticEnvironment::default(),
            &CompilerLimits::default(),
        );
        assert!(
            matches!(outcome, BindingOutcome::Invalid { .. }),
            "{join:?}: {outcome:#?}"
        );
    }
}

#[test]
fn full_joins_are_refused() {
    let outcome = bind(
        &joined(JoinKind::Full, false),
        &schema(Shape::Relation),
        &SemanticEnvironment::default(),
        &CompilerLimits::default(),
    );
    assert_eq!(code(outcome), DiagnosticCode::UnsupportedConstruct);
}
