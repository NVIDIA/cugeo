// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Computed consumers of computed Project items. A Project over an unshared
//! scalar Project whose items read some computed inner item only
//! conditionally (a CASE arm, a later AND or OR operand) binds as one
//! Project over the inner input, each use of an inner item replaced by its
//! own copy of the item's definition, so an unselected arm evaluates nothing
//! (PostgreSQL substitutes a pulled-up subquery's target expressions into
//! its parent's). Consumers that read every computed inner item on every
//! row keep both Projects: the merge would evaluate the same rows once per
//! use. Each merging test binds the written intent and the intent written
//! merged with renamed IDs.
use crate::common::*;
use crate::projection_demand::{division_domains, restores, same, trips, Intent};
use cugeo_geometry_plan::*;

#[derive(Clone, Copy, Debug)]
enum Consumer {
    /// `CASE WHEN key = 0 THEN key ELSE q END`
    Case,
    /// `0 < key AND 0 < q`
    And,
    /// `key = 0 OR 0 < q`
    Or,
    /// `CASE WHEN key = 0 THEN key WHEN 0 < key THEN q + q ELSE q END`
    Nested,
    /// `q`
    Pass,
    /// `q + key`
    Plus,
    /// `CASE WHEN 0 < q THEN key ELSE q END`
    Condition,
}

fn consumer(intent: &mut Intent, consumer: Consumer) -> u32 {
    let zero_key = |intent: &mut Intent| {
        let key = intent.key();
        let zero = intent.int(0);
        intent.call("core:equal", &[key, zero])
    };
    match consumer {
        Consumer::Case => {
            let when = zero_key(intent);
            let key = intent.key();
            let q = intent.q();
            intent.call("core:case_when", &[when, key, q])
        }
        Consumer::And => {
            let key = intent.key();
            let left = intent.positive(key);
            let q = intent.q();
            let right = intent.positive(q);
            intent.call("core:and", &[left, right])
        }
        Consumer::Or => {
            let left = zero_key(intent);
            let q = intent.q();
            let right = intent.positive(q);
            intent.call("core:or", &[left, right])
        }
        Consumer::Nested => {
            let when = zero_key(intent);
            let key = intent.key();
            let then = intent.key();
            let positive = intent.positive(key);
            let (a, b) = (intent.q(), intent.q());
            let sum = intent.call("core:add", &[a, b]);
            let q = intent.q();
            let inner = intent.call("core:case_when", &[positive, sum, q]);
            intent.call("core:case_when", &[when, then, inner])
        }
        Consumer::Pass => intent.q(),
        Consumer::Plus => {
            let q = intent.q();
            let key = intent.key();
            intent.call("core:add", &[q, key])
        }
        Consumer::Condition => {
            let q = intent.q();
            let when = intent.positive(q);
            let key = intent.key();
            let q = intent.q();
            intent.call("core:case_when", &[when, key, q])
        }
    }
}

/// `SELECT geom, key, <consumers> FROM (SELECT pickup AS geom, key,
/// key / key AS q FROM trips) d`, or, `merged`, the consumers over the Read.
fn consumer_plan(merged: bool, offset: u32, consumers: &[Consumer]) -> NormalizedPlan {
    let mut intent = Intent {
        offset,
        placed: merged,
        expressions: vec![],
    };
    let r = |id: u32| RelationId(id + offset);
    let mut relations = vec![read(offset, "trips", &[(0, 10 + offset), (1, 11 + offset)])];
    let (geom, key) = if merged {
        (intent.field(10), intent.field(11))
    } else {
        let (geom, key) = (intent.field(10), intent.field(11));
        let q = intent.quotient();
        relations.push(relation(
            30 + offset,
            RelationKind::Project {
                input: r(0),
                expressions: vec![
                    named(20 + offset, "geom", geom),
                    named(21 + offset, "key", key),
                    named(22 + offset, "q", q),
                ],
            },
        ));
        (intent.field(20), intent.field(21))
    };
    let mut items = vec![
        named(51 + offset, "geom", geom),
        named(52 + offset, "key", key),
    ];
    for (i, written) in consumers.iter().enumerate() {
        let expression = consumer(&mut intent, *written);
        items.push(named(53 + offset + i as u32, &format!("x{i}"), expression));
    }
    relations.push(relation(
        50 + offset,
        RelationKind::Project {
            input: r(if merged { 0 } else { 30 }),
            expressions: items,
        },
    ));
    NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations,
        expressions: intent.expressions,
        root: Root::Relation { relation: r(50) },
    }
}

/// Whether some Project reads another Project.
fn chained(plan: &CanonicalPlan) -> bool {
    let graph = plan.graph();
    graph.relations.iter().any(|r| match r.kind {
        BoundRelationKind::Project { input, .. } => graph
            .relations
            .iter()
            .any(|i| i.id == input && matches!(i.kind, BoundRelationKind::Project { .. })),
        _ => false,
    })
}

#[test]
fn conditional_consumers_bind_as_their_substituted_definitions() {
    use Consumer::*;
    // Each consumer set and its uses of `q`.
    for (consumers, uses) in [
        (&[Case][..], 1),
        (&[And], 1),
        (&[Or], 1),
        (&[Nested], 3),
        (&[Case, Nested], 4),
    ] {
        let original = consumer_plan(false, 0, consumers);
        same(&original, &consumer_plan(true, 1000, consumers));
        restores(&original);
        let canonical = bound(&original, &trips());
        assert!(
            !chained(&canonical),
            "{consumers:?}: {}",
            canonical.explain()
        );
        let domains = division_domains(&canonical);
        assert_eq!(
            domains.len(),
            uses,
            "{consumers:?}: {}",
            canonical.explain()
        );
        assert!(domains
            .iter()
            .all(|kind| matches!(kind, BoundRelationKind::Read { .. })));
        let graph = canonical.graph();
        let BoundRoot::Relation { relation } = graph.root else {
            unreachable!()
        };
        let root = graph.relations.iter().find(|r| r.id == relation).unwrap();
        assert_eq!(root.active_geometry, Some(FieldId(51)), "{consumers:?}");
        assert_eq!(
            graph
                .result
                .fields
                .iter()
                .map(|f| f.name.as_str())
                .take(2)
                .collect::<Vec<_>>(),
            ["geom", "key"]
        );
    }
}

#[test]
fn strict_consumers_keep_both_projects() {
    use Consumer::*;
    // `q` is read on every row by some item, beside any conditional read.
    for consumers in [
        &[Plus][..],
        &[Condition],
        &[Case, Pass],
        &[Case, Plus],
        &[Or, Condition],
    ] {
        let original = consumer_plan(false, 0, consumers);
        restores(&original);
        let canonical = bound(&original, &trips());
        assert!(
            chained(&canonical),
            "{consumers:?}: {}",
            canonical.explain()
        );
        assert_eq!(division_domains(&canonical).len(), 1, "{consumers:?}");
    }
}

#[test]
fn conditional_consumers_keep_shared_projects() {
    let mut original = consumer_plan(false, 0, &[Consumer::Case]);
    let other = original.expressions.len() as u32;
    original.expressions.push(expression(
        other,
        ExprKind::Field {
            reference: FieldRef::Id { field: FieldId(22) },
        },
    ));
    let on = other + 1;
    original.expressions.push(expression(
        on,
        ExprKind::Literal {
            value: Literal::Boolean(true),
            value_type: ValueType::boolean(false),
        },
    ));
    original.relations.extend([
        relation(
            60,
            RelationKind::Project {
                input: RelationId(30),
                expressions: vec![named(61, "other", other)],
            },
        ),
        relation(
            70,
            RelationKind::Join {
                left: RelationId(50),
                right: RelationId(60),
                join: JoinKind::Inner,
                condition: ExprId(on),
            },
        ),
    ]);
    original.root = Root::Relation {
        relation: RelationId(70),
    };
    restores(&original);
    let canonical = bound(&original, &trips());
    assert!(chained(&canonical), "{}", canonical.explain());
    assert_eq!(division_domains(&canonical).len(), 1);
}

#[test]
fn conditional_consumers_merge_through_chained_computed_projects() {
    // `SELECT CASE WHEN key = 0 THEN key ELSE r END AS x FROM (SELECT key,
    // q + q AS r FROM d) e`: the middle Project reads `q` on every row, the
    // outer reads `r` only where `key` is nonzero, so both merge.
    let chain = |merged: bool, offset: u32| {
        let mut intent = Intent {
            offset,
            placed: merged,
            expressions: vec![],
        };
        let r = |id: u32| RelationId(id + offset);
        let mut relations = vec![read(offset, "trips", &[(0, 10 + offset), (1, 11 + offset)])];
        let (key, then, sum) = if merged {
            let key = intent.field(11);
            let zero = intent.int(0);
            let when = intent.call("core:equal", &[key, zero]);
            let then = intent.field(11);
            let (a, b) = (intent.quotient(), intent.quotient());
            (when, then, intent.call("core:add", &[a, b]))
        } else {
            let (geom, key) = (intent.field(10), intent.field(11));
            let q = intent.quotient();
            relations.push(relation(
                30 + offset,
                RelationKind::Project {
                    input: r(0),
                    expressions: vec![
                        named(20 + offset, "geom", geom),
                        named(21 + offset, "key", key),
                        named(22 + offset, "q", q),
                    ],
                },
            ));
            let key = intent.field(21);
            let (a, b) = (intent.field(22), intent.field(22));
            let sum = intent.call("core:add", &[a, b]);
            relations.push(relation(
                40 + offset,
                RelationKind::Project {
                    input: r(30),
                    expressions: vec![named(41 + offset, "key", key), named(42 + offset, "r", sum)],
                },
            ));
            let key = intent.field(41);
            let zero = intent.int(0);
            let when = intent.call("core:equal", &[key, zero]);
            let then = intent.field(41);
            (when, then, intent.field(42))
        };
        let x = intent.call("core:case_when", &[key, then, sum]);
        relations.push(relation(
            50 + offset,
            RelationKind::Project {
                input: r(if merged { 0 } else { 40 }),
                expressions: vec![named(51 + offset, "x", x)],
            },
        ));
        NormalizedPlan {
            schema_digest: cugeo_geometry_plan::plan_schema_digest(),
            relations,
            expressions: intent.expressions,
            root: Root::Relation { relation: r(50) },
        }
    };
    let original = chain(false, 0);
    same(&original, &chain(true, 1000));
    restores(&original);
    let canonical = bound(&original, &trips());
    assert!(!chained(&canonical), "{}", canonical.explain());
    assert_eq!(division_domains(&canonical).len(), 2);
}
