// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Guards over computed Project items. A Filter over an unshared scalar
//! Project that reads some computed item only conditionally (a CASE arm, a
//! Boolean operand not sharing the read with its peer, or any conjunct of
//! a qual list another conjunct does not read it in) binds as the Filter
//! below that Project, each use
//! of a computed item replaced by its own copy of the item's definition, so
//! the select list is evaluated only on kept rows (PostgreSQL substitutes a
//! pulled-up subquery's target expressions into its quals). A guard that
//! reads every computed item on every row stays above the Project: the move
//! would evaluate the same rows twice. Each moving test binds the written
//! intent and the intent written in that form with renamed IDs.
use crate::common::*;
use cugeo_geometry_plan::*;

pub(crate) fn trips() -> SchemaSnapshot {
    SchemaSnapshot {
        version: "projection-demand:1".into(),
        inputs: vec![InputSchema {
            name: "trips".into(),
            fields: vec![
                field(0, "pickup", ValueType::geometry([Family::Point], false)),
                field(1, "key", ValueType::int64(true)),
            ],
            shape: Shape::Relation,
            row_domain: "trip-rows".into(),
            active_geometry: Some(FieldId(0)),
            host: None,
        }],
        ..Default::default()
    }
}

/// Intent under construction; every ID is offset by `offset`. `placed`
/// writes the Project's fields as their definitions over the Read.
pub(crate) struct Intent {
    pub(crate) offset: u32,
    pub(crate) placed: bool,
    pub(crate) expressions: Vec<Expression>,
}

impl Intent {
    pub(crate) fn push(&mut self, kind: ExprKind) -> u32 {
        let id = self.offset + self.expressions.len() as u32;
        self.expressions.push(expression(id, kind));
        id
    }
    pub(crate) fn field(&mut self, field: u32) -> u32 {
        self.push(ExprKind::Field {
            reference: FieldRef::Id {
                field: FieldId(field + self.offset),
            },
        })
    }
    pub(crate) fn call(&mut self, operation: &str, arguments: &[u32]) -> u32 {
        self.push(ExprKind::Call {
            operation: operation.into(),
            arguments: arguments.iter().map(|id| ExprId(*id)).collect(),
        })
    }
    pub(crate) fn int(&mut self, value: i64) -> u32 {
        self.push(ExprKind::Literal {
            value: Literal::Int64(value),
            value_type: ValueType::int64(false),
        })
    }
    pub(crate) fn null_boolean(&mut self) -> u32 {
        self.push(ExprKind::Literal {
            value: Literal::Null,
            value_type: ValueType::boolean(true),
        })
    }
    /// `key / key` over the Read's key.
    pub(crate) fn quotient(&mut self) -> u32 {
        let (a, b) = (self.field(11), self.field(11));
        self.call("core:divide", &[a, b])
    }
    /// The Project's `key`: its passthrough source once placed.
    pub(crate) fn key(&mut self) -> u32 {
        self.field(if self.placed { 11 } else { 21 })
    }
    /// The Project's `q`: its own copy of `key / key` once placed.
    pub(crate) fn q(&mut self) -> u32 {
        if self.placed {
            self.quotient()
        } else {
            self.field(22)
        }
    }
    pub(crate) fn positive(&mut self, value: u32) -> u32 {
        let zero = self.int(0);
        self.call("core:less_than", &[zero, value])
    }
}

#[derive(Clone, Copy, Debug)]
enum Guard {
    /// `0 < q`
    Alias,
    /// `0 < key AND 0 < q`
    AndSource,
    /// `0 < q AND 0 < key`
    AliasFirst,
    /// `0 < q OR q IS NULL`
    RepeatedOr,
    /// `CASE WHEN key = 0 THEN NULL ELSE 0 < q END`
    Case,
    /// `CASE WHEN q IS NULL THEN NULL ELSE (0 < q OR key IS NULL) AND 0 < q END`
    Nested,
}

/// Guards whose computed reads may be substituted into Boolean operands or CASE arms.
const CONDITIONAL: [Guard; 3] = [Guard::AndSource, Guard::AliasFirst, Guard::Case];

/// Guards that read `q` on every row, beside any conditional reads.
const STRICT: [Guard; 3] = [Guard::Alias, Guard::RepeatedOr, Guard::Nested];

fn guard(intent: &mut Intent, guard: Guard) -> u32 {
    match guard {
        Guard::Alias => {
            let q = intent.q();
            intent.positive(q)
        }
        Guard::AndSource => {
            let key = intent.key();
            let left = intent.positive(key);
            let q = intent.q();
            let right = intent.positive(q);
            intent.call("core:and", &[left, right])
        }
        Guard::AliasFirst => {
            let q = intent.q();
            let left = intent.positive(q);
            let key = intent.key();
            let right = intent.positive(key);
            intent.call("core:and", &[left, right])
        }
        Guard::RepeatedOr => {
            let q = intent.q();
            let left = intent.positive(q);
            let q = intent.q();
            let right = intent.call("core:is_null", &[q]);
            intent.call("core:or", &[left, right])
        }
        Guard::Case => {
            let key = intent.key();
            let zero = intent.int(0);
            let when = intent.call("core:equal", &[key, zero]);
            let null = intent.null_boolean();
            let q = intent.q();
            let otherwise = intent.positive(q);
            intent.call("core:case_when", &[when, null, otherwise])
        }
        Guard::Nested => {
            let q = intent.q();
            let when = intent.call("core:is_null", &[q]);
            let null = intent.null_boolean();
            let q = intent.q();
            let positive = intent.positive(q);
            let key = intent.key();
            let missing = intent.call("core:is_null", &[key]);
            let either = intent.call("core:or", &[positive, missing]);
            let q = intent.q();
            let positive = intent.positive(q);
            let both = intent.call("core:and", &[either, positive]);
            intent.call("core:case_when", &[when, null, both])
        }
    }
}

/// `SELECT * FROM (SELECT pickup AS geom, key, key / key AS q FROM trips) d
/// WHERE <guard>`, or, `placed`, the guard as a Filter on the Read below
/// that select list.
fn alias_guard(placed: bool, offset: u32, written: Guard) -> NormalizedPlan {
    let mut intent = Intent {
        offset,
        placed,
        expressions: vec![],
    };
    let geom = intent.field(10);
    let key = intent.field(11);
    let q = intent.quotient();
    let condition = guard(&mut intent, written);
    let r = |id: u32| RelationId(id + offset);
    let (project_input, filter_input, root) = if placed {
        (r(40), r(0), r(30))
    } else {
        (r(0), r(30), r(40))
    };
    NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![
            read(r(0).0, "trips", &[(0, 10 + offset), (1, 11 + offset)]),
            relation(
                r(30).0,
                RelationKind::Project {
                    input: project_input,
                    expressions: vec![
                        named(20 + offset, "geom", geom),
                        named(21 + offset, "key", key),
                        named(22 + offset, "q", q),
                    ],
                },
            ),
            relation(
                r(40).0,
                RelationKind::Filter {
                    input: filter_input,
                    condition: ExprId(condition),
                },
            ),
        ],
        expressions: intent.expressions,
        root: Root::Relation { relation: root },
    }
}

pub(crate) fn same(left: &NormalizedPlan, right: &NormalizedPlan) {
    let (left, right) = (bound(left, &trips()), bound(right, &trips()));
    assert!(
        left.semantically_equivalent(&right),
        "{}\n  is not bound like\n{}",
        left.explain(),
        right.explain()
    );
    assert_eq!(left.plan_fingerprint(), right.plan_fingerprint());
}

pub(crate) fn restores(plan: &NormalizedPlan) {
    let canonical = bound(plan, &trips());
    match restore(
        &canonical.to_wire(),
        &trips(),
        &SemanticEnvironment::default(),
        &CompilerLimits::default(),
    ) {
        BindingOutcome::Bound { plan: restored, .. } => {
            assert_eq!(restored.graph(), canonical.graph());
        }
        outcome => panic!("restore failed: {outcome:#?}"),
    }
}

/// The relation each division occurrence is evaluated over.
pub(crate) fn division_domains(plan: &CanonicalPlan) -> Vec<&BoundRelationKind> {
    let graph = plan.graph();
    graph
        .expressions
        .iter()
        .filter(|e| {
            matches!(
                e.kind,
                BoundExprKind::Call {
                    operation: catalog::Operation::Divide,
                    ..
                }
            )
        })
        .map(|e| {
            let EvaluationDomain::Rows { relation } = e.domain else {
                panic!("row-local division")
            };
            &graph
                .relations
                .iter()
                .find(|r| r.id == relation)
                .unwrap()
                .kind
        })
        .collect()
}

fn assert_result_contract(plan: &CanonicalPlan) {
    let graph = plan.graph();
    assert_eq!(
        graph
            .result
            .fields
            .iter()
            .map(|f| f.name.as_str())
            .collect::<Vec<_>>(),
        ["geom", "key", "q"]
    );
    let BoundRoot::Relation { relation } = graph.root else {
        unreachable!()
    };
    let root = graph.relations.iter().find(|r| r.id == relation).unwrap();
    assert_eq!(root.active_geometry, Some(FieldId(20)));
}

#[test]
fn conditional_alias_guards_bind_as_their_substituted_definitions() {
    for written in CONDITIONAL {
        let original = alias_guard(false, 0, written);
        same(&original, &alias_guard(true, 1000, written));
        restores(&original);
        let canonical = bound(&original, &trips());
        // The select-list quotient sees only kept rows; each guard use of
        // `q` is its own occurrence over the Read.
        let domains = division_domains(&canonical);
        assert_eq!(
            domains
                .iter()
                .filter(|kind| matches!(kind, BoundRelationKind::Filter { .. }))
                .count(),
            1,
            "{written:?}: {}",
            canonical.explain()
        );
        assert!(
            domains.iter().all(|kind| matches!(
                kind,
                BoundRelationKind::Filter { .. } | BoundRelationKind::Read { .. }
            )),
            "{written:?}"
        );
        assert_result_contract(&canonical);
    }
}

#[test]
fn strict_alias_guards_stay_above_the_select_list() {
    for written in STRICT {
        let original = alias_guard(false, 0, written);
        restores(&original);
        let canonical = bound(&original, &trips());
        assert_result_contract(&canonical);
        assert!(
            canonical.graph().relations.iter().any(|r| matches!(
                r.kind,
                BoundRelationKind::Filter {
                    input: RelationId(30),
                    ..
                }
            )),
            "{written:?}: {}",
            canonical.explain()
        );
        assert!(
            division_domains(&canonical)
                .iter()
                .all(|kind| matches!(kind, BoundRelationKind::Read { .. })),
            "{written:?}: {}",
            canonical.explain()
        );
    }
}

#[test]
fn alias_guards_substitute_through_chained_computed_projects() {
    // `SELECT * FROM (SELECT geom, key, q + q AS r FROM d) e
    // WHERE 0 < key AND 0 < r`: the guard reads `r`, whose definition reads
    // `q` twice, only where `key` is positive.
    let chained = |placed: bool, offset: u32| {
        let mut plan = alias_guard(placed, offset, Guard::Alias);
        let mut expressions = std::mem::take(&mut plan.expressions);
        // Keep the Project's definitions (geom, key, key / key).
        expressions.truncate(5);
        let mut intent = Intent {
            offset,
            placed,
            expressions,
        };
        let key = intent.field(if placed { 11 } else { 31 });
        let left = intent.positive(key);
        let right = if placed {
            let (a, b) = (intent.quotient(), intent.quotient());
            let sum = intent.call("core:add", &[a, b]);
            intent.positive(sum)
        } else {
            let r = intent.field(32);
            intent.positive(r)
        };
        let condition = intent.call("core:and", &[left, right]);
        let geom = intent.field(20);
        let key = intent.field(21);
        let (a, b) = (intent.field(22), intent.field(22));
        let r = intent.call("core:add", &[a, b]);
        plan.expressions = intent.expressions;
        let project = |input: u32| {
            relation(
                50 + offset,
                RelationKind::Project {
                    input: RelationId(input + offset),
                    expressions: vec![
                        named(30 + offset, "geom", geom),
                        named(31 + offset, "key", key),
                        named(32 + offset, "r", r),
                    ],
                },
            )
        };
        plan.relations[2].kind = RelationKind::Filter {
            input: RelationId(if placed { 0 } else { 50 } + offset),
            condition: ExprId(condition),
        };
        plan.relations.push(project(30));
        plan.root = Root::Relation {
            relation: RelationId(if placed { 50 } else { 40 } + offset),
        };
        plan
    };
    let original = chained(false, 0);
    same(&original, &chained(true, 1000));
    restores(&original);
}

#[test]
fn alias_guards_keep_shared_projects() {
    // The guarded Project also feeds another consumer: it is not cloned and
    // the guard stays above it.
    let mut original = alias_guard(false, 0, Guard::AndSource);
    let mut intent = Intent {
        offset: 0,
        placed: false,
        expressions: std::mem::take(&mut original.expressions),
    };
    let other = intent.field(22);
    let on = intent.push(ExprKind::Literal {
        value: Literal::Boolean(true),
        value_type: ValueType::boolean(false),
    });
    original.expressions = intent.expressions;
    original.relations.extend([
        relation(
            50,
            RelationKind::Project {
                input: RelationId(30),
                expressions: vec![named(51, "other", other)],
            },
        ),
        relation(
            60,
            RelationKind::Join {
                left: RelationId(40),
                right: RelationId(50),
                join: JoinKind::Inner,
                condition: ExprId(on),
            },
        ),
    ]);
    original.root = Root::Relation {
        relation: RelationId(60),
    };
    let canonical = bound(&original, &trips());
    assert!(canonical.graph().relations.iter().any(|r| matches!(
        r.kind,
        BoundRelationKind::Filter {
            input: RelationId(30),
            ..
        }
    )));
    assert!(division_domains(&canonical)
        .iter()
        .all(|kind| matches!(kind, BoundRelationKind::Read { .. })));
    restores(&original);
}
