// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Evaluation demand: a proof that a use of a geometry operand evaluates it
//! on every row of the Read the operand decodes, so that a family refusal
//! the operand's declaration or statistics support holds at planning.
//!
//! The proof is positive and fails closed: it holds only for the shapes it
//! recognizes, and any other shape is "not proven", so the query plans and
//! the rows it evaluates decide at run time (with the same refusal class).
//! Recognized:
//! - between the Read and the relation the use evaluates over, only
//!   Projects, Sorts and Windows (they neither add nor remove rows);
//! - a call reached from its root only through the strict operations of
//!   [`evaluates_every_argument`], with that root a Project item, a Filter's
//!   whole condition, a Sort key, a Window partition or order key, or an
//!   Aggregate key or argument of an Aggregate without FILTER;
//! - a join of kind INNER or LEFT, which decodes its input relations whole;
//! - above the owning relation, a single chain of Sorts, Windows, Projects
//!   and FILTER-free Aggregates to the plan's root relation. When a value
//!   the owner computes (a Project item, an Aggregate key or value) carries
//!   the evaluation rather than its rows (a Filter's condition, a Sort or
//!   Window key, a join), each Project above passes that value on as a plain
//!   field item and each Aggregate above takes it as a plain field argument,
//!   so the plan's output holds it.
//!
//! Not proven, among others: LIMIT or OFFSET, Filters and Joins above the
//! owner (a qual can be pushed below it), semi- and anti-joins (EXISTS),
//! window function arguments, CASE, COALESCE, AND, OR, IN, scalar
//! subqueries, a value no output holds, and a relation with more than one
//! consumer.
//!
//! The opposite fact, that no executed stage reads a Read's rows
//! ([`Analysis::unread`]), holds when every chain of consumers from the Read
//! to the root relation passes a LIMIT 0, which pulls no input.

use super::analysis::Analysis;
use cugeo_geometry_plan::{
    catalog::Operation, BoundExprKind, BoundRelationKind, BoundRoot, EvaluationDomain, FieldId,
    FieldLineage, JoinKind, OccurrenceId, RelationId,
};
use std::collections::BTreeSet;

/// Which rows of an operand's Read a use evaluates.
#[derive(Clone, Copy, Debug)]
pub(super) enum Demand {
    /// A scalar call, over the rows of its evaluation domain.
    Call(OccurrenceId),
    /// A join, which decodes its input relations' rows whole.
    JoinSides(RelationId),
}

/// What carries an evaluation from its owning relation to the plan's output.
#[derive(Clone, Copy, Debug)]
enum Carry {
    /// The owner's rows: every row it consumes is evaluated.
    Rows,
    /// A value the owner computes, as this field.
    Value(FieldId),
}

/// Whether a call of `operation` evaluates each argument on every row it is
/// evaluated on: strict operations with no short-circuit or selective
/// argument.
const fn evaluates_every_argument(operation: Operation) -> bool {
    matches!(
        operation,
        Operation::Intersection
            | Operation::Difference
            | Operation::Union
            | Operation::SymDifference
            | Operation::MakeValid
            | Operation::UnaryUnion
            | Operation::Area
            | Operation::Length
            | Operation::Perimeter
            | Operation::DistanceSphere
            | Operation::IsEmpty
            | Operation::NPoints
            | Operation::AsText
            | Operation::AsEwkt
            | Operation::Srid
            | Operation::AsBinary
            | Operation::AsEwkb
            | Operation::Centroid
            | Operation::Envelope
            | Operation::ConvexHull
            | Operation::Boundary
            | Operation::Not
            | Operation::IsNull
            | Operation::Equal
            | Operation::LessThan
            | Operation::LessEqual
            | Operation::Add
            | Operation::Subtract
            | Operation::Multiply
            | Operation::ToFloat64
            | Operation::ToInt64
    )
}

impl Analysis<'_> {
    /// Whether no executed stage reads the rows of `read`: every chain of
    /// consumers from it passes a LIMIT 0 before it ends, at the root
    /// relation or at any relation nothing consumes.
    pub(super) fn unread(&self, read: RelationId) -> bool {
        let mut pending = vec![read];
        let mut seen = BTreeSet::new();
        while let Some(relation) = pending.pop() {
            if !seen.insert(relation) {
                continue;
            }
            let consumers = self
                .consumer_relations
                .get(&relation)
                .map_or(&[][..], Vec::as_slice);
            if consumers.is_empty() {
                return false;
            }
            for consumer in consumers {
                match self.relations.get(consumer).map(|r| &r.kind) {
                    Some(BoundRelationKind::Limit { count: 0, .. }) => {}
                    Some(_) => pending.push(*consumer),
                    None => return false,
                }
            }
        }
        true
    }

    /// Whether every chain of consumers from `read` meets a step that can
    /// only drop its rows (a Filter, a LIMIT, an Aggregate, a SCALARIZE, or
    /// a SEMI or ANTI join) before the root relation and before any step
    /// that holds them (a Sort or Window, or a join that emits pairs, which
    /// may also repeat a row), passing only Projects on the way. A stream of
    /// such a Read keeps only the rows each chunk passes; `false` for a Read
    /// whose rows reach the result, or a holding step, unreduced.
    pub(super) fn rows_reduced_per_chunk(&self, read: RelationId) -> bool {
        let mut pending = vec![read];
        let mut seen = BTreeSet::new();
        while let Some(relation) = pending.pop() {
            if !seen.insert(relation) {
                continue;
            }
            let consumers = self
                .consumer_relations
                .get(&relation)
                .map_or(&[][..], Vec::as_slice);
            if consumers.is_empty() {
                return false;
            }
            for consumer in consumers {
                match self.relations.get(consumer).map(|r| &r.kind) {
                    Some(BoundRelationKind::Project { .. }) => pending.push(*consumer),
                    Some(
                        BoundRelationKind::Filter { .. }
                        | BoundRelationKind::Limit { .. }
                        | BoundRelationKind::Aggregate { .. }
                        | BoundRelationKind::Scalarize { .. }
                        | BoundRelationKind::Join {
                            join: JoinKind::Semi | JoinKind::Anti,
                            ..
                        },
                    ) => {}
                    _ => return false,
                }
            }
        }
        true
    }

    /// Whether `demand` provably evaluates `operand` on every row of the
    /// Read it decodes (see the module documentation); `false` when the
    /// shape is not one the proof recognizes.
    pub(super) fn demands_every_read_row(&self, demand: Demand, operand: OccurrenceId) -> bool {
        let Some((read, _)) = self.decoded_source(operand, 0) else {
            return false;
        };
        match demand {
            Demand::Call(call) => {
                let Some(EvaluationDomain::Rows { relation }) =
                    self.expression(call).map(|e| &e.domain)
                else {
                    return false;
                };
                let Some(root) = self.strict_root(call) else {
                    return false;
                };
                let Some((owner, carry)) = self.root_owner(root) else {
                    return false;
                };
                self.whole_rows(*relation, read) && self.demanded(owner, carry)
            }
            Demand::JoinSides(join) => match self.relations.get(&join).map(|r| &r.kind) {
                Some(BoundRelationKind::Join {
                    left,
                    right,
                    join: JoinKind::Inner | JoinKind::Left,
                    ..
                }) => {
                    (self.whole_rows(*left, read) || self.whole_rows(*right, read))
                        && self.demanded(join, Carry::Rows)
                }
                _ => false,
            },
        }
    }

    /// The root occurrence above `call` when every call between them
    /// evaluates every argument.
    fn strict_root(&self, call: OccurrenceId) -> Option<OccurrenceId> {
        let parents = self.parents();
        let mut node = call;
        while let Some(parent) = parents.get(&node) {
            let (operation, _) = self.call(*parent)?;
            if !evaluates_every_argument(operation) {
                return None;
            }
            node = *parent;
        }
        Some(node)
    }

    /// The relation evaluating `root` on every row of its input, and what
    /// carries that evaluation to its consumers.
    fn root_owner(&self, root: OccurrenceId) -> Option<(RelationId, Carry)> {
        let value = |relation: &cugeo_geometry_plan::BoundRelation| {
            relation
                .fields
                .iter()
                .find(|f| {
                    matches!(f.lineage, FieldLineage::Expression { occurrence } if occurrence == root)
                })
                .map(|f| Carry::Value(f.field.id))
        };
        self.relations.values().find_map(|relation| {
            let carry = match &relation.kind {
                BoundRelationKind::Project { expressions, .. } if expressions.contains(&root) => {
                    value(relation)?
                }
                BoundRelationKind::Filter { condition, .. } if *condition == root => Carry::Rows,
                BoundRelationKind::Sort { keys, .. }
                    if keys.iter().any(|key| key.expression == root) =>
                {
                    Carry::Rows
                }
                BoundRelationKind::Window {
                    partition, order, ..
                } if partition.contains(&root)
                    || order.iter().any(|key| key.expression == root) =>
                {
                    Carry::Rows
                }
                BoundRelationKind::Aggregate {
                    keys, aggregates, ..
                } if aggregates.iter().all(|a| a.filter.is_none()) => {
                    match aggregates.iter().find(|a| a.argument == Some(root)) {
                        Some(aggregate) => Carry::Value(aggregate.output),
                        None if keys.contains(&root) => value(relation)?,
                        None => return None,
                    }
                }
                _ => return None,
            };
            Some((relation.id, carry))
        })
    }

    /// Whether every row of `read` reaches `relation`: only Projects, Sorts
    /// and Windows lie between them.
    fn whole_rows(&self, mut relation: RelationId, read: RelationId) -> bool {
        for _ in 0..=self.relations.len() {
            if relation == read {
                return true;
            }
            relation = match self.relations.get(&relation).map(|r| &r.kind) {
                Some(
                    BoundRelationKind::Project { input, .. }
                    | BoundRelationKind::Sort { input, .. }
                    | BoundRelationKind::Window { input, .. },
                ) => *input,
                _ => return false,
            };
        }
        false
    }

    /// Whether the plan consumes every row of `relation` and, for a value
    /// `carry`, outputs that value: one chain of consumers to the root
    /// relation, each a Sort, Window, Project or FILTER-free Aggregate, with
    /// a carried value passed on as a plain field item or argument.
    fn demanded(&self, mut relation: RelationId, mut carry: Carry) -> bool {
        let BoundRoot::Relation { relation: root } = self.plan.graph().root else {
            return false;
        };
        for _ in 0..=self.relations.len() {
            let consumers = self
                .consumer_relations
                .get(&relation)
                .map_or(&[][..], Vec::as_slice);
            if relation == root {
                return consumers.is_empty();
            }
            let [consumer] = consumers else {
                return false;
            };
            let Some(bound) = self.relations.get(consumer) else {
                return false;
            };
            let plain = |occurrence: OccurrenceId, field: FieldId| {
                self.expression(occurrence)
                    .is_some_and(|e| e.kind == BoundExprKind::Field { field })
            };
            carry = match (&bound.kind, carry) {
                (BoundRelationKind::Sort { .. } | BoundRelationKind::Window { .. }, _)
                | (BoundRelationKind::Project { .. }, Carry::Rows) => carry,
                (BoundRelationKind::Project { .. }, Carry::Value(field)) => {
                    let Some(item) = bound.fields.iter().find(|f| {
                        matches!(f.lineage, FieldLineage::Expression { occurrence } if plain(occurrence, field))
                    }) else {
                        return false;
                    };
                    Carry::Value(item.field.id)
                }
                (BoundRelationKind::Aggregate { aggregates, .. }, _)
                    if aggregates.iter().any(|a| a.filter.is_some()) =>
                {
                    return false;
                }
                (BoundRelationKind::Aggregate { .. }, Carry::Rows) => Carry::Rows,
                (BoundRelationKind::Aggregate { aggregates, .. }, Carry::Value(field)) => {
                    let Some(aggregate) = aggregates
                        .iter()
                        .find(|a| a.argument.is_some_and(|argument| plain(argument, field)))
                    else {
                        return false;
                    };
                    Carry::Value(aggregate.output)
                }
                _ => return false,
            };
            relation = *consumer;
        }
        false
    }
}
