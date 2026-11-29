// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! PostgreSQL `remove_unused_subquery_outputs` replaces unread expressions
//! with NULL; unread initplans are lazy. Multiply referenced or MATERIALIZED
//! CTEs may evaluate unread outputs, while cuGeo drops unread shared outputs
//! and their errors do not surface. The catalog admits no volatile or
//! set-returning operations; adding either requires retaining their
//! evaluation. Active geometry keeps its identity.

use crate::{dto::*, plan::*};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn drop_unread_outputs(plan: &mut NormalizedPlan, graph: &PlanGraph) -> bool {
    let read = read_fields(graph);
    let removable_joins = scalar_joins_unread(graph, &read);
    let active: BTreeMap<RelationId, FieldId> = graph
        .relations
        .iter()
        .filter_map(|relation| Some((relation.id, relation.active_geometry?)))
        .collect();
    let mut changed = false;
    for relation in &mut plan.relations {
        let active = active.get(&relation.id).copied();
        match &mut relation.kind {
            RelationKind::Project { expressions, .. } => {
                let before = expressions.len();
                expressions
                    .retain(|item| read.contains(&item.output) || Some(item.output) == active);
                changed |= expressions.len() != before;
            }
            RelationKind::Aggregate { aggregates, .. } => {
                if aggregates
                    .iter()
                    .any(|a| matches!(a.aggregate, AggregateKind::Unsupported { .. }))
                {
                    continue;
                }
                let before = aggregates.len();
                // COUNT(*) preserves groups without evaluating unread arguments.
                if aggregates.iter().all(|a| !read.contains(&a.output)) {
                    let Some(first) = aggregates.first() else {
                        continue;
                    };
                    let count = AggregateExpr {
                        output: first.output,
                        name: first.name.clone(),
                        aggregate: AggregateKind::CountRows,
                        distinct: false,
                        filter: None,
                        order: vec![],
                    };
                    if aggregates.len() == 1 && aggregates[0] == count {
                        continue;
                    }
                    *aggregates = vec![count];
                    changed = true;
                    continue;
                }
                aggregates.retain(|aggregate| read.contains(&aggregate.output));
                changed |= aggregates.len() != before;
            }
            RelationKind::Window { functions, .. } => {
                // Unread functions go; when none is read the first becomes
                // ROW_NUMBER(), which never fails, and the rows pass through.
                if functions.iter().all(|f| !read.contains(&f.output)) {
                    let Some(first) = functions.first() else {
                        continue;
                    };
                    let row_number = WindowExpr {
                        output: first.output,
                        name: first.name.clone(),
                        function: WindowFunction::RowNumber,
                        frame: WindowFrame::default(),
                    };
                    if functions.len() == 1 && functions[0] == row_number {
                        continue;
                    }
                    *functions = vec![row_number];
                    changed = true;
                    continue;
                }
                let before = functions.len();
                functions.retain(|function| read.contains(&function.output));
                changed |= functions.len() != before;
            }
            _ => {}
        }
    }
    if !removable_joins.is_empty() {
        replace_relations(plan, &removable_joins);
        changed = true;
    }
    changed
}

/// Whether an operation's evaluation is observable when its value is unread
/// (volatile or set-returning). The catalog declares none.
fn demanded_regardless(_operation: crate::catalog::Operation) -> bool {
    false
}

/// Every field some consumer reads or the result exposes.
fn read_fields(graph: &PlanGraph) -> BTreeSet<FieldId> {
    let expressions = &graph.expressions;
    // The producer of every field a Project item or aggregate defines, and
    // the declared type of every field.
    let mut producers: BTreeMap<FieldId, Vec<OccurrenceId>> = BTreeMap::new();
    let mut types: BTreeMap<FieldId, &ValueType> = BTreeMap::new();
    let mut pending: Vec<OccurrenceId> = Vec::new();
    for relation in &graph.relations {
        for field in &relation.fields {
            types.insert(field.field.id, &field.field.value_type);
        }
        match &relation.kind {
            BoundRelationKind::Project {
                expressions: items, ..
            } => {
                for (item, field) in items.iter().zip(&relation.fields) {
                    producers.entry(field.field.id).or_default().push(*item);
                }
            }
            BoundRelationKind::Aggregate {
                keys, aggregates, ..
            } => {
                pending.extend(keys.iter().copied());
                // The binder admits no aggregate ORDER BY, so an aggregate
                // reads only its argument and its FILTER condition.
                for aggregate in aggregates {
                    producers
                        .entry(aggregate.output)
                        .or_default()
                        .extend(aggregate.argument.into_iter().chain(aggregate.filter));
                }
            }
            BoundRelationKind::Filter { condition, .. }
            | BoundRelationKind::Join { condition, .. } => pending.push(*condition),
            BoundRelationKind::KnnJoin { query, target, .. } => {
                pending.extend([*query, *target]);
            }
            BoundRelationKind::Sort { keys, .. } => {
                pending.extend(keys.iter().map(|key| key.expression));
            }
            BoundRelationKind::Window {
                partition,
                order,
                functions,
                ..
            } => {
                // Partition and order decide every function's value; a
                // function's arguments are read only when its output is.
                pending.extend(partition.iter().copied());
                pending.extend(order.iter().map(|key| key.expression));
                for function in functions {
                    producers
                        .entry(function.output)
                        .or_default()
                        .extend(function.arguments.iter().copied());
                }
            }
            BoundRelationKind::Unit
            | BoundRelationKind::Read { .. }
            | BoundRelationKind::Limit { .. }
            | BoundRelationKind::Scalarize { .. } => {}
        }
    }
    if let BoundRoot::Evaluate { expression, .. } = &graph.root {
        pending.push(*expression);
    }
    // An occurrence whose evaluation is observable is read wherever it is.
    pending.extend(
        expressions
            .iter()
            .filter_map(|expression| match &expression.kind {
                BoundExprKind::Call { operation, .. } if demanded_regardless(*operation) => {
                    Some(expression.id)
                }
                _ => None,
            }),
    );
    let mut read: BTreeSet<FieldId> = BTreeSet::new();
    let mut fields: Vec<FieldId> = graph.result.fields.iter().map(|field| field.id).collect();
    let mut visited: BTreeSet<OccurrenceId> = BTreeSet::new();
    loop {
        if let Some(field) = fields.pop() {
            if !read.insert(field) {
                continue;
            }
            if let Some(produced) = producers.get(&field) {
                pending.extend(produced.iter().copied());
            }
            if let Some(value_type) = types.get(&field) {
                fields.extend(super::reads::per_value_sources(value_type));
            }
            continue;
        }
        let Some(occurrence) = pending.pop() else {
            break;
        };
        if !visited.insert(occurrence) {
            continue;
        }
        match &expressions[occurrence.0 as usize].kind {
            BoundExprKind::Field { field } => fields.push(*field),
            BoundExprKind::Call { arguments, .. } => pending.extend(arguments.iter().copied()),
            BoundExprKind::Literal { .. } | BoundExprKind::Parameter { .. } => {}
        }
    }
    read
}

/// Joins `(join, kept input)` whose other input is a scalar subquery (a
/// Scalarize, exactly one row) that the join pairs with every row (an
/// always-true inner or left join condition) and none of whose fields is
/// read: the join is its kept input.
fn scalar_joins_unread(
    graph: &PlanGraph,
    read: &BTreeSet<FieldId>,
) -> BTreeMap<RelationId, RelationId> {
    let relations: BTreeMap<RelationId, &BoundRelation> =
        graph.relations.iter().map(|r| (r.id, r)).collect();
    let scalar = |id: &RelationId| {
        relations.get(id).is_some_and(|relation| {
            matches!(relation.kind, BoundRelationKind::Scalarize { .. })
                && relation.fields.iter().all(|f| !read.contains(&f.field.id))
        })
    };
    let mut joins = BTreeMap::new();
    for relation in &graph.relations {
        let BoundRelationKind::Join {
            left,
            right,
            join,
            condition,
        } = &relation.kind
        else {
            continue;
        };
        let always = matches!(
            graph.expressions[condition.0 as usize].kind,
            BoundExprKind::Literal {
                value: Literal::Boolean(true)
            }
        );
        if !always {
            continue;
        }
        match join {
            JoinKind::Inner | JoinKind::Left if scalar(right) => {
                joins.insert(relation.id, *left);
            }
            JoinKind::Inner if scalar(left) => {
                joins.insert(relation.id, *right);
            }
            _ => {}
        }
    }
    joins
}

/// Replace every reference to a key of `replaced` by its value (chains
/// resolved), then drop the relations nothing reaches from the root.
fn replace_relations(plan: &mut NormalizedPlan, replaced: &BTreeMap<RelationId, RelationId>) {
    let resolve = |mut id: RelationId| {
        while let Some(next) = replaced.get(&id) {
            id = *next;
        }
        id
    };
    for relation in &mut plan.relations {
        for input in inputs_mut(&mut relation.kind) {
            *input = resolve(*input);
        }
    }
    match &mut plan.root {
        Root::Relation { relation } => *relation = resolve(*relation),
        Root::Evaluate { left, right, .. } => {
            for side in [left, right].into_iter().flatten() {
                *side = resolve(*side);
            }
        }
    }
    let mut reached = BTreeSet::new();
    let mut pending: Vec<RelationId> = match &plan.root {
        Root::Relation { relation } => vec![*relation],
        Root::Evaluate { left, right, .. } => left.iter().chain(right.iter()).copied().collect(),
    };
    let by_id: BTreeMap<RelationId, usize> = plan
        .relations
        .iter()
        .enumerate()
        .map(|(index, relation)| (relation.id, index))
        .collect();
    while let Some(id) = pending.pop() {
        if !reached.insert(id) {
            continue;
        }
        if let Some(&index) = by_id.get(&id) {
            pending.extend(inputs(&plan.relations[index].kind));
        }
    }
    plan.relations
        .retain(|relation| reached.contains(&relation.id));
}

fn inputs(kind: &RelationKind) -> Vec<RelationId> {
    kind.inputs()
}

fn inputs_mut(kind: &mut RelationKind) -> Vec<&mut RelationId> {
    kind.inputs_mut()
}
