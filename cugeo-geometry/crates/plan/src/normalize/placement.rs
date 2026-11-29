// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Conjunct placement preserves order and does not duplicate or infer
//! conditions. Moving a KNN target condition would change its neighbours.
//! Guard placement must not widen the demand for computed expressions.

use super::{demand, Facts, Fresh};
use crate::{catalog::Operation, dto::*, plan::*};
use std::collections::{BTreeMap, BTreeSet};

/// Where one conjunct of a join's ON or WHERE condition can be placed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    Left,
    Right,
    /// Fields of both inputs.
    Both,
    /// No field (a constant conjunct), a field neither input provides, a
    /// name reference, or occurrences that disagree: never moved.
    Other,
}

/// The conjuncts of `condition` in written order (a left-deep `core:and`
/// chain, as frontends write `a AND b AND c`, flattens to `[a, b, c]`).
pub(super) fn conjuncts(plan: &NormalizedPlan, condition: ExprId) -> Vec<ExprId> {
    let mut out = Vec::new();
    let mut pending = vec![condition];
    while let Some(id) = pending.pop() {
        match plan
            .expressions
            .iter()
            .find(|e| e.id == id)
            .map(|e| &e.kind)
        {
            Some(ExprKind::Call {
                operation,
                arguments,
            }) if operation == Operation::And.id() && arguments.len() == 2 => {
                pending.push(arguments[1]);
                pending.push(arguments[0]);
            }
            _ => out.push(id),
        }
    }
    out
}

/// Whether the intent expression tree of `id` refers to fields by id only.
pub(super) fn references_by_id(plan: &NormalizedPlan, id: ExprId) -> bool {
    let mut pending = vec![id];
    while let Some(id) = pending.pop() {
        match plan
            .expressions
            .iter()
            .find(|e| e.id == id)
            .map(|e| &e.kind)
        {
            Some(ExprKind::Field {
                reference: FieldRef::Name { .. },
            })
            | Some(ExprKind::Unsupported { .. })
            | None => return false,
            Some(ExprKind::Call { arguments, .. }) => pending.extend(arguments.iter().copied()),
            _ => {}
        }
    }
    true
}

impl Facts<'_> {
    /// The fields one bound occurrence reads.
    fn fields_read(&self, id: OccurrenceId) -> BTreeSet<FieldId> {
        let mut fields = BTreeSet::new();
        let mut pending = vec![id];
        while let Some(id) = pending.pop() {
            match &self.expression(id).kind {
                BoundExprKind::Field { field } => {
                    fields.insert(*field);
                }
                BoundExprKind::Call { arguments, .. } => pending.extend(arguments.iter().copied()),
                BoundExprKind::Literal { .. } | BoundExprKind::Parameter { .. } => {}
            }
        }
        fields
    }

    fn side(
        &self,
        plan: &NormalizedPlan,
        conjunct: ExprId,
        left: RelationId,
        right: RelationId,
    ) -> Side {
        if !references_by_id(plan, conjunct) {
            return Side::Other;
        }
        let fields = self.agreed(conjunct, |occurrence| Some(self.fields_read(occurrence.id)));
        let Some(fields) = fields else {
            return Side::Other;
        };
        if fields.is_empty() {
            return Side::Other;
        }
        let in_left = fields.iter().filter(|f| self.has_field(left, **f)).count();
        let in_right = fields.iter().filter(|f| self.has_field(right, **f)).count();
        if in_left == fields.len() && in_right == 0 {
            Side::Left
        } else if in_right == fields.len() && in_left == 0 {
            Side::Right
        } else if in_left + in_right == fields.len() && in_left > 0 && in_right > 0 {
            Side::Both
        } else {
            Side::Other
        }
    }
}

/// Narrow one unshared scalar Project by a whole guard over its items. A
/// completed Aggregate/Window keeps its input evaluation domain. A Sort
/// commutes only when its keys are passthrough fields of that Project;
/// computed keys, Limits, scalar attachment and host boundaries stay put.
/// Window guards read only passthrough partition keys of every Window in a
/// Sort/Window stack; other guards retain select-list demand on the rows
/// rejected above it.
pub(super) fn place_project_guard(plan: &mut NormalizedPlan, facts: &Facts) -> bool {
    for filter in &plan.relations {
        let RelationKind::Filter { input, condition } = filter.kind else {
            continue;
        };
        let Some(below) = plan.relations.iter().find(|r| r.id == input) else {
            continue;
        };
        let (project, sort) = match &below.kind {
            RelationKind::Project { .. } => (below, None),
            RelationKind::Sort { input, keys } if !facts.shared.contains(&below.id) => {
                let Some(project) = plan.relations.iter().find(|r| r.id == *input) else {
                    continue;
                };
                (project, Some((below.id, keys)))
            }
            _ => continue,
        };
        let RelationKind::Project {
            input: source,
            expressions,
        } = &project.kind
        else {
            continue;
        };
        if facts.shared.contains(&project.id)
            || !facts.relations.contains_key(source)
            || !expressions
                .iter()
                .all(|item| references_by_id(plan, item.expression))
        {
            continue;
        }
        let passed = passthrough(plan, facts, expressions, *source);
        if passed.len() == expressions.len()
            && !matches!(
                facts.relations[source].kind,
                BoundRelationKind::Project { .. } | BoundRelationKind::Filter { .. }
            )
        {
            continue;
        }
        let Some(fields) = references_by_id(plan, condition)
            .then(|| {
                facts.agreed(condition, |occurrence| {
                    Some(facts.fields_read(occurrence.id))
                })
            })
            .flatten()
        else {
            continue;
        };
        let definitions = definitions(plan, facts, expressions, *source);
        if fields.is_empty() || !fields.iter().all(|f| definitions.contains_key(f)) {
            continue;
        }
        let source_fields = fields
            .iter()
            .map(|field| passed.get(field).copied())
            .collect::<Option<_>>();
        if source_fields.is_none() {
            let strict = demand::qual_strict_fields(plan, condition);
            if expressions
                .iter()
                .all(|item| passed.contains_key(&item.output) || strict.contains(&item.output))
            {
                continue;
            }
        }
        if !source_frontier(plan, facts, *source, source_fields.as_ref()) {
            continue;
        }
        if let Some((_, keys)) = sort {
            let safe = keys.iter().all(|key| {
                matches!(
                    plan.expressions
                        .iter()
                        .find(|e| e.id == key.expression)
                        .map(|e| &e.kind),
                    Some(ExprKind::Field {
                        reference: FieldRef::Id { .. }
                    })
                ) && facts
                    .agreed(key.expression, |occurrence| match occurrence.kind {
                        BoundExprKind::Field { field } if passed.contains_key(&field) => {
                            Some(field)
                        }
                        _ => None,
                    })
                    .is_some()
            });
            if !safe {
                continue;
            }
        }
        let (filter, project, source) = (filter.id, project.id, *source);
        let top = sort.map_or(project, |(id, _)| id);
        let mut fresh = Fresh::new(plan);
        let condition = substitute(plan, &mut fresh, condition, &definitions, None);
        for relation in &mut plan.relations {
            if relation.id == filter {
                relation.kind = RelationKind::Filter {
                    input: source,
                    condition,
                };
            } else if relation.id == project {
                let RelationKind::Project { input, .. } = &mut relation.kind else {
                    unreachable!()
                };
                *input = filter;
            }
        }
        redirect(plan, &mut fresh, filter, top, &[filter, project]);
        return true;
    }
    false
}

fn passthrough(
    plan: &NormalizedPlan,
    facts: &Facts,
    items: &[NamedExpr],
    input: RelationId,
) -> BTreeMap<FieldId, FieldId> {
    items
        .iter()
        .filter_map(|item| {
            match plan
                .expressions
                .iter()
                .find(|e| e.id == item.expression)?
                .kind
            {
                ExprKind::Field {
                    reference: FieldRef::Id { field },
                } if facts.has_field(input, field) => Some((item.output, field)),
                _ => None,
            }
        })
        .collect()
}

/// Each item's definition in `input`'s scope: passthrough items, and
/// computed by-id items whose every occurrence reads only `input` fields.
fn definitions(
    plan: &NormalizedPlan,
    facts: &Facts,
    items: &[NamedExpr],
    input: RelationId,
) -> BTreeMap<FieldId, ExprId> {
    items
        .iter()
        .filter(|item| {
            references_by_id(plan, item.expression)
                && facts
                    .agreed(item.expression, |occurrence| {
                        Some(facts.fields_read(occurrence.id))
                    })
                    .is_some_and(|fields| fields.iter().all(|f| facts.has_field(input, *f)))
        })
        .map(|item| (item.output, item.expression))
        .collect()
}

/// `fields` are the guard's passthrough source fields, or `None` when the
/// guard reads a computed item.
fn source_frontier(
    plan: &NormalizedPlan,
    facts: &Facts,
    source: RelationId,
    fields: Option<&BTreeSet<FieldId>>,
) -> bool {
    let Some(source) = facts.relations.get(&source) else {
        return false;
    };
    if !matches!(
        source.kind,
        BoundRelationKind::Read { .. }
            | BoundRelationKind::Project { .. }
            | BoundRelationKind::Filter { .. }
            | BoundRelationKind::Join { .. }
            | BoundRelationKind::KnnJoin { .. }
            | BoundRelationKind::Aggregate { .. }
            | BoundRelationKind::Window { .. }
            | BoundRelationKind::Sort { .. }
    ) {
        return false;
    }
    let mut window = *source;
    loop {
        let input = match &window.kind {
            BoundRelationKind::Sort { input, .. } => input,
            BoundRelationKind::Window {
                input, partition, ..
            } => {
                let Some(fields) = fields else {
                    return false;
                };
                if !fields.iter().all(|field| {
                    partition.iter().any(|key| {
                        let key = facts.expression(*key);
                        matches!(key.kind, BoundExprKind::Field { field: key_field } if key_field == *field)
                            && references_by_id(plan, key.origin)
                    })
                }) {
                    return false;
                }
                input
            }
            _ => break,
        };
        let Some(input) = facts.relations.get(input) else {
            return false;
        };
        window = input;
    }
    let mut pending = vec![source.id];
    let mut seen = BTreeSet::new();
    while let Some(id) = pending.pop() {
        if !seen.insert(id) {
            continue;
        }
        let Some(relation) = facts.relations.get(&id) else {
            return false;
        };
        if matches!(relation.kind, BoundRelationKind::Read { host: Some(_), .. }) {
            return false;
        }
        pending.extend(relation.kind.inputs());
    }
    true
}

pub(super) fn place_conjuncts(plan: &mut NormalizedPlan, facts: &Facts) -> bool {
    let mut consumers: BTreeMap<RelationId, Vec<RelationId>> = BTreeMap::new();
    for relation in &plan.relations {
        for input in intent_inputs(&relation.kind) {
            consumers.entry(input).or_default().push(relation.id);
        }
    }
    let root = match plan.root {
        Root::Relation { relation } => Some(relation),
        Root::Evaluate { .. } => None,
    };
    for index in 0..plan.relations.len() {
        let join_id = plan.relations[index].id;
        if let RelationKind::KnnJoin { left, right, .. } = plan.relations[index].kind {
            if place_below_knn(plan, facts, &consumers, root, join_id, left, right) {
                return true;
            }
            continue;
        }
        let RelationKind::Join {
            left,
            right,
            join,
            condition,
        } = plan.relations[index].kind
        else {
            continue;
        };
        if !matches!(join, JoinKind::Inner | JoinKind::Left)
            || !facts.relations.contains_key(&join_id)
            || facts.at_most_one_row(left)
            || facts.at_most_one_row(right)
        {
            continue;
        }
        // The WHERE conjuncts: a Filter that is the join's only consumer.
        let above = filter_above(plan, &consumers, root, join_id);
        let inner = join == JoinKind::Inner;
        let (mut on, mut to_left, mut to_right, mut where_) = (vec![], vec![], vec![], vec![]);
        let mut moved = false;
        for conjunct in conjuncts(plan, condition) {
            match (facts.side(plan, conjunct, left, right), inner) {
                (Side::Left, true) => to_left.push(conjunct),
                (Side::Right, _) => to_right.push(conjunct),
                _ => {
                    on.push(conjunct);
                    continue;
                }
            }
            moved = true;
        }
        if let Some((_, filter_condition)) = above {
            for conjunct in conjuncts(plan, filter_condition) {
                match (facts.side(plan, conjunct, left, right), inner) {
                    (Side::Left, _) => to_left.push(conjunct),
                    (Side::Right, true) => to_right.push(conjunct),
                    (Side::Both, true) => on.push(conjunct),
                    _ => {
                        where_.push(conjunct);
                        continue;
                    }
                }
                moved = true;
            }
        }
        if !moved {
            continue;
        }
        let mut fresh = Fresh::new(plan);
        let mut filter_over =
            |plan: &mut NormalizedPlan, input: RelationId, conditions: &[ExprId]| {
                let condition = and_chain(plan, &mut fresh, conditions);
                let id = fresh.relation();
                plan.relations.push(Relation {
                    literal_boundary: false,
                    id,
                    kind: RelationKind::Filter { input, condition },
                    presentation: Presentation::default(),
                });
                id
            };
        let left = if to_left.is_empty() {
            left
        } else {
            filter_over(plan, left, &to_left)
        };
        let right = if to_right.is_empty() {
            right
        } else {
            filter_over(plan, right, &to_right)
        };
        // `TRUE` (a comma join's condition) is the identity of AND.
        on.retain(|conjunct| {
            !plan.expressions.iter().any(|e| {
                e.id == *conjunct
                    && matches!(
                        e.kind,
                        ExprKind::Literal {
                            value: Literal::Boolean(true),
                            ..
                        }
                    )
            })
        });
        let condition = if on.is_empty() {
            let id = fresh.expression();
            plan.expressions.push(Expression {
                id,
                kind: ExprKind::Literal {
                    value: Literal::Boolean(true),
                    value_type: ValueType::boolean(false),
                },
                presentation: Presentation::default(),
            });
            id
        } else {
            and_chain(plan, &mut fresh, &on)
        };
        plan.relations[index].kind = RelationKind::Join {
            left,
            right,
            join,
            condition,
        };
        if let Some((filter, _)) = above {
            if where_.is_empty() {
                // The Filter keeps its input's fields: its consumers read the
                // join instead.
                plan.relations.retain(|r| r.id != filter);
                redirect(plan, &mut fresh, filter, join_id, &[]);
            } else {
                let condition = and_chain(plan, &mut fresh, &where_);
                if let Some(relation) = plan.relations.iter_mut().find(|r| r.id == filter) {
                    if let RelationKind::Filter { condition: c, .. } = &mut relation.kind {
                        *c = condition;
                    }
                }
            }
        }
        return true;
    }
    false
}

/// The WHERE Filter that is `join`'s only consumer (never the root join).
fn filter_above(
    plan: &NormalizedPlan,
    consumers: &BTreeMap<RelationId, Vec<RelationId>>,
    root: Option<RelationId>,
    join: RelationId,
) -> Option<(RelationId, ExprId)> {
    match consumers.get(&join).map(Vec::as_slice) {
        Some([consumer]) if root != Some(join) => plan
            .relations
            .iter()
            .find(|r| r.id == *consumer)
            .and_then(|r| match r.kind {
                RelationKind::Filter { condition, .. } => Some((r.id, condition)),
                _ => None,
            }),
        _ => None,
    }
}

fn place_below_knn(
    plan: &mut NormalizedPlan,
    facts: &Facts,
    consumers: &BTreeMap<RelationId, Vec<RelationId>>,
    root: Option<RelationId>,
    join: RelationId,
    left: RelationId,
    right: RelationId,
) -> bool {
    if !facts.relations.contains_key(&join) {
        return false;
    }
    let (filter, condition, below_filter, passed) =
        if let Some((filter, condition)) = filter_above(plan, consumers, root, join) {
            (filter, condition, join, BTreeMap::new())
        } else {
            let Some(project) = sole_project(plan, consumers, root, join) else {
                return false;
            };
            let Some((filter, condition)) = filter_above(plan, consumers, root, project.0) else {
                return false;
            };
            let passed = passthrough(plan, facts, &project.1, left);
            let passed = project
                .1
                .iter()
                .filter(|item| passed.contains_key(&item.output))
                .map(|item| (item.output, item.expression))
                .collect();
            (filter, condition, project.0, passed)
        };
    let mut fresh = Fresh::new(plan);
    let (mut to_left, mut where_) = (vec![], vec![]);
    for conjunct in conjuncts(plan, condition) {
        if below_filter == join {
            if facts.side(plan, conjunct, left, right) == Side::Left {
                to_left.push(conjunct);
            } else {
                where_.push(conjunct);
            }
            continue;
        }
        let fields = references_by_id(plan, conjunct)
            .then(|| {
                facts.agreed(conjunct, |occurrence| {
                    Some(facts.fields_read(occurrence.id))
                })
            })
            .flatten();
        match fields {
            Some(fields) if !fields.is_empty() && fields.iter().all(|f| passed.contains_key(f)) => {
                to_left.push(substitute(plan, &mut fresh, conjunct, &passed, None));
            }
            _ => where_.push(conjunct),
        }
    }
    if to_left.is_empty() {
        return false;
    }
    let condition = and_chain(plan, &mut fresh, &to_left);
    let below = fresh.relation();
    plan.relations.push(Relation {
        literal_boundary: false,
        id: below,
        kind: RelationKind::Filter {
            input: left,
            condition,
        },
        presentation: Presentation::default(),
    });
    if let Some(RelationKind::KnnJoin { left, .. }) = plan
        .relations
        .iter_mut()
        .find(|r| r.id == join)
        .map(|r| &mut r.kind)
    {
        *left = below;
    }
    if where_.is_empty() {
        plan.relations.retain(|r| r.id != filter);
        redirect(plan, &mut fresh, filter, below_filter, &[]);
    } else {
        let remaining = and_chain(plan, &mut fresh, &where_);
        if let Some(RelationKind::Filter { condition: c, .. }) = plan
            .relations
            .iter_mut()
            .find(|r| r.id == filter)
            .map(|r| &mut r.kind)
        {
            *c = remaining;
        }
    }
    true
}

/// The Project that is `join`'s only consumer (never the root join), with
/// its items.
fn sole_project(
    plan: &NormalizedPlan,
    consumers: &BTreeMap<RelationId, Vec<RelationId>>,
    root: Option<RelationId>,
    join: RelationId,
) -> Option<(RelationId, Vec<NamedExpr>)> {
    match consumers.get(&join).map(Vec::as_slice) {
        Some([consumer]) if root != Some(join) => plan
            .relations
            .iter()
            .find(|r| r.id == *consumer)
            .and_then(|r| match &r.kind {
                RelationKind::Project { expressions, .. } => Some((r.id, expressions.clone())),
                _ => None,
            }),
        _ => None,
    }
}

/// Copy the expression occurrence, replacing each mapped by-id field by a
/// fresh copy of its definition (not itself substituted) and redirecting an
/// optional qualified relation. Other uses of the original intent stay
/// unchanged.
pub(super) fn substitute(
    plan: &mut NormalizedPlan,
    fresh: &mut Fresh,
    id: ExprId,
    fields: &BTreeMap<FieldId, ExprId>,
    qualifier: Option<(RelationId, RelationId)>,
) -> ExprId {
    let expression = plan
        .expressions
        .iter()
        .find(|e| e.id == id)
        .cloned()
        .expect("a bound expression");
    let kind = match expression.kind.clone() {
        ExprKind::Field {
            reference: FieldRef::Id { field },
        } if fields.contains_key(&field) => {
            return substitute(plan, fresh, fields[&field], &BTreeMap::new(), None);
        }
        ExprKind::Field {
            reference:
                FieldRef::Name {
                    relation: Some(relation),
                    name,
                },
        } if qualifier.is_some_and(|(from, _)| from == relation) => ExprKind::Field {
            reference: FieldRef::Name {
                relation: qualifier.map(|(_, to)| to),
                name,
            },
        },
        ExprKind::Call {
            operation,
            arguments,
        } => ExprKind::Call {
            operation,
            arguments: arguments
                .into_iter()
                .map(|argument| substitute(plan, fresh, argument, fields, qualifier))
                .collect(),
        },
        kind => kind,
    };
    if qualifier.is_some() && kind == expression.kind {
        return id;
    }
    let copy = fresh.expression();
    plan.expressions.push(Expression {
        id: copy,
        kind,
        presentation: expression.presentation,
    });
    copy
}

/// `a AND b AND c` as the frontends write it: `((a AND b) AND c)`.
pub(super) fn and_chain(
    plan: &mut NormalizedPlan,
    fresh: &mut Fresh,
    conjuncts: &[ExprId],
) -> ExprId {
    let mut iter = conjuncts.iter().copied();
    let mut acc = iter.next().expect("at least one conjunct");
    for next in iter {
        let id = fresh.expression();
        plan.expressions.push(Expression {
            id,
            kind: ExprKind::Call {
                operation: Operation::And.id().to_owned(),
                arguments: vec![acc, next],
            },
            presentation: Presentation::default(),
        });
        acc = id;
    }
    acc
}

fn intent_inputs(kind: &RelationKind) -> Vec<RelationId> {
    kind.inputs()
}

fn redirect(
    plan: &mut NormalizedPlan,
    fresh: &mut Fresh,
    from: RelationId,
    to: RelationId,
    skip: &[RelationId],
) {
    let fields = BTreeMap::new();
    for index in 0..plan.relations.len() {
        let relation = &plan.relations[index];
        if skip.contains(&relation.id) || !relation.kind.inputs().contains(&from) {
            continue;
        }
        let mut kind = relation.kind.clone();
        for input in kind.inputs_mut() {
            if *input == from {
                *input = to;
            }
        }
        for expression in kind.expressions_mut() {
            *expression = substitute(plan, fresh, *expression, &fields, Some((from, to)));
        }
        plan.relations[index].kind = kind;
    }
    let mut root = plan.root.clone();
    match &mut root {
        Root::Relation { relation } => {
            if *relation == from {
                *relation = to;
            }
        }
        Root::Evaluate {
            left,
            right,
            expression,
            ..
        } => {
            let mut changed = false;
            for input in left.iter_mut().chain(right) {
                if *input == from {
                    *input = to;
                    changed = true;
                }
            }
            if changed {
                *expression = substitute(plan, fresh, *expression, &fields, Some((from, to)));
            }
        }
    }
    plan.root = root;
}
