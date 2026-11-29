// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! PostgreSQL `is_simple_subquery` excludes volatile and set-returning
//! targets from pull-up because evaluation is observable. The catalog
//! admits neither; adding either requires blocking their substitution.

use super::{demand, placement, Fresh};
use crate::{dto::*, plan::*};
use std::collections::BTreeMap;

pub(super) fn merge_projects(plan: &mut NormalizedPlan, graph: &PlanGraph) -> bool {
    let mut consumers: BTreeMap<RelationId, usize> = BTreeMap::new();
    let mut count = |relation: RelationId| *consumers.entry(relation).or_default() += 1;
    for relation in &plan.relations {
        for input in relation.kind.inputs() {
            count(input);
        }
    }
    match &plan.root {
        Root::Relation { relation } => count(*relation),
        Root::Evaluate { left, right, .. } => {
            left.iter().chain(right.iter()).for_each(|r| count(*r));
        }
    }
    let reference = |plan: &NormalizedPlan, expression: ExprId| match plan
        .expressions
        .iter()
        .find(|e| e.id == expression)
        .map(|e| &e.kind)
    {
        Some(ExprKind::Field { reference }) => Some(reference.clone()),
        _ => None,
    };
    let field_of = |plan: &NormalizedPlan, expression: ExprId| match reference(plan, expression) {
        Some(FieldRef::Id { field }) => Some(field),
        _ => None,
    };
    // Every merge keeps each relation's bound active geometry, so these
    // stay exact for relations this round has already rewritten.
    let active: BTreeMap<RelationId, Option<FieldId>> = graph
        .relations
        .iter()
        .map(|relation| (relation.id, relation.active_geometry))
        .collect();
    let mut fresh = Fresh::new(plan);
    let mut merged_any = false;
    'rescan: loop {
        for outer in 0..plan.relations.len() {
            let RelationKind::Project {
                input: inner_id,
                expressions: items,
            } = &plan.relations[outer].kind
            else {
                continue;
            };
            if consumers.get(inner_id) != Some(&1) {
                continue;
            }
            let Some(inner) = plan.relations.iter().position(|r| r.id == *inner_id) else {
                continue;
            };
            if plan.relations[inner].literal_boundary {
                continue;
            }
            let RelationKind::Project {
                input: base,
                expressions: produced,
            } = &plan.relations[inner].kind
            else {
                continue;
            };
            let definitions: BTreeMap<FieldId, ExprId> = produced
                .iter()
                .map(|item| (item.output, item.expression))
                .collect();
            // `None`: a computed item, copied with its inner fields substituted.
            let Some(merged) = items
                .iter()
                .map(|item| match field_of(plan, item.expression) {
                    Some(field) => definitions.get(&field).map(|source| Some(*source)),
                    None => reads_definitions(plan, item.expression, &definitions).then_some(None),
                })
                .collect::<Option<Vec<_>>>()
            else {
                continue;
            };
            if merged.contains(&None) {
                if grouped(plan, *base) {
                    continue;
                }
                // Without conditional demand, substitution repeats work on the same rows.
                let conditional =
                    demand::conditional_fields(plan, items.iter().map(|item| item.expression));
                if !produced.iter().any(|item| {
                    field_of(plan, item.expression).is_none() && conditional.contains(&item.output)
                }) {
                    continue;
                }
            }
            // The binder maps a Project's active geometry through its first
            // item that passes the input's; merging may pick another item.
            let (Some(&before), Some(&base_active)) =
                (active.get(&plan.relations[outer].id), active.get(base))
            else {
                continue;
            };
            let by_name = merged.iter().flatten().any(|expression| {
                matches!(reference(plan, *expression), Some(FieldRef::Name { .. }))
            });
            let after = base_active.and_then(|geometry| {
                items
                    .iter()
                    .zip(&merged)
                    .find(|(_, expression)| {
                        expression.is_some_and(|e| field_of(plan, e) == Some(geometry))
                    })
                    .map(|(item, _)| item.output)
            });
            if after != before || (by_name && base_active.is_some()) {
                continue;
            }
            let (base, items) = (*base, items.clone());
            let merged = items
                .into_iter()
                .zip(merged)
                .map(|(item, merged)| NamedExpr {
                    expression: merged.unwrap_or_else(|| {
                        placement::substitute(plan, &mut fresh, item.expression, &definitions, None)
                    }),
                    ..item
                })
                .collect();
            let removed = plan.relations[inner].id;
            plan.relations[outer].kind = RelationKind::Project {
                input: base,
                expressions: merged,
            };
            plan.relations.remove(inner);
            consumers.remove(&removed);
            merged_any = true;
            continue 'rescan;
        }
        return merged_any;
    }
}

/// Whether `relation` is a Window or an Aggregate, directly or below Filters.
fn grouped(plan: &NormalizedPlan, mut relation: RelationId) -> bool {
    loop {
        match plan
            .relations
            .iter()
            .find(|r| r.id == relation)
            .map(|r| &r.kind)
        {
            Some(RelationKind::Filter { input, .. }) => relation = *input,
            Some(RelationKind::Window { .. } | RelationKind::Aggregate { .. }) => return true,
            _ => return false,
        }
    }
}

/// Whether the computed by-id tree `id` reads only fields `definitions`
/// defines, each by a by-id tree.
fn reads_definitions(
    plan: &NormalizedPlan,
    id: ExprId,
    definitions: &BTreeMap<FieldId, ExprId>,
) -> bool {
    let mut pending = vec![id];
    while let Some(id) = pending.pop() {
        match plan
            .expressions
            .iter()
            .find(|e| e.id == id)
            .map(|e| &e.kind)
        {
            Some(ExprKind::Field {
                reference: FieldRef::Id { field },
            }) => {
                if !definitions
                    .get(field)
                    .is_some_and(|definition| placement::references_by_id(plan, *definition))
                {
                    return false;
                }
            }
            Some(ExprKind::Call { arguments, .. }) => pending.extend(arguments.iter().copied()),
            Some(ExprKind::Literal { .. } | ExprKind::Parameter { .. }) => {}
            _ => return false,
        }
    }
    true
}
