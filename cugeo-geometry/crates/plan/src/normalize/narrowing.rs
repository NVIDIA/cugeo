// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Narrowing preserves consumer fields, row order and column order. It
//! declines unresolved references and exposed breaker columns.

use super::Fresh;
use crate::{dto::*, plan::*};
use std::collections::{BTreeMap, BTreeSet};

/// The fields an expression tree reads by id, or `None` when it reads a
/// field by name or holds an unknown node.
fn fields_read(by_id: &BTreeMap<ExprId, &Expression>, root: ExprId) -> Option<BTreeSet<FieldId>> {
    let mut fields = BTreeSet::new();
    let mut pending = vec![root];
    while let Some(id) = pending.pop() {
        match &by_id.get(&id)?.kind {
            ExprKind::Field {
                reference: FieldRef::Id { field },
            } => {
                fields.insert(*field);
            }
            ExprKind::Field {
                reference: FieldRef::Name { .. },
            }
            | ExprKind::Unsupported { .. } => return None,
            ExprKind::Call { arguments, .. } => pending.extend(arguments.iter().copied()),
            ExprKind::Literal { .. } | ExprKind::Parameter { .. } => {}
        }
    }
    Some(fields)
}

/// A copy of the tree at `root` reading `remap[f]` for every remapped field
/// `f`; the original tree may be shared and is left untouched.
fn remapped(
    plan: &mut NormalizedPlan,
    fresh: &mut Fresh,
    remap: &BTreeMap<FieldId, FieldId>,
    root: ExprId,
) -> ExprId {
    let expression = plan
        .expressions
        .iter()
        .find(|e| e.id == root)
        .expect("fields_read resolved every node")
        .clone();
    let kind = match expression.kind {
        ExprKind::Field {
            reference: FieldRef::Id { field },
        } => ExprKind::Field {
            reference: FieldRef::Id {
                field: remap.get(&field).copied().unwrap_or(field),
            },
        },
        ExprKind::Call {
            operation,
            arguments,
        } => ExprKind::Call {
            operation,
            arguments: arguments
                .into_iter()
                .map(|argument| remapped(plan, fresh, remap, argument))
                .collect(),
        },
        other => other,
    };
    let id = fresh.expression();
    plan.expressions.push(Expression {
        id,
        kind,
        presentation: expression.presentation,
    });
    id
}

/// The relations above `breaker` whose expressions read the breaker's
/// columns (the breaker included), or `None` when the columns reach the
/// result, a join or an unresolvable reference.
fn readers(
    plan: &NormalizedPlan,
    consumers: &BTreeMap<RelationId, Vec<usize>>,
    breaker: usize,
) -> Option<Vec<usize>> {
    let root = match plan.root {
        Root::Relation { relation } => relation,
        Root::Evaluate { .. } => return None,
    };
    let mut found = vec![breaker];
    let mut pending = vec![breaker];
    while let Some(index) = pending.pop() {
        let id = plan.relations[index].id;
        if id == root {
            return None;
        }
        for &consumer in consumers.get(&id).into_iter().flatten() {
            if found.contains(&consumer) {
                continue;
            }
            match plan.relations[consumer].kind {
                RelationKind::Filter { .. }
                | RelationKind::Sort { .. }
                | RelationKind::Limit { .. }
                | RelationKind::Scalarize { .. } => {
                    found.push(consumer);
                    pending.push(consumer);
                }
                RelationKind::Project { .. } | RelationKind::Aggregate { .. } => {
                    found.push(consumer)
                }
                _ => return None,
            }
        }
    }
    Some(found)
}

pub(super) fn narrow_left_breakers(plan: &mut NormalizedPlan, graph: &PlanGraph) -> bool {
    let mut consumers: BTreeMap<RelationId, Vec<usize>> = BTreeMap::new();
    for (index, relation) in plan.relations.iter().enumerate() {
        let inputs = match &relation.kind {
            RelationKind::Project { input, .. }
            | RelationKind::Filter { input, .. }
            | RelationKind::Aggregate { input, .. }
            | RelationKind::Sort { input, .. }
            | RelationKind::Limit { input, .. }
            | RelationKind::Scalarize { input } => vec![*input],
            RelationKind::Join { left, right, .. } | RelationKind::KnnJoin { left, right, .. } => {
                vec![*left, *right]
            }
            _ => vec![],
        };
        for input in inputs {
            consumers.entry(input).or_default().push(index);
        }
    }
    let kind_of = |id: RelationId| plan.relations.iter().find(|r| r.id == id).map(|r| &r.kind);
    let bound_fields = |id: RelationId| -> Option<Vec<(FieldId, String)>> {
        graph.relations.iter().find(|r| r.id == id).map(|r| {
            r.fields
                .iter()
                .map(|f| (f.field.id, f.field.name.clone()))
                .collect()
        })
    };
    for breaker in 0..plan.relations.len() {
        let input = match plan.relations[breaker].kind {
            RelationKind::Sort { input, .. } | RelationKind::Limit { input, .. } => input,
            _ => continue,
        };
        let mut base = input;
        while let Some(RelationKind::Filter { input, .. }) = kind_of(base) {
            base = *input;
        }
        let Some(RelationKind::Join {
            join: JoinKind::Left,
            right: nullable,
            ..
        }) = kind_of(base)
        else {
            continue;
        };
        let nullable = *nullable;
        let Some(readers) = readers(plan, &consumers, breaker) else {
            continue;
        };
        let by_id: BTreeMap<ExprId, &Expression> =
            plan.expressions.iter().map(|e| (e.id, e)).collect();
        let mut read = BTreeSet::new();
        let mut resolved = true;
        for &reader in &readers {
            let mut kind = plan.relations[reader].kind.clone();
            for root in kind.expressions_mut() {
                match fields_read(&by_id, *root) {
                    Some(fields) => read.extend(fields),
                    None => resolved = false,
                }
            }
        }
        let (Some(columns), Some(nullable_columns)) = (bound_fields(input), bound_fields(nullable))
        else {
            continue;
        };
        let unread_nullable = nullable_columns
            .iter()
            .any(|(field, _)| !read.contains(field) && columns.iter().any(|(c, _)| c == field));
        if !resolved || !unread_nullable {
            continue;
        }
        let mut kept: Vec<_> = columns
            .iter()
            .filter(|(f, _)| read.contains(f))
            .cloned()
            .collect();
        if kept.is_empty() {
            // A row count above the breaker reads no column; keep one
            // preserved-side column so the projection has a row domain.
            kept.extend(columns.first().cloned());
        }
        let mut fresh = Fresh::new(plan);
        let mut remap = BTreeMap::new();
        let mut expressions = Vec::new();
        for (field, name) in kept {
            let expression = fresh.expression();
            plan.expressions.push(Expression {
                id: expression,
                kind: ExprKind::Field {
                    reference: FieldRef::Id { field },
                },
                presentation: Presentation::default(),
            });
            let output = fresh.field();
            remap.insert(field, output);
            expressions.push(NamedExpr {
                output,
                name,
                expression,
            });
        }
        let project = fresh.relation();
        for &reader in &readers {
            let mut kind = plan.relations[reader].kind.clone();
            for root in kind.expressions_mut() {
                *root = remapped(plan, &mut fresh, &remap, *root);
            }
            plan.relations[reader].kind = kind;
        }
        match &mut plan.relations[breaker].kind {
            RelationKind::Sort { input, .. } | RelationKind::Limit { input, .. } => {
                *input = project
            }
            _ => unreachable!("the breaker is a Sort or Limit"),
        }
        plan.relations.push(Relation {
            literal_boundary: false,
            id: project,
            kind: RelationKind::Project { input, expressions },
            presentation: Presentation::default(),
        });
        return true;
    }
    false
}
