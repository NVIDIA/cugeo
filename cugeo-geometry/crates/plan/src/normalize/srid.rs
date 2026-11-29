// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

/// A literal label over a Binary decode is that decode with an explicit SRID.
/// Projected decodes receive a separate labeled output for each labeled use.
/// Each use keeps its own policy; shared decodes and other consumers keep theirs.
pub(super) fn label_decodes(plan: &mut NormalizedPlan, facts: &Facts<'_>) -> bool {
    let mut replacements = BTreeMap::new();
    let mut projected = Vec::new();
    for expression in &plan.expressions {
        let replacement = facts.agreed(expression.id, |value| {
            let BoundExprKind::Call {
                operation: Operation::SetSrid,
                arguments,
                ..
            } = &value.kind
            else {
                return None;
            };
            let label = facts.expression(arguments[1]);
            if !matches!(
                label.kind,
                BoundExprKind::Literal {
                    value: Literal::Int32(_)
                }
            ) {
                return None;
            }
            let operand = facts.expression(arguments[0]);
            if let Some((source, _)) =
                crate::functions::wkb_decode(operand, &facts.graph.expressions)
            {
                return Some((Some(facts.expression(source).origin), None, label.origin));
            }
            let BoundExprKind::Field { field } = operand.kind else {
                return None;
            };
            projected_decode(facts, field).then_some((None, Some(field), label.origin))
        });
        if let Some((source, field, label)) = replacement {
            let Some(source) = source else {
                projected.push((expression.id, field.unwrap(), label));
                continue;
            };
            replacements.insert(
                expression.id,
                ExprKind::Call {
                    operation: Operation::GeomFromWkb.id().into(),
                    arguments: vec![source, label],
                },
            );
        }
    }
    let mut fresh = Fresh::new(plan);
    for (id, field, label) in projected {
        let Some((relation, source)) =
            plan.relations.iter().enumerate().find_map(|(i, relation)| {
                let RelationKind::Project { expressions, .. } = &relation.kind else {
                    return None;
                };
                expressions
                    .iter()
                    .find(|item| item.output == field)
                    .map(|item| (i, item.expression))
            })
        else {
            continue;
        };
        let output = fresh.field();
        let labeled = fresh.expression();
        plan.expressions.push(Expression {
            id: labeled,
            kind: ExprKind::Call {
                operation: Operation::SetSrid.id().into(),
                arguments: vec![source, label],
            },
            presentation: Presentation::default(),
        });
        let RelationKind::Project { expressions, .. } = &mut plan.relations[relation].kind else {
            unreachable!();
        };
        expressions.push(NamedExpr {
            output,
            name: format!("srid_{}", output.0),
            expression: labeled,
        });
        replacements.insert(
            id,
            ExprKind::Field {
                reference: FieldRef::Id { field: output },
            },
        );
    }
    let changed = !replacements.is_empty();
    for expression in &mut plan.expressions {
        if let Some(kind) = replacements.remove(&expression.id) {
            expression.kind = kind;
        }
    }
    changed
}

fn projected_decode(facts: &Facts<'_>, mut field: FieldId) -> bool {
    for _ in 0..facts.graph.relations.len() {
        let Some(occurrence) = facts.graph.relations.iter().find_map(|relation| {
            relation
                .fields
                .iter()
                .find_map(|candidate| match candidate.lineage {
                    FieldLineage::Expression { occurrence } if candidate.field.id == field => {
                        Some(occurrence)
                    }
                    _ => None,
                })
        }) else {
            return false;
        };
        let value = facts.expression(occurrence);
        if crate::functions::wkb_decode(value, &facts.graph.expressions).is_some() {
            return true;
        }
        let BoundExprKind::Field { field: next } = value.kind else {
            return false;
        };
        field = next;
    }
    false
}
