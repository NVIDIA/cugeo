// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Aggregate FILTER lowering preserves NULL-skipping and evaluates the
//! condition once per row. DISTINCT uses grouping equality; a NULL group is
//! skipped by COUNT, SUM and AVG. Keyless aggregation retains its empty row.

use super::Fresh;
use crate::{catalog::Operation, dto::*, plan::*};
use std::collections::BTreeMap;

pub(super) fn fold_filters(plan: &mut NormalizedPlan, graph: &PlanGraph) -> bool {
    let mut fresh = Fresh::new(plan);
    let bound = bound_aggregates(graph);
    let mut new_expressions = Vec::new();
    let mut changed = false;
    for relation in &mut plan.relations {
        let RelationKind::Aggregate { aggregates, .. } = &mut relation.kind else {
            continue;
        };
        for aggregate in aggregates {
            let Some(condition) = aggregate.filter else {
                continue;
            };
            let (value, value_type) = match &aggregate.aggregate {
                AggregateKind::CountRows => {
                    let id = fresh.expression();
                    new_expressions.push(expression(
                        id,
                        ExprKind::Literal {
                            value: Literal::Boolean(true),
                            value_type: ValueType::boolean(false),
                        },
                    ));
                    (id, ValueType::boolean(true))
                }
                AggregateKind::CountValid { expression }
                | AggregateKind::Average { expression }
                | AggregateKind::Sum { expression }
                | AggregateKind::Min { expression }
                | AggregateKind::Max { expression } => {
                    let Some(argument_type) = bound
                        .get(&aggregate.output)
                        .and_then(|a| a.argument)
                        .map(|a| graph.expressions[a.0 as usize].value_type.clone())
                    else {
                        continue;
                    };
                    // case_when selects between Float64 arms too (its own
                    // signature, not a case_value_type).
                    if argument_type.data != DataType::Float64
                        && !crate::catalog::case_value_type(&argument_type.data)
                    {
                        continue;
                    }
                    (
                        *expression,
                        ValueType {
                            nullable: true,
                            ..argument_type
                        },
                    )
                }
                AggregateKind::CollectGeometry { .. }
                | AggregateKind::UnionGeometry { .. }
                | AggregateKind::Unsupported { .. } => continue,
            };
            let null = fresh.expression();
            new_expressions.push(expression(
                null,
                ExprKind::Literal {
                    value: Literal::Null,
                    value_type,
                },
            ));
            let case = fresh.expression();
            new_expressions.push(expression(
                case,
                ExprKind::Call {
                    operation: Operation::CaseWhen.id().to_owned(),
                    arguments: vec![condition, value, null],
                },
            ));
            aggregate.aggregate = match aggregate.aggregate {
                AggregateKind::CountRows | AggregateKind::CountValid { .. } => {
                    AggregateKind::CountValid { expression: case }
                }
                AggregateKind::Average { .. } => AggregateKind::Average { expression: case },
                AggregateKind::Sum { .. } => AggregateKind::Sum { expression: case },
                AggregateKind::Min { .. } => AggregateKind::Min { expression: case },
                AggregateKind::Max { .. } => AggregateKind::Max { expression: case },
                AggregateKind::CollectGeometry { .. }
                | AggregateKind::UnionGeometry { .. }
                | AggregateKind::Unsupported { .. } => unreachable!("skipped above"),
            };
            aggregate.filter = None;
            changed = true;
        }
    }
    plan.expressions.extend(new_expressions);
    changed
}

pub(super) fn group_distinct(plan: &mut NormalizedPlan, graph: &PlanGraph) -> bool {
    let mut changed = false;
    for relation in &mut plan.relations {
        let RelationKind::Aggregate { aggregates, .. } = &mut relation.kind else {
            continue;
        };
        for aggregate in aggregates.iter_mut() {
            if aggregate.distinct
                && matches!(
                    aggregate.aggregate,
                    AggregateKind::Min { .. } | AggregateKind::Max { .. }
                )
            {
                aggregate.distinct = false;
                changed = true;
            }
        }
    }
    if changed {
        return true;
    }
    let bound = bound_aggregates(graph);
    let mut fresh = Fresh::new(plan);
    let by_id: BTreeMap<ExprId, Expression> =
        plan.expressions.iter().map(|e| (e.id, e.clone())).collect();
    let mut new_relations = Vec::new();
    let mut new_expressions = Vec::new();
    for relation in &mut plan.relations {
        let RelationKind::Aggregate {
            input,
            keys,
            aggregates,
        } = &mut relation.kind
        else {
            continue;
        };
        let Some(first) = aggregates.first() else {
            continue;
        };
        let Some(argument) = first.aggregate.argument() else {
            continue;
        };
        let groupable = aggregates.iter().all(|aggregate| {
            aggregate.distinct
                && aggregate.filter.is_none()
                && aggregate.order.is_empty()
                && aggregate
                    .aggregate
                    .argument()
                    .is_some_and(|other| same_tree(&by_id, argument, other))
        });
        let key_type = bound
            .get(&first.output)
            .and_then(|a| a.argument)
            .map(|a| &graph.expressions[a.0 as usize].value_type.data);
        if !groupable || !key_type.is_some_and(crate::catalog::grouping_key_type) {
            continue;
        }
        // Inner: the original keys under fresh outputs, then the argument.
        let mut inner_keys = Vec::with_capacity(keys.len() + 1);
        for key in keys.iter_mut() {
            let output = fresh.field();
            inner_keys.push(NamedExpr {
                output,
                name: format!("distinct_group_{}", output.0),
                expression: key.expression,
            });
            key.expression = field_reference(&mut fresh, &mut new_expressions, output);
        }
        let value = fresh.field();
        inner_keys.push(NamedExpr {
            output: value,
            name: format!("distinct_value_{}", value.0),
            expression: argument,
        });
        let inner = fresh.relation();
        new_relations.push(Relation {
            literal_boundary: false,
            id: inner,
            kind: RelationKind::Aggregate {
                input: *input,
                keys: inner_keys,
                aggregates: vec![],
            },
            presentation: Presentation::default(),
        });
        *input = inner;
        for aggregate in aggregates.iter_mut() {
            let reference = field_reference(&mut fresh, &mut new_expressions, value);
            aggregate.aggregate = match aggregate.aggregate {
                AggregateKind::CountValid { .. } => AggregateKind::CountValid {
                    expression: reference,
                },
                AggregateKind::Average { .. } => AggregateKind::Average {
                    expression: reference,
                },
                AggregateKind::Sum { .. } => AggregateKind::Sum {
                    expression: reference,
                },
                AggregateKind::Min { .. } => AggregateKind::Min {
                    expression: reference,
                },
                AggregateKind::Max { .. } => AggregateKind::Max {
                    expression: reference,
                },
                AggregateKind::CollectGeometry { .. } => AggregateKind::CollectGeometry {
                    expression: reference,
                },
                AggregateKind::UnionGeometry { .. } => AggregateKind::UnionGeometry {
                    expression: reference,
                },
                AggregateKind::CountRows | AggregateKind::Unsupported { .. } => {
                    unreachable!("every grouped aggregate has an argument")
                }
            };
            aggregate.distinct = false;
        }
        changed = true;
    }
    plan.relations.extend(new_relations);
    plan.expressions.extend(new_expressions);
    changed
}

fn bound_aggregates(graph: &PlanGraph) -> BTreeMap<FieldId, &BoundAggregate> {
    graph
        .relations
        .iter()
        .filter_map(|relation| match &relation.kind {
            BoundRelationKind::Aggregate { aggregates, .. } => Some(aggregates),
            _ => None,
        })
        .flatten()
        .map(|aggregate| (aggregate.output, aggregate))
        .collect()
}

fn expression(id: ExprId, kind: ExprKind) -> Expression {
    Expression {
        id,
        kind,
        presentation: Presentation::default(),
    }
}

fn field_reference(fresh: &mut Fresh, expressions: &mut Vec<Expression>, field: FieldId) -> ExprId {
    let id = fresh.expression();
    expressions.push(expression(
        id,
        ExprKind::Field {
            reference: FieldRef::Id { field },
        },
    ));
    id
}

/// Whether two intent expressions denote the same value: equal kinds over
/// structurally equal arguments, whatever their identifiers.
fn same_tree(by_id: &BTreeMap<ExprId, Expression>, a: ExprId, b: ExprId) -> bool {
    if a == b {
        return true;
    }
    let (Some(a), Some(b)) = (by_id.get(&a), by_id.get(&b)) else {
        return false;
    };
    match (&a.kind, &b.kind) {
        (
            ExprKind::Call {
                operation: oa,
                arguments: aa,
            },
            ExprKind::Call {
                operation: ob,
                arguments: ab,
            },
        ) => {
            oa == ob
                && aa.len() == ab.len()
                && aa.iter().zip(ab).all(|(x, y)| same_tree(by_id, *x, *y))
        }
        (ka, kb) => ka == kb,
    }
}
