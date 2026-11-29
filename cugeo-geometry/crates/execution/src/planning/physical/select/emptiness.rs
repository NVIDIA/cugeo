// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Emptiness-only geometry columns: the Binary Read fields whose every
//! `spatial:geom_from_wkb` decode is consumed only as the operand of
//! `spatial:is_empty`. Such a column needs no decode where the source keeps
//! its WKB: emptiness is read from the record headers (the native stage plan
//! makes the same decision from the lowered program and binds the WKB).

use super::analysis::Analysis;
use cugeo_geometry_plan::{catalog::Operation, BoundExprKind, BoundRoot};
use cugeo_geometry_plan::{FieldId, OccurrenceId, RelationId};
use std::collections::{BTreeMap, BTreeSet};

struct DecodeFields {
    program: BTreeMap<RelationId, BTreeSet<String>>,
    mixed_policies: BTreeSet<(String, String)>,
}

/// Source columns requiring occurrence-local CUDA decoding: distinct policies
/// on one input, or a Read using both the bytes and a decoded value.
fn decode_fields(analysis: &Analysis<'_>) -> DecodeFields {
    let graph = analysis.plan.graph();
    let input = |read| {
        graph
            .relations
            .iter()
            .find_map(|relation| {
                if relation.id != read {
                    return None;
                }
                match &relation.kind {
                    cugeo_geometry_plan::BoundRelationKind::Read { input, .. } => {
                        Some(input.as_str())
                    }
                    _ => None,
                }
            })
            .expect("decoded Read")
    };
    let mut policies = BTreeMap::<(&str, String), BTreeSet<_>>::new();
    let mut decodes = Vec::new();
    for expression in &graph.expressions {
        let Some((_, policy)) =
            cugeo_geometry_plan::functions::wkb_decode(expression, &graph.expressions)
        else {
            continue;
        };
        let Some((read, field)) = analysis.decoded_read(expression.id) else {
            continue;
        };
        let name = analysis.column_name(&(read, field));
        policies
            .entry((input(read), name.clone()))
            .or_default()
            .insert(policy);
        decodes.push((read, field, name));
    }
    let distinct = policies
        .iter()
        .filter(|(_, values)| values.len() > 1)
        .map(|((input, column), _)| ((*input).to_owned(), column.clone()))
        .collect();
    let mut raw = BTreeSet::new();
    for field in &graph.result.fields {
        if field.value_type.data == cugeo_geometry_plan::DataType::Binary {
            if let Some(column) = analysis.origin_read(field.id) {
                raw.insert(column);
            }
        }
    }
    for relation in &graph.relations {
        if let cugeo_geometry_plan::BoundRelationKind::Aggregate { aggregates, .. } = &relation.kind
        {
            for aggregate in aggregates {
                if !matches!(
                    aggregate.function,
                    cugeo_geometry_plan::BoundAggregateFunction::Min
                        | cugeo_geometry_plan::BoundAggregateFunction::Max
                ) {
                    continue;
                }
                let Some(occurrence) = aggregate.argument else {
                    continue;
                };
                if let Some(expression) = analysis.expression(occurrence) {
                    if expression.value_type.data == cugeo_geometry_plan::DataType::Binary {
                        if let BoundExprKind::Field { field } = expression.kind {
                            if let Some(column) = analysis.origin_read(field) {
                                raw.insert(column);
                            }
                        }
                    }
                }
            }
        }
    }
    let emptiness = emptiness_only_fields(analysis);
    let mixed: BTreeSet<_> = decodes
        .iter()
        .filter(|(read, field, name)| {
            (raw.contains(&(*read, *field))
                && !emptiness
                    .get(read)
                    .is_some_and(|fields| fields.contains(field)))
                || policies[&(input(*read), name.clone())].len() > 1
        })
        .map(|(read, _, name)| (input(*read), name.clone()))
        .collect();
    let mut result = BTreeMap::<_, BTreeSet<_>>::new();
    for (read, field, name) in decodes {
        if mixed.contains(&(input(read), name.clone()))
            && !emptiness
                .get(&read)
                .is_some_and(|fields| fields.contains(&field))
        {
            result.entry(read).or_default().insert(name);
        }
    }
    DecodeFields {
        program: result,
        mixed_policies: distinct,
    }
}

pub(super) fn program_decoded_fields(
    analysis: &Analysis<'_>,
) -> BTreeMap<RelationId, BTreeSet<String>> {
    decode_fields(analysis).program
}

pub(super) fn mixed_policy_fields(analysis: &Analysis<'_>) -> BTreeSet<(String, String)> {
    decode_fields(analysis).mixed_policies
}

/// Per Read, the source fields every decode of which only `is_empty` reads.
pub(super) fn emptiness_only_fields(
    analysis: &Analysis<'_>,
) -> BTreeMap<RelationId, BTreeSet<FieldId>> {
    let graph = analysis.plan.graph();
    // Per occurrence: (every use, uses as an is_empty operand).
    let mut uses: BTreeMap<OccurrenceId, (usize, usize)> = BTreeMap::new();
    let mut count = |occurrence: OccurrenceId, emptiness: bool| {
        let entry = uses.entry(occurrence).or_default();
        entry.0 += 1;
        entry.1 += usize::from(emptiness);
    };
    for expression in &graph.expressions {
        if let BoundExprKind::Call {
            operation,
            arguments,
            ..
        } = &expression.kind
        {
            for argument in arguments {
                count(*argument, *operation == Operation::IsEmpty);
            }
        }
    }
    for relation in &graph.relations {
        relation
            .kind
            .occurrences()
            .into_iter()
            .for_each(|e| count(e, false))
    }
    if let BoundRoot::Evaluate { expression, .. } = graph.root {
        count(expression, false);
    }
    // A column qualifies when it has a decode and every decode qualifies.
    let mut columns: BTreeMap<(RelationId, FieldId), bool> = BTreeMap::new();
    for expression in &graph.expressions {
        let Some(column) = analysis.decoded_read(expression.id) else {
            continue;
        };
        let (all, emptiness) = uses.get(&expression.id).copied().unwrap_or_default();
        let only = all > 0 && all == emptiness;
        columns
            .entry(column)
            .and_modify(|qualifies| *qualifies &= only)
            .or_insert(only);
    }
    let mut result: BTreeMap<RelationId, BTreeSet<FieldId>> = BTreeMap::new();
    for ((read, field), only) in columns {
        if only {
            result.entry(read).or_default().insert(field);
        }
    }
    result
}
