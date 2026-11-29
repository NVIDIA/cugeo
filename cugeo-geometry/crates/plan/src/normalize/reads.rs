// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Each Read keeps its own required fields and per-value property sources;
//! a host-bound Read retains its declared evaluation boundary.

use crate::{dto::*, evidence::Dependency, plan::*};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn narrow_reads(plan: &mut NormalizedPlan, graph: &PlanGraph) -> bool {
    let mut live: BTreeSet<FieldId> = graph
        .expressions
        .iter()
        .flat_map(|expression| &expression.dependencies)
        .filter_map(|dependency| match dependency {
            Dependency::Field { field } => Some(*field),
            _ => None,
        })
        .collect();
    live.extend(graph.result.fields.iter().map(|field| field.id));
    let mut kept: BTreeMap<RelationId, BTreeSet<FieldId>> = BTreeMap::new();
    let mut host = BTreeSet::new();
    for relation in &graph.relations {
        let BoundRelationKind::Read { host: bound, .. } = &relation.kind else {
            continue;
        };
        if bound.is_some() {
            host.insert(relation.id);
            continue;
        }
        // A kept geometry keeps the field its per-value property reads.
        let mut read: BTreeSet<FieldId> = relation
            .fields
            .iter()
            .filter(|field| live.contains(&field.field.id))
            .flat_map(|field| {
                std::iter::once(field.field.id).chain(per_value_sources(&field.field.value_type))
            })
            .collect();
        let sources = relation.fields.iter().filter_map(|field| {
            let FieldLineage::Input { field: source, .. } = &field.lineage else {
                return None;
            };
            read.remove(&field.field.id).then_some(*source)
        });
        kept.entry(relation.id).or_default().extend(sources);
    }
    let mut changed = false;
    for relation in &mut plan.relations {
        if host.contains(&relation.id) {
            continue;
        }
        let RelationKind::Read { fields, .. } = &mut relation.kind else {
            continue;
        };
        let Some(kept) = kept.get(&relation.id) else {
            continue;
        };
        let before = fields.len();
        fields.retain(|field| kept.contains(&field.source));
        changed |= fields.len() != before;
    }
    changed
}

pub(super) fn per_value_sources(value_type: &ValueType) -> Vec<FieldId> {
    match &value_type.data {
        DataType::Geometry(geometry) | DataType::Geography(geometry) => geometry
            .properties
            .iter()
            .filter_map(|property| match property.value {
                PropertyState::PerValue(field) => Some(field),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}
