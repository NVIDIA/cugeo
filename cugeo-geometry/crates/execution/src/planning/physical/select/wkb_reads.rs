// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Columns read only through `spatial:geom_from_wkb`: the Read fields some
//! `geom_from_wkb` decodes whose source column, over every Read of its
//! input, no other expression, key or result column reads. Only such a
//! column's decode may admit a malformed row as a NULL row
//! (`GroupedInputProjection::admits_malformed_rows`): a NULL test, a result
//! column or any other read would see that row as NULL.

use super::analysis::Analysis;
use super::solver::Column;
use cugeo_geometry_plan::{catalog::Operation, BoundExprKind, BoundRelationKind, BoundRoot};
use cugeo_geometry_plan::{FieldId, OccurrenceId, RelationId};
use std::collections::{BTreeMap, BTreeSet};

/// Decoded sources consumed by explicit geography construction through
/// row-preserving geometry calls, with no ordinary geometry consumer.
pub(super) fn geography_only_fields(
    analysis: &Analysis<'_>,
) -> BTreeMap<RelationId, BTreeSet<FieldId>> {
    let graph = analysis.plan.graph();
    if !graph.expressions.iter().any(|expression| {
        matches!(
            expression.kind,
            BoundExprKind::Call {
                operation: Operation::ToGeography,
                ..
            }
        )
    }) {
        return BTreeMap::new();
    }

    let mut geography = BTreeSet::new();
    let mut ordinary = BTreeSet::new();
    for expression in &graph.expressions {
        let BoundExprKind::Call {
            operation,
            arguments,
            ..
        } = &expression.kind
        else {
            continue;
        };
        for (position, argument) in arguments.iter().enumerate() {
            if *operation == Operation::ToGeography && position == 0 {
                geography.extend(analysis.operand_sources(*argument));
            } else if position != 0
                || !matches!(operation, Operation::GeomFromWkb | Operation::SetSrid)
            {
                ordinary.extend(analysis.operand_sources(*argument));
            }
        }
    }
    for relation in &graph.relations {
        if !matches!(relation.kind, BoundRelationKind::Project { .. }) {
            ordinary.extend(
                relation
                    .kind
                    .occurrences()
                    .into_iter()
                    .flat_map(|occurrence| analysis.operand_sources(occurrence)),
            );
        }
    }
    match graph.root {
        BoundRoot::Evaluate { expression, .. } => {
            ordinary.extend(analysis.operand_sources(expression))
        }
        BoundRoot::Relation { relation } => {
            if let Some(root) = graph.relations.iter().find(|root| root.id == relation) {
                for field in &root.fields {
                    if !matches!(
                        field.field.value_type.data,
                        cugeo_geometry_plan::DataType::Geometry(_)
                    ) {
                        continue;
                    }
                    if let Some(source) = analysis.origin_read(field.field.id) {
                        ordinary.insert(source);
                    }
                    match field.lineage {
                        cugeo_geometry_plan::FieldLineage::Expression { occurrence } => {
                            ordinary.extend(analysis.operand_sources(occurrence))
                        }
                        cugeo_geometry_plan::FieldLineage::CollectGeometry { argument, .. }
                        | cugeo_geometry_plan::FieldLineage::UnionGeometry { argument, .. } => {
                            ordinary.extend(analysis.operand_sources(argument))
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    let ordinary: BTreeSet<_> = ordinary
        .iter()
        .filter_map(|column| analysis.source_column(column))
        .collect();
    let mut result: BTreeMap<RelationId, BTreeSet<FieldId>> = BTreeMap::new();
    for (read, field) in geography {
        if analysis
            .source_column(&(read, field))
            .is_some_and(|source| !ordinary.contains(&source))
        {
            result.entry(read).or_default().insert(field);
        }
    }
    result
}

/// Per Read, the decoded fields every read of whose source column is the
/// operand of `spatial:geom_from_wkb`.
pub(super) fn geom_from_wkb_only_fields(
    analysis: &Analysis<'_>,
) -> BTreeMap<RelationId, BTreeSet<FieldId>> {
    let graph = analysis.plan.graph();
    let field_column = |occurrence: OccurrenceId| -> Option<Column> {
        match analysis.expression(occurrence)?.kind {
            BoundExprKind::Field { field } => analysis.origin_read(field),
            _ => None,
        }
    };
    let mut decoded = BTreeSet::new();
    let mut read_otherwise = BTreeSet::new();
    for expression in &graph.expressions {
        let BoundExprKind::Call {
            operation,
            arguments,
            ..
        } = &expression.kind
        else {
            continue;
        };
        for (position, argument) in arguments.iter().enumerate() {
            let Some(column) = field_column(*argument) else {
                continue;
            };
            if *operation == Operation::GeomFromWkb && position == 0 {
                decoded.insert(column);
            } else {
                read_otherwise.insert(column);
            }
        }
    }
    // A Project item that is a bare field passes it through: its readers
    // resolve to the Read field themselves.
    for relation in &graph.relations {
        if matches!(relation.kind, BoundRelationKind::Project { .. }) {
            continue;
        }
        read_otherwise.extend(
            relation
                .kind
                .occurrences()
                .into_iter()
                .filter_map(field_column),
        );
    }
    if let BoundRoot::Evaluate { expression, .. } = graph.root {
        read_otherwise.extend(field_column(expression));
    }
    read_otherwise.extend(
        graph
            .result
            .fields
            .iter()
            .filter_map(|field| analysis.origin_read(field.id)),
    );
    let read_otherwise: BTreeSet<_> = read_otherwise
        .iter()
        .filter_map(|column| analysis.source_column(column))
        .collect();
    let mut result: BTreeMap<RelationId, BTreeSet<FieldId>> = BTreeMap::new();
    for (read, field) in decoded {
        if analysis
            .source_column(&(read, field))
            .is_some_and(|source| !read_otherwise.contains(&source))
        {
            result.entry(read).or_default().insert(field);
        }
    }
    result
}
