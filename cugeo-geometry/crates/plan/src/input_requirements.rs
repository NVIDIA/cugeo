// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::evidence::Dependency;
use crate::*;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

/// Minimal source columns one canonical Read needs.
///
/// `input` is the canonical key supplied by the input declaration and `read`
/// the Read relation (its row-identity occurrence); two Reads of one input
/// have one projection each, narrowed to their own fields and decodes. Fields
/// keep their source-schema identifiers and order, allowing a local-file
/// catalog to project a GeoParquet scan before constructing execution
/// bindings. A read is retained even when `fields` is empty (for example,
/// `count(*)`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct InputRequirement {
    pub input: String,
    pub read: RelationId,
    pub row_domain: String,
    pub fields: Vec<Field>,
    pub active_geometry: Option<FieldId>,
    /// Direct Binary fields which must be decoded as WKB before the canonical
    /// Geometry occurrence is evaluated.
    pub wkb_decodes: Vec<WkbDecode>,
    /// Fields this Read's plan reads as raw WKB (the result publishes them, or
    /// an aggregate, window function or call other than a NULL test takes
    /// their value) that a Read of the input decodes, so the input carries
    /// both forms.
    pub raw_wkb: Vec<FieldId>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct WkbDecode {
    pub source_field: FieldId,
    pub policy: crate::functions::WkbDecodePolicy,
    /// The decoded source type, before relational NULL extension.
    pub target_type: ValueType,
}
/// Derive owned logical scan and direct-Binary WKB requirements from a verified plan.
///
/// Returns one record per Read, including host-boundary and zero-column Reads,
/// in declaration order then Read ID order. Unreferenced declarations are omitted.
/// Fields retain declared types (including geometry properties), IDs and schema
/// order. Decode targets use declared source nullability, before join extension.
/// Raw WKB is retained only for a field the result publishes through
/// pass-through lineage or an operator reads as a value (an aggregate, a
/// window function or a call other than a decode or a NULL test), when any
/// Read of the same input decodes that field. Records retain no runtime resources.
///
/// This metadata grants no physical decode role, reader capability or
/// execution admission.
///
/// # Errors
/// Returns [`DiagnosticCode::CachedPlanMismatch`] when declarations or semantics
/// differ from the bound pair, before deriving any requirements.
pub fn derive_input_requirements(
    plan: &CanonicalPlan,
    declarations: &SchemaSnapshot,
    semantics: &SemanticEnvironment,
) -> Result<Vec<InputRequirement>, Diagnostic> {
    if !plan.matches_declarations(declarations, semantics) {
        return Err(Diagnostic::new(
            DiagnosticCode::CachedPlanMismatch,
            "input requirements",
            "declarations or semantic environment differ from the bound plan",
        ));
    }
    /// The Read and source field a field or by-id field reference reads.
    fn source_field(
        graph: &PlanGraph,
        field: FieldId,
        seen: &mut BTreeSet<FieldId>,
    ) -> Option<(RelationId, FieldId)> {
        let mut field = field;
        loop {
            if !seen.insert(field) {
                return None;
            }
            let lineage = graph
                .relations
                .iter()
                .flat_map(|relation| &relation.fields)
                .find(|candidate| candidate.field.id == field)
                .map(|candidate| &candidate.lineage)?;
            match lineage {
                FieldLineage::Input { field: source, .. } => {
                    return graph
                        .relations
                        .iter()
                        .find(|relation| {
                            matches!(relation.kind, BoundRelationKind::Read { .. })
                                && relation
                                    .fields
                                    .iter()
                                    .any(|candidate| candidate.field.id == field)
                        })
                        .map(|read| (read.id, *source));
                }
                FieldLineage::Expression { occurrence } => {
                    let expression = graph
                        .expressions
                        .iter()
                        .find(|expression| expression.id == *occurrence)?;
                    let BoundExprKind::Field { field: next } = expression.kind else {
                        return None;
                    };
                    field = next;
                }
                _ => return None,
            }
        }
    }

    let graph = plan.graph();
    let reads = graph
        .relations
        .iter()
        .filter_map(|relation| match &relation.kind {
            BoundRelationKind::Read { input, .. } => {
                Some((relation.id, (input.as_str(), relation)))
            }
            _ => None,
        })
        .collect::<BTreeMap<_, _>>();
    let referenced_fields = graph
        .expressions
        .iter()
        .flat_map(|expression| expression.dependencies.iter())
        .filter_map(|dependency| match dependency {
            Dependency::Field { field } => Some(*field),
            _ => None,
        })
        .chain(graph.result.fields.iter().map(|field| field.id))
        .collect::<BTreeSet<_>>();
    let source_fields: BTreeMap<RelationId, BTreeSet<FieldId>> = reads
        .iter()
        .map(|(read, (_, relation))| {
            let fields = relation
                .fields
                .iter()
                .filter(|field| referenced_fields.contains(&field.field.id))
                .filter_map(|field| match &field.lineage {
                    FieldLineage::Input { field, .. } => Some(*field),
                    _ => None,
                })
                .collect();
            (*read, fields)
        })
        .collect();
    let mut wkb_decodes: BTreeMap<
        RelationId,
        BTreeMap<(FieldId, crate::functions::WkbDecodePolicy), ValueType>,
    > = BTreeMap::new();
    for expression in &graph.expressions {
        let Some((argument, policy)) = crate::functions::wkb_decode(expression, &graph.expressions)
        else {
            continue;
        };
        let Some(BoundExpression {
            kind: BoundExprKind::Field { field },
            value_type:
                ValueType {
                    data: DataType::Binary,
                    ..
                },
            ..
        }) = graph
            .expressions
            .iter()
            .find(|candidate| candidate.id == argument)
        else {
            continue;
        };
        let Some((read, source_field)) = source_field(graph, *field, &mut BTreeSet::new()) else {
            continue;
        };
        wkb_decodes
            .entry(read)
            .or_default()
            .insert((source_field, policy), expression.value_type.clone());
    }

    // The occurrences read as raw values: a call's operands but a decode's
    // source and a NULL test's operand, and what every relation but a Project
    // evaluates. The decoded geometry answers a NULL test, since the strict
    // decode is NULL exactly where the WKB is. A Project forwards its input's
    // field; what reads the forwarded field is counted where it reads it.
    let mut raw_operands: BTreeSet<OccurrenceId> = BTreeSet::new();
    for expression in &graph.expressions {
        if let BoundExprKind::Call {
            operation,
            arguments,
            ..
        } = &expression.kind
        {
            if *operation == crate::catalog::Operation::IsNull {
                continue;
            }
            let decoded = crate::functions::wkb_decode(expression, &graph.expressions)
                .map(|(source, _)| source);
            raw_operands.extend(
                arguments
                    .iter()
                    .copied()
                    .filter(|argument| Some(*argument) != decoded),
            );
        }
    }
    for relation in &graph.relations {
        if !matches!(relation.kind, BoundRelationKind::Project { .. }) {
            raw_operands.extend(relation.kind.occurrences());
        }
    }

    // A field one Read reads raw (the result publishes it, or an operator
    // above reads its value) and any Read of its input decodes: the input's
    // loaded table carries both forms.
    let decoded: BTreeSet<(&str, FieldId)> = wkb_decodes
        .iter()
        .flat_map(|(read, decodes)| {
            let input = reads[read].0;
            decodes.keys().map(move |(source, _)| (input, *source))
        })
        .collect();
    let mut raw_wkb: BTreeMap<RelationId, BTreeSet<FieldId>> = BTreeMap::new();
    let raw_fields = graph.result.fields.iter().map(|field| field.id).chain(
        graph
            .expressions
            .iter()
            .filter(|expression| raw_operands.contains(&expression.id))
            .filter_map(|expression| match expression.kind {
                BoundExprKind::Field { field } => Some(field),
                _ => None,
            }),
    );
    for field in raw_fields {
        if let Some((read, source)) = source_field(graph, field, &mut BTreeSet::new()) {
            if decoded.contains(&(reads[&read].0, source)) {
                raw_wkb.entry(read).or_default().insert(source);
            }
        }
    }

    Ok(declarations
        .inputs
        .iter()
        .flat_map(|declaration| {
            reads
                .iter()
                .filter(|(_, (input, _))| *input == declaration.name)
                .map(|(read, _)| (declaration, *read))
                .collect::<Vec<_>>()
        })
        .map(|(declaration, read)| {
            let required = &source_fields[&read];
            InputRequirement {
                input: declaration.name.clone(),
                read,
                row_domain: declaration.row_domain.clone(),
                fields: declaration
                    .fields
                    .iter()
                    .filter(|field| required.contains(&field.id))
                    .cloned()
                    .collect(),
                active_geometry: declaration
                    .active_geometry
                    .filter(|field| required.contains(field)),
                wkb_decodes: wkb_decodes
                    .get(&read)
                    .into_iter()
                    .flatten()
                    .map(|((source_field, policy), target_type)| {
                        let mut target_type = target_type.clone();
                        target_type.nullable = declaration
                            .fields
                            .iter()
                            .find(|field| field.id == *source_field)
                            .expect("source lineage names a declared field")
                            .value_type
                            .nullable;
                        WkbDecode {
                            source_field: *source_field,
                            policy: *policy,
                            target_type,
                        }
                    })
                    .collect(),
                raw_wkb: raw_wkb
                    .get(&read)
                    .map(|fields| fields.iter().copied().collect())
                    .unwrap_or_default(),
            }
        })
        .collect())
}
