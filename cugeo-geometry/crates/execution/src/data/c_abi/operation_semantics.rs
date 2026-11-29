// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

pub(super) fn operation_semantic(
    operation: &PhysicalOperation,
    plan: &CanonicalPlan,
) -> Result<OperationSemantic, CAbiError> {
    let occurrence = match operation {
        PhysicalOperation::Field { occurrence, .. }
        | PhysicalOperation::Literal { occurrence }
        | PhysicalOperation::Parameter { occurrence }
        | PhysicalOperation::ScalarCall { occurrence, .. } => Some(*occurrence),
        _ => None,
    };
    let expression = occurrence
        .map(|id| {
            plan.graph()
                .expressions
                .iter()
                .find(|expression| expression.id == id)
                .ok_or_else(|| {
                    CAbiError::new(
                        CugeoGeometryCudfStatusCode::ProgramMismatch,
                        "canonical expression",
                    )
                })
        })
        .transpose()?;
    let (kind, logical_type, nullable, valid, bits, name, detail, digest) =
        match (operation, expression) {
            (PhysicalOperation::Read { relation }, None) => {
                let relation = plan
                    .graph()
                    .relations
                    .iter()
                    .find(|candidate| candidate.id == *relation)
                    .ok_or_else(|| {
                        CAbiError::new(
                            CugeoGeometryCudfStatusCode::ProgramMismatch,
                            "canonical read relation",
                        )
                    })?;
                let cugeo_geometry_plan::BoundRelationKind::Read { input, .. } = &relation.kind
                else {
                    return Err(CAbiError::new(
                        CugeoGeometryCudfStatusCode::ProgramMismatch,
                        "canonical read kind",
                    ));
                };
                (
                    CUGEO_GEOMETRY_CUDF_SEMANTIC_READ,
                    0,
                    0,
                    0,
                    0,
                    input.as_bytes().to_vec(),
                    Vec::new(),
                    serialized_digest("spatial-execution/canonical-relation", relation)?,
                )
            }
            (PhysicalOperation::Literal { .. }, Some(expression)) => {
                let BoundExprKind::Literal { value } = &expression.kind else {
                    return Err(CAbiError::new(
                        CugeoGeometryCudfStatusCode::ProgramMismatch,
                        "literal expression",
                    ));
                };
                let logical_type = literal_logical_type(&expression.value_type.data)?;
                let (valid, bits, text, detail) = match value {
                    Literal::Null => (0, 0, Vec::new(), Vec::new()),
                    Literal::Boolean(value) => (1, u64::from(*value), Vec::new(), Vec::new()),
                    Literal::Int32(value) => (1, (*value as i64) as u64, Vec::new(), Vec::new()),
                    Literal::Int64(value) => (1, *value as u64, Vec::new(), Vec::new()),
                    Literal::Float64(value) => (1, *value, Vec::new(), Vec::new()),
                    Literal::Text(value) => (1, 0, value.as_bytes().to_vec(), Vec::new()),
                    // Stage contract (native program_validation_calls.cpp): a
                    // Decimal's unscaled coefficient at any precision, and
                    // Timestamp / Duration counts of the declared unit, as
                    // signed 64-bit value bits. A coefficient outside that
                    // range has no encoding.
                    Literal::Decimal(coefficient) => {
                        let Ok(value) = coefficient.parse::<i64>() else {
                            return Err(CAbiError::new(
                                CugeoGeometryCudfStatusCode::TypeMismatch,
                                "decimal literal coefficient outside 64 bits",
                            ));
                        };
                        (1, value as u64, Vec::new(), Vec::new())
                    }
                    Literal::Timestamp(value) | Literal::Duration(value) => {
                        (1, *value as u64, Vec::new(), Vec::new())
                    }
                    // Signed days since 1970-01-01.
                    Literal::Date(days) => (1, (*days as i64) as u64, Vec::new(), Vec::new()),
                    Literal::GeometryWkt { text } => {
                        let inferred = cugeo_geometry_plan::geometry_wkt_literal_type(text)
                            .ok_or_else(|| {
                                CAbiError::new(
                                    CugeoGeometryCudfStatusCode::TypeMismatch,
                                    "GeometryWkt literal text",
                                )
                            })?;
                        if inferred != expression.value_type {
                            return Err(CAbiError::new(
                                CugeoGeometryCudfStatusCode::TypeMismatch,
                                "GeometryWkt literal type",
                            ));
                        }
                        let DataType::Geometry(geometry) = &inferred.data else {
                            unreachable!()
                        };
                        let detail = if geometry.families == [Family::Point].into() {
                            b"geometry_wkt_point_xy_srid_0".to_vec()
                        } else if geometry.families == [Family::Polygon].into() {
                            b"geometry_wkt_polygon_xy_srid_0".to_vec()
                        } else {
                            return Err(CAbiError::new(
                                CugeoGeometryCudfStatusCode::TypeMismatch,
                                "GeometryWkt literal family",
                            ));
                        };
                        (1, 0, text.as_bytes().to_vec(), detail)
                    }
                };
                (
                    CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL,
                    logical_type,
                    u32::from(expression.value_type.nullable),
                    valid,
                    bits,
                    text,
                    detail,
                    serialized_digest("spatial-execution/canonical-expression", expression)?,
                )
            }
            (PhysicalOperation::Parameter { .. }, Some(expression)) => {
                let BoundExprKind::Parameter { name } = &expression.kind else {
                    return Err(CAbiError::new(
                        CugeoGeometryCudfStatusCode::ProgramMismatch,
                        "parameter expression",
                    ));
                };
                (
                    CUGEO_GEOMETRY_CUDF_SEMANTIC_PARAMETER,
                    scalar_logical_type(&expression.value_type.data)?,
                    u32::from(expression.value_type.nullable),
                    0,
                    0,
                    name.as_bytes().to_vec(),
                    Vec::new(),
                    serialized_digest("spatial-execution/canonical-expression", expression)?,
                )
            }
            (PhysicalOperation::ScalarCall { .. }, Some(expression)) => {
                let BoundExprKind::Call {
                    operation,
                    overload,
                    ..
                } = &expression.kind
                else {
                    return Err(CAbiError::new(
                        CugeoGeometryCudfStatusCode::ProgramMismatch,
                        "call expression",
                    ));
                };
                let logical_type = program_logical_type(&expression.value_type.data);
                (
                    CUGEO_GEOMETRY_CUDF_SEMANTIC_CALL,
                    logical_type,
                    u32::from(expression.value_type.nullable),
                    0,
                    0,
                    operation.id().as_bytes().to_vec(),
                    overload.as_bytes().to_vec(),
                    serialized_digest("spatial-execution/canonical-expression", expression)?,
                )
            }
            (PhysicalOperation::Field { .. }, Some(expression)) => (
                CUGEO_GEOMETRY_CUDF_SEMANTIC_NONE,
                0,
                0,
                0,
                0,
                Vec::new(),
                Vec::new(),
                serialized_digest("spatial-execution/canonical-expression", expression)?,
            ),
            (_, None) => (
                CUGEO_GEOMETRY_CUDF_SEMANTIC_NONE,
                0,
                0,
                0,
                0,
                Vec::new(),
                Vec::new(),
                serialized_digest("spatial-execution/physical-operation", operation)?,
            ),
            _ => {
                return Err(CAbiError::new(
                    CugeoGeometryCudfStatusCode::ProgramMismatch,
                    "operation semantic kind",
                ))
            }
        };
    let type_metadata = if matches!(
        kind,
        CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL
            | CUGEO_GEOMETRY_CUDF_SEMANTIC_PARAMETER
            | CUGEO_GEOMETRY_CUDF_SEMANTIC_CALL
    ) {
        logical_type_metadata(
            &expression
                .expect("value semantic retains a canonical expression")
                .value_type,
        )?
    } else {
        LogicalTypeMetadata::EMPTY
    };
    if type_metadata.logical_type != logical_type {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ProgramMismatch,
            "operation logical type metadata",
        ));
    }
    if name.len() > CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES as usize
        || detail.len() > CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES as usize
    {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LimitExceeded,
            "operation semantic text",
        ));
    }
    Ok(OperationSemantic {
        kind,
        logical_type,
        decimal_precision: type_metadata.decimal_precision,
        decimal_scale: type_metadata.decimal_scale,
        time_unit: type_metadata.time_unit,
        timestamp_adjusted_to_utc: type_metadata.timestamp_adjusted_to_utc,
        type_digest: type_metadata.type_digest,
        nullable,
        valid,
        bits,
        name,
        detail,
        digest,
    })
}

fn push_reference(
    references: &mut Vec<CugeoGeometryCudfProgramReference>,
    graph: &crate::planning::physical::ir::PhysicalGraph,
    kind: u32,
    id: u64,
    auxiliary: u64,
) {
    let id = if kind == CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE {
        producer(graph, cugeo_geometry_plan::OccurrenceId(id as u32))
    } else {
        id
    };
    references.push(CugeoGeometryCudfProgramReference {
        kind,
        flags: 0,
        id,
        auxiliary,
        ..CugeoGeometryCudfProgramReference::new()
    });
}

fn producer(
    graph: &crate::planning::physical::ir::PhysicalGraph,
    occurrence: cugeo_geometry_plan::OccurrenceId,
) -> u64 {
    u64::from(
        graph
            .producer_occurrence(occurrence)
            .expect("verified physical occurrence producer")
            .0,
    )
}

pub(super) fn append_operation_references(
    operation: &PhysicalOperation,
    graph: &crate::planning::physical::ir::PhysicalGraph,
    references: &mut Vec<CugeoGeometryCudfProgramReference>,
) -> Result<(u32, u64, u64, u64, u64), CAbiError> {
    let record = match operation {
        PhysicalOperation::Unit { relation } => {
            (CUGEO_GEOMETRY_CUDF_OP_UNIT, u64::from(relation.0), 0, 0, 0)
        }
        PhysicalOperation::Read { relation } => {
            (CUGEO_GEOMETRY_CUDF_OP_READ, u64::from(relation.0), 0, 0, 0)
        }
        PhysicalOperation::Project {
            relation,
            input,
            expressions,
        } => {
            for expression in expressions {
                push_reference(
                    references,
                    graph,
                    CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE,
                    u64::from(expression.0),
                    0,
                );
            }
            (
                CUGEO_GEOMETRY_CUDF_OP_PROJECT,
                u64::from(relation.0),
                u64::from(input.0),
                expressions.len() as u64,
                0,
            )
        }
        PhysicalOperation::Field { occurrence, field } => (
            CUGEO_GEOMETRY_CUDF_OP_FIELD,
            u64::from(occurrence.0),
            u64::from(field.0),
            0,
            0,
        ),
        PhysicalOperation::Literal { occurrence } => (
            CUGEO_GEOMETRY_CUDF_OP_LITERAL,
            u64::from(occurrence.0),
            0,
            0,
            0,
        ),
        PhysicalOperation::Parameter { occurrence } => (
            CUGEO_GEOMETRY_CUDF_OP_PARAMETER,
            u64::from(occurrence.0),
            0,
            0,
            0,
        ),
        PhysicalOperation::ScalarCall {
            occurrence,
            arguments,
        } => {
            for argument in arguments {
                push_reference(
                    references,
                    graph,
                    CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE,
                    u64::from(argument.0),
                    0,
                );
            }
            (
                CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL,
                u64::from(occurrence.0),
                arguments.len() as u64,
                0,
                0,
            )
        }
        PhysicalOperation::Filter {
            relation,
            input,
            condition,
        } => (
            CUGEO_GEOMETRY_CUDF_OP_FILTER,
            u64::from(relation.0),
            u64::from(input.0),
            producer(graph, *condition),
            0,
        ),
        PhysicalOperation::RelationalJoin {
            relation,
            left,
            right,
            condition,
        } => (
            CUGEO_GEOMETRY_CUDF_OP_RELATIONAL_JOIN,
            u64::from(relation.0),
            u64::from(left.0),
            u64::from(right.0),
            producer(graph, *condition),
        ),
        PhysicalOperation::KnnJoin {
            relation,
            left,
            right,
            query,
            target,
            ..
        } => {
            push_reference(
                references,
                graph,
                CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE,
                u64::from(query.0),
                0,
            );
            push_reference(
                references,
                graph,
                CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE,
                u64::from(target.0),
                0,
            );
            (
                CUGEO_GEOMETRY_CUDF_OP_KNN_JOIN,
                u64::from(relation.0),
                u64::from(left.0),
                u64::from(right.0),
                0,
            )
        }
        PhysicalOperation::Aggregate {
            relation,
            input,
            keys,
            aggregates,
        } => {
            for key in keys {
                push_reference(
                    references,
                    graph,
                    CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE,
                    u64::from(key.0),
                    0,
                );
            }
            for aggregate in aggregates {
                let kind = match aggregate.kind() {
                    PhysicalAggregateKind::CountRows => 1,
                    PhysicalAggregateKind::CountValid => 2,
                    PhysicalAggregateKind::Average => CUGEO_GEOMETRY_CUDF_AGGREGATE_AVERAGE,
                    PhysicalAggregateKind::CollectGeometry => {
                        CUGEO_GEOMETRY_CUDF_AGGREGATE_COLLECT_GEOMETRY
                    }
                    PhysicalAggregateKind::UnionGeometry => {
                        CUGEO_GEOMETRY_CUDF_AGGREGATE_UNION_GEOMETRY
                    }
                    PhysicalAggregateKind::Sum => CUGEO_GEOMETRY_CUDF_AGGREGATE_SUM,
                    PhysicalAggregateKind::Min => CUGEO_GEOMETRY_CUDF_AGGREGATE_MIN,
                    PhysicalAggregateKind::Max => CUGEO_GEOMETRY_CUDF_AGGREGATE_MAX,
                };
                push_reference(
                    references,
                    graph,
                    CUGEO_GEOMETRY_CUDF_REF_AGGREGATE,
                    u64::from(aggregate.output().0),
                    u64::from(kind),
                );
                if let Some(argument) = aggregate.argument() {
                    push_reference(
                        references,
                        graph,
                        CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE,
                        u64::from(argument.0),
                        0,
                    );
                }
            }
            (
                CUGEO_GEOMETRY_CUDF_OP_AGGREGATE,
                u64::from(relation.0),
                u64::from(input.0),
                keys.len() as u64,
                aggregates.len() as u64,
            )
        }
        PhysicalOperation::Limit {
            relation,
            input,
            count,
        } => (
            CUGEO_GEOMETRY_CUDF_OP_LIMIT,
            u64::from(relation.0),
            u64::from(input.0),
            *count,
            0,
        ),
        PhysicalOperation::Scalarize { relation, input } => (
            CUGEO_GEOMETRY_CUDF_OP_SCALARIZE,
            u64::from(relation.0),
            u64::from(input.0),
            0,
            0,
        ),
        PhysicalOperation::Sort {
            relation,
            input,
            keys,
        } => {
            for key in keys {
                let direction = match key.direction() {
                    cugeo_geometry_plan::SortDirection::Ascending => {
                        CUGEO_GEOMETRY_CUDF_SORT_ASCENDING
                    }
                    cugeo_geometry_plan::SortDirection::Descending => {
                        CUGEO_GEOMETRY_CUDF_SORT_DESCENDING
                    }
                };
                let nulls = match key.nulls() {
                    cugeo_geometry_plan::NullPlacement::First => CUGEO_GEOMETRY_CUDF_NULLS_FIRST,
                    cugeo_geometry_plan::NullPlacement::Last => CUGEO_GEOMETRY_CUDF_NULLS_LAST,
                };
                push_reference(
                    references,
                    graph,
                    CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE,
                    u64::from(key.occurrence().0),
                    (u64::from(direction) << 32) | u64::from(nulls),
                );
            }
            (
                CUGEO_GEOMETRY_CUDF_OP_SORT,
                u64::from(relation.0),
                u64::from(input.0),
                keys.len() as u64,
                0,
            )
        }
        PhysicalOperation::TopK {
            relation,
            sort_relation: _,
            input,
            keys,
            limit,
        } => {
            for key in keys {
                let direction = match key.direction() {
                    cugeo_geometry_plan::SortDirection::Ascending => {
                        CUGEO_GEOMETRY_CUDF_SORT_ASCENDING
                    }
                    cugeo_geometry_plan::SortDirection::Descending => {
                        CUGEO_GEOMETRY_CUDF_SORT_DESCENDING
                    }
                };
                let nulls = match key.nulls() {
                    cugeo_geometry_plan::NullPlacement::First => CUGEO_GEOMETRY_CUDF_NULLS_FIRST,
                    cugeo_geometry_plan::NullPlacement::Last => CUGEO_GEOMETRY_CUDF_NULLS_LAST,
                };
                push_reference(
                    references,
                    graph,
                    CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE,
                    u64::from(key.occurrence().0),
                    (u64::from(direction) << 32) | u64::from(nulls),
                );
            }
            (
                CUGEO_GEOMETRY_CUDF_OP_TOP_K,
                u64::from(relation.0),
                u64::from(input.0),
                keys.len() as u64,
                *limit,
            )
        }
        PhysicalOperation::Window {
            relation,
            input,
            partition,
            order,
            functions,
        } => window_references(
            *relation,
            *input,
            partition,
            order,
            functions,
            &mut |kind, id, auxiliary| push_reference(references, graph, kind, id, auxiliary),
        ),
        PhysicalOperation::ValidateRequirements { requirements } => {
            for requirement in requirements {
                push_reference(
                    references,
                    graph,
                    CUGEO_GEOMETRY_CUDF_REF_REQUIREMENT,
                    u64::from(requirement.0),
                    0,
                );
            }
            (
                CUGEO_GEOMETRY_CUDF_OP_REQUIREMENT_VALIDATION,
                0,
                requirements.len() as u64,
                0,
                0,
            )
        }
        PhysicalOperation::Result { root } => match root {
            BoundRoot::Relation { relation } => (
                CUGEO_GEOMETRY_CUDF_OP_RESULT,
                u64::from(relation.0),
                CUGEO_GEOMETRY_CUDF_REF_RELATION as u64,
                0,
                0,
            ),
            BoundRoot::Evaluate {
                expression,
                domain,
                nulls,
            } => {
                let _ = (domain, nulls);
                (
                    CUGEO_GEOMETRY_CUDF_OP_RESULT,
                    producer(graph, *expression),
                    CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE as u64,
                    0,
                    0,
                )
            }
        },
    };
    Ok(record)
}
