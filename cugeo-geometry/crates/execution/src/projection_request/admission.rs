// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

pub(super) fn build_expression_canonical_plan(
    schema: &SchemaSnapshot,
    environment: &SemanticEnvironment,
    compiler_limits: &CompilerLimits,
    declared: &InputSchema,
    projection: &ProjectionExpressionArena,
) -> Result<cugeo_geometry_plan::CanonicalPlan, ProjectionRequestError> {
    let semantic_error =
        |error| ProjectionRequestError::new(ProjectionRequestStage::SemanticPlanning, error);
    if projection.nodes.len() > compiler_limits.nodes
        || projection.outputs.len() > compiler_limits.fields
    {
        return Err(ProjectionRequestError::new(
            ProjectionRequestStage::SemanticPlanning,
            "projection expression exceeds the compiler node or field limit",
        ));
    }
    if usize::try_from(projection.submitted_edges)
        .ok()
        .and_then(|edges| edges.checked_add(projection.nodes.len()))
        .and_then(|units| units.checked_add(2))
        .is_none_or(|units| units > compiler_limits.nodes)
    {
        return Err(ProjectionRequestError::new(
            ProjectionRequestStage::SemanticPlanning,
            "projection expression exceeds the compiler node-and-edge limit",
        ));
    }
    let mut reachable = vec![false; projection.nodes.len()];
    let mut pending = projection
        .outputs
        .iter()
        .map(|output| output.expression)
        .collect::<Vec<_>>();
    while let Some(index) = pending.pop() {
        if index >= projection.nodes.len() {
            return Err(ProjectionRequestError::new(
                ProjectionRequestStage::SemanticPlanning,
                "projection output references an absent expression",
            ));
        }
        if std::mem::replace(&mut reachable[index], true) {
            continue;
        }
        match projection.nodes[index] {
            ProjectionExpressionNode::Field(_) | ProjectionExpressionNode::Literal { .. } => {}
            ProjectionExpressionNode::IsNull(input)
            | ProjectionExpressionNode::ToInt64(input)
            | ProjectionExpressionNode::Not(input) => {
                pending.push(input);
            }
            ProjectionExpressionNode::Equal(left, right)
            | ProjectionExpressionNode::And(left, right)
            | ProjectionExpressionNode::Or(left, right) => {
                pending.push(left);
                pending.push(right);
            }
        }
    }
    let mut builder = EngineBuilder::new(schema, environment, compiler_limits);
    let read = builder.read(&declared.name).map_err(semantic_error)?;
    let mut expressions = vec![None; projection.nodes.len()];
    for (index, node) in projection.nodes.iter().enumerate() {
        if !reachable[index] {
            continue;
        }
        let child = |child: usize| {
            expressions
                .get(child)
                .and_then(Option::as_ref)
                .ok_or_else(|| {
                    ProjectionRequestError::new(
                        ProjectionRequestStage::SemanticPlanning,
                        "expression edge is absent or violates append-only topological order",
                    )
                })
        };
        let expression = match node {
            ProjectionExpressionNode::Field(source) => {
                let source = builder
                    .source_field(&read, *source)
                    .map_err(semantic_error)?;
                builder.field(&source).map_err(semantic_error)?
            }
            ProjectionExpressionNode::Literal { value, value_type } => {
                builder.literal(value, value_type).map_err(semantic_error)?
            }
            ProjectionExpressionNode::IsNull(input) => builder
                .call(Operation::IsNull, &[child(*input)?])
                .map_err(semantic_error)?,
            ProjectionExpressionNode::Equal(left, right) => {
                // Preserve both ordered argument edges even for Equal(x, x).
                // Canonical binding assigns each edge its own occurrence.
                builder
                    .call(Operation::Equal, &[child(*left)?, child(*right)?])
                    .map_err(semantic_error)?
            }
            ProjectionExpressionNode::ToInt64(input) => builder
                .call(Operation::ToInt64, &[child(*input)?])
                .map_err(semantic_error)?,
            ProjectionExpressionNode::Not(input) => builder
                .call(Operation::Not, &[child(*input)?])
                .map_err(semantic_error)?,
            ProjectionExpressionNode::And(left, right) => builder
                .call(Operation::And, &[child(*left)?, child(*right)?])
                .map_err(semantic_error)?,
            ProjectionExpressionNode::Or(left, right) => builder
                .call(Operation::Or, &[child(*left)?, child(*right)?])
                .map_err(semantic_error)?,
        };
        expressions[index] = Some(expression);
    }
    let projected_expressions = projection
        .outputs
        .iter()
        .map(|output| {
            expressions[output.expression]
                .as_ref()
                .map(|expression| (output.alias.as_str(), expression))
                .ok_or_else(|| {
                    ProjectionRequestError::new(
                        ProjectionRequestStage::SemanticPlanning,
                        "projection output expression was not lowered",
                    )
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let projected = builder
        .project(&read, &projected_expressions)
        .map_err(semantic_error)?;
    match builder.bind(&projected).map_err(semantic_error)? {
        BindingOutcome::Bound { plan, .. } => Ok(plan),
        BindingOutcome::NeedsBindings { diagnostics, .. }
        | BindingOutcome::Invalid { diagnostics } => Err(rejected_binding(&diagnostics)),
    }
}

/// The semantic-planning refusal that lists the binder's `diagnostics`, each
/// as `Diagnostic`'s `Debug` text.
pub(super) fn rejected_binding(
    diagnostics: &[cugeo_geometry_plan::Diagnostic],
) -> ProjectionRequestError {
    ProjectionRequestError::new(
        ProjectionRequestStage::SemanticPlanning,
        format!("canonical binding rejected expression projection: {diagnostics:?}"),
    )
}

pub(super) fn admitted_logic_input<'a>(
    index: usize,
    types: &'a [ValueType],
    operation: &str,
) -> Result<&'a ValueType, ProjectionRequestError> {
    types
        .get(index)
        .filter(|value_type| value_type.data == DataType::Boolean)
        .ok_or_else(|| {
            ProjectionRequestError::new(
                ProjectionRequestStage::RequestAdmission,
                format!("{operation} references an absent or non-Boolean expression"),
            )
        })
}

pub(super) fn admitted_logic_depth(
    index: usize,
    depths: &[usize],
    operation: &str,
) -> Result<usize, ProjectionRequestError> {
    depths.get(index).copied().ok_or_else(|| {
        ProjectionRequestError::new(
            ProjectionRequestStage::RequestAdmission,
            format!("{operation} references an absent expression"),
        )
    })
}

pub(super) fn checked_depth(
    depth: usize,
    operation: &str,
) -> Result<usize, ProjectionRequestError> {
    depth.checked_add(1).ok_or_else(|| {
        ProjectionRequestError::new(
            ProjectionRequestStage::RequestAdmission,
            format!("{operation} expression depth overflow"),
        )
    })
}

fn admitted_primitive_input<'a>(
    index: usize,
    nodes: &[ProjectionExpressionNode],
    types: &'a [ValueType],
    operation: &str,
) -> Result<&'a ValueType, ProjectionRequestError> {
    if !matches!(
        nodes.get(index),
        Some(ProjectionExpressionNode::Field(_)) | Some(ProjectionExpressionNode::Literal { .. })
    ) {
        return Err(ProjectionRequestError::new(
            ProjectionRequestStage::RequestAdmission,
            format!("{operation} requires a direct field or literal operand"),
        ));
    }
    types.get(index).ok_or_else(|| {
        ProjectionRequestError::new(
            ProjectionRequestStage::RequestAdmission,
            format!("{operation} references an absent expression"),
        )
    })
}

pub(super) fn admitted_is_null_input<'a>(
    index: usize,
    nodes: &[ProjectionExpressionNode],
    types: &'a [ValueType],
) -> Result<&'a ValueType, ProjectionRequestError> {
    let value_type = admitted_composable_primitive_input(index, nodes, types, "IsNull")?;
    let authorized = match nodes.get(index) {
        Some(ProjectionExpressionNode::Field(_) | ProjectionExpressionNode::ToInt64(_)) => true,
        Some(ProjectionExpressionNode::Literal { value, value_type }) => {
            supported_fixed_width_literal(value, value_type)
        }
        _ => false,
    };
    if !authorized {
        return Err(ProjectionRequestError::new(
            ProjectionRequestStage::RequestAdmission,
            "IsNull literal is outside the exact direct fixed-width authority",
        ));
    }
    Ok(value_type)
}

pub(super) fn admitted_equality_input<'a>(
    index: usize,
    nodes: &[ProjectionExpressionNode],
    types: &'a [ValueType],
    side: &str,
) -> Result<&'a ValueType, ProjectionRequestError> {
    let value_type = admitted_composable_primitive_input(index, nodes, types, "Equal")?;
    let authorized = match nodes.get(index) {
        Some(ProjectionExpressionNode::Field(_) | ProjectionExpressionNode::ToInt64(_)) => {
            equality_data_type(&value_type.data)
        }
        Some(ProjectionExpressionNode::Literal { value, value_type }) => {
            equality_data_type(&value_type.data) && supported_fixed_width_literal(value, value_type)
        }
        _ => false,
    };
    if !authorized {
        return Err(ProjectionRequestError::new(
            ProjectionRequestStage::RequestAdmission,
            format!("Equal {side} operand is outside the exact Boolean/Int32/Int64 authority"),
        ));
    }
    Ok(value_type)
}

pub(super) fn admitted_to_int64_input<'a>(
    index: usize,
    nodes: &[ProjectionExpressionNode],
    types: &'a [ValueType],
) -> Result<&'a ValueType, ProjectionRequestError> {
    let value_type = admitted_primitive_input(index, nodes, types, "ToInt64")?;
    if value_type.data != DataType::Int32 {
        return Err(ProjectionRequestError::new(
            ProjectionRequestStage::RequestAdmission,
            "ToInt64 requires a direct Int32 field or literal",
        ));
    }
    Ok(value_type)
}

fn admitted_composable_primitive_input<'a>(
    index: usize,
    nodes: &[ProjectionExpressionNode],
    types: &'a [ValueType],
    operation: &str,
) -> Result<&'a ValueType, ProjectionRequestError> {
    if !matches!(
        nodes.get(index),
        Some(
            ProjectionExpressionNode::Field(_)
                | ProjectionExpressionNode::Literal { .. }
                | ProjectionExpressionNode::ToInt64(_)
        )
    ) {
        return Err(ProjectionRequestError::new(
            ProjectionRequestStage::RequestAdmission,
            format!("{operation} requires a field, literal, or ToInt64 operand"),
        ));
    }
    types.get(index).ok_or_else(|| {
        ProjectionRequestError::new(
            ProjectionRequestStage::RequestAdmission,
            format!("{operation} references an absent expression"),
        )
    })
}

fn equality_data_type(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Boolean | DataType::Int32 | DataType::Int64
    )
}

pub(super) fn supported_fixed_width_literal(value: &Literal, value_type: &ValueType) -> bool {
    matches!(
        (value, &value_type.data, value_type.nullable),
        (Literal::Boolean(_), DataType::Boolean, false)
            | (Literal::Int32(_), DataType::Int32, false)
            | (Literal::Int64(_), DataType::Int64, false)
            | (Literal::Float64(_), DataType::Float64, false)
            | (Literal::Null, DataType::Boolean, true)
            | (Literal::Null, DataType::Int32, true)
            | (Literal::Null, DataType::Int64, true)
            | (Literal::Null, DataType::Float64, true)
    )
}

pub(super) fn validate_host_result(
    expected: &[Field],
    expected_row_count: u64,
    maximum_rows: u64,
    actual: ProjectionHostResult,
) -> Result<ProjectionHostResult, ProjectionRequestError> {
    if actual.row_count != expected_row_count || actual.row_count > maximum_rows {
        return Err(ProjectionRequestError::new(
            ProjectionRequestStage::ResultValidation,
            "host result row count differs from the input domain or exceeds the configured maximum",
        ));
    }
    if actual.columns.len() != expected.len() {
        return Err(ProjectionRequestError::new(
            ProjectionRequestStage::ResultValidation,
            "host result column count differs from the canonical result contract",
        ));
    }
    let rows = usize::try_from(actual.row_count).map_err(|_| {
        ProjectionRequestError::new(
            ProjectionRequestStage::ResultValidation,
            "host result row count is not addressable",
        )
    })?;
    for (index, (column, field)) in actual.columns.iter().zip(expected).enumerate() {
        if column.field != *field || column.values.data_type() != field.value_type.data {
            return Err(ProjectionRequestError::new(
                ProjectionRequestStage::ResultValidation,
                format!("host result field or type {index} differs from the canonical contract"),
            ));
        }
        if column.values.len() != rows {
            return Err(ProjectionRequestError::new(
                ProjectionRequestStage::ResultValidation,
                format!("host result values length mismatch in column {index}"),
            ));
        }
        match (&column.validity, field.value_type.nullable) {
            (HostValidity::AllValid, true) => {
                return Err(ProjectionRequestError::new(
                    ProjectionRequestStage::ResultValidation,
                    format!("nullable host result column {index} has no validity bytes"),
                ));
            }
            (HostValidity::Bytes(validity), _) if validity.len() != rows => {
                return Err(ProjectionRequestError::new(
                    ProjectionRequestStage::ResultValidation,
                    format!("host result validity length mismatch in column {index}"),
                ));
            }
            (HostValidity::Bytes(validity), _) if validity.iter().any(|value| *value > 1) => {
                return Err(ProjectionRequestError::new(
                    ProjectionRequestStage::ResultValidation,
                    format!("host result validity is not byte-per-row in column {index}"),
                ));
            }
            (HostValidity::Bytes(validity), false) if validity.contains(&0) => {
                return Err(ProjectionRequestError::new(
                    ProjectionRequestStage::ResultValidation,
                    format!("nonnullable host result column {index} contains NULL"),
                ));
            }
            _ => {}
        }
        if let ProjectionHostValues::Boolean(values) = &column.values {
            if values
                .iter()
                .zip(validity_iter(&column.validity, rows))
                .any(|(value, valid)| valid && *value > 1)
            {
                return Err(ProjectionRequestError::new(
                    ProjectionRequestStage::ResultValidation,
                    format!("host result Boolean payload is invalid in column {index}"),
                ));
            }
        }
    }
    Ok(actual)
}

fn validity_iter(validity: &HostValidity, rows: usize) -> impl Iterator<Item = bool> + '_ {
    (0..rows).map(move |row| match validity {
        HostValidity::AllValid => true,
        HostValidity::Bytes(bytes) => bytes.get(row).copied() == Some(1),
    })
}
