// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

/// An owner-bound reference to one node in a [`ProjectionExpressionArena`].
///
/// Handles may be reused as multiple ordered operands or outputs. The arena
/// preserves that graph reuse while canonical binding still assigns a fresh
/// occurrence identity to every argument edge and projected output root.
#[derive(Clone, Debug)]
pub struct ProjectionExpressionHandle {
    owner: std::sync::Arc<()>,
    node: usize,
}

/// Failure to add an edge or output to a projection expression arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProjectionExpressionBuildError {
    ForeignHandle,
    NonPrimitiveOperand,
    MissingOutput,
}

impl fmt::Display for ProjectionExpressionBuildError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ForeignHandle => {
                formatter.write_str("expression handle belongs to a different projection arena")
            }
            Self::NonPrimitiveOperand => formatter.write_str(
                "operand is not a field, literal, or operation-admitted ToInt64 expression",
            ),
            Self::MissingOutput => formatter.write_str("projection output index is absent"),
        }
    }
}

impl StdError for ProjectionExpressionBuildError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum ProjectionExpressionNode {
    Field(FieldId),
    Literal {
        value: Literal,
        value_type: ValueType,
    },
    IsNull(usize),
    Equal(usize, usize),
    ToInt64(usize),
    Not(usize),
    And(usize, usize),
    Or(usize, usize),
}

impl ProjectionExpressionNode {
    const fn edge_count(&self) -> u8 {
        match self {
            Self::Field(_) | Self::Literal { .. } => 0,
            Self::IsNull(_) | Self::ToInt64(_) | Self::Not(_) => 1,
            Self::Equal(_, _) | Self::And(_, _) | Self::Or(_, _) => 2,
        }
    }
}

/// One ordered output of a [`ProjectionExpressionArena`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectionExpressionOutput {
    pub(super) expression: usize,
    pub(super) alias: String,
}

impl ProjectionExpressionOutput {
    pub fn alias(&self) -> &str {
        &self.alias
    }
}

/// Append-only arena for a bounded, ordered projection expression DAG.
///
/// Fields and literals may be projected directly. `to_int64` accepts only a
/// direct field/literal handle and admits only Int32 after type resolution;
/// Int64 identity is represented by the operand itself. `is_null` and `equal`
/// additionally accept an earlier admitted `to_int64` result. `not`, `and`, and
/// `or` accept any earlier Boolean-valued node. This allows nested graphs without
/// a recursive public data structure. Types, nullability, and all resource
/// bounds are checked by the adapter before native handle creation.
#[derive(Debug)]
pub struct ProjectionExpressionArena {
    owner: std::sync::Arc<()>,
    pub(super) nodes: Vec<ProjectionExpressionNode>,
    pub(super) submitted_edges: u128,
    pub(super) outputs: Vec<ProjectionExpressionOutput>,
}

impl Default for ProjectionExpressionArena {
    fn default() -> Self {
        Self::new()
    }
}

impl ProjectionExpressionArena {
    pub fn new() -> Self {
        Self {
            owner: std::sync::Arc::new(()),
            nodes: Vec::new(),
            submitted_edges: 0,
            outputs: Vec::new(),
        }
    }

    pub fn field(&mut self, source: FieldId) -> ProjectionExpressionHandle {
        self.push(ProjectionExpressionNode::Field(source))
    }

    pub fn literal(&mut self, value: Literal, value_type: ValueType) -> ProjectionExpressionHandle {
        self.push(ProjectionExpressionNode::Literal { value, value_type })
    }

    /// # Errors
    /// Returns `ForeignHandle` for an invalid arena handle or `NonPrimitiveOperand` unless
    /// the operand is `Field`, `Literal` or `ToInt64`.
    pub fn is_null(
        &mut self,
        input: &ProjectionExpressionHandle,
    ) -> Result<ProjectionExpressionHandle, ProjectionExpressionBuildError> {
        let input = self.owned_composable_primitive_node(input)?;
        Ok(self.push(ProjectionExpressionNode::IsNull(input)))
    }

    /// # Errors
    /// Returns `ForeignHandle` for an invalid arena handle or `NonPrimitiveOperand` unless
    /// the operand is `Field`, `Literal` or `ToInt64`.
    pub fn equal(
        &mut self,
        left: &ProjectionExpressionHandle,
        right: &ProjectionExpressionHandle,
    ) -> Result<ProjectionExpressionHandle, ProjectionExpressionBuildError> {
        let left = self.owned_composable_primitive_node(left)?;
        let right = self.owned_composable_primitive_node(right)?;
        Ok(self.push(ProjectionExpressionNode::Equal(left, right)))
    }

    /// Add the canonical lossless integer-widening operation.
    ///
    /// Int32 operands widen to Int64 and preserve nullability. Int64 identity is
    /// already canonical as the original handle and has no cast node, native
    /// recipe, or alternate authority record.
    ///
    /// # Errors
    /// Returns `ForeignHandle` for an invalid arena handle or `NonPrimitiveOperand` for
    /// anything other than `Field` or `Literal`.
    pub fn to_int64(
        &mut self,
        input: &ProjectionExpressionHandle,
    ) -> Result<ProjectionExpressionHandle, ProjectionExpressionBuildError> {
        let input = self.owned_primitive_node(input)?;
        Ok(self.push(ProjectionExpressionNode::ToInt64(input)))
    }

    /// # Errors
    /// Returns a build error if a handle belongs to another expression arena.
    pub fn not(
        &mut self,
        input: &ProjectionExpressionHandle,
    ) -> Result<ProjectionExpressionHandle, ProjectionExpressionBuildError> {
        let input = self.owned_node(input)?;
        Ok(self.push(ProjectionExpressionNode::Not(input)))
    }

    /// # Errors
    /// Returns a build error if a handle belongs to another expression arena.
    pub fn and(
        &mut self,
        left: &ProjectionExpressionHandle,
        right: &ProjectionExpressionHandle,
    ) -> Result<ProjectionExpressionHandle, ProjectionExpressionBuildError> {
        let left = self.owned_node(left)?;
        let right = self.owned_node(right)?;
        Ok(self.push(ProjectionExpressionNode::And(left, right)))
    }

    /// # Errors
    /// Returns a build error if a handle belongs to another expression arena.
    pub fn or(
        &mut self,
        left: &ProjectionExpressionHandle,
        right: &ProjectionExpressionHandle,
    ) -> Result<ProjectionExpressionHandle, ProjectionExpressionBuildError> {
        let left = self.owned_node(left)?;
        let right = self.owned_node(right)?;
        Ok(self.push(ProjectionExpressionNode::Or(left, right)))
    }

    /// # Errors
    /// Returns a build error if a handle belongs to another expression arena.
    pub fn project(
        &mut self,
        alias: impl Into<String>,
        expression: &ProjectionExpressionHandle,
    ) -> Result<(), ProjectionExpressionBuildError> {
        let expression = self.owned_node(expression)?;
        self.outputs.push(ProjectionExpressionOutput {
            expression,
            alias: alias.into(),
        });
        Ok(())
    }

    pub fn outputs(&self) -> &[ProjectionExpressionOutput] {
        &self.outputs
    }

    /// # Errors
    /// Returns `MissingOutput` if either ordinal is outside the output list.
    pub fn swap_outputs(
        &mut self,
        left: usize,
        right: usize,
    ) -> Result<(), ProjectionExpressionBuildError> {
        if left >= self.outputs.len() || right >= self.outputs.len() {
            return Err(ProjectionExpressionBuildError::MissingOutput);
        }
        self.outputs.swap(left, right);
        Ok(())
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Bind this request through the canonical semantic planner.
    ///
    /// Runtime execution performs full request and input admission independently.
    ///
    /// # Errors
    /// Returns `ProjectionRequestError` for other than one declared input or
    /// canonical binding/admission failures.
    pub fn canonical_plan(
        &self,
        schema: &SchemaSnapshot,
        environment: &SemanticEnvironment,
        compiler_limits: &CompilerLimits,
    ) -> Result<cugeo_geometry_plan::CanonicalPlan, ProjectionRequestError> {
        let [declared] = schema.inputs.as_slice() else {
            return Err(ProjectionRequestError::new(
                ProjectionRequestStage::RequestAdmission,
                "ordinary projection requires exactly one declared input",
            ));
        };
        build_expression_canonical_plan(schema, environment, compiler_limits, declared, self)
    }

    pub(super) fn push(&mut self, node: ProjectionExpressionNode) -> ProjectionExpressionHandle {
        let index = self.nodes.len();
        self.submitted_edges += u128::from(node.edge_count());
        self.nodes.push(node);
        ProjectionExpressionHandle {
            owner: self.owner.clone(),
            node: index,
        }
    }

    fn owned_node(
        &self,
        handle: &ProjectionExpressionHandle,
    ) -> Result<usize, ProjectionExpressionBuildError> {
        if !std::sync::Arc::ptr_eq(&self.owner, &handle.owner) || handle.node >= self.nodes.len() {
            return Err(ProjectionExpressionBuildError::ForeignHandle);
        }
        Ok(handle.node)
    }

    fn owned_primitive_node(
        &self,
        handle: &ProjectionExpressionHandle,
    ) -> Result<usize, ProjectionExpressionBuildError> {
        let node = self.owned_node(handle)?;
        if !matches!(
            self.nodes[node],
            ProjectionExpressionNode::Field(_) | ProjectionExpressionNode::Literal { .. }
        ) {
            return Err(ProjectionExpressionBuildError::NonPrimitiveOperand);
        }
        Ok(node)
    }

    fn owned_composable_primitive_node(
        &self,
        handle: &ProjectionExpressionHandle,
    ) -> Result<usize, ProjectionExpressionBuildError> {
        let node = self.owned_node(handle)?;
        if !matches!(
            self.nodes[node],
            ProjectionExpressionNode::Field(_)
                | ProjectionExpressionNode::Literal { .. }
                | ProjectionExpressionNode::ToInt64(_)
        ) {
            return Err(ProjectionExpressionBuildError::NonPrimitiveOperand);
        }
        Ok(node)
    }
}
