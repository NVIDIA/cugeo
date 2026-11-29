// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

impl<R: ProjectionRequestRuntime> ProjectionRequestAdapter<R> {
    pub fn new(runtime: R, config: ProjectionRequestConfig) -> Self {
        Self { runtime, config }
    }

    pub fn runtime(&self) -> &R {
        &self.runtime
    }

    pub fn runtime_mut(&mut self) -> &mut R {
        &mut self.runtime
    }

    pub fn into_runtime(self) -> R {
        self.runtime
    }

    /// Execute one ordered projection of a bounded expression DAG.
    ///
    /// # Errors
    /// Returns a staged `ProjectionRequestError` for request admission, binding,
    /// physical planning, native execution or result validation; host delivery also
    /// reports export errors.
    pub fn execute(
        &mut self,
        input: &BoundInput,
        projection: &ProjectionExpressionArena,
    ) -> Result<ProjectionHostResult, ProjectionRequestError> {
        self.execute_retained(input, projection)?.export_host()
    }

    /// Execute an expression DAG and retain its native result after releasing
    /// the original caller table, program, and context handles.
    ///
    /// # Errors
    /// Returns a staged `ProjectionRequestError` for request admission, binding,
    /// physical planning, native execution or result validation; host delivery also
    /// reports export errors.
    pub fn execute_retained<'a>(
        &'a mut self,
        input: &BoundInput,
        projection: &ProjectionExpressionArena,
    ) -> Result<ProjectionRetainedResult<'a, R>, ProjectionRequestError> {
        let declared = self.admit_request(input, projection)?;
        let (plan, physical) = self.plan(declared, projection)?;
        self.execute_planned_retained(input, &plan, &physical)
    }

    fn execute_planned_retained<'a>(
        &'a mut self,
        input: &BoundInput,
        plan: &cugeo_geometry_plan::CanonicalPlan,
        physical: &PhysicalProgram,
    ) -> Result<ProjectionRetainedResult<'a, R>, ProjectionRequestError> {
        let descriptor = select_stage_program(
            plan,
            physical,
            SelectOptions::default(),
            self.runtime.complete_backend_digest(),
        )
        .map_err(|error| {
            let stage = match error {
                StageProgramError::NotExecutable(_) => ProjectionRequestStage::PhysicalLowering,
                StageProgramError::Description(_) => ProjectionRequestStage::ProgramDescription,
            };
            ProjectionRequestError::new(stage, error)
        })?;
        let mut result = self.drive_native_retained(input, &descriptor)?;
        if let Err(error) = self.runtime.validate_result(
            &mut result,
            &physical.graph().result().fields,
            input.row_count(),
            self.config.request_limits.maximum_rows,
        ) {
            self.runtime.release_result(result);
            return Err(ProjectionRequestError::runtime::<R>(
                ProjectionRequestStage::ResultValidation,
                error,
            ));
        }
        Ok(ProjectionRetainedResult {
            runtime: &mut self.runtime,
            result: Some(result),
            expected_fields: physical.graph().result().fields.clone(),
            expected_row_count: input.row_count(),
            maximum_rows: self.config.request_limits.maximum_rows,
        })
    }

    fn admit_input<'a>(
        &'a self,
        input: &BoundInput,
    ) -> Result<&'a InputSchema, ProjectionRequestError> {
        let limits = self.config.request_limits;
        let [declared] = self.config.schema.inputs.as_slice() else {
            return Err(ProjectionRequestError::new(
                ProjectionRequestStage::RequestAdmission,
                "ordinary projection requires exactly one declared input",
            ));
        };
        if declared.shape != Shape::Relation
            || declared.active_geometry.is_some()
            || declared.fields.iter().any(|field| {
                !matches!(
                    field.value_type.data,
                    DataType::Boolean | DataType::Int32 | DataType::Int64 | DataType::Float64
                )
            })
        {
            return Err(ProjectionRequestError::new(
                ProjectionRequestStage::RequestAdmission,
                "ordinary projection admits only one geometry-free fixed-width relation",
            ));
        }
        if input.input().as_str() != declared.name
            || input.row_domain().name() != declared.row_domain
            || !input.geometries().is_empty()
            || input.table().fields() != declared.fields
            || input.row_count() > limits.maximum_rows
        {
            return Err(ProjectionRequestError::new(
                ProjectionRequestStage::InputAdmission,
                "bound input identity, schema, row domain, geometry scope, or row count differs from the declaration",
            ));
        }
        Ok(declared)
    }

    pub(super) fn admit_request<'a>(
        &'a self,
        input: &BoundInput,
        projection: &ProjectionExpressionArena,
    ) -> Result<&'a InputSchema, ProjectionRequestError> {
        self.admit_projection_count(projection.outputs.len())?;
        if projection
            .outputs
            .iter()
            .any(|output| output.alias.is_empty())
        {
            return Err(ProjectionRequestError::new(
                ProjectionRequestStage::RequestAdmission,
                "projection aliases must be nonempty",
            ));
        }
        let limits = self.config.request_limits;
        let submitted_nodes = projection.nodes.len();
        if submitted_nodes > limits.maximum_expression_nodes {
            return Err(ProjectionRequestError::new(
                ProjectionRequestStage::RequestAdmission,
                "projection expression exceeds the configured node limit",
            ));
        }
        let submitted_edges = usize::try_from(projection.submitted_edges).map_err(|_| {
            ProjectionRequestError::new(
                ProjectionRequestStage::RequestAdmission,
                "projection expression edge count is not addressable",
            )
        })?;
        if submitted_edges > limits.maximum_expression_edges {
            return Err(ProjectionRequestError::new(
                ProjectionRequestStage::RequestAdmission,
                "projection expression exceeds the configured edge limit",
            ));
        }
        if submitted_nodes
            .checked_add(submitted_edges)
            .and_then(|count| count.checked_add(2))
            .is_none_or(|count| count > self.config.compiler_limits.nodes)
        {
            return Err(ProjectionRequestError::new(
                ProjectionRequestStage::RequestAdmission,
                "projection expression exceeds the compiler node-and-edge envelope",
            ));
        }
        let declared = self.admit_input(input)?;
        let mut depths = admission_vector(projection.nodes.len());
        let mut types = admission_vector(projection.nodes.len());
        for node in &projection.nodes {
            let (depth, value_type) = match node {
                ProjectionExpressionNode::Field(source) => {
                    let value_type = declared
                        .fields
                        .iter()
                        .find(|field| field.id == *source)
                        .map(|field| field.value_type.clone())
                        .ok_or_else(|| {
                            ProjectionRequestError::new(
                                ProjectionRequestStage::RequestAdmission,
                                "projection expression references an undeclared field",
                            )
                        })?;
                    (1, value_type)
                }
                ProjectionExpressionNode::Literal { value, value_type } => {
                    if !supported_fixed_width_literal(value, value_type) {
                        return Err(ProjectionRequestError::new(
                            ProjectionRequestStage::RequestAdmission,
                            "literal payload, type, or nullability is outside the supported fixed-width literal domain",
                        ));
                    }
                    (1, value_type.clone())
                }
                ProjectionExpressionNode::IsNull(input) => {
                    admitted_is_null_input(*input, &projection.nodes, &types)?;
                    let input_depth = admitted_logic_depth(*input, &depths, "IsNull")?;
                    (
                        checked_depth(input_depth, "IsNull")?,
                        ValueType::boolean(false),
                    )
                }
                ProjectionExpressionNode::Equal(left, right) => {
                    let left_type =
                        admitted_equality_input(*left, &projection.nodes, &types, "left")?;
                    let right_type =
                        admitted_equality_input(*right, &projection.nodes, &types, "right")?;
                    if left_type.data != right_type.data {
                        return Err(ProjectionRequestError::new(
                            ProjectionRequestStage::RequestAdmission,
                            "Equal requires exact matching Boolean, Int32, or Int64 operand types",
                        ));
                    }
                    let left_depth = admitted_logic_depth(*left, &depths, "Equal")?;
                    let right_depth = admitted_logic_depth(*right, &depths, "Equal")?;
                    (
                        checked_depth(left_depth.max(right_depth), "Equal")?,
                        ValueType::boolean(left_type.nullable || right_type.nullable),
                    )
                }
                ProjectionExpressionNode::ToInt64(input) => {
                    let input_type = admitted_to_int64_input(*input, &projection.nodes, &types)?;
                    let depth = admitted_logic_depth(*input, &depths, "ToInt64")?;
                    (
                        checked_depth(depth, "ToInt64")?,
                        ValueType::int64(input_type.nullable),
                    )
                }
                ProjectionExpressionNode::Not(input) => {
                    let input_type = admitted_logic_input(*input, &types, "Not")?;
                    let depth = admitted_logic_depth(*input, &depths, "Not")?;
                    (
                        checked_depth(depth, "Not")?,
                        ValueType::boolean(input_type.nullable),
                    )
                }
                ProjectionExpressionNode::And(left, right)
                | ProjectionExpressionNode::Or(left, right) => {
                    let left_type = admitted_logic_input(*left, &types, "binary logic")?;
                    let right_type = admitted_logic_input(*right, &types, "binary logic")?;
                    let left_depth = admitted_logic_depth(*left, &depths, "binary logic")?;
                    let right_depth = admitted_logic_depth(*right, &depths, "binary logic")?;
                    (
                        checked_depth(left_depth.max(right_depth), "binary logic")?,
                        ValueType::boolean(left_type.nullable || right_type.nullable),
                    )
                }
            };
            if depth > limits.maximum_expression_depth {
                return Err(ProjectionRequestError::new(
                    ProjectionRequestStage::RequestAdmission,
                    "projection expression exceeds the configured depth limit",
                ));
            }
            depths.push(depth);
            types.push(value_type);
        }
        if projection
            .outputs
            .iter()
            .any(|output| output.expression >= projection.nodes.len())
        {
            return Err(ProjectionRequestError::new(
                ProjectionRequestStage::RequestAdmission,
                "projection output references an absent expression",
            ));
        }
        Ok(declared)
    }

    fn admit_projection_count(
        &self,
        projection_count: usize,
    ) -> Result<(), ProjectionRequestError> {
        let limits = self.config.request_limits;
        if limits.maximum_rows == 0
            || limits.maximum_rows > crate::data::c_abi::CUGEO_GEOMETRY_CUDF_MAX_ROWS
            || limits.maximum_projection_fields == 0
            || limits.maximum_projection_fields > self.config.compiler_limits.fields
            || limits.maximum_expression_nodes == 0
            || limits.maximum_expression_edges == 0
            || limits.maximum_expression_depth == 0
            || limits.maximum_expression_depth > self.config.compiler_limits.depth
        {
            return Err(ProjectionRequestError::new(
                ProjectionRequestStage::RequestAdmission,
                "configured limits are outside the bounded native/compiler envelope",
            ));
        }
        if projection_count == 0 || projection_count > limits.maximum_projection_fields {
            return Err(ProjectionRequestError::new(
                ProjectionRequestStage::RequestAdmission,
                "projection must contain a bounded nonzero number of occurrences",
            ));
        }
        Ok(())
    }

    pub(super) fn plan(
        &self,
        declared: &InputSchema,
        projection: &ProjectionExpressionArena,
    ) -> Result<(cugeo_geometry_plan::CanonicalPlan, PhysicalProgram), ProjectionRequestError> {
        let plan = build_expression_canonical_plan(
            &self.config.schema,
            &self.config.environment,
            &self.config.compiler_limits,
            declared,
            projection,
        )?;
        let physical = lower_with_options(
            &plan,
            &self.config.implementation,
            self.config.contract_target,
            self.config.physical_limits,
            self.config.capability_limits,
        )
        .map_err(|error| {
            ProjectionRequestError::new(ProjectionRequestStage::PhysicalLowering, error)
        })?;
        Ok((plan, physical))
    }

    fn drive_native_retained(
        &mut self,
        input: &BoundInput,
        descriptor: &CugeoGeometryCudfOwnedProgramDesc,
    ) -> Result<R::Result, ProjectionRequestError> {
        let mut context = Some(
            self.runtime
                .create_context(self.config.request_limits)
                .map_err(|error| {
                    ProjectionRequestError::runtime::<R>(
                        ProjectionRequestStage::ContextCreation,
                        error,
                    )
                })?,
        );
        let mut program = None;
        let mut table = None;
        let mut result = None;
        let request = (|| {
            program = Some(
                self.runtime
                    .compile_program(context.as_mut().expect("context acquired"), descriptor)
                    .map_err(|error| {
                        ProjectionRequestError::runtime::<R>(
                            ProjectionRequestStage::ProgramCompilation,
                            error,
                        )
                    })?,
            );
            table = Some(
                self.runtime
                    .import_table(
                        context.as_mut().expect("context acquired"),
                        program.as_mut().expect("program acquired"),
                        input,
                    )
                    .map_err(|error| {
                        ProjectionRequestError::runtime::<R>(
                            ProjectionRequestStage::TableImport,
                            error,
                        )
                    })?,
            );
            result = Some(
                self.runtime
                    .execute(
                        context.as_mut().expect("context acquired"),
                        program.as_mut().expect("program acquired"),
                        table.as_mut().expect("table acquired"),
                    )
                    .map_err(|error| {
                        ProjectionRequestError::runtime::<R>(
                            ProjectionRequestStage::Execution,
                            error,
                        )
                    })?,
            );
            Ok(result.take().expect("result acquired"))
        })();
        if request.is_err() {
            if let Some(handle) = result.take() {
                self.runtime.release_result(handle);
            }
        }
        if let Some(handle) = table.take() {
            self.runtime.release_table(handle);
        }
        if let Some(handle) = program.take() {
            self.runtime.release_program(handle);
        }
        if let Some(handle) = context.take() {
            self.runtime.release_context(handle);
        }
        request
    }
}
