// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Product-facing adapter for the first bounded Phase 5 execution slice.
//!
//! This module accepts one ordinary, geometry-free host table and an explicit
//! ordered bounded expression DAG. Its leaves are declared fixed-width fields
//! or dispatch-authorized literals; lossless Int32 `ToInt64` calls and
//! `IsNull`/`Equal` calls may compose, while three-valued `Not`/`And`/`Or`
//! calls form Boolean DAGs. It deliberately has no request representation for
//! filters, joins, geometry, parameters, other casts, or text.

mod adapter;
mod admission;
mod expression;
#[cfg(test)]
mod tests;

use crate::{
    data::{c_abi::CugeoGeometryCudfOwnedProgramDesc, BoundInput, HostValidity},
    engine::EngineBuilder,
    planning::physical::{
        capability::{CapabilityLimits, ImplementationIdentity},
        contract::ContractTarget,
        ir::PhysicalLimits,
        lower_with_options,
        select::{select_stage_program, SelectOptions, StageProgramError},
        PhysicalProgram,
    },
};
use cugeo_geometry_plan::{
    catalog::Operation, BindingOutcome, CompilerLimits, DataType, Field, FieldId, InputSchema,
    Literal, SchemaSnapshot, SemanticEnvironment, Shape, ValueType,
};
use std::{error::Error as StdError, fmt};

#[cfg(test)]
std::thread_local! {
    static ADMISSION_VECTOR_RESERVED_SLOTS: std::cell::Cell<usize> = const {
        std::cell::Cell::new(0)
    };
}

fn admission_vector<T>(capacity: usize) -> Vec<T> {
    #[cfg(test)]
    ADMISSION_VECTOR_RESERVED_SLOTS.with(|slots| {
        slots.set(slots.get().saturating_add(capacity));
    });
    Vec::with_capacity(capacity)
}

#[cfg(test)]
fn reset_admission_vector_reserved_slots() {
    ADMISSION_VECTOR_RESERVED_SLOTS.with(|slots| slots.set(0));
}

#[cfg(test)]
fn admission_vector_reserved_slots() -> usize {
    ADMISSION_VECTOR_RESERVED_SLOTS.with(std::cell::Cell::get)
}

/// Request and native-context row bounds for the ordinary projection slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProjectionRequestLimits {
    pub maximum_rows: u64,
    pub maximum_projection_fields: usize,
    /// Canonical expression nodes in the request arena.
    pub maximum_expression_nodes: usize,
    /// Ordered call argument edges. Repeated operands count once per edge.
    pub maximum_expression_edges: usize,
    pub maximum_expression_depth: usize,
}

impl Default for ProjectionRequestLimits {
    fn default() -> Self {
        Self {
            maximum_rows: crate::data::c_abi::CUGEO_GEOMETRY_CUDF_MAX_ROWS,
            maximum_projection_fields: 1024,
            maximum_expression_nodes: 2048,
            maximum_expression_edges: 4096,
            maximum_expression_depth: 64,
        }
    }
}

/// Immutable planning configuration for one declared input schema.
#[derive(Clone)]
pub struct ProjectionRequestConfig {
    pub schema: SchemaSnapshot,
    pub environment: SemanticEnvironment,
    pub compiler_limits: CompilerLimits,
    /// The image lowered programs are for; every stage carries it.
    pub implementation: ImplementationIdentity,
    pub contract_target: ContractTarget,
    pub physical_limits: PhysicalLimits,
    pub capability_limits: CapabilityLimits,
    pub request_limits: ProjectionRequestLimits,
}

impl ProjectionRequestConfig {
    pub fn new(schema: SchemaSnapshot, implementation: ImplementationIdentity) -> Self {
        Self {
            schema,
            environment: SemanticEnvironment::default(),
            compiler_limits: CompilerLimits::default(),
            implementation,
            contract_target: ContractTarget::default(),
            physical_limits: PhysicalLimits::default(),
            capability_limits: CapabilityLimits::default(),
            request_limits: ProjectionRequestLimits::default(),
        }
    }
}

/// Owned values copied through the native typed-host export boundary.
#[derive(Clone, Debug, PartialEq)]
pub enum ProjectionHostValues {
    Boolean(Vec<u8>),
    Int32(Vec<i32>),
    Int64(Vec<i64>),
    /// Exact IEEE-754 payload bits, preserving NaN payloads and signed zero.
    Float64Bits(Vec<u64>),
}

impl ProjectionHostValues {
    pub fn len(&self) -> usize {
        match self {
            Self::Boolean(values) => values.len(),
            Self::Int32(values) => values.len(),
            Self::Int64(values) => values.len(),
            Self::Float64Bits(values) => values.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn data_type(&self) -> DataType {
        match self {
            Self::Boolean(_) => DataType::Boolean,
            Self::Int32(_) => DataType::Int32,
            Self::Int64(_) => DataType::Int64,
            Self::Float64Bits(_) => DataType::Float64,
        }
    }
}

/// One validated projected host column.
#[derive(Clone, Debug, PartialEq)]
pub struct ProjectionHostColumn {
    field: Field,
    values: ProjectionHostValues,
    validity: HostValidity,
}

impl ProjectionHostColumn {
    pub(crate) fn new(field: Field, values: ProjectionHostValues, validity: HostValidity) -> Self {
        Self {
            field,
            values,
            validity,
        }
    }

    pub fn field(&self) -> &Field {
        &self.field
    }

    pub fn values(&self) -> &ProjectionHostValues {
        &self.values
    }

    pub fn validity(&self) -> &HostValidity {
        &self.validity
    }
}

/// Validated result of one complete direct-field projection request.
#[derive(Clone, Debug, PartialEq)]
pub struct ProjectionHostResult {
    row_count: u64,
    columns: Vec<ProjectionHostColumn>,
}

impl ProjectionHostResult {
    pub(crate) fn new(row_count: u64, columns: Vec<ProjectionHostColumn>) -> Self {
        Self { row_count, columns }
    }

    pub const fn row_count(&self) -> u64 {
        self.row_count
    }

    pub fn columns(&self) -> &[ProjectionHostColumn] {
        &self.columns
    }
}

/// Native operations required by the request-scoped adapter.
pub trait ProjectionRequestRuntime {
    type Error: StdError + Send + Sync + 'static;
    type Context;
    type Program;
    type Table;
    type Result;

    fn complete_backend_digest(&self) -> crate::data::c_abi::CugeoGeometryCudfDigest256;
    /// The cugeo-geometry-cudf status code (`CUGEO_GEOMETRY_CUDF_*`) of `error`, when the native
    /// image raised it; `None` for failures raised outside the image.
    fn native_status(_error: &Self::Error) -> Option<i32> {
        None
    }
    /// # Errors
    /// Returns the runtime error for invalid limits or failed context creation.
    fn create_context(
        &mut self,
        limits: ProjectionRequestLimits,
    ) -> Result<Self::Context, Self::Error>;
    /// # Errors
    /// Returns the runtime error for program mismatch, refused admission or compilation failure.
    fn compile_program(
        &mut self,
        context: &mut Self::Context,
        program: &CugeoGeometryCudfOwnedProgramDesc,
    ) -> Result<Self::Program, Self::Error>;
    /// # Errors
    /// Returns the runtime error for incompatible input metadata or import/resource failure.
    fn import_table(
        &mut self,
        context: &mut Self::Context,
        program: &mut Self::Program,
        input: &BoundInput,
    ) -> Result<Self::Table, Self::Error>;
    /// # Errors
    /// Returns the runtime error for input/program mismatch, execution or resource failure.
    fn execute(
        &mut self,
        context: &mut Self::Context,
        program: &mut Self::Program,
        input: &mut Self::Table,
    ) -> Result<Self::Result, Self::Error>;
    /// Authenticate immutable native result metadata against the canonical
    /// request before any retained/device consumer can observe the result.
    ///
    /// # Errors
    /// Returns the runtime error for result fields, identities or row counts
    /// that differ from the request; host export also reports copy/budget failures.
    fn validate_result(
        &mut self,
        result: &mut Self::Result,
        expected_fields: &[Field],
        expected_row_count: u64,
        maximum_rows: u64,
    ) -> Result<(), Self::Error>;
    /// Export one result after the adapter has released the original table,
    /// program, and context handles. Implementations must therefore return a
    /// result from `execute` that independently retains every dependency needed
    /// by this call and by final result retirement.
    ///
    /// # Errors
    /// Returns the runtime error for result fields, identities or row counts
    /// that differ from the request; host export also reports copy/budget failures.
    fn export_host(
        &mut self,
        result: &mut Self::Result,
        expected_fields: &[Field],
        expected_row_count: u64,
        maximum_rows: u64,
    ) -> Result<ProjectionHostResult, Self::Error>;

    fn release_result(&mut self, result: Self::Result);
    fn release_table(&mut self, table: Self::Table);
    fn release_program(&mut self, program: Self::Program);
    fn release_context(&mut self, context: Self::Context);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProjectionRequestStage {
    RequestAdmission,
    InputAdmission,
    SemanticPlanning,
    PhysicalLowering,
    ProgramDescription,
    ContextCreation,
    ProgramCompilation,
    TableImport,
    Execution,
    HostExport,
    ResultValidation,
}

#[derive(Debug)]
pub struct ProjectionRequestError {
    stage: ProjectionRequestStage,
    detail: String,
    native_status: Option<i32>,
}

impl ProjectionRequestError {
    fn new(stage: ProjectionRequestStage, detail: impl fmt::Display) -> Self {
        Self {
            stage,
            detail: detail.to_string(),
            native_status: None,
        }
    }

    /// A failure the runtime reported during `stage`.
    fn runtime<R: ProjectionRequestRuntime>(
        stage: ProjectionRequestStage,
        error: R::Error,
    ) -> Self {
        Self {
            native_status: R::native_status(&error),
            ..Self::new(stage, error)
        }
    }

    /// The cugeo-geometry-cudf status code (`CUGEO_GEOMETRY_CUDF_*`) the native image failed with;
    /// `None` when no native call raised the failure.
    pub const fn native_status(&self) -> Option<i32> {
        self.native_status
    }

    pub const fn stage(&self) -> ProjectionRequestStage {
        self.stage
    }

    pub fn detail(&self) -> &str {
        &self.detail
    }
}

impl fmt::Display for ProjectionRequestError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "Phase 5 ordinary projection request failed during {:?}: {}",
            self.stage, self.detail
        )
    }
}

impl StdError for ProjectionRequestError {}

/// Reusable owner of the complete one-table ordinary-projection choreography.
pub struct ProjectionRequestAdapter<R> {
    runtime: R,
    config: ProjectionRequestConfig,
}

/// One validated native projection result after every original caller handle
/// (table, program, and context) has been released.
///
/// The result binding is the sole native lifetime anchor until this value is
/// dropped. A concrete runtime may add device-consumer methods for this type;
/// the generic surface retains the existing typed host export.
pub struct ProjectionRetainedResult<'a, R: ProjectionRequestRuntime> {
    pub(crate) runtime: &'a mut R,
    pub(crate) result: Option<R::Result>,
    expected_fields: Vec<Field>,
    expected_row_count: u64,
    maximum_rows: u64,
}

impl<R: ProjectionRequestRuntime> ProjectionRetainedResult<'_, R> {
    pub const fn expected_row_count(&self) -> u64 {
        self.expected_row_count
    }

    pub fn expected_fields(&self) -> &[Field] {
        &self.expected_fields
    }

    /// # Errors
    /// Returns a `HostExport` runtime error or a result-contract validation error.
    pub fn export_host(&mut self) -> Result<ProjectionHostResult, ProjectionRequestError> {
        let native = self
            .runtime
            .export_host(
                self.result.as_mut().expect("retained result is live"),
                &self.expected_fields,
                self.expected_row_count,
                self.maximum_rows,
            )
            .map_err(|error| {
                ProjectionRequestError::runtime::<R>(ProjectionRequestStage::HostExport, error)
            })?;
        validate_host_result(
            &self.expected_fields,
            self.expected_row_count,
            self.maximum_rows,
            native,
        )
    }
}

impl<R: ProjectionRequestRuntime> Drop for ProjectionRetainedResult<'_, R> {
    fn drop(&mut self) {
        if let Some(result) = self.result.take() {
            self.runtime.release_result(result);
        }
    }
}

use admission::*;
pub use expression::*;
