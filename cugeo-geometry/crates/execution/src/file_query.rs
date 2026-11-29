// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Query-shaped local-file request orchestration.
//!
//! Logical input requirements derived from the verified plan are the scan
//! contract. The WKB decoder's cugeo-geometry-cuda geometry role is derived from
//! canonical relation lineage.

use crate::failure::RefusalClass;
use crate::{
    data::c_abi::{CugeoGeometryCudfDigest256, CugeoGeometryCudfOwnedProgramDesc},
    grouped_request::{
        GroupedHostResult, GroupedInputProjection, GroupedLoadedInput, GroupedRequestLimits,
    },
    planning::physical::select::{
        GeometryHints, NotExecutable, ObservedFamilies, SelectOptions, UniqueKeys,
    },
};
use cugeo_geometry_sql::{SqlCatalog, SqlCode, SqlLimits};
use std::{error::Error as StdError, fmt};

mod adapter;
mod attempt;
mod bound;
mod partitioned;
mod plan;
mod refusal_classes;
mod replan;
mod scan_filter;
mod sql;
mod sql_sources;

pub use crate::planning::physical::contract::ResultGeometryEncoding;
pub use adapter::{
    execute_bound_query, execute_bound_query_in_context, execute_bound_retained_in_context,
    execute_bound_stream_in_context, FileQueryAdapter, ResultBatches, RetainedResult,
};
pub use bound::{BoundQuery, BoundQueryOptions, ParameterBinding, ParameterValue};
pub use partitioned::{PartitionRequest, PartitionedScan, StreamedScan};
pub(crate) use plan::source_metadata;
pub use plan::{prepare_bound_query, InputRoles, PlannedFileQuery};
pub use replan::RefutedFamily;
#[cfg(test)]
pub(crate) use sql::compile;
pub(crate) use sql::compile_discovered;
#[cfg(test)]
pub(crate) fn sql_compile_calls() -> usize {
    sql::COMPILE_CALLS.with(std::cell::Cell::get)
}
pub use sql::plan_file_query;
pub use sql_sources::{install_sql_sources, sql_source_assignments};

/// Native operations needed by the query-shaped local-file adapter.
///
/// The runtime owns concrete handles and releases them in reverse acquisition
/// order. Input tables keep their original scanner row domains; selection of a
/// scalar geometry is an execution operation, never a scanner-side slice.
pub trait FileQueryRuntime {
    type Error: StdError + Send + Sync + 'static;
    type Source;
    type Context;
    type Program;
    type Table;
    type Result;
    type ResultStream;

    fn complete_backend_digest(&self) -> CugeoGeometryCudfDigest256;

    /// Prepare bound meaning, optionally reusing verified metadata retained by
    /// a caller-owned context. The default prepares every call.
    ///
    /// # Errors
    /// Returns `FileQueryError` for mismatched declarations, encoding admission,
    /// physical lowering/selection, parameter/source binding or C ABI description failures.
    fn prepare_query<C: crate::grouped_request::GroupedSourceCatalog<Source = Self::Source>>(
        &mut self,
        _context: Option<&mut Self::Context>,
        request: &BoundQuery,
        sources: &C,
    ) -> Result<PlannedFileQuery<Self::Source>, FileQueryError> {
        prepare_bound_query(request, sources, self.complete_backend_digest())
    }

    /// # Errors
    /// Returns the runtime error for invalid limits or failed context/resource creation.
    fn create_context(
        &mut self,
        limits: GroupedRequestLimits,
    ) -> Result<Self::Context, Self::Error>;
    /// # Errors
    /// Returns the runtime error for program identity mismatch, refused native
    /// admission or compilation/resource failure.
    fn compile_program(
        &mut self,
        context: &mut Self::Context,
        physical: &crate::planning::physical::PhysicalProgram,
        descriptor: &CugeoGeometryCudfOwnedProgramDesc,
    ) -> Result<Self::Program, Self::Error>;
    /// # Errors
    /// Returns the runtime error for source I/O, incompatible projected metadata,
    /// decode failure or resource exhaustion; publishes no loaded input on failure.
    fn load_projected(
        &mut self,
        context: &mut Self::Context,
        program: &mut Self::Program,
        source: &Self::Source,
        projection: &GroupedInputProjection,
    ) -> Result<GroupedLoadedInput<Self::Table>, Self::Error>;
    /// # Errors
    /// Returns the runtime error for invalid inputs/parameters, refused execution
    /// or resource/device failure; deferred stream failures are reported on pull.
    fn execute(
        &mut self,
        context: &mut Self::Context,
        program: &mut Self::Program,
        parameters: &[ParameterBinding],
        inputs: &mut [Self::Table],
    ) -> Result<Self::Result, Self::Error>;
    /// # Errors
    /// Returns the runtime error for a result-contract mismatch or host export failure.
    fn export_host(
        &mut self,
        result: &mut Self::Result,
        expected_fields: &[cugeo_geometry_plan::Field],
    ) -> Result<GroupedHostResult, Self::Error>;

    /// Execute over complete inputs and publish the result as a stream of
    /// batches (`cugeo_geometry_cudf_execute_result_stream`): only a plan whose
    /// [`PlannedFileQuery::result_stream`] is a shape. `chunk_read_limit` bounds each batch's retained device
    /// bytes (0: the plan's batches). The stream keeps the program and
    /// inputs it needs; the caller may release its own handles to them.
    /// Nothing runs until [`Self::stream_next`].
    ///
    /// # Errors
    /// Returns the runtime error for invalid inputs/parameters, refused execution
    /// or resource/device failure; deferred stream failures are reported on pull.
    fn execute_stream(
        &mut self,
        context: &mut Self::Context,
        program: &mut Self::Program,
        parameters: &[ParameterBinding],
        inputs: &mut [Self::Table],
        chunk_read_limit: u64,
    ) -> Result<Self::ResultStream, Self::Error>;
    /// The stream's next batch, `None` once every row was published. A
    /// failure ends the stream: every later call fails the same way and no
    /// row is published twice.
    ///
    /// # Errors
    /// Returns the terminal runtime error if execution or batch delivery fails.
    fn stream_next(
        &mut self,
        stream: &mut Self::ResultStream,
    ) -> Result<Option<Self::Result>, Self::Error>;
    /// Release the stream, cancelling the work not yet done; batches already
    /// returned stay valid.
    fn release_stream(&mut self, stream: Self::ResultStream);

    fn release_result(&mut self, result: Self::Result);
    /// Bind `table` to `reads` alone, Reads it was loaded for, each as its
    /// own execution input; its rows and columns stay as loaded.
    fn bind_reads(&mut self, table: &mut Self::Table, reads: &[cugeo_geometry_plan::RelationId]);
    fn release_table(&mut self, table: Self::Table);
    fn release_program(&mut self, program: Self::Program);
    fn release_context(&mut self, context: Self::Context);

    /// Whether `error` refuses a join side by the geometry family the data
    /// shows: a WKB decode that meets a family its decode kind excludes, or a
    /// join stage whose Point or region-probe operand's later chunk
    /// contradicts the family the stage chose. Only such a refusal is
    /// answered by planning the join's sides from the data; every other
    /// refusal is returned as is. The context
    /// stays usable after it and nothing was published. Replanning is finite:
    /// each observation widening adds a family, declared-only sides run at
    /// most once, and no equivalent execution plan runs twice.
    fn refuses_observed_family(_error: &Self::Error) -> bool {
        false
    }

    /// The column and family of a decode refusal by the family the data
    /// shows (a [`Self::refuses_observed_family`] refusal that names one),
    /// so the plan is made again with that family observed in that column.
    fn refuted_family(_error: &Self::Error) -> Option<RefutedFamily> {
        None
    }

    /// Whether `error`, raised while executing, is the decode rejection of an
    /// input row that a loaded table carries: a Read of the rejected rows'
    /// column that no LIMIT decides the row errors of, or a LIMIT that cannot
    /// keep its count without them, raised it. The failure is the input
    /// load's, so it reports [`FileQueryStage::InputLoad`].
    fn raises_input_rejection(_error: &Self::Error) -> bool {
        false
    }

    /// Whether this runtime implements the streamed-scan methods below. When it
    /// does, resident inputs load before a streamable input so the streamed
    /// scan can be planned under the envelope they leave.
    fn supports_streamed_scan(&self) -> bool {
        false
    }

    /// Load a resident input of a streamed or retried attempt, or of a plan
    /// with a partner-stream fallback. Runtimes may drop state the execution
    /// never reads again (such as WKB bytes already decoded and read raw by
    /// no Read) so more of the envelope is left to chunks or to the retry.
    /// Defaults to `load_projected`.
    ///
    /// # Errors
    /// Returns the runtime error for source I/O, incompatible projected metadata,
    /// decode failure or resource exhaustion; publishes no loaded input on failure.
    fn load_resident_projected(
        &mut self,
        context: &mut Self::Context,
        program: &mut Self::Program,
        source: &Self::Source,
        projection: &GroupedInputProjection,
    ) -> Result<GroupedLoadedInput<Self::Table>, Self::Error> {
        self.load_projected(context, program, source, projection)
    }

    /// Bounded row-range chunks for scanning a streamable input under this
    /// runtime's memory envelope, given the already-loaded resident inputs.
    /// `None` (the default) reads the input whole. A plan with at most one
    /// chunk is also read whole.
    ///
    /// # Errors
    /// Overrides return the runtime error if source inspection or bounded scan
    /// planning fails. The default returns `Ok(None)`.
    fn plan_streamed_scan(
        &mut self,
        _context: &mut Self::Context,
        _program: &mut Self::Program,
        _source: &Self::Source,
        _projection: &GroupedInputProjection,
        _resident: &[Self::Table],
    ) -> Result<Option<Vec<ScanChunk>>, Self::Error> {
        Ok(None)
    }

    /// Whether an input of `source` that no executed stage reads
    /// ([`GroupedInputProjection::unread`]) loads as zero rows of its row
    /// domain, through [`Self::load_projected_rows`] with an empty chunk.
    /// `false` (the default) loads it whole.
    fn loads_unread_as_zero_rows(&self, _source: &Self::Source) -> bool {
        false
    }

    /// Load exactly the rows of one planned chunk of a streamable input.
    ///
    /// # Errors
    /// Returns the runtime error for source I/O, incompatible projected metadata,
    /// decode failure or resource exhaustion; publishes no loaded input on failure.
    fn load_projected_rows(
        &mut self,
        _context: &mut Self::Context,
        _program: &mut Self::Program,
        _source: &Self::Source,
        _projection: &GroupedInputProjection,
        _chunk: ScanChunk,
    ) -> Result<GroupedLoadedInput<Self::Table>, Self::Error> {
        unreachable!("runtime planned no streamed scan")
    }

    /// Whether a streamed input of `source` can be scanned again from its
    /// first chunk within one execution (the chunk stream's rewind). A runtime
    /// that cannot re-read its source keeps this default, and execution then
    /// stays single-pass over that input.
    fn streamed_replay(&self, _source: &Self::Source) -> StreamReplay {
        StreamReplay::ForwardOnly
    }

    /// Execute with `first_chunk` as the streamed input's first chunk. The
    /// runtime loads `chunks[1..]` itself, one at a time, as execution pulls
    /// them, so at most one chunk of the streamed input is resident. When
    /// [`Self::streamed_replay`] is [`StreamReplay::Rewindable`], execution may
    /// rewind the input, and the runtime then loads `chunks[0..]` again in the
    /// same order. A failure to load one of those chunks is reported as an
    /// input load, exactly as the same failure of a complete read.
    #[allow(clippy::too_many_arguments)]
    /// # Errors
    /// Implementations return `StreamedExecutionError` distinguishing source-load
    /// from execution failures. The default is unreachable unless an override plans chunks.
    fn execute_streamed(
        &mut self,
        _context: &mut Self::Context,
        _program: &mut Self::Program,
        _parameters: &[ParameterBinding],
        _resident: &mut [Self::Table],
        _first_chunk: Self::Table,
        _source: &Self::Source,
        _projection: &GroupedInputProjection,
        _chunks: &[ScanChunk],
    ) -> Result<Self::Result, StreamedExecutionError<Self::Error>> {
        unreachable!("runtime planned no streamed scan")
    }

    /// Row-range partitions for a partitionable input, planned under the
    /// memory the execution has left once its other resident inputs are
    /// loaded, next to a chunk of the `streamed` input's source and
    /// projection, when one streams.
    ///
    /// For [`PartitionRequest::IfNeeded`], `None` (the default, and whenever
    /// the input is expected to fit) loads it resident, as does a plan with
    /// at most one partition. For [`PartitionRequest::AfterExhaustion`],
    /// `None` means the runtime cannot plan smaller partitions.
    ///
    /// # Errors
    /// Overrides return the runtime error if source inspection or bounded scan
    /// planning fails. The default returns `Ok(None)`.
    fn plan_partitioned_input(
        &mut self,
        _context: &mut Self::Context,
        _program: &mut Self::Program,
        _source: &Self::Source,
        _projection: &GroupedInputProjection,
        _streamed: Option<(&Self::Source, &GroupedInputProjection)>,
        _request: PartitionRequest,
    ) -> Result<Option<Vec<ScanChunk>>, Self::Error> {
        Ok(None)
    }

    /// Whether `error` reports that device or host memory ran out (an
    /// allocation failed or a device memory limit was exceeded). Nothing was
    /// published and the context stays usable, so an execution with a
    /// partitionable input is retried with that input in (smaller)
    /// partitions.
    fn exhausts_resources(_error: &Self::Error) -> bool {
        false
    }

    /// How many times [`Self::reclaim`] can release bytes for one execution
    /// that creates no retained state it does not use: one per tier of
    /// retained state a call releases. An execution reruns after at most
    /// this many releases; a further exhaustion falls back to
    /// partitions or fails, so a release that does not stay free cannot
    /// repeat without end.
    const RECLAIM_TIERS: u32 = 1;

    /// Release device memory the context retains for later executions and
    /// the running one does not use, when an execution ran out of device
    /// memory; returns the bytes released. The execution is then attempted
    /// again as it was before falling back to partitions, at most
    /// [`Self::RECLAIM_TIERS`] times per execution. The default retains nothing.
    ///
    /// # Errors
    /// Overrides return the runtime error if reclaiming unused storage fails;
    /// the default returns `Ok(0)`.
    fn reclaim(&mut self, _context: &mut Self::Context) -> Result<u64, Self::Error> {
        Ok(0)
    }

    /// Narrow what [`Self::reclaim`] keeps for the running execution to the
    /// retained state `inputs` read: each planned input's source and
    /// projection. Called once per execution, before its first attempt. The
    /// default retains nothing.
    fn lease_inputs<'a>(
        &mut self,
        _context: &mut Self::Context,
        _inputs: impl Iterator<Item = (&'a Self::Source, &'a GroupedInputProjection)>,
    ) where
        Self::Source: 'a,
    {
    }

    /// The cugeo-geometry-cudf status code (`CUGEO_GEOMETRY_CUDF_*`) of `error`, when the native
    /// image raised it; `None` for failures raised outside the image.
    fn native_status(_error: &Self::Error) -> Option<i32> {
        None
    }

    /// Whether this runtime refused the input or route of `error` itself, in
    /// Rust rather than through a native status, because it has no native
    /// execution route for it. The failure is then a refusal of class
    /// [`RefusalClass::DRIVER_REFUSAL`] in [`RejectionLayer::Planner`], its
    /// message starting with the reason code `CapabilityGap`.
    fn refuses_capability(_error: &Self::Error) -> bool {
        false
    }

    /// Execute with `resident[partitioned.input]` a 0-row table standing for
    /// a partitioned input, and with a streamed input when `streamed` is set
    /// (as [`Self::execute_streamed`]). The runtime loads the partitions
    /// itself, one at a time and from the first again on every rewind, as
    /// execution pulls them; a failure to load one is an input load.
    ///
    /// # Errors
    /// Implementations return `StreamedExecutionError` distinguishing source-load
    /// from execution failures. The default is unreachable unless an override plans chunks.
    fn execute_partitioned(
        &mut self,
        _context: &mut Self::Context,
        _program: &mut Self::Program,
        _parameters: &[ParameterBinding],
        _resident: &mut [Self::Table],
        _streamed: Option<StreamedScan<'_, Self::Table, Self::Source>>,
        _partitioned: PartitionedScan<'_, Self::Source>,
    ) -> Result<Self::Result, StreamedExecutionError<Self::Error>> {
        unreachable!("runtime planned no partitioned input")
    }

    /// Whether a caller-supplied context was created for `limits`. Runtimes
    /// that can inspect their context envelope should override this so a
    /// shared context can never execute under a different row envelope.
    fn context_matches_limits(
        &self,
        _context: &Self::Context,
        _limits: GroupedRequestLimits,
    ) -> bool {
        true
    }
}

/// Whether a streamed input can be scanned more than once in one execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamReplay {
    /// The chunks can be produced once only.
    ForwardOnly,
    /// The chunks can be produced again, identically, from the first.
    Rewindable,
}

/// Why a streamed execution failed.
#[derive(Debug)]
pub enum StreamedExecutionError<E> {
    /// Reading, decoding or importing one of the later chunks failed; a
    /// complete read reports the same failure as an input load.
    InputLoad(E),
    /// The execution itself failed.
    Execution(E),
}

/// One contiguous source row range `[first_row, first_row + row_count)` of a
/// streamed input, in dataset order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScanChunk {
    pub first_row: u64,
    pub row_count: u64,
}

#[derive(Clone)]
pub struct FileQueryConfig {
    pub parameters: Vec<ParameterBinding>,
    pub sql_catalog: SqlCatalog,
    pub sql_limits: SqlLimits,
    pub physical_limits: crate::planning::physical::ir::PhysicalLimits,
    pub capability_limits: crate::planning::physical::capability::CapabilityLimits,
    pub request_limits: GroupedRequestLimits,
    /// Select options: a plan inside the stage vocabulary plans as a stage
    /// program; every other plan is refused with the operation it cannot
    /// execute.
    pub select: SelectOptions,
    /// Declared GeoParquet geometry families of the mapped sources; Select
    /// picks implementations from them and the stage route verifies every
    /// decoded chunk against them.
    pub geometry_hints: GeometryHints,
    /// Families observed in the mapped sources' data (row-group statistics),
    /// never declarations: Select plans by them, every decode still checks
    /// its rows, and a refused row makes the adapter plan again with that
    /// family observed (`file_query/replan.rs`).
    pub observed_families: ObservedFamilies,
    /// Source columns declared keys of their input; Select marks a Float8
    /// AVERAGE over KNN pairs ORDERED only when it is grouped by one of the
    /// query side's (see [`UniqueKeys`]).
    pub unique_keys: UniqueKeys,
    /// The encoding asked of the RESULT's geometry fields; each field's is
    /// [`crate::planning::physical::contract::result_geometry_layout`]'s.
    pub result_geometry_encoding: ResultGeometryEncoding,
}

impl FileQueryConfig {
    fn bound_options(&self) -> BoundQueryOptions {
        BoundQueryOptions {
            physical_limits: self.physical_limits,
            capability_limits: self.capability_limits,
            request_limits: self.request_limits,
            select: self.select,
            geometry_hints: self.geometry_hints.clone(),
            observed_families: self.observed_families.clone(),
            unique_keys: self.unique_keys.clone(),
            result_geometry_encoding: self.result_geometry_encoding,
        }
    }

    pub fn new(sql_catalog: SqlCatalog) -> Self {
        Self::from_bound_options(sql_catalog, BoundQueryOptions::default())
    }

    fn from_bound_options(sql_catalog: SqlCatalog, options: BoundQueryOptions) -> Self {
        let BoundQueryOptions {
            physical_limits,
            capability_limits,
            request_limits,
            select,
            geometry_hints,
            observed_families,
            unique_keys,
            result_geometry_encoding,
        } = options;
        Self {
            parameters: Vec::new(),
            sql_catalog,
            sql_limits: SqlLimits::default(),
            physical_limits,
            capability_limits,
            request_limits,
            select,
            geometry_hints,
            observed_families,
            unique_keys,
            result_geometry_encoding,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileQueryStage {
    SqlCompilation,
    DataFrameCompilation,
    SourceBinding,
    PhysicalLowering,
    ProgramDescription,
    ContextCreation,
    ProgramCompilation,
    InputLoad,
    InputAdmission,
    Execution,
    HostExport,
}

impl FileQueryStage {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SqlCompilation => "sql_compilation",
            Self::DataFrameCompilation => "dataframe_compilation",
            Self::SourceBinding => "source_binding",
            Self::PhysicalLowering => "physical_lowering",
            Self::ProgramDescription => "program_description",
            Self::ContextCreation => "context_creation",
            Self::ProgramCompilation => "program_compilation",
            Self::InputLoad => "input_load",
            Self::InputAdmission => "input_admission",
            Self::Execution => "execution",
            Self::HostExport => "host_export",
        }
    }

    /// The layer for a failure of this stage without a native status.
    pub const fn default_layer(self) -> RejectionLayer {
        match self {
            Self::SqlCompilation | Self::DataFrameCompilation => RejectionLayer::Frontend,
            Self::SourceBinding
            | Self::PhysicalLowering
            | Self::ProgramDescription
            | Self::ContextCreation
            | Self::ProgramCompilation
            | Self::InputLoad
            | Self::InputAdmission
            | Self::Execution
            | Self::HostExport => RejectionLayer::Planner,
        }
    }
}

/// The layer that refused or failed a local-file query.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RejectionLayer {
    /// Frontend intent, parsing, name binding and typing.
    Frontend,
    /// Rust planning and status-free Rust checks at any query stage.
    Planner,
    /// A failure carrying a status returned by the native cugeo-geometry-cudf image.
    Native,
}

impl RejectionLayer {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Frontend => "frontend",
            Self::Planner => "planner",
            Self::Native => "native",
        }
    }
}

impl fmt::Display for RejectionLayer {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

#[derive(Debug)]
pub enum DataFrameContext {
    Intent(crate::dataframe::DataFrameError),
    Invalid,
    NeedsBindings,
}

#[derive(Debug)]
struct DataFrameFailure {
    context: DataFrameContext,
    missing: Vec<cugeo_geometry_plan::MissingBinding>,
}

#[derive(Debug, Default)]
struct FileQueryContext {
    cause: Option<crate::failure::Cause>,
    dataframe: Option<DataFrameFailure>,
}

#[derive(Debug)]
pub struct FileQueryError {
    stage: FileQueryStage,
    detail: Box<str>,
    observed_family_refusal: bool,
    /// The column and family of an observed-family refusal, when it names
    /// one.
    refuted: Option<RefutedFamily>,
    resources_exhausted: bool,
    native_status: Option<i32>,
    refusal: Option<RefusalClass>,
    sql_code: Option<SqlCode>,
    select_refusal: Option<Box<NotExecutable>>,
    context: Option<Box<FileQueryContext>>,
}

impl FileQueryError {
    fn new(stage: FileQueryStage, detail: impl fmt::Display) -> Self {
        Self {
            stage,
            detail: detail.to_string().into_boxed_str(),
            observed_family_refusal: false,
            refuted: None,
            resources_exhausted: false,
            native_status: None,
            refusal: None,
            sql_code: None,
            select_refusal: None,
            context: None,
        }
    }

    pub(crate) fn abi_failure(stage: FileQueryStage, error: crate::data::c_abi::CAbiError) -> Self {
        let status = error.code() as i32;
        Self {
            native_status: Some(status),
            refusal: RefusalClass::of_native_status(status),
            resources_exhausted: crate::data::c_abi::cugeo_geometry_cudf_status_exhausts_resources(
                status,
            ),
            ..Self::new(stage, error)
        }
    }

    fn cached_plan_mismatch(diagnostic: cugeo_geometry_plan::Diagnostic) -> Self {
        Self::caused(FileQueryStage::SourceBinding, diagnostic.into())
    }

    /// The deciding binder diagnostic, including declaration/environment identity
    /// failures from bound preparation (`CachedPlanMismatch`).
    pub fn binding_diagnostic(&self) -> Option<&cugeo_geometry_plan::Diagnostic> {
        match self.cause() {
            Some(crate::failure::Cause::Binder(diagnostic)) => Some(diagnostic),
            _ => None,
        }
    }

    /// A stage failure carrying the deciding common cause.
    pub fn caused(stage: FileQueryStage, cause: crate::failure::Cause) -> Self {
        let detail = match &cause {
            crate::failure::Cause::Binder(d) => format!("{}: {}", d.code, d.detail),
            crate::failure::Cause::Builder(e) => e.to_string(),
            crate::failure::Cause::Decimal(e) => e.to_string(),
            crate::failure::Cause::Coercion(e) => e.to_string(),
        };
        Self {
            refusal: cause.outcome().refusal_class(),
            context: Some(Box::new(FileQueryContext {
                cause: Some(cause),
                dataframe: None,
            })),
            ..Self::new(stage, detail)
        }
    }

    pub const fn cause(&self) -> Option<&crate::failure::Cause> {
        match &self.context {
            Some(context) => context.cause.as_ref(),
            None => None,
        }
    }

    /// Concrete dataframe context, separate from the deciding common cause.
    pub fn dataframe_context(&self) -> Option<&DataFrameContext> {
        self.context
            .as_ref()
            .and_then(|context| context.dataframe.as_ref())
            .map(|failure| &failure.context)
    }

    /// Actual unresolved requirements, including when no diagnostic was supplied.
    pub fn missing_bindings(&self) -> &[cugeo_geometry_plan::MissingBinding] {
        self.context
            .as_ref()
            .and_then(|context| context.dataframe.as_ref())
            .map_or(&[], |failure| &failure.missing)
    }

    pub fn dataframe(error: crate::dataframe::DataFrameError) -> Self {
        let mut failure = match error.common_cause() {
            Some(cause) => Self::caused(FileQueryStage::DataFrameCompilation, cause),
            None => Self::new(FileQueryStage::DataFrameCompilation, &error),
        };
        if matches!(error, crate::dataframe::DataFrameError::LimitExceeded(_)) {
            failure.refusal = Some(RefusalClass::ResourceLimit);
        } else if matches!(
            error,
            crate::dataframe::DataFrameError::UnsupportedScalar
                | crate::dataframe::DataFrameError::UnsupportedGeometryLineage { .. }
                | crate::dataframe::DataFrameError::MissingCapability { .. }
                | crate::dataframe::DataFrameError::UnsupportedAggregate(_)
                | crate::dataframe::DataFrameError::UnsupportedGroupingOption(_)
        ) {
            failure.refusal = Some(RefusalClass::MissingCapability);
        }
        failure
            .context
            .get_or_insert_with(Default::default)
            .dataframe = Some(DataFrameFailure {
            context: DataFrameContext::Intent(error),
            missing: vec![],
        });
        failure
    }

    /// Convert a real binder outcome without fabricating a diagnostic for an
    /// empty diagnostic list. Non-bound outcomes always remain errors.
    ///
    /// # Errors
    /// Returns an error for `Invalid` or `NeedsBindings`, retaining all diagnostics
    /// and missing declarations, including when the diagnostic list is empty.
    pub fn dataframe_plan(
        outcome: cugeo_geometry_plan::BindingOutcome,
    ) -> Result<cugeo_geometry_plan::CanonicalPlan, Self> {
        use cugeo_geometry_plan::BindingOutcome;
        let (context, missing, diagnostics) = match outcome {
            BindingOutcome::Bound { plan, .. } => return Ok(plan),
            BindingOutcome::Invalid { diagnostics } => {
                (DataFrameContext::Invalid, vec![], diagnostics)
            }
            BindingOutcome::NeedsBindings {
                missing,
                diagnostics,
            } => (DataFrameContext::NeedsBindings, missing, diagnostics),
        };
        let mut failure = match diagnostics.into_iter().next() {
            Some(diagnostic) => {
                Self::caused(FileQueryStage::DataFrameCompilation, diagnostic.into())
            }
            None => Self::new(
                FileQueryStage::DataFrameCompilation,
                match context {
                    DataFrameContext::Invalid => "invalid dataframe binding",
                    _ => "dataframe needs bindings",
                },
            ),
        };
        failure
            .context
            .get_or_insert_with(Default::default)
            .dataframe = Some(DataFrameFailure { context, missing });
        Err(failure)
    }

    /// SQL keeps its coarse code and presentation, with common classification taking precedence.
    fn sql(diagnostic: cugeo_geometry_sql::SqlDiagnostic) -> Self {
        let detail = format!("{:?}: {}", diagnostic.code, diagnostic.rendered_detail());
        let cause = diagnostic
            .binder
            .map(|d| (*d).into())
            .or_else(|| diagnostic.decimal.map(Into::into))
            .or_else(|| diagnostic.coercion.map(|e| (*e).into()));
        let mut error = match cause {
            Some(cause) => Self::caused(FileQueryStage::SqlCompilation, cause),
            None => Self {
                refusal: RefusalClass::of_sql_code(diagnostic.code),
                ..Self::new(FileQueryStage::SqlCompilation, &detail)
            },
        };
        error.sql_code = Some(diagnostic.code);
        error.detail = detail.into_boxed_str();
        error
    }

    /// A refusal of `class` raised by the layer of `stage`.
    fn refused(stage: FileQueryStage, class: RefusalClass, detail: impl fmt::Display) -> Self {
        Self {
            refusal: Some(class),
            ..Self::new(stage, detail)
        }
    }

    /// A source description the catalog refuses, at
    /// [`FileQueryStage::SourceBinding`] with the refusal's class.
    pub fn source_binding(error: &crate::source::FileCatalogError) -> Self {
        Self {
            refusal: error.refusal_class(),
            ..Self::new(FileQueryStage::SourceBinding, error)
        }
    }

    /// A GeoParquet write request the Rust plan refuses, at
    /// [`FileQueryStage::PhysicalLowering`] in the planner layer with the
    /// reason's class, before any native call of the write.
    pub(crate) fn geoparquet_write_plan(
        error: &crate::geoparquet_write::GeoParquetWritePlanError,
    ) -> Self {
        Self {
            refusal: error.refusal_class(),
            ..Self::new(FileQueryStage::PhysicalLowering, error)
        }
    }

    /// Select's refusal of the plan, of class [`RefusalClass::SELECT_REFUSAL`]
    /// in the planner layer, raised during physical lowering.
    fn not_executable(refusal: &NotExecutable) -> Self {
        Self {
            select_refusal: Some(Box::new(refusal.clone())),
            ..Self::refused(
                FileQueryStage::PhysicalLowering,
                RefusalClass::SELECT_REFUSAL,
                refusal,
            )
        }
    }

    /// A failure reported by the runtime during `stage`: native when it
    /// carries a native status, planner otherwise. An execution failure
    /// that raises an input's decode rejection
    /// ([`FileQueryRuntime::raises_input_rejection`]) reports
    /// [`FileQueryStage::InputLoad`].
    pub(crate) fn runtime<R: FileQueryRuntime>(stage: FileQueryStage, error: R::Error) -> Self {
        let stage = if stage == FileQueryStage::Execution && R::raises_input_rejection(&error) {
            FileQueryStage::InputLoad
        } else {
            stage
        };
        let observed_family_refusal = R::refuses_observed_family(&error);
        let refuted = observed_family_refusal
            .then(|| R::refuted_family(&error))
            .flatten();
        let resources_exhausted = R::exhausts_resources(&error);
        let native_status = R::native_status(&error);
        let driver_refusal = R::refuses_capability(&error);
        let refusal = if driver_refusal {
            Some(RefusalClass::DRIVER_REFUSAL)
        } else if resources_exhausted {
            Some(RefusalClass::ResourceLimit)
        } else {
            native_status.and_then(RefusalClass::of_native_status)
        };
        let failure = if driver_refusal {
            Self::new(stage, format_args!("CapabilityGap: {error}"))
        } else {
            Self::new(stage, error)
        };
        Self {
            observed_family_refusal,
            refuted,
            resources_exhausted,
            native_status,
            refusal,
            ..failure
        }
    }

    /// This retry failure, followed by the refusal of the first attempt.
    fn after_refused_attempt(mut self, first: &Self) -> Self {
        self.detail = format!(
            "{}; the first attempt, with geometry families chosen by observed statistics, predicate direction or grouping keys, was refused during {:?}: {}",
            self.detail, first.stage, first.detail
        ).into_boxed_str();
        self
    }

    pub const fn stage(&self) -> FileQueryStage {
        self.stage
    }

    pub const fn layer(&self) -> RejectionLayer {
        if self.native_status.is_some() {
            RejectionLayer::Native
        } else {
            self.stage.default_layer()
        }
    }

    /// Whether the runtime failed with a resource status a smaller unit of
    /// work may fit (`cugeo_geometry_cudf_status_exhausts_resources`), device or host.
    pub const fn exhausts_resources(&self) -> bool {
        self.resources_exhausted
    }

    /// Whether the runtime ran out of device memory or a device memory
    /// limit: [`Self::exhausts_resources`] other than
    /// [`Self::exhausts_host_memory`].
    pub const fn exhausts_device_memory(&self) -> bool {
        self.resources_exhausted && !self.exhausts_host_memory()
    }

    /// Whether the runtime ran out of host memory
    /// (`cugeo_geometry_cudf_status_exhausts_host_memory`, such as
    /// `CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED`). Device memory the session retains does
    /// not cause it.
    pub const fn exhausts_host_memory(&self) -> bool {
        match self.native_status {
            Some(status) => {
                crate::data::c_abi::cugeo_geometry_cudf_status_exhausts_host_memory(status)
            }
            None => false,
        }
    }

    pub fn detail(&self) -> &str {
        &self.detail
    }

    /// The cugeo-geometry-cudf status code (`CUGEO_GEOMETRY_CUDF_*`) the native image failed with,
    /// such as `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`; `None` when no native call raised it.
    pub const fn native_status(&self) -> Option<i32> {
        self.native_status
    }

    /// The refusal class, when this failure is a refusal.
    pub const fn refusal_class(&self) -> Option<RefusalClass> {
        self.refusal
    }

    /// The SQL frontend's diagnostic code of an `SqlCompilation` failure;
    /// `None` for every other stage.
    pub const fn sql_code(&self) -> Option<SqlCode> {
        self.sql_code
    }

    /// Select's refusal, with the subject (the refusing operation, stage
    /// implementation or rule) and the reason; `None` for every other
    /// failure, including a lowering refusal of the same class.
    pub fn select_refusal(&self) -> Option<&NotExecutable> {
        self.select_refusal.as_deref()
    }

    /// The SQLSTATE cuGeo raises for this failure, in PostgreSQL's code
    /// space, from the first source that gives one: the common cause;
    /// the frontend's [`SqlCode::sqlstate`]; the native status's
    /// [`cugeo_geometry_cudf_status_sqlstate`](crate::data::c_abi::cugeo_geometry_cudf_status_sqlstate);
    /// the refusal class's [`RefusalClass::sqlstate`]. It equals PostgreSQL's SQLSTATE only
    /// where PostgreSQL raises an error for the same query and data; for a
    /// refusal PostgreSQL would answer. `None` when no code determines it,
    /// such as an SQL type mismatch, which spans SQLSTATEs.
    pub const fn sqlstate(&self) -> Option<&'static str> {
        if let Some(context) = &self.context {
            if let Some(failure) = &context.dataframe {
                if matches!(
                    failure.context,
                    DataFrameContext::Intent(crate::dataframe::DataFrameError::UnsupportedScalar)
                ) {
                    return None;
                }
            }
        }
        if let Some(cause) = self.cause() {
            if let Some(state) = cause.sqlstate() {
                return Some(state);
            }
        }
        if let Some(code) = self.sql_code {
            if let Some(state) = code.sqlstate() {
                return Some(state);
            }
        }
        if let Some(status) = self.native_status {
            if let Some(state) = crate::data::c_abi::cugeo_geometry_cudf_status_sqlstate(status) {
                return Some(state);
            }
        }
        match self.refusal {
            Some(class) => Some(class.sqlstate(self.resources_exhausted)),
            None => None,
        }
    }
}

impl fmt::Display for FileQueryError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "local-file query failed during {:?} (layer: {}): {}",
            self.stage,
            self.layer(),
            self.detail
        )
    }
}

impl StdError for FileQueryError {}

struct ResolvedInput<S> {
    source: S,
    projection: GroupedInputProjection,
}

/// The bound tables of a plan: `delivered`, one per table Select delivers
/// (`StagePlan::tables`); `shared`, one per input
/// (`StagePlan::shared_tables`) when a streamed Read loads its own table
/// beside other Reads of its input, else empty; and `fallback`
/// (`StagePlan::fallback_tables`) when a Read streams beside its pair-join
/// partner only after `delivered` ran out of device memory, else empty. An
/// execution whose streamed input fits in one chunk loads `shared` instead
/// of `delivered`, so its input is read once.
struct Bindings<S> {
    delivered: Vec<ResolvedInput<S>>,
    shared: Vec<ResolvedInput<S>>,
    fallback: Vec<ResolvedInput<S>>,
}

#[cfg(test)]
#[path = "../tests/support/native_status_expectations.rs"]
pub(crate) mod native_status_expectations;
#[cfg(test)]
mod refusal_class_tests;
#[cfg(test)]
mod scan_row_filter_tests;

#[cfg(test)]
mod compile_once_tests;
