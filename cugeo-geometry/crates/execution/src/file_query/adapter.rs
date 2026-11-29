// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SQL and bound requests prepare and reselect observed families, then execute
//! in a fresh or borrowed context. Acquired handles release in reverse order;
//! results may be delivered to the host, retained, or batched.

use super::{
    attempt::{self, Executed},
    replan,
    sql::plan_timed,
    Bindings, BoundQuery, FileQueryConfig, FileQueryError, FileQueryRuntime, FileQueryStage,
    PlannedFileQuery,
};
use crate::{
    data::c_abi::CugeoGeometryCudfOwnedProgramDesc,
    grouped_request::{GroupedHostResult, GroupedRequestLimits, GroupedSourceCatalog},
};

pub struct FileQueryAdapter<R> {
    runtime: R,
    config: FileQueryConfig,
}

impl<R: FileQueryRuntime> FileQueryAdapter<R> {
    pub fn new(runtime: R, config: FileQueryConfig) -> Self {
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

    /// # Errors
    /// Returns `FileQueryError` with the failing SQL, planning, source, context,
    /// admission, execution or delivery stage and its typed diagnostic; shared-context
    /// execution also rejects mismatched request limits.
    pub fn execute<C>(
        &mut self,
        sql: &str,
        sources: &C,
    ) -> Result<GroupedHostResult, FileQueryError>
    where
        C: GroupedSourceCatalog<Source = R::Source>,
    {
        self.execute_with(sql, sources, None, None, &mut deliver_host::<R>)
    }

    /// Create a request context under this adapter's request limits. The
    /// caller may use it for source discovery before
    /// [`Self::execute_in_context`], then releases it after execution.
    ///
    /// # Errors
    /// Returns a runtime error at `ContextCreation` if context creation fails.
    pub fn create_context(&mut self) -> Result<R::Context, FileQueryError> {
        self.runtime
            .create_context(self.config.request_limits)
            .map_err(|error| FileQueryError::runtime::<R>(FileQueryStage::ContextCreation, error))
    }

    /// Execute through a caller-owned context instead of creating one. Every
    /// caller reference to a program, table and result acquired here is released,
    /// in reverse order, before this returns; the context stays with the caller.
    ///
    /// Runtimes may attach state to the context that outlives one request.
    /// The native runtime keeps each Parquet source opened through a context
    /// with its parsed footers until `release_sources` ends that query's use.
    /// Its bounded footer cache checks file identities before reuse by the
    /// next query. A change during an active read fails with an I/O error.
    ///
    /// # Errors
    /// Returns `FileQueryError` with the failing SQL, planning, source, context,
    /// admission, execution or delivery stage and its typed diagnostic; shared-context
    /// execution also rejects mismatched request limits.
    pub fn execute_in_context<C>(
        &mut self,
        context: &mut R::Context,
        sql: &str,
        sources: &C,
    ) -> Result<GroupedHostResult, FileQueryError>
    where
        C: GroupedSourceCatalog<Source = R::Source>,
    {
        self.check_shared_context(context)?;
        self.execute_with(sql, sources, Some(context), None, &mut deliver_host::<R>)
    }

    /// [`Self::execute_in_context`] that returns the native result instead
    /// of exporting it to host memory. The program and input tables are
    /// released before this returns; the caller owns the result and releases
    /// it with [`FileQueryRuntime::release_result`], before or after the
    /// context. A result's device memory stays charged to `context` until
    /// it is released: geometry columns to the context's spatial budget, so
    /// later queries in the same context get a smaller spatial envelope.
    ///
    /// # Errors
    /// Returns `FileQueryError` with the failing SQL, planning, source, context,
    /// admission, execution or delivery stage and its typed diagnostic; shared-context
    /// execution also rejects mismatched request limits.
    pub fn execute_retained_in_context<C>(
        &mut self,
        context: &mut R::Context,
        sql: &str,
        sources: &C,
    ) -> Result<RetainedResult<R::Result>, FileQueryError>
    where
        C: GroupedSourceCatalog<Source = R::Source>,
    {
        self.check_shared_context(context)?;
        self.execute_with(
            sql,
            sources,
            Some(context),
            None,
            &mut |_, executed, fields| {
                Ok(RetainedResult {
                    result: whole::<R>(executed),
                    fields,
                })
            },
        )
    }

    /// [`Self::execute_retained_in_context`] that delivers the result in
    /// batches. A plan whose result streams
    /// ([`crate::planning::physical::select::StagePlan::result_stream`])
    /// over inputs that load resident executes as a result stream, each
    /// batch at most `chunk_read_limit` retained device bytes (0: the
    /// plan's batches); any other plan executes whole and its result is the
    /// one batch. The first batch is pulled before this returns, so a
    /// failure up to it is retried and replanned as an execution is; a
    /// failure of a later batch ([`Self::stream_next`]) is returned as it
    /// is. Caller references to the program and input tables are released before this returns;
    /// the caller releases the batches with
    /// [`Self::release_stream`] and each batch with
    /// [`FileQueryRuntime::release_result`].
    ///
    /// # Errors
    /// Returns a staged `FileQueryError` for planning, source binding, context
    /// limits, native admission, execution or delivery failure. Stream creation
    /// reports failures through the first batch; later failures are returned on pull.
    pub fn execute_stream_in_context<C>(
        &mut self,
        context: &mut R::Context,
        sql: &str,
        sources: &C,
        chunk_read_limit: u64,
    ) -> Result<ResultBatches<R::ResultStream, R::Result>, FileQueryError>
    where
        C: GroupedSourceCatalog<Source = R::Source>,
    {
        self.check_shared_context(context)?;
        self.execute_with(
            sql,
            sources,
            Some(context),
            Some(chunk_read_limit),
            &mut |_, executed, fields| Ok(batches::<R>(executed, fields)),
        )
    }

    /// The next batch of `batches`, `None` once every batch was returned.
    /// The caller owns each batch. A failure ends the stream (every later
    /// call fails the same way) and is not retried: batches were published.
    ///
    /// # Errors
    /// Returns a runtime `FileQueryError` at `Execution` if the next batch fails;
    /// no retry occurs after publication.
    pub fn stream_next(
        &mut self,
        batches: &mut ResultBatches<R::ResultStream, R::Result>,
    ) -> Result<Option<R::Result>, FileQueryError> {
        batches.next(&mut self.runtime)
    }

    /// Cancel unpublished work; already returned batches retain their owners.
    pub fn release_stream(&mut self, batches: ResultBatches<R::ResultStream, R::Result>) {
        batches.release(&mut self.runtime);
    }

    fn check_shared_context(&self, context: &R::Context) -> Result<(), FileQueryError> {
        check_context(&self.runtime, context, self.config.request_limits)
    }

    fn execute_with<C, T>(
        &mut self,
        sql: &str,
        sources: &C,
        context: Option<&mut R::Context>,
        stream: Option<u64>,
        deliver: &mut Deliver<'_, R, T>,
    ) -> Result<T, FileQueryError>
    where
        C: GroupedSourceCatalog<Source = R::Source>,
    {
        let profile = crate::native_grouped_request::query_profile_enabled();
        let plan_start = std::time::Instant::now();
        let (request, planned, compile_ms) = plan_timed(
            sql,
            &self.config,
            sources,
            self.runtime.complete_backend_digest(),
        )?;
        if profile {
            eprintln!(
                "{{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"sql_compile\",\"purpose\":\"execution\",\"elapsed_ms\":{compile_ms:.3},\"plan_total_ms\":{:.3}}}",
                crate::native_grouped_request::query_profile_stage_ms(plan_start),
            );
        }
        execute_prepared(
            &mut self.runtime,
            &request,
            sources,
            planned,
            context,
            stream,
            deliver,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_prepared<R, C, T>(
    runtime: &mut R,
    request: &BoundQuery,
    sources: &C,
    planned: PlannedFileQuery<R::Source>,
    context: Option<&mut R::Context>,
    stream: Option<u64>,
    deliver: &mut Deliver<'_, R, T>,
) -> Result<T, FileQueryError>
where
    R: FileQueryRuntime,
    C: GroupedSourceCatalog<Source = R::Source>,
{
    let profile = crate::native_grouped_request::query_profile_enabled();
    if profile {
        eprintln!(
            "{}",
            serde_json::json!({
                "cugeo_geometry_cudf_query_profile": 1,
                "stage": "select",
                "selection": planned.selection().summary(),
                "fused": planned.selection().fused(),
            })
        );
    }

    let mut context = context;
    let mut config = request.options.clone();
    let mut planned = planned;
    let mut first: Option<FileQueryError> = None;
    let mut replans = replan::Replans::new(planned.selection());
    loop {
        let streams = planned.result_stream().is_some();
        let result = drive(
            runtime,
            config.request_limits,
            &planned.inputs,
            &planned.physical,
            &planned.descriptor,
            &request.parameters,
            &request.declarations.parameters,
            context.as_deref_mut(),
            stream.filter(|_| streams),
            deliver,
        );
        let error = match result {
            Err(error) if error.observed_family_refusal => error,
            Err(error) => {
                return Err(match &first {
                    Some(first) => error.after_refused_attempt(first),
                    None => error,
                })
            }
            ok => return ok,
        };
        // The data refused a geometry family the plan chose for a
        // column (from observed statistics, predicate direction or
        // grouping keys). Nothing was published, so plan again with
        // what the data showed, until no other plan is left.
        let backend_digest = runtime.complete_backend_digest();
        let replanned = replans.next(&config, &error, |candidate| {
            let replanned =
                super::plan::prepare_with_options(request, candidate, sources, backend_digest)
                    .ok()?;
            let identity = replan::execution_identity(replanned.selection());
            Some((replanned, identity))
        });
        let Some((candidate, purpose, replanned)) = replanned else {
            return Err(match &first {
                Some(first) => error.after_refused_attempt(first),
                None => error,
            });
        };
        if profile {
            eprintln!(
                "{}",
                serde_json::json!({
                    "cugeo_geometry_cudf_query_profile": 1,
                    "stage": "select",
                    "purpose": purpose.as_str(),
                    "refusal": error.detail(),
                    "observed": candidate
                        .observed_families
                        .iter()
                        .map(|((input, column), observed)| {
                            serde_json::json!({"input": input, "column": column, "observed": observed})
                        })
                        .collect::<Vec<_>>(),
                    "selection": replanned.selection().summary(),
                    "fused": replanned.selection().fused(),
                })
            );
        }
        first.get_or_insert(error);
        config = candidate;
        planned = replanned;
    }
}

/// A request's last step: it takes what the execution published and the
/// result fields the program publishes, and owns releasing it.
type Deliver<'a, R, T> = dyn FnMut(&mut R, Executed<R>, Vec<cugeo_geometry_plan::Field>) -> Result<T, FileQueryError>
    + 'a;

/// The result of an execution made without a stream request.
fn whole<R: FileQueryRuntime>(executed: Executed<R>) -> R::Result {
    match executed {
        Executed::Whole(result) => result,
        Executed::Stream { .. } => {
            unreachable!("an execution without a stream request publishes its result whole")
        }
    }
}

/// A native result the caller owns, with the fields it publishes in order.
#[derive(Debug)]
pub struct RetainedResult<T> {
    pub result: T,
    pub fields: Vec<cugeo_geometry_plan::Field>,
}

/// Results delivered in batches through the SQL or bound entry points:
/// a native result stream or one whole result. Every batch publishes the
/// same fields in order. Unordered results promise the multiset of rows;
/// ORDER BY results preserve row order across the batches.
#[derive(Debug)]
pub struct ResultBatches<S, T> {
    pub fields: Vec<cugeo_geometry_plan::Field>,
    pending: Option<T>,
    stream: Option<S>,
}

impl<S, T> ResultBatches<S, T> {
    /// Return the next owned batch. After publication a runtime failure is
    /// terminal and repeats on subsequent pulls without a retry.
    ///
    /// # Errors
    /// Returns a runtime `FileQueryError` at `Execution` if the next batch fails;
    /// no retry occurs after publication.
    pub fn next<R: FileQueryRuntime<ResultStream = S, Result = T>>(
        &mut self,
        runtime: &mut R,
    ) -> Result<Option<T>, FileQueryError> {
        if let Some(batch) = self.pending.take() {
            return Ok(Some(batch));
        }
        let Some(stream) = self.stream.as_mut() else {
            return Ok(None);
        };
        runtime
            .stream_next(stream)
            .map_err(|error| FileQueryError::runtime::<R>(FileQueryStage::Execution, error))
    }

    /// Release the pending batch and cancel the stream. Returned batches stay valid.
    pub fn release<R: FileQueryRuntime<ResultStream = S, Result = T>>(self, runtime: &mut R) {
        if let Some(batch) = self.pending {
            runtime.release_result(batch);
        }
        if let Some(stream) = self.stream {
            runtime.release_stream(stream);
        }
    }

    /// Whether the batches come from a result stream rather than one whole
    /// result.
    pub fn streams(&self) -> bool {
        self.stream.is_some()
    }

    /// The fields, the batch to return first (the first batch of a stream,
    /// or the whole result), and the stream that yields the rest.
    pub fn into_parts(self) -> (Vec<cugeo_geometry_plan::Field>, Option<T>, Option<S>) {
        (self.fields, self.pending, self.stream)
    }
}

fn deliver_host<R: FileQueryRuntime>(
    runtime: &mut R,
    executed: Executed<R>,
    fields: Vec<cugeo_geometry_plan::Field>,
) -> Result<GroupedHostResult, FileQueryError> {
    let mut result = whole::<R>(executed);
    let exported = runtime
        .export_host(&mut result, &fields)
        .map_err(|error| FileQueryError::runtime::<R>(FileQueryStage::HostExport, error));
    runtime.release_result(result);
    exported
}

#[allow(clippy::too_many_arguments)]
fn drive<R: FileQueryRuntime, T>(
    runtime: &mut R,
    limits: GroupedRequestLimits,
    bindings: &Bindings<R::Source>,
    physical: &crate::planning::physical::PhysicalProgram,
    descriptor: &CugeoGeometryCudfOwnedProgramDesc,
    parameters: &[super::ParameterBinding],
    declared: &std::collections::BTreeMap<String, cugeo_geometry_plan::ValueType>,
    shared: Option<&mut R::Context>,
    stream: Option<u64>,
    deliver: &mut Deliver<'_, R, T>,
) -> Result<T, FileQueryError> {
    if let Some(context) = shared {
        return drive_in(
            runtime, limits, bindings, physical, descriptor, parameters, declared, context, stream,
            deliver,
        );
    }
    let context_start = std::time::Instant::now();
    let mut context = runtime
        .create_context(limits)
        .map_err(|error| FileQueryError::runtime::<R>(FileQueryStage::ContextCreation, error))?;
    if crate::native_grouped_request::query_profile_enabled() {
        eprintln!(
            "{{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"execution_context\",\"context_create_ms\":{:.3}}}",
            crate::native_grouped_request::query_profile_stage_ms(context_start),
        );
    }
    let request = drive_in(
        runtime,
        limits,
        bindings,
        physical,
        descriptor,
        parameters,
        declared,
        &mut context,
        stream,
        deliver,
    );
    runtime.release_context(context);
    request
}

/// Acquire the program, inputs and result in `context`, hand the result (or
/// result stream) to `deliver`, then release the program and inputs in
/// reverse acquisition order on every path. A result that never reaches
/// `deliver` is released first. The context outlives this call.
#[allow(clippy::too_many_arguments)]
fn drive_in<R: FileQueryRuntime, T>(
    runtime: &mut R,
    limits: GroupedRequestLimits,
    bindings: &Bindings<R::Source>,
    physical: &crate::planning::physical::PhysicalProgram,
    descriptor: &CugeoGeometryCudfOwnedProgramDesc,
    parameters: &[super::ParameterBinding],
    declared: &std::collections::BTreeMap<String, cugeo_geometry_plan::ValueType>,
    context: &mut R::Context,
    stream: Option<u64>,
    deliver: &mut Deliver<'_, R, T>,
) -> Result<T, FileQueryError> {
    let mut program = None;
    let mut tables = Vec::new();

    let request = (|| {
        program = Some(
            runtime
                .compile_program(context, physical, descriptor)
                .map_err(|error| {
                    FileQueryError::runtime::<R>(FileQueryStage::ProgramCompilation, error)
                })?,
        );
        let result = attempt::load_and_execute(
            runtime,
            context,
            program.as_mut().expect("program acquired"),
            bindings,
            parameters,
            declared,
            limits,
            stream,
            &mut tables,
        )?;
        deliver(runtime, result, physical.graph().result().fields.clone())
    })();

    let teardown_start = std::time::Instant::now();
    for table in tables.into_iter().rev() {
        runtime.release_table(table);
    }
    if let Some(handle) = program.take() {
        runtime.release_program(handle);
    }
    if crate::native_grouped_request::query_profile_enabled() {
        eprintln!(
            "{{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"execution_teardown\",\"elapsed_ms\":{:.3}}}",
            crate::native_grouped_request::query_profile_stage_ms(teardown_start),
        );
    }
    request
}

/// Execute bound meaning whole and export host columns. Every acquired runtime
/// handle is released before return, including the private context.
///
/// # Errors
/// Returns a staged `FileQueryError` for planning, source binding, context
/// limits, native admission, execution or delivery failure.
pub fn execute_bound_query<R, C>(
    runtime: &mut R,
    request: &BoundQuery,
    sources: &C,
) -> Result<GroupedHostResult, FileQueryError>
where
    R: FileQueryRuntime,
    C: GroupedSourceCatalog<Source = R::Source>,
{
    execute_bound_with(
        runtime,
        request,
        sources,
        None,
        None,
        &mut deliver_host::<R>,
    )
}

/// Execute in a borrowed context whose limits must match the request. The
/// context stays with its caller; all acquired handles are released.
///
/// # Errors
/// Returns a staged `FileQueryError` for planning, source binding, context
/// limits, native admission, execution or delivery failure.
pub fn execute_bound_query_in_context<R, C>(
    runtime: &mut R,
    context: &mut R::Context,
    request: &BoundQuery,
    sources: &C,
) -> Result<GroupedHostResult, FileQueryError>
where
    R: FileQueryRuntime,
    C: GroupedSourceCatalog<Source = R::Source>,
{
    execute_bound_with(
        runtime,
        request,
        sources,
        Some(context),
        None,
        &mut deliver_host::<R>,
    )
}

/// Execute in a borrowed context and return an owned native result. Release it
/// through the runtime; its memory remains charged until release.
///
/// # Errors
/// Returns a staged `FileQueryError` for planning, source binding, context
/// limits, native admission, execution or delivery failure.
pub fn execute_bound_retained_in_context<R, C>(
    runtime: &mut R,
    context: &mut R::Context,
    request: &BoundQuery,
    sources: &C,
) -> Result<RetainedResult<R::Result>, FileQueryError>
where
    R: FileQueryRuntime,
    C: GroupedSourceCatalog<Source = R::Source>,
{
    execute_bound_with(
        runtime,
        request,
        sources,
        Some(context),
        None,
        &mut |_, executed, fields| {
            Ok(RetainedResult {
                result: whole::<R>(executed),
                fields,
            })
        },
    )
}

/// Deliver bound meaning in retained batches with the same first-publication
/// recovery and terminal late failures as the SQL facade.
///
/// # Errors
/// Returns a staged `FileQueryError` for planning, source binding, context
/// limits, native admission, execution or delivery failure. Stream creation
/// reports failures through the first batch; later failures are returned on pull.
pub fn execute_bound_stream_in_context<R, C>(
    runtime: &mut R,
    context: &mut R::Context,
    request: &BoundQuery,
    sources: &C,
    chunk_read_limit: u64,
) -> Result<ResultBatches<R::ResultStream, R::Result>, FileQueryError>
where
    R: FileQueryRuntime,
    C: GroupedSourceCatalog<Source = R::Source>,
{
    execute_bound_with(
        runtime,
        request,
        sources,
        Some(context),
        Some(chunk_read_limit),
        &mut |_, executed, fields| Ok(batches::<R>(executed, fields)),
    )
}

fn execute_bound_with<R, C, T>(
    runtime: &mut R,
    request: &BoundQuery,
    sources: &C,
    mut context: Option<&mut R::Context>,
    stream: Option<u64>,
    deliver: &mut Deliver<'_, R, T>,
) -> Result<T, FileQueryError>
where
    R: FileQueryRuntime,
    C: GroupedSourceCatalog<Source = R::Source>,
{
    if let Some(context) = context.as_ref() {
        check_context(runtime, context, request.options.request_limits)?;
    }
    let planned = runtime.prepare_query(context.as_deref_mut(), request, sources)?;
    execute_prepared(runtime, request, sources, planned, context, stream, deliver)
}

fn check_context<R: FileQueryRuntime>(
    runtime: &R,
    context: &R::Context,
    limits: GroupedRequestLimits,
) -> Result<(), FileQueryError> {
    if runtime.context_matches_limits(context, limits) {
        return Ok(());
    }
    Err(FileQueryError::new(
        FileQueryStage::ContextCreation,
        "supplied context was not created for the adapter request limits",
    ))
}

fn batches<R: FileQueryRuntime>(
    executed: Executed<R>,
    fields: Vec<cugeo_geometry_plan::Field>,
) -> ResultBatches<R::ResultStream, R::Result> {
    match executed {
        Executed::Whole(result) => ResultBatches {
            fields,
            pending: Some(result),
            stream: None,
        },
        Executed::Stream { stream, first } => ResultBatches {
            fields,
            pending: first,
            stream: Some(stream),
        },
    }
}
