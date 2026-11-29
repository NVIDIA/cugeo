// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Loading a request's inputs and executing it (resident, with a
//! streamed input, a partitioned input or both, or as a result stream up to
//! its first batch), and retrying an execution
//! that ran out of device memory once its context released retained state
//! it does not use (a bounded number of times), else with its partitionable input read in row-range
//! partitions, smaller on every further retry, else once with a Read
//! streamed beside its pair-join partner where Select planned that fallback,
//! keeping each loaded table that is the table a fallback binding loads
//! resident.

use super::{
    partitioned::{self, PartitionPlan, Retry},
    Bindings, FileQueryError, FileQueryRuntime, FileQueryStage, PartitionedScan, ResolvedInput,
    ScanChunk, StreamedExecutionError, StreamedScan,
};
use crate::failure::RefusalClass;
use crate::{
    data::c_abi::{CUGEO_GEOMETRY_CUDF_MAX_ROWS, CUGEO_GEOMETRY_CUDF_MAX_STREAMED_ROWS},
    grouped_request::{GroupedInputProjection, GroupedLoadedInput, GroupedRequestLimits},
};

/// What a failed attempt held of the partitionable input.
#[derive(Clone, Copy)]
enum Candidate {
    /// Not loaded yet, or the request has none.
    Absent,
    Resident,
    /// Read in `count` partitions, planned `halvings` times smaller than the
    /// first retry plan (`None`: planned before any exhaustion).
    Partitioned {
        count: usize,
        halvings: Option<u32>,
    },
}

/// What an execution published.
pub(super) enum Executed<R: FileQueryRuntime> {
    /// The whole result.
    Whole(R::Result),
    /// A result stream and its first batch (`None`: the stream had none).
    Stream {
        stream: R::ResultStream,
        first: Option<R::Result>,
    },
}

enum Failed {
    Error {
        error: FileQueryError,
        candidate: Candidate,
    },
    /// A retry found no partition plan smaller than the one that failed.
    NoSmallerPartitions,
}

impl Failed {
    fn error(candidate: Candidate) -> impl FnOnce(FileQueryError) -> Self {
        move |error| Self::Error { error, candidate }
    }
}

/// The tables of a failed attempt that hold their binding's input complete:
/// (binding, position in the attempt's tables).
type Complete = Vec<(usize, usize)>;

/// Load the inputs into `tables` and execute.
///
/// When an attempt runs out of device memory while loading or executing,
/// the runtime first releases what its context retains for later executions
/// and this one does not use ([`FileQueryRuntime::reclaim`]); when that
/// releases any bytes, every table the attempt loaded is released and the
/// same attempt runs again, at most [`FileQueryRuntime::RECLAIM_TIERS`]
/// times. When an attempt holding the partitionable input
/// (resident or in partitions) runs out of device memory and nothing more
/// is reclaimed, every table it loaded is released
/// and execution starts again from its first input load with that input
/// partitioned, planned from the device memory measured after the release;
/// each further exhaustion asks for smaller partitions until the runtime has
/// none smaller. A failed execution publishes nothing and leaves the context
/// usable, and every attempt reads its streamed input from the first chunk.
/// The tables of the last attempt stay in `tables` for the caller.
///
/// An attempt loads `bindings.delivered`, or `bindings.shared` when its
/// streamed input fits in one chunk and loads complete: a Read that would
/// have streamed beside other Reads of its input then shares their table.
///
/// When `bindings.fallback` is set and those steps end in a device memory
/// exhaustion, execution starts again, once, from `bindings.fallback`, with
/// its Read streamed beside its pair-join partner and the same steps on
/// exhaustion; when that Read would fit in one chunk, the exhaustion is
/// returned instead. Each fallback binding that is neither streamed nor
/// unread keeps a complete table of the failed attempt that is the table it
/// loads ([`GroupedInputProjection::loads_same_table`]), bound to its Reads
/// ([`FileQueryRuntime::bind_reads`]), in place of its first load; every
/// other table is released before the fallback loads. A failure of that
/// execution names the exhaustion it followed.
///
/// With `stream` (a `chunk_read_limit`), an attempt over resident inputs
/// executes as a result stream and pulls its first batch, so a failure up
/// to that batch, which published nothing, is retried like any other. An
/// attempt that streams or partitions an input executes whole.
#[allow(clippy::too_many_arguments)]
pub(super) fn load_and_execute<R: FileQueryRuntime>(
    runtime: &mut R,
    context: &mut R::Context,
    program: &mut R::Program,
    bindings: &Bindings<R::Source>,
    parameters: &[super::ParameterBinding],
    declared: &std::collections::BTreeMap<String, cugeo_geometry_plan::ValueType>,
    limits: GroupedRequestLimits,
    stream: Option<u64>,
    tables: &mut Vec<R::Table>,
) -> Result<Executed<R>, FileQueryError> {
    runtime.lease_inputs(
        context,
        bindings
            .delivered
            .iter()
            .map(|binding| (&binding.source, &binding.projection)),
    );
    let streamed = streamed_input(runtime, context, program, &bindings.delivered)?;
    let loaded = match streamed {
        None if !bindings.shared.is_empty() => &bindings.shared,
        _ => &bindings.delivered,
    };
    let mut reclaims = 0;
    let mut complete = Complete::new();
    let exhausted = match retry_exhaustion(
        runtime,
        context,
        program,
        parameters,
        declared,
        (loaded, streamed),
        limits,
        stream,
        tables,
        Vec::new(),
        &mut complete,
        &mut reclaims,
        !bindings.fallback.is_empty(),
    ) {
        Err(error) if !bindings.fallback.is_empty() && error.retryable_exhaustion() => error,
        result => return result,
    };
    let fallback = &bindings.fallback;
    let kept = keep_same_tables(runtime, (loaded, &complete), fallback, tables);
    let streamed = match streamed_input(runtime, context, program, fallback) {
        Ok(Some(streamed)) => streamed,
        failed => {
            tables.extend(kept.into_iter().flatten());
            return Err(match failed {
                Err(error) => error.after_shared_exhaustion(&exhausted),
                _ => exhausted,
            });
        }
    };
    let input = fallback[streamed].projection.relation().as_str();
    if crate::native_grouped_request::query_profile_enabled() {
        eprintln!(
            "{}",
            serde_json::json!({
                "cugeo_geometry_cudf_query_profile": 1,
                "stage": "partner_stream_fallback",
                "streamed_input": input,
                "failed_stage": format!("{:?}", exhausted.stage),
                "detail": exhausted.detail,
            })
        );
    }
    retry_exhaustion(
        runtime,
        context,
        program,
        parameters,
        declared,
        (fallback, Some(streamed)),
        limits,
        stream,
        tables,
        kept,
        &mut complete,
        &mut reclaims,
        true,
    )
    .map_err(|error| error.after_shared_exhaustion(&exhausted))
}

/// Take from `tables`, the tables of a failed attempt over `shared`
/// (`complete` naming those that hold their binding complete), one table
/// for each `fallback` binding that is neither streamed nor unread and whose
/// table one of them is, bound to that binding's Reads, at the binding's
/// index; release every other table, last loaded first.
fn keep_same_tables<R: FileQueryRuntime>(
    runtime: &mut R,
    (shared, complete): (&[ResolvedInput<R::Source>], &Complete),
    fallback: &[ResolvedInput<R::Source>],
    tables: &mut Vec<R::Table>,
) -> Vec<Option<R::Table>> {
    let mut keeps = vec![None; tables.len()];
    for (index, binding) in fallback.iter().enumerate() {
        let projection = &binding.projection;
        if projection.streamable() || projection.unread() {
            continue;
        }
        if let Some(&(_, position)) = complete.iter().find(|(shared_index, position)| {
            keeps[*position].is_none()
                && shared[*shared_index]
                    .projection
                    .loads_same_table(projection)
        }) {
            keeps[position] = Some(index);
        }
    }
    let mut kept = fallback.iter().map(|_| None).collect::<Vec<_>>();
    for (mut table, keep) in tables.drain(..).zip(keeps).rev() {
        match keep {
            Some(index) => {
                runtime.bind_reads(&mut table, fallback[index].projection.reads());
                kept[index] = Some(table);
            }
            None => runtime.release_table(table),
        }
    }
    kept
}

/// Execute over `bindings` with its input `streamed` streamed, and retry a
/// device memory exhaustion by reclaiming (counted in `reclaims`, shared by
/// every call of one execution), then with the partitionable input in
/// smaller partitions ([`load_and_execute`]). The first attempt takes the
/// `kept` table of a binding, by binding index, in place of its load. On
/// failure, `complete` names the last attempt's complete tables. Every
/// attempt loads its resident tables as a streamed one does when
/// `constrained`.
#[allow(clippy::too_many_arguments)]
fn retry_exhaustion<R: FileQueryRuntime>(
    runtime: &mut R,
    context: &mut R::Context,
    program: &mut R::Program,
    parameters: &[super::ParameterBinding],
    declared: &std::collections::BTreeMap<String, cugeo_geometry_plan::ValueType>,
    (bindings, streamed): (&[ResolvedInput<R::Source>], Option<usize>),
    limits: GroupedRequestLimits,
    stream: Option<u64>,
    tables: &mut Vec<R::Table>,
    mut kept: Vec<Option<R::Table>>,
    complete: &mut Complete,
    reclaims: &mut u32,
    constrained: bool,
) -> Result<Executed<R>, FileQueryError> {
    let candidate = partitioned::candidate(runtime, bindings);
    let mut retry = None;
    let mut exhausted: Option<(FileQueryError, usize)> = None;
    let mut retries = 0_u32;
    loop {
        let attempt = Attempt {
            parameters,
            declared,
            bindings,
            limits,
            streamed,
            candidate,
            retry,
            stream,
            constrained,
        };
        let failed = attempt.run(runtime, context, program, tables, &mut kept, complete);
        let (error, held) = match failed {
            Ok(result) => return Ok(result),
            Err(Failed::Error { error, candidate }) => (error, candidate),
            Err(Failed::NoSmallerPartitions) => {
                let (error, partitions) = exhausted.expect("a retry follows an exhaustion");
                return Err(error.with_no_smaller_partitions(retries - 1, partitions));
            }
        };
        if *reclaims < R::RECLAIM_TIERS && error.retryable_exhaustion() {
            let reclaimed = runtime
                .reclaim(context)
                .map_err(|reclaim| FileQueryError::runtime::<R>(error.stage, reclaim))?;
            if reclaimed != 0 {
                *reclaims += 1;
                for table in tables.drain(..).rev() {
                    runtime.release_table(table);
                }
                if crate::native_grouped_request::query_profile_enabled() {
                    eprintln!(
                        "{}",
                        serde_json::json!({
                            "cugeo_geometry_cudf_query_profile": 1,
                            "stage": "reclaim_retry",
                            "reclaimed_bytes": reclaimed,
                            "failed_stage": format!("{:?}", error.stage),
                            "detail": error.detail,
                        })
                    );
                }
                continue;
            }
        }
        let next = match held {
            _ if !error.resources_exhausted
                || !matches!(
                    error.stage,
                    FileQueryStage::InputLoad | FileQueryStage::Execution
                ) =>
            {
                None
            }
            Candidate::Absent => None,
            Candidate::Resident => Some((
                Retry {
                    halvings: 0,
                    more_than: 1,
                },
                1,
            )),
            Candidate::Partitioned { count, halvings } => Some((
                Retry {
                    halvings: halvings.map_or(0, |halvings| halvings + 1),
                    more_than: count,
                },
                count,
            )),
        };
        let Some((next, partitions)) = next else {
            return Err(match exhausted {
                Some((first, _)) => error.after_exhausted_attempt(retries, &first),
                None => error,
            });
        };
        for table in tables.drain(..).rev() {
            runtime.release_table(table);
        }
        if crate::native_grouped_request::query_profile_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({
                    "cugeo_geometry_cudf_query_profile": 1,
                    "stage": "partition_fallback",
                    "retry": retries + 1,
                    "failed_stage": format!("{:?}", error.stage),
                    "failed_partitions": partitions,
                    "detail": error.detail,
                })
            );
        }
        retries += 1;
        retry = Some(next);
        exhausted = Some((error, partitions));
    }
}

impl FileQueryError {
    /// Whether loading or executing ran out of device memory
    /// ([`Self::exhausts_device_memory`]): what a reclaim, a smaller input or
    /// a streamed partner can relieve.
    fn retryable_exhaustion(&self) -> bool {
        self.exhausts_device_memory()
            && matches!(
                self.stage,
                FileQueryStage::InputLoad | FileQueryStage::Execution
            )
    }

    /// This failure of the execution that streamed a Read beside its
    /// pair-join partner after the shared tables ran out (`exhausted`).
    fn after_shared_exhaustion(mut self, exhausted: &Self) -> Self {
        self.detail = format!(
            "{}; this was the retry with a Read streamed beside its pair-join partner, after the shared tables ran out of device memory during {:?}: {}",
            self.detail, exhausted.stage, exhausted.detail
        )
        .into_boxed_str();
        self
    }

    /// The memory this exhaustion ran out of, as the retry diagnostics name it.
    fn exhausted_memory(&self) -> &'static str {
        if self.exhausts_host_memory() {
            "host memory"
        } else {
            "device memory"
        }
    }

    /// This exhaustion ended `retries` retries with the partitionable input
    /// in partitions (`partitions` in this attempt), and the runtime plans
    /// none smaller.
    fn with_no_smaller_partitions(mut self, retries: u32, partitions: usize) -> Self {
        self.detail = format!(
            "{}; {} ran out with the partitionable input in {partitions} row-range partition(s) after {retries} retries, and no smaller partitions remain",
            self.detail,
            self.exhausted_memory()
        ).into_boxed_str();
        self
    }

    /// This failure of retry `retries`, which followed `exhausted`.
    fn after_exhausted_attempt(mut self, retries: u32, exhausted: &Self) -> Self {
        self.detail = format!(
            "{}; this was retry {retries} with the partitionable input in row-range partitions, after {} ran out during {:?}: {}",
            self.detail,
            exhausted.exhausted_memory(),
            exhausted.stage,
            exhausted.detail
        ).into_boxed_str();
        self
    }
}

/// The input that streams: the streamable input when even the whole input
/// envelope cannot hold it as one chunk. Otherwise every input loads
/// complete, exactly as a request without streaming.
fn streamed_input<R: FileQueryRuntime>(
    runtime: &mut R,
    context: &mut R::Context,
    program: &mut R::Program,
    bindings: &[ResolvedInput<R::Source>],
) -> Result<Option<usize>, FileQueryError> {
    if bindings
        .iter()
        .filter(|binding| binding.projection.streamable())
        .count()
        > 1
    {
        return Err(FileQueryError::new(
            FileQueryStage::InputAdmission,
            "a request streams at most one input",
        ));
    }
    if !runtime.supports_streamed_scan() {
        return Ok(None);
    }
    let Some(index) = bindings
        .iter()
        .position(|binding| binding.projection.streamable())
    else {
        return Ok(None);
    };
    Ok(runtime
        .plan_streamed_scan(
            context,
            program,
            &bindings[index].source,
            &bindings[index].projection,
            &[],
        )
        .map_err(|error| FileQueryError::runtime::<R>(FileQueryStage::InputLoad, error))?
        .is_some_and(|chunks| chunks.len() > 1)
        .then_some(index))
}

/// One execution attempt: which input streams, which is partitionable and
/// whether this attempt follows an exhaustion.
struct Attempt<'a, S> {
    parameters: &'a [super::ParameterBinding],
    declared: &'a std::collections::BTreeMap<String, cugeo_geometry_plan::ValueType>,
    bindings: &'a [ResolvedInput<S>],
    limits: GroupedRequestLimits,
    streamed: Option<usize>,
    candidate: Option<usize>,
    retry: Option<Retry>,
    stream: Option<u64>,
    /// Load resident tables as a streamed or retried attempt does
    /// (`load_resident_projected`), so a table its retry keeps holds what the
    /// retry would load.
    constrained: bool,
}

/// The partitioned input of an attempt: its binding, its position among
/// the resident tables and its partitions.
struct Partitioned {
    binding: usize,
    table: usize,
    partitions: Vec<ScanChunk>,
}

impl<S> Attempt<'_, S> {
    /// Load and execute, with each `kept` table, taken by binding index,
    /// in its binding's slot; `complete` names the tables of this attempt
    /// that hold their binding complete.
    fn run<R: FileQueryRuntime<Source = S>>(
        &self,
        runtime: &mut R,
        context: &mut R::Context,
        program: &mut R::Program,
        tables: &mut Vec<R::Table>,
        kept: &mut [Option<R::Table>],
        complete: &mut Complete,
    ) -> Result<Executed<R>, Failed> {
        let mut slots = self
            .bindings
            .iter()
            .enumerate()
            .map(|(index, _)| {
                kept.get_mut(index)
                    .and_then(Option::take)
                    .map(|table| (table, true))
            })
            .collect::<Vec<_>>();
        let loaded = self.load_resident(runtime, context, program, &mut slots);
        // Resident tables in binding order; every loaded table is handed to
        // `tables` before any error returns, so it is released.
        let positions = slots
            .iter()
            .scan(0, |next, slot| {
                let position = *next;
                *next += usize::from(slot.is_some());
                Some(position)
            })
            .collect::<Vec<_>>();
        *complete = slots
            .iter()
            .zip(&positions)
            .enumerate()
            .filter(|(_, (slot, _))| matches!(slot, Some((_, true))))
            .map(|(binding, (_, position))| (binding, *position))
            .collect();
        tables.extend(slots.into_iter().flatten().map(|(table, _)| table));
        let (partitioned, held) = match loaded? {
            Some((binding, partitions, halvings)) => {
                let held = Candidate::Partitioned {
                    count: partitions.len(),
                    halvings,
                };
                let partitioned = Partitioned {
                    binding,
                    table: positions[binding],
                    partitions,
                };
                (Some(partitioned), held)
            }
            None if self.candidate.is_some() => (None, Candidate::Resident),
            None => (None, Candidate::Absent),
        };
        self.execute(runtime, context, program, tables, partitioned)
            .map_err(Failed::error(held))
    }

    /// Load every resident input into its empty binding slot, with whether
    /// the table holds the input complete: the other inputs
    /// first (an unread input as zero rows where the runtime loads its
    /// source so), so the partitionable input is
    /// planned under the memory they leave, then the partitionable input,
    /// resident or (when planned in partitions) as the 0-row table standing
    /// for them. A partitionable input whose slot holds a table executes
    /// with it resident. Returns the partitioned binding, its partitions and
    /// their halvings.
    #[allow(clippy::type_complexity)]
    fn load_resident<R: FileQueryRuntime<Source = S>>(
        &self,
        runtime: &mut R,
        context: &mut R::Context,
        program: &mut R::Program,
        slots: &mut [Option<(R::Table, bool)>],
    ) -> Result<Option<(usize, Vec<ScanChunk>, Option<u32>)>, Failed> {
        // Under a streamed input, after an exhaustion or before a fallback,
        // decoded WKB bytes no Read reads raw are released at once to leave
        // memory to the rest.
        let constrained = self.constrained || self.streamed.is_some() || self.retry.is_some();
        for (index, binding) in self.bindings.iter().enumerate() {
            if Some(index) == self.streamed
                || Some(index) == self.candidate
                || slots[index].is_some()
            {
                continue;
            }
            let zero_rows =
                binding.projection.unread() && runtime.loads_unread_as_zero_rows(&binding.source);
            let loaded = if zero_rows {
                runtime.load_projected_rows(
                    context,
                    program,
                    &binding.source,
                    &binding.projection,
                    ScanChunk {
                        first_row: 0,
                        row_count: 0,
                    },
                )
            } else if constrained {
                runtime.load_resident_projected(
                    context,
                    program,
                    &binding.source,
                    &binding.projection,
                )
            } else {
                runtime.load_projected(context, program, &binding.source, &binding.projection)
            };
            self.admit::<R>(index, loaded, !zero_rows, slots)
                .map_err(Failed::error(Candidate::Absent))?;
        }
        let Some(index) = self.candidate.filter(|index| slots[*index].is_none()) else {
            return Ok(None);
        };
        let binding = &self.bindings[index];
        let plan = partitioned::plan(
            runtime,
            context,
            program,
            binding,
            self.streamed.map(|index| &self.bindings[index]),
            self.retry,
            self.limits,
        )
        .map_err(Failed::error(Candidate::Absent))?;
        match plan {
            PartitionPlan::NoSmaller => Err(Failed::NoSmallerPartitions),
            PartitionPlan::Resident => {
                let loaded = if constrained {
                    runtime.load_resident_projected(
                        context,
                        program,
                        &binding.source,
                        &binding.projection,
                    )
                } else {
                    runtime.load_projected(context, program, &binding.source, &binding.projection)
                };
                self.admit::<R>(index, loaded, true, slots)
                    .map_err(Failed::error(Candidate::Resident))?;
                Ok(None)
            }
            PartitionPlan::Partitions {
                partitions,
                halvings,
            } => {
                let loaded = runtime.load_projected_rows(
                    context,
                    program,
                    &binding.source,
                    &binding.projection,
                    ScanChunk {
                        first_row: 0,
                        row_count: 0,
                    },
                );
                self.admit::<R>(index, loaded, false, slots)
                    .map_err(Failed::error(Candidate::Partitioned {
                        count: partitions.len(),
                        halvings,
                    }))?;
                Ok(Some((index, partitions, halvings)))
            }
        }
    }

    /// Admit one loaded input into its slot, `complete` when it holds every
    /// row of its input. A rejected input is still stored so request teardown
    /// releases it with the rest; its validation error is not retryable, so
    /// no retry keeps it.
    fn admit<R: FileQueryRuntime>(
        &self,
        index: usize,
        loaded: Result<GroupedLoadedInput<R::Table>, R::Error>,
        complete: bool,
        slots: &mut [Option<(R::Table, bool)>],
    ) -> Result<(), FileQueryError> {
        let loaded = loaded
            .map_err(|error| FileQueryError::runtime::<R>(FileQueryStage::InputLoad, error))?;
        let admitted =
            validate_loaded(&self.bindings[index].projection, &loaded, self.limits, None);
        slots[index] = Some((loaded.into_table(), complete));
        admitted
    }

    /// Plan and load the streamed input's first chunk (or load it whole),
    /// then execute over `tables`.
    fn execute<R: FileQueryRuntime<Source = S>>(
        &self,
        runtime: &mut R,
        context: &mut R::Context,
        program: &mut R::Program,
        tables: &mut Vec<R::Table>,
        partitioned: Option<Partitioned>,
    ) -> Result<Executed<R>, FileQueryError> {
        let chunks = match self.streamed {
            Some(index) => runtime
                .plan_streamed_scan(
                    context,
                    program,
                    &self.bindings[index].source,
                    &self.bindings[index].projection,
                    tables,
                )
                .map_err(|error| FileQueryError::runtime::<R>(FileQueryStage::InputLoad, error))?
                .filter(|chunks| chunks.len() > 1),
            None => None,
        };
        let mut first_chunk = None;
        if let (Some(index), Some(chunks)) = (self.streamed, chunks.as_ref()) {
            let binding = &self.bindings[index];
            validate_scan_chunks(chunks, self.limits)?;
            let first = runtime
                .load_projected_rows(
                    context,
                    program,
                    &binding.source,
                    &binding.projection,
                    chunks[0],
                )
                .map_err(|error| FileQueryError::runtime::<R>(FileQueryStage::InputLoad, error))?;
            let admitted = validate_loaded(
                &binding.projection,
                &first,
                self.limits,
                Some(chunks[0].row_count),
            );
            if let Err(error) = admitted {
                tables.push(first.into_table());
                return Err(error);
            }
            first_chunk = Some(first.into_table());
        } else if let Some(index) = self.streamed {
            let binding = &self.bindings[index];
            let loaded = runtime
                .load_projected(context, program, &binding.source, &binding.projection)
                .map_err(|error| FileQueryError::runtime::<R>(FileQueryStage::InputLoad, error))?;
            admit_loaded(&binding.projection, loaded, self.limits, tables)?;
        }
        let streamed_error = |error| match error {
            StreamedExecutionError::InputLoad(error) => {
                FileQueryError::runtime::<R>(FileQueryStage::InputLoad, error)
            }
            StreamedExecutionError::Execution(error) => {
                FileQueryError::runtime::<R>(FileQueryStage::Execution, error)
            }
        };
        if let Err(error) =
            crate::data::c_abi::validate_parameter_bindings(self.parameters, self.declared)
        {
            if let Some(table) = first_chunk.take() {
                tables.push(table);
            }
            return Err(FileQueryError::abi_failure(
                FileQueryStage::Execution,
                error,
            ));
        }
        let streamed_scan = first_chunk.map(|first_chunk| {
            let index = self
                .streamed
                .expect("a first chunk is loaded only for a streamed input");
            StreamedScan {
                first_chunk,
                source: &self.bindings[index].source,
                projection: &self.bindings[index].projection,
                chunks: chunks.as_deref().expect("a first chunk has a planned scan"),
            }
        });
        let execution_error =
            |error| FileQueryError::runtime::<R>(FileQueryStage::Execution, error);
        match (partitioned, streamed_scan) {
            (None, None) if self.stream.is_some() => {
                let limit = self.stream.expect("a stream request");
                let mut stream = runtime
                    .execute_stream(context, program, self.parameters, tables, limit)
                    .map_err(execution_error)?;
                match runtime.stream_next(&mut stream) {
                    Ok(first) => Ok(Executed::Stream { stream, first }),
                    Err(error) => {
                        runtime.release_stream(stream);
                        Err(execution_error(error))
                    }
                }
            }
            (Some(partitioned), streamed_scan) => runtime
                .execute_partitioned(
                    context,
                    program,
                    self.parameters,
                    tables,
                    streamed_scan,
                    PartitionedScan {
                        input: partitioned.table,
                        source: &self.bindings[partitioned.binding].source,
                        projection: &self.bindings[partitioned.binding].projection,
                        partitions: &partitioned.partitions,
                    },
                )
                .map_err(streamed_error)
                .map(Executed::Whole),
            (None, Some(scan)) => runtime
                .execute_streamed(
                    context,
                    program,
                    self.parameters,
                    tables,
                    scan.first_chunk,
                    scan.source,
                    scan.projection,
                    scan.chunks,
                )
                .map_err(streamed_error)
                .map(Executed::Whole),
            (None, None) => runtime
                .execute(context, program, self.parameters, tables)
                .map_err(execution_error)
                .map(Executed::Whole),
        }
    }
}

/// A streamed scan plan must cover its input contiguously from row zero with
/// nonempty chunks. Every chunk is one materialized table, so it fits the
/// per-table row envelope; only the total may exceed it, up to the streamed
/// (signed Int64) row envelope.
pub(super) fn validate_scan_chunks(
    chunks: &[ScanChunk],
    limits: GroupedRequestLimits,
) -> Result<(), FileQueryError> {
    let mut next = 0_u64;
    let mut largest_chunk = 0_u64;
    for chunk in chunks {
        if chunk.first_row != next || chunk.row_count == 0 {
            return Err(FileQueryError::new(
                FileQueryStage::InputAdmission,
                "streamed scan chunks are not contiguous nonempty row ranges",
            ));
        }
        if chunk.row_count > CUGEO_GEOMETRY_CUDF_MAX_ROWS {
            return Err(FileQueryError::new(
                FileQueryStage::InputAdmission,
                "a streamed scan chunk exceeds the libcudf signed-Int32 table row limit",
            ));
        }
        next = next.checked_add(chunk.row_count).ok_or_else(|| {
            FileQueryError::new(FileQueryStage::InputAdmission, "streamed scan row overflow")
        })?;
        largest_chunk = largest_chunk.max(chunk.row_count);
    }
    if next > CUGEO_GEOMETRY_CUDF_MAX_STREAMED_ROWS {
        return Err(FileQueryError::new(
            FileQueryStage::InputAdmission,
            "streamed input exceeds the signed-Int64 streamed row limit",
        ));
    }
    if largest_chunk > limits.maximum_rows_per_input {
        return Err(FileQueryError::refused(
            FileQueryStage::InputAdmission,
            RefusalClass::ResourceLimit,
            "a streamed scan chunk exceeds the configured table row limit",
        ));
    }
    if next > limits.maximum_streamed_rows_per_input {
        return Err(FileQueryError::refused(
            FileQueryStage::InputAdmission,
            RefusalClass::ResourceLimit,
            "streamed input exceeds the configured streamed row limit",
        ));
    }
    Ok(())
}

/// Admit one loaded input into the request's tables. A rejected input is
/// still handed to `tables`, so request teardown releases it with the rest.
fn admit_loaded<T>(
    expected: &GroupedInputProjection,
    loaded: GroupedLoadedInput<T>,
    limits: GroupedRequestLimits,
    tables: &mut Vec<T>,
) -> Result<(), FileQueryError> {
    let admitted = validate_loaded(expected, &loaded, limits, None);
    tables.push(loaded.into_table());
    admitted
}

fn validate_loaded<T>(
    expected: &GroupedInputProjection,
    actual: &GroupedLoadedInput<T>,
    limits: GroupedRequestLimits,
    planned_rows: Option<u64>,
) -> Result<(), FileQueryError> {
    if actual.relation() != expected.relation()
        || actual.reads() != expected.reads()
        || actual.row_domain() != expected.row_domain()
        || actual.fields() != expected.fields()
    {
        return Err(FileQueryError::new(
            FileQueryStage::InputAdmission,
            "loaded source identity, Reads, row domain, or fields differ from the verified projection",
        ));
    }
    if actual.row_count() > CUGEO_GEOMETRY_CUDF_MAX_ROWS {
        return Err(FileQueryError::new(
            FileQueryStage::InputAdmission,
            "loaded source exceeds the libcudf signed-Int32 row limit",
        ));
    }
    if planned_rows.is_some_and(|rows| actual.row_count() != rows) {
        return Err(FileQueryError::new(
            FileQueryStage::InputAdmission,
            "loaded chunk rows differ from the planned row range",
        ));
    }
    if actual.row_count() > limits.maximum_rows_per_input {
        return Err(FileQueryError::refused(
            FileQueryStage::InputAdmission,
            RefusalClass::ResourceLimit,
            "loaded source exceeds the configured row limit",
        ));
    }
    Ok(())
}
