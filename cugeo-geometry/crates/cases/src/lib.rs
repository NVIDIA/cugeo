// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![warn(clippy::missing_errors_doc)]

//! Test-only crate: see `tests/cases/case_admission.rs` for the tier-0 case-table
//! admission check over `tools/spatialbench_generalization/cases`.
//!
//! It also links cugeo-geometry-cudf's CPU-only program admission (compiled by
//! `build.rs`), so tier-0 tests can ask whether native admission accepts a
//! program Rust emits, without libcudf or a device: [`native_admission`],
//! in which shape native streams its result: [`native_result_stream`], and
//! which relations a LIMIT's row-error scope holds and which Project items
//! wait for a TopK's rows: [`native_row_error_scopes`].
//! It links cugeo-geometry-cudf's table descriptor preflight too:
//! [`native_table_preflight`], [`native_provider_spatial_table_preflight`].

use cugeo_geometry_execution::data::c_abi::{
    CugeoGeometryCudfProgramDesc, CugeoGeometryCudfProviderSpatialTableDesc,
    CugeoGeometryCudfTableDesc, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
};
use cugeo_geometry_execution::failure::RefusalClass;
use cugeo_geometry_execution::file_query::{
    FileQueryError, FileQueryStage, PlannedFileQuery, RejectionLayer,
};
use cugeo_geometry_execution::planning::physical::select::{NotExecutable, ResultStreamShape};
use cugeo_geometry_plan::RelationId;
use std::ffi::{c_char, c_int, CStr, OsString};
use std::path::PathBuf;

extern "C" {
    fn spatial_cases_postgis_srid(srid: i32) -> i32;
    fn spatial_cases_stage_admission(
        descriptor: *const CugeoGeometryCudfProgramDesc,
        streamed: *const u64,
        streamed_count: usize,
        partitioned: *const u64,
        owners: *const usize,
        partitioned_count: usize,
        message: *mut c_char,
        capacity: usize,
    ) -> c_int;
    fn spatial_cases_result_stream(
        descriptor: *const CugeoGeometryCudfProgramDesc,
        shape: *mut c_int,
        message: *mut c_char,
        capacity: usize,
    ) -> c_int;
    fn spatial_cases_wkb_fields(
        descriptor: *const CugeoGeometryCudfProgramDesc,
        form: c_int,
        lines: *mut c_char,
        capacity: usize,
    ) -> c_int;
    fn spatial_cases_stage_facts(
        descriptor: *const CugeoGeometryCudfProgramDesc,
        lines: *mut c_char,
        capacity: usize,
    ) -> c_int;
    fn spatial_cases_row_error_scopes(
        descriptor: *const CugeoGeometryCudfProgramDesc,
        lines: *mut c_char,
        capacity: usize,
    ) -> c_int;
    fn spatial_cases_stage_strategies(
        descriptor: *const CugeoGeometryCudfProgramDesc,
        lines: *mut c_char,
        capacity: usize,
    ) -> c_int;
    fn spatial_cases_table_preflight(
        descriptor: *const CugeoGeometryCudfTableDesc,
        message: *mut c_char,
        capacity: usize,
    ) -> c_int;
    fn spatial_cases_provider_spatial_table_preflight(
        descriptor: *const CugeoGeometryCudfProviderSpatialTableDesc,
        message: *mut c_char,
        capacity: usize,
    ) -> c_int;
}

/// The native geometry contract's stored SRID for any int4 label.
pub fn native_postgis_srid(srid: i32) -> i32 {
    // SAFETY: the total scalar helper accepts every int4 and accesses no memory.
    unsafe { spatial_cases_postgis_srid(srid) }
}

/// Runs `call` with a message buffer the callee NUL-terminates and returns
/// its status with that message.
fn status_and_message(call: impl FnOnce(*mut c_char, usize) -> c_int) -> (c_int, String) {
    let mut message = [0 as c_char; 512];
    let status = call(message.as_mut_ptr(), message.len());
    // SAFETY: the callee NUL-terminates `message` within its length.
    let message = unsafe { CStr::from_ptr(message.as_ptr()) };
    (status, message.to_string_lossy().into_owned())
}

/// The status of cugeo-geometry-cudf's preflight of `descriptor`
/// (`validate_table_preflight`, the CPU checks `cugeo_geometry_cudf_table_import` runs
/// before it reads a buffer), with its message; `CUGEO_GEOMETRY_CUDF_SUCCESS` when it
/// passes and -1 for an exception that is no status.
///
/// # Safety
///
/// Every span and array `descriptor` points at, with the CUDA access record
/// each column names, is readable for its stated size during the call; the
/// preflight reads no value, offsets, chars or validity buffer.
pub unsafe fn native_table_preflight(descriptor: &CugeoGeometryCudfTableDesc) -> (c_int, String) {
    // SAFETY: the caller's contract above.
    status_and_message(|message, capacity| unsafe {
        spatial_cases_table_preflight(descriptor, message, capacity)
    })
}

/// As [`native_table_preflight`], for `cugeo_geometry_cudf_table_import_provider_spatial`
/// (`validate_provider_spatial_table_preflight`).
///
/// # Safety
///
/// As [`native_table_preflight`], for the base table, the geometry array and
/// the CUDA access record each geometry names; the preflight reads no
/// provider object.
pub unsafe fn native_provider_spatial_table_preflight(
    descriptor: &CugeoGeometryCudfProviderSpatialTableDesc,
) -> (c_int, String) {
    // SAFETY: the caller's contract above.
    status_and_message(|message, capacity| unsafe {
        spatial_cases_provider_spatial_table_preflight(descriptor, message, capacity)
    })
}

/// The (input, source column) of every Read field native StagePlan proves
/// emptiness-only (every decode of it only ST_IsEmpty consumes), one entry
/// per Read, sorted.
///
/// # Errors
/// Returns the native CPU-admission status and diagnostic when the program is refused.
pub fn native_emptiness_fields(
    descriptor: &CugeoGeometryCudfProgramDesc,
) -> Result<Vec<(String, String)>, NativeRefusal> {
    native_wkb_fields(descriptor, 0)
}

fn native_wkb_fields(
    descriptor: &CugeoGeometryCudfProgramDesc,
    form: c_int,
) -> Result<Vec<(String, String)>, NativeRefusal> {
    let mut lines = vec![0 as c_char; 1 << 16];
    // SAFETY: `descriptor` is borrowed for the call; `lines` is writable for
    // its length and the callee NUL-terminates within it.
    let status =
        unsafe { spatial_cases_wkb_fields(descriptor, form, lines.as_mut_ptr(), lines.len()) };
    // SAFETY: NUL-terminated by the callee (see above).
    let text = unsafe { CStr::from_ptr(lines.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    if status != 0 {
        return Err(NativeRefusal {
            status,
            message: text,
        });
    }
    let mut fields: Vec<(String, String)> = text
        .lines()
        .filter_map(|line| line.split_once('\t'))
        .map(|(input, column)| (input.to_owned(), column.to_owned()))
        .collect();
    fields.sort();
    Ok(fields)
}

/// One fact native StagePlan records for a stage before any device work.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeStageFact {
    /// The stage's index in the program.
    pub stage: usize,
    /// `keyed` for a SPATIAL_JOIN's keyed self-pairs fact
    /// (`backends/cudf/contracts/carried-geometry.md`, join-condition
    /// strategies), `overlap_areas` for a stage evaluating
    /// `ST_Area(ST_Intersection(a, b))` without writing the intersection
    /// (`contracts/expressions.md`, overlap areas).
    pub fact: String,
    /// The keyed orientation (`ascending`, `descending`, `unequal`), or the
    /// count of overlap areas.
    pub detail: String,
}

/// The keyed self-pairs and overlap-area facts native StagePlan records for
/// `descriptor`'s stages, in stage order.
///
/// # Errors
/// Returns the native refusal, or status -1 for a malformed line.
pub fn native_stage_facts(
    descriptor: &CugeoGeometryCudfProgramDesc,
) -> Result<Vec<NativeStageFact>, NativeRefusal> {
    let mut lines = vec![0 as c_char; 1 << 16];
    // SAFETY: `descriptor` is borrowed for the call; `lines` is writable for
    // its length and the callee NUL-terminates within it.
    let status = unsafe { spatial_cases_stage_facts(descriptor, lines.as_mut_ptr(), lines.len()) };
    // SAFETY: NUL-terminated by the callee (see above).
    let text = unsafe { CStr::from_ptr(lines.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    if status != 0 {
        return Err(NativeRefusal {
            status,
            message: text,
        });
    }
    text.lines()
        .map(|line| {
            let malformed = || NativeRefusal {
                status: -1,
                message: format!("stage fact line {line:?}"),
            };
            let mut fields = line.splitn(3, '\t');
            let stage = fields
                .next()
                .and_then(|s| s.parse().ok())
                .ok_or_else(malformed)?;
            let fact = fields.next().ok_or_else(malformed)?.to_owned();
            let detail = fields.next().ok_or_else(malformed)?.to_owned();
            Ok(NativeStageFact {
                stage,
                fact,
                detail,
            })
        })
        .collect()
}

/// Each relation native StagePlan puts in a LIMIT's row-error scope
/// (`backends/cudf/contracts/limit.md`), in plan order: its kind
/// (read, filter, project, join or limit) and the plan relation index of the
/// LIMIT that decides its row-level errors. A Project whose items no sort
/// key reads raise only on the rows a TopK, or a LIMIT over a Sort, keeps
/// appears as `deferred:<item ordinals, comma-separated>` with the index of
/// that TopK or LIMIT; a TopK or LIMIT whose deferred errors a LIMIT above
/// decides appears as `passes` with the index of that LIMIT.
///
/// # Errors
/// Returns the native refusal, or status -1 for malformed scope records.
pub fn native_row_error_scopes(
    descriptor: &CugeoGeometryCudfProgramDesc,
) -> Result<Vec<(String, usize)>, NativeRefusal> {
    let mut lines = vec![0 as c_char; 1 << 16];
    // SAFETY: `descriptor` is borrowed for the call; `lines` is writable for
    // its length and the callee NUL-terminates within it.
    let status =
        unsafe { spatial_cases_row_error_scopes(descriptor, lines.as_mut_ptr(), lines.len()) };
    // SAFETY: NUL-terminated by the callee (see above).
    let text = unsafe { CStr::from_ptr(lines.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    if status != 0 {
        return Err(NativeRefusal {
            status,
            message: text,
        });
    }
    text.lines()
        .map(|line| {
            let (kind, limit) = line.split_once('\t').ok_or_else(|| NativeRefusal {
                status: -1,
                message: format!("row-error scope line {line:?}"),
            })?;
            let limit = limit.parse().map_err(|_| NativeRefusal {
                status: -1,
                message: format!("row-error scope line {line:?}"),
            })?;
            Ok((kind.to_owned(), limit))
        })
        .collect()
}

/// The (input, column) of every Read's emptiness-only column Rust selection
/// chose, one entry per Read, sorted; empty for a non-stage selection.
pub fn rust_emptiness_fields<S>(planned: &PlannedFileQuery<S>) -> Vec<(String, String)> {
    let cugeo_geometry_execution::planning::physical::select::Selection::Stage(plan) =
        planned.selection()
    else {
        return Vec::new();
    };
    let mut fields: Vec<(String, String)> = plan
        .inputs
        .iter()
        .flat_map(|read| {
            read.emptiness_only
                .iter()
                .map(|column| (read.input.clone(), column.clone()))
        })
        .collect();
    fields.sort();
    fields
}

/// A native admission refusal: its `cugeo_geometry_cudf_status` and `"<check>: <message>"`,
/// where the check is `PV`, `ProgramBindingSchema`, `StagePlan` or
/// `stream contract`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeRefusal {
    pub status: i32,
    pub message: String,
}

impl std::fmt::Display for NativeRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "status {}: {}", self.status, self.message)
    }
}

/// Whether cugeo-geometry-cudf admits `descriptor` before any device work when the
/// table the Reads `streamed` bind streams (none when empty) and the table
/// each entry of `partitioned` (the Reads that bind it) names arrives in
/// partitions: native PV, the Read binding schema, StagePlan and the stream
/// contract (`check_stage_executable`), as the executor runs them. A refusal
/// there is what an execution reports as NotExecutable (status 25) after
/// Rust planning accepted the query.
///
/// # Errors
/// Returns the native CPU-admission status and diagnostic when the program is refused.
pub fn native_admission(
    descriptor: &CugeoGeometryCudfProgramDesc,
    streamed: &[RelationId],
    partitioned: &[&[RelationId]],
) -> Result<(), NativeRefusal> {
    let streamed: Vec<u64> = streamed.iter().map(|read| u64::from(read.0)).collect();
    let (partitioned, owners): (Vec<u64>, Vec<usize>) = partitioned
        .iter()
        .enumerate()
        .flat_map(|(owner, reads)| reads.iter().map(move |read| (u64::from(read.0), owner)))
        .unzip();
    let mut message = [0 as c_char; 512];
    // SAFETY: `descriptor` and every array it points at are borrowed for the
    // call; the Read arrays outlive it with their stated lengths; `message`
    // is writable for its length and the callee NUL-terminates within it.
    let status = unsafe {
        spatial_cases_stage_admission(
            descriptor,
            streamed.as_ptr(),
            streamed.len(),
            partitioned.as_ptr(),
            owners.as_ptr(),
            partitioned.len(),
            message.as_mut_ptr(),
            message.len(),
        )
    };
    if status == 0 {
        return Ok(());
    }
    // SAFETY: NUL-terminated by the callee (see above).
    let message = unsafe { CStr::from_ptr(message.as_ptr()) };
    Err(NativeRefusal {
        status,
        message: message.to_string_lossy().into_owned(),
    })
}

/// One stage as native admission plans it: its implementation's ABI name,
/// the kind of each demand term program validation bound to it (in record
/// order), the strategy the rule table chose, each row that declined it as
/// `<strategy>:<reason>`, and the labels of the fused chains that run or end
/// in it (`<first stage>-<last stage>:<end>`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeStageStrategy {
    pub implementation: String,
    pub demands: Vec<String>,
    pub strategy: String,
    pub declined: Vec<String>,
    pub segments: Vec<String>,
}

/// Each stage of `descriptor` as native admission plans it (native PV, which
/// binds every demand term, and StagePlan, which chooses every strategy),
/// before any device work.
///
/// # Errors
/// Returns the native refusal of the program.
pub fn native_stage_strategies(
    descriptor: &CugeoGeometryCudfProgramDesc,
) -> Result<Vec<NativeStageStrategy>, NativeRefusal> {
    let mut lines = vec![0 as c_char; 1 << 16];
    // SAFETY: `descriptor` and every array it points at are borrowed for the
    // call; `lines` is writable for its length and the callee NUL-terminates
    // within it.
    let status =
        unsafe { spatial_cases_stage_strategies(descriptor, lines.as_mut_ptr(), lines.len()) };
    // SAFETY: NUL-terminated by the callee (see above).
    let text = unsafe { CStr::from_ptr(lines.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    if status != 0 {
        return Err(NativeRefusal {
            status,
            message: text,
        });
    }
    let list = |field: &str, separator: char| -> Vec<String> {
        if field == "-" {
            Vec::new()
        } else {
            field.split(separator).map(str::to_owned).collect()
        }
    };
    Ok(text
        .lines()
        .map(|line| {
            let fields: Vec<&str> = line.split('\t').collect();
            NativeStageStrategy {
                implementation: fields[0].to_owned(),
                demands: list(fields[1], ','),
                strategy: fields[2].to_owned(),
                declined: list(fields[3], ';'),
                segments: list(fields[4], ','),
            }
        })
        .collect())
}

/// The shape in which cugeo-geometry-cudf streams `descriptor`'s result over
/// complete inputs (`cugeo_geometry_cudf_execute_result_stream`'s CPU admission: native
/// PV, the Read binding schema, StagePlan and `result_stream_shape`), or its
/// refusal (NotExecutable for a program that executes only as one result).
/// A shape this crate does not know is a refusal with status -1.
///
/// # Errors
/// Returns the native refusal, or status -1 for an unknown stream shape.
pub fn native_result_stream(
    descriptor: &CugeoGeometryCudfProgramDesc,
) -> Result<ResultStreamShape, NativeRefusal> {
    let mut shape: c_int = -1;
    let mut message = [0 as c_char; 512];
    // SAFETY: `descriptor` and every array it points at are borrowed for the
    // call; `shape` and `message` are writable and the callee NUL-terminates
    // `message` within its length.
    let status = unsafe {
        spatial_cases_result_stream(descriptor, &mut shape, message.as_mut_ptr(), message.len())
    };
    if status == 0 {
        return match shape {
            0 => Ok(ResultStreamShape::Paged),
            1 => Ok(ResultStreamShape::Sorted),
            unknown => Err(NativeRefusal {
                status: -1,
                message: format!("result stream: native shape {unknown} is unknown"),
            }),
        };
    }
    // SAFETY: NUL-terminated by the callee (see above).
    let message = unsafe { CStr::from_ptr(message.as_ptr()) };
    Err(NativeRefusal {
        status,
        message: message.to_string_lossy().into_owned(),
    })
}

/// Rust's result stream decision on `planned`
/// ([`PlannedFileQuery::result_stream`]),
/// when native admission makes the same one: the shape, or `None` when both
/// refuse to stream it; otherwise the disagreement. `Ok(None)` too for a
/// query Select did not plan as stages.
///
/// # Errors
/// Returns the Rust/native shape disagreement or an unexpected native refusal.
pub fn result_stream_agreement<S>(
    planned: &PlannedFileQuery<S>,
) -> Result<Option<ResultStreamShape>, String> {
    if planned.selection().stage_plan().is_none() {
        return Ok(None);
    }
    let rust = planned.result_stream();
    let native = native_result_stream(&planned.descriptor().descriptor());
    match (rust, &native) {
        (Some(shape), Ok(native_shape)) if shape == *native_shape => Ok(Some(shape)),
        (None, Err(refusal)) if refusal.status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE => Ok(None),
        _ => Err(format!("result stream: Rust {rust:?}, native {native:?}")),
    }
}

/// One execution's input choice: the Reads of the streamed table and of the
/// partitioned table (empty for none).
pub type InputChoice = (Vec<RelationId>, Vec<RelationId>);

/// Every streamed and partitioned input choice an execution of `planned` can
/// make: its streamable table streams or loads whole, and its partitionable
/// table arrives in partitions or loads whole (each depends on the data and
/// device memory, so every combination is possible). A whole load of a
/// streamable table loads the shared tables when the plan has them
/// ([`PlannedFileQuery::shared_input_roles`]), with their partitionable table.
/// After a device memory exhaustion an execution may load the fallback
/// tables ([`PlannedFileQuery::fallback_input_roles`]), whose streamable
/// table streams or loads whole beside its partner, with their
/// partitionable table.
pub fn input_choices<S>(planned: &PlannedFileQuery<S>) -> Vec<InputChoice> {
    let delivered = planned.input_roles();
    let shared = planned.shared_input_roles();
    let streamed = delivered.iter().find(|table| table.streamed);
    let partitioned = |tables: &[cugeo_geometry_execution::file_query::InputRoles]| {
        let first = tables.iter().find(|table| table.partitionable);
        std::iter::once(Vec::new()).chain(first.map(|table| table.reads.clone()))
    };
    let mut choices = Vec::new();
    for partitioned in partitioned(&delivered) {
        if let Some(streamed) = streamed {
            choices.push((streamed.reads.clone(), partitioned.clone()));
        }
        if shared.is_empty() {
            choices.push((Vec::new(), partitioned));
        }
    }
    if !shared.is_empty() {
        choices.extend(partitioned(&shared).map(|partitioned| (Vec::new(), partitioned)));
    }
    let fallback = planned.fallback_input_roles();
    if let Some(streamed) = fallback.iter().find(|table| table.streamed) {
        for partitioned in partitioned(&fallback) {
            choices.push((streamed.reads.clone(), partitioned.clone()));
            choices.push((Vec::new(), partitioned));
        }
    }
    choices
}

/// Native admission of `planned` under every choice of [`input_choices`]:
/// the refusals, if any, one line each.
pub fn native_refusals<S>(planned: &PlannedFileQuery<S>) -> Vec<String> {
    let descriptor = planned.descriptor().descriptor();
    input_choices(planned)
        .into_iter()
        .filter_map(|(streamed, partitioned)| {
            let partitioned: Vec<&[RelationId]> = Some(partitioned.as_slice())
                .filter(|reads| !reads.is_empty())
                .into_iter()
                .collect();
            native_admission(&descriptor, &streamed, &partitioned)
                .err()
                .map(|refusal| {
                    format!("streamed {streamed:?}, partitioned {partitioned:?}: {refusal}")
                })
        })
        .collect()
}

/// Panics unless native admission accepts the program Rust planned for
/// `sql` under every input choice an execution can make.
pub fn assert_native_admits<S>(sql: &str, planned: &PlannedFileQuery<S>) {
    let refusals = native_refusals(planned);
    assert!(
        refusals.is_empty(),
        "Rust planned a program native admission refuses:\n{sql}\n{}",
        refusals.join("\n")
    );
    // Rust loads an emptiness-only column undecoded where the source keeps
    // WKB; native must bind those same columns to their WKB.
    let native = native_emptiness_fields(&planned.descriptor().descriptor())
        .unwrap_or_else(|refusal| panic!("native emptiness fields of\n{sql}\n{refusal}"));
    assert_eq!(
        rust_emptiness_fields(planned),
        native,
        "Rust and native emptiness-only columns differ:\n{sql}"
    );
    let native = native_wkb_fields(&planned.descriptor().descriptor(), 1)
        .unwrap_or_else(|refusal| panic!("native program-decoded fields of\n{sql}\n{refusal}"));
    let mut rust = Vec::new();
    if let cugeo_geometry_execution::planning::physical::select::Selection::Stage(plan) =
        planned.selection()
    {
        for read in &plan.inputs {
            rust.extend(
                read.program_decoded
                    .iter()
                    .map(|column| (read.input.clone(), column.clone())),
            );
        }
    }
    rust.sort();
    assert_eq!(
        rust, native,
        "Rust and native program-decoded fields differ:\n{sql}"
    );
}

/// Select's refusal in `error`, with its subject and reason. Panics unless
/// `error` is a Select refusal: a missing capability of the planner layer,
/// raised during physical lowering.
pub fn select_refusal<'a>(sql: &str, error: &'a FileQueryError) -> &'a NotExecutable {
    assert_eq!(
        (error.stage(), error.layer(), error.refusal_class()),
        (
            FileQueryStage::PhysicalLowering,
            RejectionLayer::Planner,
            Some(RefusalClass::SELECT_REFUSAL)
        ),
        "{sql}: {error}"
    );
    error
        .select_refusal()
        .unwrap_or_else(|| panic!("not a Select refusal:\n{sql}\n{error}"))
}

/// This crate's directory, absolute: `CARGO_MANIFEST_DIR` at compile time.
#[allow(clippy::disallowed_macros)]
pub const MANIFEST_DIR: &str = env!("CARGO_MANIFEST_DIR");

/// Every environment variable cugeo-geometry-cases reads at run time. A regenerate switch
/// (`SPATIAL_CASES_WRITE_<ARTIFACT>`) or dump switch
/// (`SPATIAL_CASES_<NAME>_DUMP`) makes a test write a file through
/// [`write_then_fail`]; a scope switch changes what a test covers and writes
/// nothing. `tests/qualification/test_run_all_suites.py` reads
/// this list and fails unless `tools/run_all_suites.sh` refuses each entry
/// that is not scope-only.
pub const SWITCHES: &[&str] = &[
    "SPATIAL_CASES_PROGRAM_DUMP",
    "SPATIAL_CASES_REJECTIONS_DUMP",
    "SPATIAL_CASES_SELECT_DUMP",
    "SPATIAL_CASES_TIER0_ALL",
    "SPATIAL_CASES_WRITE_COMPILED_CASES",
    "SPATIAL_CASES_WRITE_CONTENT_IDENTITIES",
    "SPATIAL_CASES_WRITE_PLAN_FINGERPRINTS",
    "SPATIAL_CASES_WRITE_PROGRAM_IDENTITY",
    "SPATIAL_CASES_WRITE_QUERY_STAGES",
    "SPATIAL_CASES_WRITE_STAGE_STRATEGIES",
];

/// The value of environment variable `name`, `None` when it is unset.
/// Panics unless `name` is in [`SWITCHES`]. The crate's `clippy.toml`
/// refuses `std::env::{var, var_os, vars, vars_os}`, `env!` and
/// `option_env!` elsewhere, so every variable a test reads is listed there.
#[allow(clippy::disallowed_methods)]
pub fn switch(name: &str) -> Option<OsString> {
    assert!(
        SWITCHES.contains(&name),
        "{name} is not in cugeo_geometry_cases::SWITCHES"
    );
    std::env::var_os(name)
}

/// One file a regenerate switch (`SPATIAL_CASES_WRITE_*`) or dump switch
/// (`SPATIAL_CASES_*_DUMP`) asked a test to write.
pub struct SwitchWrite {
    pub switch: &'static str,
    pub path: PathBuf,
    pub contents: String,
}

/// Writes every file in `writes`, then panics naming each path and switch.
/// Returns only when `writes` is empty, so a test run with any switch set
/// fails, however the variable reached the test process (shell, Cargo
/// `[env]`, ctest `ENVIRONMENT`). Panics on a failed write as well.
pub fn write_then_fail(writes: Vec<SwitchWrite>) {
    if writes.is_empty() {
        return;
    }
    let mut written = Vec::new();
    for write in writes {
        std::fs::write(&write.path, &write.contents)
            .unwrap_or_else(|error| panic!("{}: {}: {error}", write.switch, write.path.display()));
        written.push(format!(
            "wrote {}; rerun without {} to compare",
            write.path.display(),
            write.switch
        ));
    }
    panic!("{}", written.join("\n"));
}

#[cfg(test)]
mod tests {
    #[test]
    #[should_panic(
        expected = "SPATIAL_CASES_WRITE_UNLISTED is not in cugeo_geometry_cases::SWITCHES"
    )]
    fn switch_refuses_a_name_switches_does_not_list() {
        super::switch(&format!("SPATIAL_CASES_{}", "WRITE_UNLISTED"));
    }
}
