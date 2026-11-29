---
name: cugeo-geometry-code-review
description: cugeo-geometry's extension of cugeo-code-review - its deep paths, reference, checks, commands and failure examples. Load together with cugeo-code-review when reviewing or receiving findings on a change to cugeo-geometry.
---

# cuGeo geometry code review

This skill extends [cugeo-code-review](../../../../.agents/skills/cugeo-code-review/SKILL.md),
whose method, checklist, severities and findings format apply unchanged. It
adds what a review of cugeo-geometry checks and runs. Paths are relative to
`cugeo-geometry/`. Apply
[cugeo-geometry-gpu-engineering](../cugeo-geometry-gpu-engineering/SKILL.md)
to device code.

## Deep-path and standard examples

- **Engine contracts:** the public headers and export maps
  (`backends/cuda/include/`, `crates/execution-c/include/`,
  `backends/cudf/include/spatial_cudf/api.h`,
  `backends/*/cmake/*exports.map`); struct and function-pointer mirrors
  (`crates/execution/src/data/c_abi/`,
  `src/native_grouped_request/symbols.rs`, `src/native_projection_request.rs`,
  `backends/cuda/bindings/rust/src/raw.rs`) and the generator the
  builds run to derive them (`tools/abi_*.py`, `tools/abi_build.rs`,
  `tools/status_classes.py`); the contracts
  (`backends/cuda/contracts/`, `backends/cudf/contracts/`).
- **Wrong results:** kernels that decide or compute results, such as
  predicates and joins
  (`backends/cuda/src/device/region_intersects.cu`,
  `point_dwithin_join.cu`) and aggregation
  (`backends/cudf/src/stage_plan/stage_aggregate.cpp`); Rust Select
  and admission (`crates/execution/src/planning/physical/select/`,
  `src/fragment/`);
  spatial-cudf admission and stage execution, such as the semi or anti row
  selection in `backends/cudf/src/stage_plan/stage_equi_join.cpp`; the
  binder's name resolution (`crates/plan/src/binder/`); the admission
  oracle (`crates/cases/tests/cases/stage_admission_oracle.rs`).
- **Gate decision:** `tools/run_all_suites.sh`, `tools/tiers.py`, the
  SpatialBench grader's `gate_failure` and `report(gate=True)` in
  `tools/spatialbench_generalization/run.py`, the `preflight` and `check`
  decisions of `tools/test_membership.py`,
  the reference pin `tests/fixtures/reference-environment.json`, and
  `TestTiers.cmake` and `ComputeSanitizer.cmake`.
- **Standard:** the device pool and its routing
  (`backends/cudf/src/device_memory_pool.cpp`,
  `device_memory_router.cpp`), stage-scoped allocation
  (`backends/cuda/src/device/workspace_scope.h`), test kernels under
  `backends/cuda/tests/`, `SCUDF_QUERY_PROFILE` timing, and device
  code moved without a behavior change.

## Commands

- **Reference answers:** stored oracle files that
  [tools/AGENTS.md](../../../tools/AGENTS.md) "Stored oracle values" describes.
  No reviewer runs PostgreSQL or PostGIS.
- **GPU:** run each GPU command under `tools/gpu_run`; the runners call it
  themselves.
- **Structure:** `tools/engine_layers.py` and
  `tools/adapter_layers.py --root <component>` when engine or adapter files
  moved.

## What to check

- **Every line of code is a line of maintenance.**
  ([AGENTS.md](../../../../AGENTS.md#architecture-rules), "Keep it simple")

### Correctness against PostgreSQL and PostGIS

- Boundaries include touching, distance equal to the radius and ties under
  `LIMIT`; errors carry their SQLSTATE.
- Delivery modes: resident, streamed, partitioned, fused and forced generic,
  whole and chunked.
- The contracts that document a difference are `contracts/` and the stage
  contracts. A topology difference is a defect by
  cugeo-geometry-gpu-engineering "Bits where cheap or required".
- Failure: a LATERAL kNN returns 3 rows where PostGIS returns 5, because
  targets whose distance overflows to NULL drop out of the fill count.

### Meaning and refusals

- SQL PostgreSQL accepts is never refused as `InvalidName` or `TypeMismatch`;
  a capability gap is `Unsupported` or `UnadmittedType`.
- The deciding layers are the binder, Select, native admission and the
  adapter. Callers read `RejectionLayer`, `RefusalClass`, `scudf_status` and
  `cudf_interop::classify`.
- Failure: an invalid date literal reaches Python as `resource_limit`, so the
  caller retries smaller instead of fixing the value.

### Architecture and ownership

- Meaning goes in `spatial-plan`, never capability; routing goes through
  Select; spatial computation goes in `spatial-cuda`; relational work stays
  with the host engine.
- Dispatch reads canonical types, lineage and row domains
  ([AGENTS.md](../../../../AGENTS.md#architecture-rules) "Dispatch on
  meaning").
- Row identity: a relational transform keeps its row domain, maps to it, or
  creates one. Geometry facts sit on a column or expression; streaming,
  materialization and partitioning sit on a relation.

### Duplication and reuse

- In device code, start from the canonical implementations
  cugeo-geometry-gpu-engineering names, such as the `segments::` primitives,
  `segments::Readback`, `RingFacts` and the named L0 predicates. A new
  strategy shows its equal answers as that skill's "Strategy equality" says.
- Shared owners include `cudf-interop` for cuDF-to-SDK plumbing and
  `spatial_plan::functions` for shared signatures.
- Failure: a third copy of the native status table in the Python binding
  drifts when `api.h` gains a status, and Python reports the wrong class.

### Interfaces

- Failure: compile returns `INVALID_ARGUMENT` on a wrong diagnostic size and
  leaves `*output` stale, so a caller releases a handle it never received.

### Admission consistency

- Rust Select and spatial-cudf CPU admission change together; a new shape has
  a composition in `stage_admission_oracle/compositions.rs` (spatial-cases).
- Every new exception in `stage_admission_oracle.rs` (`NEEDLESS_RESIDENCY`,
  `PINNED_REFUSALS`) has a stated reason, and the oracle's floors still fail
  when the new coverage stops planning.
- Failure: native admits Point × Point topology while Rust's family solver
  still refuses it, so declared Point inputs fail in lowering.

### Performance

- Per-row host reads include `get_element` and `.value(stream)` inside a
  loop. The budget is cugeo-geometry-gpu-engineering "Batched readback" and
  "Control on the device"; measurements follow its "Measuring".
- A new tier-2 timeout is a finding.

### Device code

- The sanitizer run follows spatial-cuda "Validation gate".
- Failure: a failure after the result's geometry is charged unwinds into a
  destructor that calls `std::terminate`, and the host process aborts.

### Toolchain

- Code builds against stock libcudf where the component promises it.

## Findings example

For a change that adds `SqlCode::DatetimeValueOutOfRange =>
Some(Self::ResourceLimit)` to `RefusalClass::of_sql_code`:

> **Major**, `cugeo-geometry/crates/execution/src/file_query.rs:448`
> (`RefusalClass::of_sql_code`): the frontend's value-domain errors become
> retryable resource refusals.
>
> - Breaks: the reference behavior that PostgreSQL rejects an out-of-range
>   date with SQLSTATE 22008, a value-domain error, and the refusal-class
>   contract that a value-domain error is never retryable.
> - Failure: `SELECT DATE '2024-02-30' FROM v` returns
>   `refusal_class="resource_limit"`; PostgreSQL raises SQLSTATE 22008, an
>   error the caller fixes rather than retries.
> - Fix: leave `DatetimeValueOutOfRange` unclassified, and add the query to the
>   classification test.
> - **Ran:** the query through `cugeo.geometry.sql` on the branch.
