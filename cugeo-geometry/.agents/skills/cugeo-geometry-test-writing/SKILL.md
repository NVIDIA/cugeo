---
name: cugeo-geometry-test-writing
description: cugeo-geometry's extension of cugeo-test-writing - its test surfaces, PostgreSQL/PostGIS oracle, inputs and delivery modes, error codes, membership and tier registration. Load together with cugeo-test-writing before writing, changing, tiering or reviewing a test in cugeo-geometry (cargo, live Rust, Python, spatial-cudf or SDK ctest, tools).
---

# cuGeo geometry test writing

This skill extends [cugeo-test-writing](../../../../.agents/skills/cugeo-test-writing/SKILL.md),
whose checklists apply unchanged; each item below adds cugeo-geometry's part
of the item of the same name. Paths are relative to `cugeo-geometry/`. The
[test-writing guide](../../../docs/site/writing-tests.md) explains each rule
with a before-and-after example from cugeo-geometry's suites; its "after"
forms are marked as in the tree or proposed. Read the section a rule points
to before you apply it for the first time.
[tools/AGENTS.md](../../../tools/AGENTS.md) applies as well.

## Writing checklist

- **Every line of code is a line of maintenance.**
  ([AGENTS.md](../../../../AGENTS.md#architecture-rules), "Keep it simple")
- **Surface.** The surfaces are the local-file query path (`query_cli`,
  `sx-query`, `*_live.rs`), the spatial-cudf C ABI and stage programs, the
  SDK API, and Select and admission in `spatial-cases`. `tests/test_cugeo.py`
  covers the Python API and runs in the merge gate with its GPU classes; put
  GPU tests of SQL behavior across cases and delivery modes in a
  `*_live.rs` module of `crates/execution/tests/live/`. A new Rust
  test file joins its surface's binary as a module
  ([Where things go](../../../docs/implementation/where-things-go.md)).
  [Choosing the surface](../../../docs/site/writing-tests.md#choosing-the-surface).
- **Oracle.** The reference is PostgreSQL/PostGIS, through its stored outputs
  ([rule](../../../../AGENTS.md#correctness)); the build that produced them is
  in `tests/fixtures/reference-environment.json`.
  [Expected values](../../../docs/site/writing-tests.md#expected-values),
  [Unit tests](../../../docs/site/writing-tests.md#unit-tests).
- **Fakes.** Run the real runtime, libcudf and SDK. The exposed boundaries
  include an injected provider failure and an allocator through
  `scudf_allocator`.
  [Real code and fakes](../../../docs/site/writing-tests.md#real-code-and-fakes).
- **Inputs.** Boundaries are touching, on edge, distance equal to the radius,
  and ties under `ORDER BY ... LIMIT`; shapes are degenerate and
  mixed-family. The sizes that switch code paths include page capacity 1 and
  3, split scan chunks, more Points than lanes and Int64 offsets. Delivery
  modes are whole and chunked, fused and forced generic, resident and
  streamed.
  [Inputs](../../../docs/site/writing-tests.md#inputs).
- **Assertions.** [Assertions](../../../docs/site/writing-tests.md#assertions).
- **Determinism.** The tie rule under `ORDER BY ... LIMIT` is `BoundaryTie` in
  `tools/spatialbench_generalization/run.py`. The gate retries once after a
  timeout, and a sanitizer ctest runs once more when compute-sanitizer
  failed to attach to the device.
  [Order, ties and determinism](../../../docs/site/writing-tests.md#order-ties-and-determinism).
- **Lifetimes.** The accounted memory is `used_bytes`; `api.h` states what is
  unspecified.
  [Lifetimes](../../../docs/site/writing-tests.md#lifetimes).
- **Streams.** The event a call waits on is its `sync_event`.
- **Errors.** The codes are `native_status()`, `stage_failure()` with
  `stage()`, `layer()`, `refusal_class()`, `sql_code()`,
  `select_refusal()`; `cugeo.geometry.QueryError` fields; `scudf_status`. Never
  `contains("status 25")`. Reference parity compares the SQLSTATE or message
  the generator recorded from PostgreSQL. Map SQLSTATEs to statuses by the
  [status taxonomy](../../../backends/cudf/AGENTS.md#key-concepts).
  [Errors and refusals](../../../docs/site/writing-tests.md#errors-and-refusals).
- **Documentation.** `tools/docs_examples.py` runs the registered code
  blocks of the site ([Check documentation
  examples](../../../../docs/site/example-validation.md));
  `test_docs_examples.py` and `test_docs_site.py` test that runner and the
  site build. `test_sql_support_page.py` tests the generator of the supported
  SQL page against its matrix.
- **Can fail.** Mutate with
  [`tools/mutate_diff.py`](../../../tools/AGENTS.md#mutation-runs). Register
  ctest entries that may skip with `SKIP_RETURN_CODE 77`. `unittest` cannot
  exit 77, so a Python check that needs a service is a script that
  `tools/run_all_suites.sh` runs as its own suite, never a `skipTest` or
  `skipUnless` in a gate suite. The test-membership log prints a SKIP line
  for each skipped test. A test that may skip needs a reasoned declaration, one file
  `tests/membership/skips/<suite>/<test>.txt`, except a sanitizer entry that skips only
  under the waiver of an external defect its output matched
  (`backends/cuda/cmake/ComputeSanitizer.cmake`); an `#[ignore]`
  cargo test needs one unless a
  live test or ctest runner runs it, and an entry that needs a host tool is
  registered on every host and exits 77 without it. The gate runs every
  test its build lists: adding, renaming, re-tiering or removing a test edits
  no membership file
  ([test membership](../../../tools/AGENTS.md#test-membership)).
  [Tests that can fail](../../../docs/site/writing-tests.md#tests-that-can-fail).
- **Tier.** Every merge-tier ctest entry, sanitizer runs included, runs
  within 60 s on every GPU the tests support, an RTX A4000 or a
  Jetson Thor included: shrink an entry over it (rows,
  grid, repetitions) so it runs the same kernels and branches, or move it
  nightly with a merge representative under 60 s. The merge tier keeps one
  memcheck run per kernel family, and one racecheck run per family with
  shared memory or warp operations of its own; racecheck and synccheck go
  nightly where the kernels have none. Declare another tier with the ctest
  label `tier:nightly` or `tier:on-demand`, `@tiers.tier(...)` from
  `tools/tiers.py`, or a `tier:<tier>` clause in a live test's ignore reason
  ([tools/AGENTS.md](../../../tools/AGENTS.md#test-tiers)).
  Every merge-tier Python unittest test method runs within 60 s as well,
  as the recorded run measures it: shrink it, or move it nightly with a
  merge representative that runs the same code on smaller inputs.
  [Cost and tiers](../../../docs/site/writing-tests.md#cost-and-tiers).
