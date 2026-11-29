# spatial-execution

`spatial-execution` lowers verified canonical plans to sealed physical programs,
selects stage programs, binds inputs to sources and drives spatial-cudf through
its C ABI. It also compiles typed fragments for embedding engines. See the
[README](README.md) for features, `sx-query` and feature checks, and
[Where things go](../../docs/implementation/where-things-go.md#cugeo-geometry-execution)
for code, tests, fixtures and tools.

## Planning and execution

- Planning is metadata-only: `src/planning/` opens no reader, loads no native
  code and touches no device. Only the lowerer creates a `PhysicalProgram`;
  it has no public constructor or `Deserialize`. Every canonical requirement
  has its own operation and contract, or lowering refuses.
- Derive logical scan and decode requirements through
  `spatial_plan::derive_input_requirements` before source resolution. Keep
  per-Read narrowing and identity while `file_query/plan.rs` unions physical
  needs for the shared source.
- Select owns routing. It returns a stage plan or `NotExecutable` with a
  subject and reason. Rust contracts and identities describe the program;
  native admission decides whether the loaded image can execute it.
- Fused matchers take parameters from operation records or decline with a
  reason. Keep generic composition available and test it with forced-generic
  `Fusion`. Derive join sides from lineage, not input position. Extend shared
  geometry and delivery analysis rather than adding consumer-specific checks.
- Keep declared, derived, observed and assumed geometry evidence distinct
  ([`observed.rs`](src/planning/physical/select/observed.rs)). A declared
  family is a data contract; an observed family still requires checking every
  row. On a refuted observation, the adapter widens the affected column's
  observation and replans without rerunning an equivalent refused plan
  ([`replan.rs`](src/file_query/replan.rs)).
- Keep rejection layers and error kinds explicit. The adapter's
  [attempt logic](src/file_query/attempt.rs) reclaims retained state,
  retries eligible resource exhaustion with smaller partitions when possible,
  and then once with a Read streamed beside its pair-join partner where
  Select planned that fallback.
  Use `FakeRuntime` in `tests/file_query_adapter/` to test replanning, retries,
  release order and partitioning without a GPU.
- All image loaders use the shared
  [build-identity validator](src/native_grouped_request/build_identity.rs).
  Libraries leave the embedding process environment alone; only `sx-query`
  sets process defaults.
- Put native-dependent code behind its feature. Run the
  [feature checks](README.md#check-every-feature-combination) when changing
  feature-gated code or the feature list.

## Generated ABI and tests

Paths and commands below are relative to `cugeo-geometry`.

- `backends/cudf/include/spatial_cudf/api.h` is the source of the
  Rust ABI mirror and layout test, which the crate's build script generates
  with the status and refusal renderings; it reruns when a header or table
  changes. The generator's
  [documentation](../../tools/abi_mirrors.py) lists inputs, outputs, carrier
  types and checks. Initialize descriptor literals with `..ScudfX::new()`.
  The header convention that fields and `arguments[]` elements use an enum's
  carrier is not verified by the generator.
- Mark live tests with an ignore reason naming their requirements. The
  [live-test runner](../../tools/live_tests.py) runs its registered tests;
  `spatial_cudf_native_parity` tests run in spatial-cudf ctests, so register
  each new one in a selector in
  [`run_rust_public_dso_test.py`](../../backends/cudf/tests/run_rust_public_dso_test.py).
- Follow the [fixture and oracle instructions](../../docs/site/writing-tests.md#expected-values).
  The [query corpus](tests/fixtures/postgis-query-corpus.json) lists target
  shapes; inclusion does not claim support.

## Adding a stage implementation

Define the meaning in [spatial-plan](../plan/AGENTS.md) and the
frontend binding in [spatial-sql](../sql/AGENTS.md) as needed. Add the
implementation code and matcher in Select, and the native stage and admission
in [spatial-cudf](../../backends/cudf/AGENTS.md#adding-a-stage-implementation).
Update Select and admission-oracle compositions in
[spatial-cases](../cases/AGENTS.md) and regenerate affected pins. Test
the adapter with `FakeRuntime` and add a live test against a stored PostGIS
fixture.

## Python

`python/cugeo/geometry` is the Python API; `crates/python`
builds its `cugeo.geometry._rust` extension. The extension marshals; reader
detection, option validation and SQL belong in Rust. New readers add no Python
dispatch. Importing `cugeo.geometry` and building table sources must not
initialize CUDA. Test Python API changes in `tests/test_cugeo.py`.
[Where things go](../../docs/implementation/where-things-go.md#cugeogeometry-python)
maps the API and
[extension](../../docs/implementation/where-things-go.md#cugeo-geometry-python).

## C binding

[spatial-execution-c](../execution-c/README.md) builds the static
fragment compilation bridge. Its binding decodes requests and reports ABI
misuse; validation, binding and refusal classification belong to
[`fragment`](src/fragment.rs), while capability and extent decisions belong to
[Select](src/planning/physical/select/fragment.rs). Apply `fragment_extent`
before reading a request array.

Classify common binder and builder causes through `failure` and its generated
mapping, with a test for each new code. `fragment::classify` converts the common
outcome to the C embedding class; a common Error embeds as UnsupportedMeaning. For multiple binder diagnostics, invalid meaning outranks a limit, which
outranks a capability gap. Keep the binding engine-free and its headers
limited to standard and sibling headers; its
[dependency test](../execution-c/tests/dependencies.rs) checks the
boundary.

Change `#[repr(C)]` structs, corresponding headers and engine callers
together; the build generates the layout tests, probes and pins. Map new
structs and constants in `tools/abi_model.py` as the generator requires. Requests carry `struct_size`, not a version field.
[Where things go](../../docs/implementation/where-things-go.md#cugeo-geometry-execution-c)
maps the binding.
