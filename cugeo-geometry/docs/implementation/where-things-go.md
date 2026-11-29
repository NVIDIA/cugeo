<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Where things go

The project's [AGENTS.md](../../AGENTS.md#map) names the component that owns a
piece of code. Each section below covers one component of that map and names,
for each kind of code, the file or directory a new piece joins and what
belongs there.

Suppose a spatial-cudf live test needs an application's device allocator. The
[cugeo-geometry-cudf](#cugeo-geometry-cudf) section lists the live stage harness under test
helpers, and `backends/cudf/tests/live_stage_context.hpp` already
holds `ApplicationAllocator`. The test includes that header; it does not copy
the allocator. The same lookup applies to every kind of code:

1. Find the component, then the row for the kind of code you are adding:
   production code, public headers and ABI mirrors, test helpers and fakes,
   fault seams and interposers, fixtures and their generators, oracles, or
   tools.
2. Extend the file or directory the row names. A helper that two components
   need has one copy: cuDF-to-SDK plumbing that two adapters share lives in
   [cudf-interop](#cudf-interop), and an adapter extends it there instead of
   adding its own.
3. When no row fits, add the file beside the closest row and update this page
   in the same change.

Rust integration tests follow it too. Each crate's tests directory holds a few
test binaries, one per surface, each a directory whose main file declares the
binary's test files as modules, such as `crates/execution/tests/live/`.
A new test file joins the binary of its surface as a module. A helper that
several modules of one binary use, such as those of
`crates/execution/tests/support/`, is declared once in that main file by
`#[path]` and imported with `use crate::<helper>`. A test file is a binary of
its own only when it needs its own process: it loads a library into the
process's global scope (`crates/execution/tests/conflicting_library.rs`),
reruns its binary under a substituted CUDA driver
(`crates/execution/tests/native_grouped_request_symbols.rs`), or a
ctest entry runs it with its own failure-injection environment
(`crates/execution/tests/cugeo_geometry_cudf_native_parity/`).

Native test support follows the same rule. A helper lives in the lowest
component that every test using it already depends on, in the support
directory of that component's tests. Each helper family has one self-test
beside it, which fails when the helper stops holding, refusing or counting as
its callers rely on:

- Stream gates, fault-seam lookups, the SDK lease fake, the SDK setup
  helpers and the pair digest need only the CUDA runtime and the SDK, so they live in
  `backends/cuda/tests/support/`.
  An SDK built with `BUILD_TESTING` installs them as the package component
  `test_support`, and the tests of cudf-interop and spatial-cudf link
  `cugeo::geometry_cuda_test_support` from that installed SDK, as they link the SDK
  itself. Self-tests: `backends/cuda/tests/support/stream_gate_test.cpp`
  for `StreamGate`, `backends/cuda/tests/support/interposer_test.cpp`
  for `next_symbol`, `seam_symbol` and `called_from_sdk`,
  `backends/cuda/tests/support/driver_symbol_test.cpp` for
  `driver_symbol`, and `backends/cuda/tests/support/lease_test.cpp`
  for `FakeLeases`, the provider-side lease fake of a fake provider table,
  and `OwnedLease`, the guard that releases a lease the SDK published.
  `backends/cuda/tests/support/sdk_test.cpp` tests the SDK setup
  helpers of
  `backends/cuda/tests/support/cugeo_geometry_cuda_test_support/sdk.hpp`:
  the device allocation `Device`, a context's accounting `memory` and the
  shared context `options`.
  `backends/cuda/tests/support/pair_digest_test.cpp` tests
  `pair_digest`, the FNV-1a hash a test prints so that two builds' pairs can
  be compared.
  Provider tables are private to spatial-cuda
  (`backends/cuda/src/providers/provider.h`), so only spatial-cuda's
  own tests can wire `FakeLeases`. An interposer whose effect a passing test
  cannot observe proves its load with a proof file, which
  `backends/cuda/cmake/RunLateH2d.cmake` checks for the late-write
  library. The installed `test_support` carries that library's source and
  `spatial_cuda_late_h2d_test` as well, which builds the library in the tree
  that runs it, so the adapters' tests register late-write runs as the SDK's
  own tests do.
- Fakes and resources built on cuDF or RMM live in
  `backends/cudf-interop/tests/support/`. cudf-interop's tests link them
  through `cugeo::cudf_interop_test_support`; spatial-cudf compiles the same
  headers from the source tree, as it does cudf-interop's headers. Self-tests:
  `backends/cudf-interop/tests/support/lifecycle_fakes_test.cpp` for the
  lifecycle fakes and
  `backends/cudf-interop/tests/support/counting_resource_test.cpp` for
  `CountingResource`. `backends/cudf-interop/tests/support/LateH2dCudf.cmake`
  builds `backends/cudf-interop/tests/support/late_h2d_cudf.cpp`, which hands
  the copies libcudf makes through its exported copy functions to the
  late-write library: libcudf links its CUDA runtime statically, so no preload
  sees them otherwise. Self-test:
  `backends/cudf-interop/tests/support/late_h2d_cudf_test.cpp`.
- A helper that one component's tests use stays in that component, such as
  spatial-cudf's `backends/cudf/tests/support/failing_resource.hpp`,
  whose self-test is
  `backends/cudf/tests/support/failing_resource_test.cpp`. The
  self-tests of its other helpers run first inside the test executable of a
  caller that already builds against what the helper needs, sharing the
  checks of `backends/cudf/tests/support/self_test.hpp`:
  `backends/cudf/tests/support/expect_status_test.cpp` in
  `spatial_cudf_arrow_schema_metadata_test`,
  `backends/cudf/tests/support/fake_driver_test.cpp` in
  `spatial_cudf_native_lifecycle_test`, and
  `backends/cudf/tests/support/host_io_test.cpp` and
  `backends/cudf/tests/support/native_test_context_test.cpp` in
  `spatial_cudf_live_stage_route_test`. When a
  second component's tests need it, the helper moves to the component both
  depend on, in a change that only moves code.

Paths are relative to the project root. A row reading "none" says where
that kind of code goes instead. The test
`tests/documentation/test_where_things_go.py` fails when a path
on this page no longer exists, when a component of the Map in `AGENTS.md` has no
section, or when a component's AGENTS.md does not link its section.

## cugeo-geometry-plan

Root: `crates/plan`. Guide: [AGENTS.md](../../crates/plan/AGENTS.md).

| Kind | Path | What belongs there |
| --- | --- | --- |
| Production code | `crates/plan/src/catalog.rs` | Operations and their meaning, types, NULL and empty behavior |
| Production code | `crates/plan/src/binder/` | Binding, one file per concern; implementation requirements in `requirements.rs` |
| Production code | `crates/plan/src/normalize/` | Normalize rewrites, one rule per file |
| Production code | `crates/plan/src/functions.rs`, `crates/plan/src/arithmetic.rs` | Overloads and result types shared with frontends |
| Production code | `crates/plan/src/input_requirements.rs` | Pure per-Read scan fields, direct-Binary WKB decode targets and result-published raw retention |
| Production code | `crates/plan/src/diagnostic.rs` | `DiagnosticCode` and typed diagnostic subjects |
| Public headers and ABI mirrors | `crates/plan/src/lib.rs` | The public Rust surface: `bind`, `restore`, re-exports |
| Public headers and ABI mirrors | `crates/plan/src/dto.rs`, `crates/plan/src/wire.rs` | Untrusted wire and cache formats that pass through `bind` or `restore` |
| Test helpers and fakes | `crates/plan/tests/common/mod.rs` | The test interpreter, shared with the examples through `#[path]` |
| Fault seams and interposers | none | Binding is pure; tests feed hostile declarations to `bind` and `restore` |
| Fixtures and generators | `crates/plan/tests/fixtures/` | Published plan views, regenerated by `crates/plan/examples/explain.rs` |
| Fixtures and generators | `crates/plan/tests/fixtures/spatial-plan-support.json` | The support matrix, regenerated by the same example |
| Fixtures and generators | `crates/plan/tests/fixtures/srid-authority-catalog/` | Every pinned `spatial_ref_sys` authority row and its manifest, from `tools/srid_catalog_fixture.py` |
| Fixtures and generators | `crates/plan/tests/fixtures/transform-srid-oracle/` | Independent pinned Transform resolver, stored-label and overload observations |
| Oracles | `crates/plan/tests/common/mod.rs` | The interpreter over a frozen PostGIS predicate table |
| Oracles | `crates/plan/tests/support/payload.rs` | The Value-based payload-budget oracle, shared through `#[path]` by spatial-plan unit and plan tests and spatial-sql frontend tests |
| Tools | `crates/plan/examples/` | `explain` (generator) and `qualify` (binder qualification) |

## cugeo-geometry-sql

Root: `crates/sql`. Guide: [AGENTS.md](../../crates/sql/AGENTS.md).

| Kind | Path | What belongs there |
| --- | --- | --- |
| Production code | `crates/sql/src/frontend/` | Parse analysis, in the module that owns the construct: `relations/`, `scalar/`, `windows/`, `literals/` |
| Production code | `crates/sql/src/frontend.rs` | SQL compilation and result typmods bound to the graph/catalog pair |
| Production code | `crates/sql/src/limits.rs` | Lexical, AST and expansion budgets |
| Production code | `crates/sql/src/reference.rs` | The PostgreSQL emitter for differential tests (feature `reference`) |
| Production code | `crates/sql/src/reference_catalog.rs` | PostgreSQL overload resolution over the embedded reference inventory |
| Production code | `crates/sql/src/support.rs` | The SQL support matrix |
| Public headers and ABI mirrors | `crates/sql/src/lib.rs`, `crates/sql/src/catalog.rs` | `SqlCode`, `SqlDiagnostic` and the `SqlCatalog` contract adapters fill |
| Test helpers and fakes | `crates/sql/examples/common/mod.rs` | The shared test catalog, included by tests through `#[path]` |
| Test helpers and fakes | `crates/sql/tests/support/reference_probes.rs` | The reference catalog's probe outcomes, read from its manifest's shards; included by tests through `#[path]` |
| Fault seams and interposers | none | Hostile input goes through `compile`; the mutation loop is in `crates/sql/tests/frontend/acceptance.rs` |
| Fixtures and generators | `crates/sql/tests/fixtures/output-names/` | PostgreSQL output-name verdicts |
| Fixtures and generators | `crates/sql/tests/fixtures/literal-input/` | PostgreSQL verdicts on integer, float8, numeric and Boolean constant text |
| Fixtures and generators | `crates/sql/tests/fixtures/default-names/` | PostgreSQL default column names |
| Fixtures and generators | `crates/sql/tests/fixtures/aggregate-precedence/` | Pinned PostgreSQL aggregate diagnostic query corpus, capture and derived cases |
| Fixtures and generators | `crates/sql/tests/fixtures/reference-catalog/` | The pinned reference's function, operator, cast and type inventory the frontend resolves overloads against, and the probe resolutions that test it |
| Fixtures and generators | `crates/sql/tests/fixtures/spatial-sql-support.json` | The support matrix, from `crates/sql/examples/sql_frontend.rs` |
| Oracles | `crates/sql/src/reference.rs` | Emits PostgreSQL SQL from a verified graph |
| Tools | `crates/sql/examples/sql_frontend.rs` | The support-matrix generator |

## cugeo-geometry-execution

Root: `crates/execution`. Guide: [AGENTS.md](../../crates/execution/AGENTS.md).

| Kind | Path | What belongs there |
| --- | --- | --- |
| Production code | `crates/execution/src/planning/physical/select/` | Select: one matcher or family rule per file; `mod.rs` owns the vocabulary claim and stage partition |
| Production code | `crates/execution/src/planning/` | Metadata-only lowering, capability contracts and the seal |
| Production code | `crates/execution/src/dataframe/` | Owned deferred source/read/project intent, scoped columns and pure builder/binder compilation |
| Production code | `crates/execution/src/file_query/plan.rs` | Derive shared logical requirements, union physical source needs and bind sources in canonical Read order |
| Production code | `crates/execution/src/file_query/` | Request orchestration: attempts, replanning, partitions |
| Production code | `crates/execution/src/native_grouped_request/` | Native image loading, symbols, build identity, handle ownership |
| Production code | `crates/execution/src/fragment.rs`, `crates/execution/src/fragment/` | Typed fragments for external engines and their refusal classes |
| Production code | `crates/execution/src/query_cli/` | `sx-query`, the only code that sets process defaults |
| Public headers and ABI mirrors | `crates/execution/src/data/c_abi/` | The Rust mirror of `backends/cudf/include/cugeo/geometry/cudf/api.h` |
| Public headers and ABI mirrors | `crates/execution/src/lib.rs` | The crate's public surface |
| Test helpers and fakes | `crates/execution/tests/support/` | One helper per concern: failure codes, Select profile events, the caller device pool, PostgreSQL errors, SpatialBench result readers, and the native parity binary's C ABI mirror (`cugeo_geometry_cudf_abi.rs`), `NativeApi` (`native_api.rs`), CUDA driver calls (`cuda_driver.rs`), status helpers (`parity_support.rs`) and fixtures (`parity_fixtures.rs`) |
| Test helpers and fakes | `crates/execution/tests/file_query_adapter/fake_runtime.rs` | `FakeRuntime`, the `FileQueryRuntime` double for GPU-free adapter tests |
| Fault seams and interposers | `crates/execution/tests/file_query_adapter/fake_runtime.rs` | Injected native statuses, refused decodes and corrupted loads |
| Fault seams and interposers | `backends/cudf/tests/test_support.h` | Native failure injection that `crates/execution/tests/cugeo_geometry_cudf_native_parity/main.rs` reaches through the test DSO |
| Fixtures and generators | `crates/execution/tests/fixtures/` | One directory per fixture. A new one has a `manifest.json` naming its generator, `tools/*_file_fixture.py`; older ones, such as the `spatialbench-*` and `geoparquet-*` directories, have none |
| Fixtures and generators | `crates/execution/tests/fixtures/postgis-copy-capture/` | Stored PostgreSQL COPY-binary captures, row descriptions and PostGIS answers of the PostgreSQL connector. Its CPU tests are `tests/planning/postgis_capture.rs`, which also checks the files, hashes and cases, and `tests/qualification/test_postgis_copy_capture_manifest.py`, which checks the reference identity; its device tests are `tests/live/postgis_capture_live.rs` (`postgis` feature); both read it through `tests/support/postgis_capture.rs` |
| Fixtures and generators | `crates/execution/tests/fixtures/postgis-query-corpus.json` | The query shapes of the long-term PostGIS semantic catalog; it holds no expected values |
| Oracles | `tools/*_file_fixture.py` | Expected rows each generator records from the reference its fixture's `manifest.json` names |
| Tools | `crates/execution/src/bin/query.rs` | The query CLI that live tests drive |
| Tools | `crates/execution/examples/` | The schema discovery and typed-plan examples |

## cugeo-geometry-python

Root: `crates/python`. Guide: [AGENTS.md](../../crates/execution/AGENTS.md#python).

| Kind | Path | What belongs there |
| --- | --- | --- |
| Production code | `crates/python/src/` | Marshalling only: queries, capsules and the caller memory resource; no logic |
| Public headers and ABI mirrors | `crates/python/src/lib.rs` | The `cugeo.geometry._rust` module surface |
| Test helpers and fakes | none | Tests drive the extension through `cugeo.geometry` in `tests/test_cugeo.py` |
| Fault seams and interposers | none | A caller resource supplied in Python is the boundary tests vary |
| Fixtures and generators | none | `tests/test_cugeo.py` reads fixtures of `crates/execution/tests/fixtures/` |
| Oracles | none | Expected rows come from the spatial-execution fixtures |
| Tools | none | Built by the Python package build |

## cugeo-geometry-execution-c

Root: `crates/execution-c`. Guide: [AGENTS.md](../../crates/execution/AGENTS.md#c-binding).

| Kind | Path | What belongs there |
| --- | --- | --- |
| Production code | `crates/execution-c/src/` | Request decoding and ABI-misuse reporting; no planning logic |
| Public headers and ABI mirrors | `crates/execution-c/include/cugeo/geometry/` | `fragment.h` and `function.h`, standard headers only |
| Public headers and ABI mirrors | `crates/execution-c/tests/layout.rs` | Layout pins of every `#[repr(C)]` struct, generated at build time |
| Public headers and ABI mirrors | `crates/execution-c/tests/c-consumer/` | A C consumer that compiles and links against the headers |
| Test helpers and fakes | none | Tests call the C entry points directly |
| Fault seams and interposers | none | ABI misuse is constructed in `crates/execution-c/tests/abi.rs` |
| Fixtures and generators | none | No checked-in data |
| Oracles | `crates/execution-c/tests/abi.rs` | Fragment plans compared with the SQL frontend's plans of the same query |
| Tools | `crates/execution-c/cmake/headers.cmake` | The header-only CMake target engines compile against |

## cugeo-geometry-cases

Root: `crates/cases`. Guide: [AGENTS.md](../../crates/cases/AGENTS.md).

| Kind | Path | What belongs there |
| --- | --- | --- |
| Production code | none | A test-only crate |
| Public headers and ABI mirrors | none | No public surface |
| Test helpers and fakes | `crates/cases/src/lib.rs` | `native_admission`, `assert_native_admits`, `input_choices`, `native_table_preflight`; `switch`, the one environment read, and `write_then_fail` |
| Fault seams and interposers | none | Admission runs on the CPU; probes are SQL inputs |
| Fixtures and generators | `crates/cases/tests/fixtures/` | Plan pins and admission probes; regeneration commands are in `crates/cases/README.md` |
| Fixtures and generators | `crates/cases/tests/program_identity.tsv`, `crates/cases/tests/planner_rejections.tsv` | Program and refusal pins |
| Oracles | `crates/cases/native/stage_admission.cpp` | spatial-cudf's native admission, compiled from `backends/cudf/cmake/cpu-admission-sources.txt` |
| Oracles | `crates/cases/native/table_preflight.cpp` | spatial-cudf's table descriptor preflight, compiled from the same list |
| Oracles | `crates/cases/tests/cases/table_preflight_parity.rs` | New table descriptor cases for the Rust-versus-native cross-check |
| Oracles | `crates/cases/tests/cases/stage_admission_oracle/compositions.rs` | New compositions for the Rust-versus-native cross-check |
| Tools | `crates/cases/build.rs` | Compiles the native admission oracle |

## cugeo-geometry-cuda

Root: `backends/cuda`. Guide: [AGENTS.md](../../backends/cuda/AGENTS.md).

| Kind | Path | What belongs there |
| --- | --- | --- |
| Production code | `backends/cuda/engine-layers.toml` | The layer of every geometry-engine file; a new engine file gets its row |
| Production code | `backends/cuda/architecture.md` | Geometry-engine layers, file map, include edges and internal contracts |
| Production code | `backends/cuda/src/device/`, `backends/cuda/src/geometry/`, `backends/cuda/src/index/` | Kernels, device passes, numerics and indexes |
| Production code | `backends/cuda/src/index/selection.h` | The one choice of which index answers a query; its [README](../../backends/cuda/src/index/README.md) states the design rule |
| Production code | `backends/cuda/src/io/`, `backends/cuda/src/preparation/`, `backends/cuda/src/fragments/` | Decode, import and export; prepared inputs; query fragments |
| Production code | `backends/cuda/src/primitives/` | The CCCL bridge |
| Production code | `backends/cuda/src/providers/` | Validation, sequencing and publication; no geometry |
| Production code | `backends/cuda/src/api/` | The `extern "C"` boundary |
| Production code | `backends/cuda/contracts/` | One contract per operation family, written before its kernels |
| Public headers and ABI mirrors | `backends/cuda/include/cugeo/geometry/cuda/` | `api.h` (plain C), `cuda_interop.h` with `cuda_interop/`, `api.hpp` |
| Public headers and ABI mirrors | `backends/cuda/cmake/exports.map`, `backends/cuda/cmake/abi_probe.c`, `backends/cuda/tests/sdk/abi_contracts.c` | Exported symbols and ABI asserts |
| Public headers and ABI mirrors | `backends/cuda/bindings/rust/` | The Rust binding and its layout test |
| Test helpers and fakes | `backends/cuda/tests/sdk/*_fixture.hpp` | Per-operation SDK fixtures |
| Test helpers and fakes | `backends/cuda/tests/sdk/host_allocator.hpp` | A host's device allocator with a byte budget |
| Test helpers and fakes | `backends/cuda/tests/sdk/geometry_spans.hpp` | The span walk of a `scuda_geometry_desc`, its fill shape and the span-copying fill of the SDK tests that borrow and fill geometry storage |
| Test helpers and fakes | `backends/cuda/tests/geometry/generated_rows.hpp`, `backends/cuda/tests/geometry/ring_corpus.hpp` | Generated rows and ring corpora |
| Test helpers and fakes | `backends/cuda/tests/geometry/unary_union_fixture.hpp` | Typed retained scalar-union observations and host comparisons |
| Test helpers and fakes | `backends/cuda/tests/geometry/unary_union_rows.hpp` | Per-row unary-union rows as decoded or WKB-stored geometry, output rows read through a storage lease, and the check of a row against its retained observation |
| Test helpers and fakes | `backends/cuda/tests/support/` | `StreamGate`, the seam lookups `next_symbol`, `seam_symbol`, `driver_symbol` and `called_from_sdk`, the lease fake `FakeLeases` with its guard `OwnedLease` (`cugeo_geometry_cuda_test_support/lease.hpp`), the SDK setup helpers `Device`, `memory` and `options` (`cugeo_geometry_cuda_test_support/sdk.hpp`), and `pair_digest` (`cugeo_geometry_cuda_test_support/pair_digest.hpp`), shared with the native tests of spatial-cuda, cudf-interop and spatial-cudf through `cugeo::geometry_cuda_test_support` (`cmake/TestSupportTargets.cmake`); the Rust tests keep their gate in `backends/cuda/bindings/rust/tests/support/cuda.rs` |
| Fault seams and interposers | `backends/cuda/tests/allocation/faults.cpp`, `backends/cuda/tests/allocation/host_fault.cpp` | Package-only allocation failures |
| Fault seams and interposers | `backends/cuda/tests/sdk/host_allocator_preload.cpp` | `LD_PRELOAD` interposer that attaches the test allocator to every context |
| Fault seams and interposers | `backends/cuda/tests/sdk/fence_faults.cpp`, `backends/cuda/tests/metadata/native_fence.hpp` | Fence failure injection; `native_fence.hpp` binds it to a private runtime executable (`spatial_cuda_private_fence_runtime` in `backends/cuda/cmake/MetadataTargets.cmake`) and holds its `Fault` and `Join` guards |
| Fault seams and interposers | `backends/cuda/tests/sdk/runtime_faults.cpp`, `backends/cuda/tests/sdk/cuda_status_faults.cpp` | CUDA runtime failures forced on the SDK's own calls; the seam reports whether a failure fired, and the test asserts it. Installed with `test_support` as source with `spatial_cuda_runtime_faults_test` (`backends/cuda/cmake/RuntimeFaults.cmake`), which builds the library in the tree that runs it |
| Fault seams and interposers | `backends/cuda/tests/io/stream_wait_faults.cpp` | The SDK's stream waits on one armed event dropped; the seam counts the dropped waits, and the test asserts the count and that it observed the violation |
| Fault seams and interposers | `backends/cuda/tests/io/late_h2d_copies.cpp`, `backends/cuda/cmake/RunLateH2d.cmake`, `backends/cuda/cmake/LateH2dTests.cmake` | The late host-to-device write guard; its proof file is the pattern for a seam whose effect a passing test cannot observe. Installed with `test_support` as source with `spatial_cuda_late_h2d_test`, which builds the library in the tree that runs it; `scuda_test_late_h2d_forward` delays the copies a forwarding shim hands it |
| Fixtures and generators | `backends/cuda/tests/geometry/fixtures/` | PostGIS oracle tables, from `tools/geometry_*_oracle.py`; SpatialBench Q9 SF1 pairs in `spatialbench-q9-sf1.tsv`, from `tools/generate_cugeo_geometry_cuda_q9_overlay_fixture.py` |
| Fixtures and generators | `backends/cuda/tests/geometry/fixtures/unary-union-cases.hpp` | Native observations from `tools/geometry_unary_union_fixture.py` |
| Fixtures and generators | `backends/cuda/tests/device/fixtures/` | Independent numerical fixtures for CUDA device tests, with each generator beside its data |
| Fixtures and generators | `backends/cuda/tests/validity/` | Frozen PostGIS answers and region-rule results |
| Fixtures and generators | `backends/cuda/tests/classification/`, `backends/cuda/tests/fragments/` | Frozen PostGIS answers and their receipts |
| Oracles | `tools/geometry_*_oracle.py` | Expected values from the pinned PostGIS |
| Oracles | `backends/cuda/tests/geometry/*_reference.cuh`, `*_reference.hpp` | Independent sequential references for engine operations; `exact_distance_reference.hpp` decides pair distances and their zero, membership and intersection on exact rationals |
| Tools | `tools/engine_layers.py` | The layer check |
| Tools | `backends/cuda/cmake/` | Test registration: `spatial_cuda_add_test` (`cmake/TestRegistration.cmake`) builds each test or example executable and registers its ctest entries. One `<Area>Targets.cmake` per area, except that the SDK's and the index's tests and examples register one file per test executable (`tests/sdk/*.cmake`, `tests/sdk/examples/*.cmake`, `tests/index/*.cmake`), which `cmake/SdkTargets.cmake` and `cmake/IndexTargets.cmake` include in sorted order |
| Tools | `backends/cuda/benchmarks/` | Benchmarks and their recorded inputs |

## cugeo-geometry-cudf

Root: `backends/cudf`. Guide: [AGENTS.md](../../backends/cudf/AGENTS.md).

| Kind | Path | What belongs there |
| --- | --- | --- |
| Production code | `backends/cudf/src/program_validation.cpp` | Record and program validation, with its siblings |
| Production code | `backends/cudf/src/stage_plan/` | `StagePlan`, stage roles and the stage runtime |
| Production code | `backends/cudf/contracts/` | Stage and shared contracts, with their topic index in `README.md` |
| Production code | `backends/cudf/cmake/cpu-admission-sources.txt` | The list every CPU admission source joins |
| Production code | `backends/cudf/src/` | File sources, memory routing and limits, the API boundary |
| Production code | `backends/cudf/dependencies/source-archives.lock`, `backends/cudf/cmake/SourceArchives.cmake` | Source archives a native build compiles, pinned by URL and SHA-256, and the static libraries built from them; their licenses go in `third_party/` |
| Public headers and ABI mirrors | `backends/cudf/include/cugeo/geometry/cudf/` | `api.h` (C99) and `arrow_c_abi.h` |
| Public headers and ABI mirrors | `backends/cudf/descriptor-tests/` | `arrow_layout_probe.c`; the build generates the `api.h` layout pins with `tools/abi_mirrors.py` |
| Public headers and ABI mirrors | `crates/execution/src/data/c_abi/` | The Rust mirror, generated from `api.h` at build time |
| Test helpers and fakes | `backends/cudf/tests/live_stage_support.hpp` | Entry header of the live stage harness: oracle comparison and per-call fault injection |
| Test helpers and fakes | `backends/cudf/tests/live_stage_context.hpp` | The live context, including `ApplicationAllocator` |
| Test helpers and fakes | `backends/cudf/tests/live_stage_*_support.hpp` | Join, KNN, pair and exact helpers of the harness |
| Test helpers and fakes | `backends/cudf/tests/stage_program_builder.hpp`, `backends/cudf/tests/stage_program_builder_test_support.hpp` | CPU-only stage programs and their accept and reject drivers |
| Test helpers and fakes | `backends/cudf/tests/*_fixture.hpp`, `backends/cudf/tests/program_fixtures.hpp` | Programs and tables for one operation family |
| Test helpers and fakes | `backends/cudf/tests/support/` | Helpers only spatial-cudf tests use: the native test context (`native_test_context.hpp`), the fake CUDA driver (`fake_driver.hpp`), `expect_status`, `write_file` and `download` (`host_io.hpp`), and the failing `std::pmr` resource |
| Fault seams and interposers | `backends/cudf/src/test_support*.cpp` | Test-only exports, listed in `cmake/test-exports.map` and declared in `tests/test_support.h` |
| Fault seams and interposers | `backends/cudf/src/stage_plan/stage_injected_ops.hpp` | Spatial provider calls routed through `StageFaults` |
| Fault seams and interposers | `backends/cudf/tests/live_stage_failing_pool.hpp`, `backends/cudf/tests/current_resource_denial.hpp` | Failing device pools and a denied current resource |
| Fault seams and interposers | `backends/cudf/tests/host_allocator_library.cpp` | A loadable device allocator for `sx-query` |
| Fault seams and interposers | `backends/cudf/tests/sdk_decode_fault.hpp` | SDK decode statuses forced on the file sources |
| Fixtures and generators | `backends/cudf/tests/fixtures/stage_oracle/` | The PostGIS stage oracle: its cases in `oracle_*_cases.py` and `generate.py`, its stored answers in `stage_oracle.inc` |
| Fixtures and generators | `backends/cudf/tests/fixtures/` | One directory per fixture. A new one has its `generate.py`; `libcudf_defect` and `parquet-zero-rows` have none |
| Fixtures and generators | `backends/cudf/tests/identity-fixtures.json` | Identity fixtures, from `tools/generate_cugeo_geometry_cudf_identity_fixtures.py` |
| Oracles | `backends/cudf/tests/fixtures/stage_oracle/stage_oracle.inc` | Expected stage results from the pinned PostGIS, never from cuGeo |
| Tools | `backends/cudf/tests/check_*.py` | Source policy checks: ABI pin coverage, gathers, joins, materialization |
| Tools | `backends/cudf/tools/` | Patch validators and identity and manifest generators |
| Tools | `backends/cudf/cmake/CugeoGeometryCudfTest.cmake` | Test registration: `spatial_cudf_add_test` builds and registers a test executable and `spatial_cudf_add_test_command` registers any other ctest entry; each test's native, runtime and sanitizer entries live in registration files beside its source, such as `backends/cudf/tests/cuda_exhaustion_test.native.cmake`, which the modules in `backends/cudf/cmake/` load |
| Tools | `backends/cudf/tests/run_rust_public_dso_test.py` | Runs the Rust parity tests against the test DSO |
| Tools | `backends/cudf/tests/run_router_coverage_sql_test.py` | Runs live SQL tests on the router coverage image (`tests/support/router_coverage_image.cpp`) and checks its router counts |
| Tools | `backends/cudf/tests/router_coverage_paths.py` | Writes `tests/router_coverage_paths.tsv`, the query paths the merge tier's router coverage entries must reach, from their ctest log |

## cudf-interop

Root: `backends/cudf-interop`. Guide: [AGENTS.md](../../backends/cudf-interop/AGENTS.md).

| Kind | Path | What belongs there |
| --- | --- | --- |
| Production code | `backends/cudf-interop/interop-layers.toml` | The layer of every source; a new source gets its row |
| Production code | `backends/cudf-interop/src/runtime/` | Sessions, resources, streams, identities, lifecycle owners |
| Production code | `backends/cudf-interop/src/interop/` | WKB columns, pair gathers, byte layouts, geometry exports |
| Production code | `backends/cudf-interop/src/interop/cudf_compat.hpp` | libcudf calls whose resource parameters differ across releases |
| Public headers and ABI mirrors | `backends/cudf-interop/include/cugeo/geometry/cudf_interop/` | `contracts/` (engine-free), `runtime/`, `interop/` |
| Test helpers and fakes | `backends/cudf-interop/tests/test_support.hpp` | WKB writers, column builders and readback, independent of the code under test |
| Test helpers and fakes | `backends/cudf-interop/tests/check.hpp` | The assertion and case runner |
| Test helpers and fakes | `backends/cudf-interop/tests/support/` | cuDF- and RMM-level support that adapter tests share: `CountingResource` and the lifecycle fakes |
| Fault seams and interposers | `backends/cudf-interop/tests/support/cugeo_geometry_cudf_interop_test_support/lifecycle_fakes.hpp` | Operation tables with failing cancels and releases, shared with spatial-cudf; `lifecycle_test.cpp` adds failing allocations |
| Fault seams and interposers | `backends/cudf-interop/tests/support/late_h2d_cudf.cpp`, `backends/cudf-interop/tests/support/LateH2dCudf.cmake` | The preload that forwards the copies libcudf makes through its exported copy functions, which its static CUDA runtime hides from other preloads, to the SDK's late host-to-device write guard; shared with spatial-cudf, whose breaker geometry sections run under it |
| Fixtures and generators | none | Tests build their inputs with `test_support.hpp` |
| Oracles | none | Each test derives its expected values from its inputs |
| Tools | `tools/adapter_layers.py` | The layer check, with `--root backends/cudf-interop` |

## cugeo-geometry-velox

Root: `backends/velox`. Guide: [AGENTS.md](../../backends/velox/AGENTS.md).

| Kind | Path | What belongs there |
| --- | --- | --- |
| Production code | `backends/velox/adapter-layers.toml` | The layer of every source; a new source gets its row |
| Production code | `backends/velox/src/exec/` | Operation drivers, one operation per file group, 400-line target |
| Production code | `backends/velox/src/registration/` | Plan nodes, registration and spatial node insertion |
| Production code | `backends/velox/src/interop/`, `backends/velox/src/runtime/`, `backends/velox/src/errors/` | Value adaptation, the engine resource, Velox errors |
| Public headers and ABI mirrors | `backends/velox/include/cugeo/geometry/velox/` | One directory per layer; `contracts/` is plain C |
| Test helpers and fakes | `backends/velox/examples/benchmark_fixture.h` | Matched fixtures with exact counts |
| Test helpers and fakes | `backends/cudf-interop/tests/support/` | Shared cuDF-level support; the examples do not use it yet, and `engine_resource_contract.cpp` holds its own `CountingResource` |
| Fault seams and interposers | none | `backends/velox/examples/refusal_contract.cpp` checks every status mapping without injection |
| Fixtures and generators | `backends/velox/tools/file-fixture.py` | Independent Parquet fixture bytes |
| Oracles | `backends/velox/examples/` | Exact rows and counts from independent oracles in each example |
| Tools | `backends/velox/tools/` | Snapshot preparation, cuDF configuration, benchmarks |
| Tools | `backends/velox/patches/` | Velox and cuDF patches with `manifest.json` |

## metadata

Root: `common/metadata`. Guide: [AGENTS.md](../../common/metadata/AGENTS.md).

| Kind | Path | What belongs there |
| --- | --- | --- |
| Production code | `common/metadata/src/geoparquet.cpp` | GeoParquet and GeoArrow parsing and shared CRS-object interpretation |
| Public headers and ABI mirrors | `common/metadata/include/cugeo/geometry/metadata/geoparquet.h`, `common/metadata/include/cugeo/geometry/metadata/geoarrow.h` | Footer and extension facts, dataset declarations, EPSG codes and stored SRIDs |
| Test helpers and fakes | none | The tests are self-contained |
| Fault seams and interposers | none | Malformed JSON is test input |
| Fixtures and generators | `common/metadata/src/srid_authority_rows.inc`, `common/metadata/src/srid_authority_data/`, `tools/srid_catalog_fixture.py` | One generated catalog array with bounded data fragments; `render-native` owns its complete output set |
| Oracles | `common/metadata/tests/geoparquet.cpp`, `common/metadata/tests/geoarrow.cpp`, `crates/plan/tests/fixtures/srid-authority-catalog/catalog.json` | Footer and extension facts beside their input JSON; stored labels from the independent pinned catalog capture |
| Tools | none | Built and tested with CMake |

## cugeo.geometry (Python)

Root: `python/cugeo/geometry`. Guide:
[AGENTS.md](../../crates/execution/AGENTS.md#python).

| Kind | Path | What belongs there |
| --- | --- | --- |
| Production code | `python/cugeo/geometry/__init__.py`, `python/cugeo/geometry/_build_identity.py` | The Python API and its build-identity types; marshalling only, logic stays in Rust |
| Public headers and ABI mirrors | `python/cugeo/geometry/__init__.py` | Every name the package exports |
| Test helpers and fakes | `tests/test_cugeo.py` | Its CPU and GPU test classes, full-row pilot comparator and stage checks |
| Fault seams and interposers | none | RMM resources run in child processes, as `tests/test_cugeo.py` states |
| Fixtures and generators | `crates/execution/tests/fixtures/` | Shared with the Rust live tests |
| Oracles | `crates/execution/tests/fixtures/` | The PostGIS-generated expected rows |
| Tools | none | Built with the `cugeo.geometry._rust` extension |

## tools

Root: `tools`. Guide: [AGENTS.md](../../tools/AGENTS.md).

| Kind | Path | What belongs there |
| --- | --- | --- |
| Production code | `tools/` | One file per tool; its docstring states its kind (check, runner, generator, evidence writer, hardware probe) |
| Production code | `../tools/` | A tool every cuGeo library uses as it stands: the issue tracker client and the token usage report; the gate runner, test membership, the pre-commit hook and the fail-open lint stay in `tools/` ([guide](../../../tools/AGENTS.md)) |
| Production code | `tools/abi_mirrors.py`, `tools/abi_*.py`, `tools/status_classes.py` | The ABI-mirror generator the builds run: `abi_mirrors.py` is its command line and driver, `abi_build.rs` its Cargo build-script half; the other `abi_*.py` and `status_classes.py` are its modules, each named in its docstring by concern; extend the module that owns the concern |
| Production code | `tools/test_membership.py`, `tools/membership/` | The test-membership check: `test_membership.py` is its command line and its `preflight` and `check` drivers; each module in `membership/` owns the concern its docstring names; extend the module that owns the concern |
| Production code | `tools/fail_open.py` | The fail-open lint the pre-commit hook runs |
| Production code | `tools/python_floor.py` | The check that the project's tracked Python parses on its declared floor |
| Production code | `tools/upstream_names.py` | The lint of reference-engine internal names in every library's tracked text outside stored oracle data, which the test-membership preflight runs |
| Production code | `tools/tracker_references.py` | The lint of tracker links and bare `#IID` references in every library's tracked files, which the test-membership preflight runs |
| Production code | `tools/spatialbench_generalization/` | The SpatialBench case table and its runner |
| Production code | `tools/engine_layers.py` | Shared layer, include and line-count helpers; extend them |
| Production code | `tools/pre_commit.py`, `tools/pre_commit_checks/` | The pre-commit hook's driver and its checks, one module per check that the driver discovers. A new check is a new module, never a list in the driver or the hook; its selection test goes in its tool's test with `tests/qualification/pre_commit_selection.py` |
| Production code | `tools/pilot_workflow_status.py` | Report the public pilot methods through their shared execution and comparison owner in `tests/test_cugeo.py` |
| Production code | `tools/pilot_workflow_timing.py` | Time each pilot workflow, step by step and end to end, in cuGeo, SedonaDB, DuckDB Spatial and GeoPandas on seeded inputs, timing only results that match the full stored PostGIS answers produced outside the repository; it runs no PostGIS. Its gate test is `tests/qualification/test_pilot_workflow_timing.py` |
| Production code | `tools/pilot_workflow_dataframes.py` | The GeoPandas implementations of the pilot workflows' complete forms that `tools/pilot_workflow_timing.py` runs in its `pilot-engines` dependency group |
| Production code | `tools/manifest_cases.py`, `tools/oracle_manifest.py`, `tools/tiers.py` | Shared helpers: manifest comparison, the reference fixture manifest and its offline check, and test tiers |
| Public headers and ABI mirrors | none | Tools publish no interface |
| Test helpers and fakes | none | Each tool's test in `tests/qualification/` holds its own helpers |
| Fault seams and interposers | none | Tool tests drive `main()` on temporary trees |
| Fixtures and generators | `tools/wkb_emptiness_file_fixture.py` | Raw/canonical transport captures, typed outcomes, provenance and occurrence checks in `crates/execution/tests/fixtures/wkb-emptiness/` |
| Fixtures and generators | `tools/*_file_fixture.py`, `tools/geometry_*_oracle.py` | Generators; each docstring names the files it writes |
| Fixtures and generators | `tools/srid_label_fixture.py` | Checks the scalar SRID and WKB answers of pinned PostGIS stored in `tests/fixtures/srid-label/manifest.json` |
| Fixtures and generators | `tools/generate_cugeo_geometry_cuda_q9_overlay_fixture.py` | Generates `backends/cuda/tests/geometry/fixtures/spatialbench-q9-sf1.tsv` |
| Fixtures and generators | `tools/pilot_workflow_inputs.py` | Generates `tests/fixtures/pilot-workflow-inputs/` |
| Fixtures and generators | `tools/pilot_workflow_input_scale.py` | Writes the seven seeded pilot layers at 10K, 100K and 1M parcels from the recipes and the stored repairs, and records their rows and sha256 in `tests/fixtures/pilot-workflow-scaled-inputs.json`; it runs no PostgreSQL |
| Fixtures and generators | `tools/generate_cugeo_geometry_cudf_identity_fixtures.py` | Generates `backends/cudf/tests/identity-fixtures.json` |
| Oracles | `tools/wkb_collection_reader.py` | Offline source-derived ordered geometry, binary serialization and fact checks over the existing collection capture; EWKT and error text are hash-checked diagnostics |
| Tools | `tools/native/` | CUDA SDK package helpers: native test command forms, source inventory and manifests |

## tests

Root: `tests`. Guide: [AGENTS.md](../../tools/AGENTS.md).

| Kind | Path | What belongs there |
| --- | --- | --- |
| Production code | none | Tests only |
| Public headers and ABI mirrors | none | Tests only |
| Test helpers and fakes | `tests/qualification/` | One `test_<tool>.py` per tool, with its own fixture helpers; `pre_commit_selection.py` and `file_fixture_modes.py` hold the assertions several tools' tests share: a pre-commit check's selection, and a file fixture generator's `generate` and `check` modes |
| Test helpers and fakes | `tests/documentation/` | The tests that read this project's documentation as input, which the `python-documentation` suite runs; a documentation-only change gates on that suite alone |
| Fault seams and interposers | none | Drifted environments and temporary trees are built inside each test |
| Fixtures and generators | `tests/fixtures/` | The reference pin and shared corpora |
| Fixtures and generators | `tests/fixtures/pilot-workflow-inputs/` | Planar SRID 0 GeoParquet inputs and `inputs.json`, from `tools/pilot_workflow_inputs.py` |
| Oracles | `tests/fixtures/pilot-workflow-input-repairs/` | Pinned PostGIS `ST_MakeValid` repairs of the seeded zone and exclusion-zone rows at each scale (`repairs.parquet`) and anchor rows, captured outside the repository and sealed by its manifest |
| Fixtures and generators | `tests/membership/` | Skip, unrun-file and negative-control waivers, by hand, each with its reason |
| Oracles | `tests/fixtures/reference-environment.json` | The pinned PostgreSQL, PostGIS, GEOS and PROJ |
| Oracles | `tests/fixtures/srid-label/manifest.json` | Exact scalar SRID, WKB and SQLSTATE answers from pinned PostGIS |
| Fixtures and generators | `tests/fixtures/point-zone-intersects.json` | cuGeo-authored Point and zone intersects cases |
| Oracles | `tests/fixtures/point-zone-intersects.json` | Pinned PostGIS answers of those cases |
| Oracles | `tests/fixtures/numerical-corpus.json`, `tests/fixtures/numerical-extension.json`, `tests/fixtures/profile-bounds.json` | cuGeo-authored single-ring numerical cases with pinned PostGIS validity and intersects answers |
| Tools | `tools/test_membership.py` | The membership check |

## .githooks

Root: `../.githooks`. Guide: [AGENTS.md](../../tools/AGENTS.md#pre-commit-hook).

| Kind | Path | What belongs there |
| --- | --- | --- |
| Production code | `../.githooks/pre-commit` | The hook's shell wrapper: the SPDX header fix of the staged files, then the check-only tool checks and the uv invocation, no list of checks |
| Production code | `../.githooks/bootstrap.py` | The standard-library bootstrap that builds the index snapshot and runs the snapshot's driver |
| Production code | `../.githooks/pre-merge-commit` | Runs `pre-commit` for a merge that commits without conflicts |
| Public headers and ABI mirrors | none | Hooks publish no interface |
| Test helpers and fakes | none | `tests/documentation/test_pre_commit.py` drives the real hooks in temporary repositories |
| Fault seams and interposers | none | The tests set the environment and `PATH` of the hook |
| Fixtures and generators | none | The hooks run generators; they own none |
| Oracles | none | The generators' own check modes decide |
| Tools | `tools/pre_commit.py`, `tools/pre_commit_checks/` | The driver; each check module maps its paths to its check |

## docs

Root: `docs`. Guide: [AGENTS.md](../AGENTS.md).

| Kind | Path | What belongs there |
| --- | --- | --- |
| Production code | `docs/site/` | The documentation site, by Diataxis type |
| Production code | `docs/implementation/` | Library architecture, contract, ADR and baseline documents: what exists. SDK engine architecture and operation contracts live in `backends/cuda/architecture.md` and `backends/cuda/contracts/`. Plans are tracker milestones and issues |
| Public headers and ABI mirrors | none | Documentation only |
| Test helpers and fakes | none | Documentation only |
| Fault seams and interposers | none | Documentation only |
| Fixtures and generators | none | Generated support matrices live with their crate test fixtures |
| Oracles | none | Documentation only |
| Tools | `docs/site/conf.py` | The Sphinx configuration |

## third_party

Root: `third_party`. Guide: [NOTICE](../../NOTICE).

| Kind | Path | What belongs there |
| --- | --- | --- |
| Production code | none | None |
| Public headers and ABI mirrors | none | None |
| Test helpers and fakes | none | None |
| Fault seams and interposers | none | None |
| Fixtures and generators | none | None |
| Oracles | none | None |
| Tools | none | None |
