<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# cugeo-geometry-cudf-interop

`cugeo-geometry-cudf-interop` connects libcudf tables to the cugeo-geometry-cuda SDK. An engine that
keeps its data in cuDF columns uses it to open an SDK session over its own
device memory resource, decode a WKB column into SDK geometry, gather payload
columns for the pairs an SDK cursor returns, and export SDK geometry back to a
WKB column. The data stays on the GPU throughout.

The library depends only on libcudf, RMM, CCCL, the CUDA driver and runtime,
and the installed SDK. It has no dependency on Velox, DuckDB, Sirius,
cugeo-geometry-cudf, GEOS or cuGeo's Rust crates, so any cuDF-based engine can link
it. cugeo-geometry-velox and cugeo-geometry-cudf use it today.

## Example: decode a WKB column

An engine has a cuDF table whose column 0 holds Point WKB, the stream on
which that column was produced, and its device memory resource `mr`, for
example an `rmm::mr::cuda_async_memory_resource`. It describes the resource
once, opens a session, and decodes:

```cpp
#include <cugeo/geometry/cudf_interop/interop/wkb.hpp>
#include <cugeo/geometry/cudf_interop/runtime/identity.hpp>
#include <cugeo/geometry/cudf_interop/runtime/session.hpp>
namespace interop = cugeo::geometry::cudf_interop;

auto resource = interop::describe_resource(mr, stream);  // copies mr; probes pool and managed
auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
std::unique_ptr<interop::spatial_session> session;
const interop::session_options options{.profile = interop::postgis,
    .device_bytes = 64ull << 20, .host_bytes = 8ull << 20, .page_rows = 4096,
    .point_tile = 128, .work_per_launch = 4096};
if (interop::spatial_session::open(options, resource, &session, &diagnostic) != CUGEO_GEOMETRY_CUDA_SUCCESS) {
  // diagnostic.message says why; CUGEO_GEOMETRY_CUDA_UNSUPPORTED for a managed resource
}
cugeo_geometry_cuda_geometry* raw = nullptr;
auto decoded = interop::decode_wkb(session->get(), session->cuda_context(), session->device(),
    table.column(0), interop::wkb_family::point,
    interop::geometry_identity(CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, 0),  // the column's assurance and SRID
    stream, mr, &raw, &diagnostic);
cugeo::geometry::cuda::geometry points(raw);
```

The caller chooses every session option: the semantic profile of its plan,
the context's budgets and page size, and the work sizing. The profile is a
`semantic_profile`, which no integer converts to and which has no default, so
an initializer that omits it or lists only limits does not compile. The SDK refuses a
profile it does not execute with `CUGEO_GEOMETRY_CUDA_UNSUPPORTED` and a zero limit or size
with `CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR`. The session's SDK device memory comes from `mr`, so the engine's pool also
serves the SDK. `decode_wkb` reads the column on the device after the
work already queued on `stream`, keeps its own copy, and returns:

- `status` other than `CUGEO_GEOMETRY_CUDA_SUCCESS` when the SDK rejects the data or runs
  out of budget, for example `CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR` for malformed WKB or
  `CUGEO_GEOMETRY_CUDA_CAPACITY` when the session's `device_bytes` or the resource is
  exhausted;
- `mismatch` when the column decodes but holds a family other than the
  declared one (a MultiPolygon declaration admits Polygon rows too), or Z or
  M coordinates.

An optional last argument, `wkb_decode_options`, sets SDK decode flags:
`project_xy` drops Z and M, so such rows decode as XY instead of a
`mismatch`, and `explicit_srid` gives every row the identity's SRID, so an
EWKB SRID that differs from it is ignored instead of failing with
`CUGEO_GEOMETRY_CUDA_CRS_MISMATCH`. By default neither is set.

`points` is set only when neither happens. NULL rows stay NULL, and a sliced
column is read from its offset.

The library returns SDK statuses and classifies each by its code alone
(`classify` in `contracts/status_classes.hpp`).
[status-classes.toml](../cuda/contracts/status-classes.toml) in
cugeo-geometry-cuda holds the class of every status and what each class means; the
build generates `contracts/status_classes.hpp`, with `failure`, `classify` and
the `status_classes` rows, from it and the SDK header
([`tools/abi_mirrors.py`](../../tools/abi_mirrors.py)), and installs it beside
the other headers. A value the SDK does not define is `internal`.

`unsupported_meaning` is the third refusal class; no SDK status has it, and
an engine raises it for a `mismatch` or a `column_mismatch`. `check` and
`throw_sdk` throw `cugeo::geometry::cudf_interop::error`, which carries the status and
its class. The engine decides the error each class becomes. cugeo-geometry-velox, for
example, raises a resource limit as a refusal with its `CUGEO_RESOURCE_LIMIT`
code (`checkSpatial` in
[errors/errors.h](../velox/include/cugeo/geometry/velox/errors/errors.h)).

## What the library provides

| Header | Provides |
| --- | --- |
| `runtime/resource.hpp` | `describe_resource` and the SDK allocator bridge over any CCCL device resource |
| `runtime/session.hpp` | `spatial_session` (one SDK context), `make_device_lease_owner` and `lease_retainer`, which keeps a lease whose release failed, `check_cuda` and its `driver_error` with the original `CUresult` |
| `runtime/identity.hpp` | `geometry_identity`: process-unique geometry identities with the caller's assurance and SRID |
| `runtime/lifecycle.hpp` | owners that retire SDK handles, pair cursors and device leases on every path, and `next_pair_page`, which halves the page capacity on a retryable `CUGEO_GEOMETRY_CUDA_CAPACITY` |
| `runtime/stream.hpp` | `wait_for`: order one stream after another on the device; `stream_retention`: hold an owner until the stream passes the work that reads it |
| `interop/bytes.hpp` | `view_bytes`: the offsets and chars of a STRING or binary LIST column; `offsets_origin`; `column_validity`; `zero_offsets`; `attach_empty_text_offsets` for zero-row text columns |
| [`interop/wkb.hpp`](include/cugeo/geometry/cudf_interop/interop/wkb.hpp) | `decode_wkb` and `export_wkb` between cuDF STRING columns and SDK geometry; `copy_wkb_export` copies an export into a column; `describe_wkb_column` describes an SDK WKB column |
| `interop/geometry_export.hpp` | `geometry_export`: one SDK Arrow export of any encoding, blocking or, for WKB, stream-ordered, with `written_wkb`, the spans a stream-ordered WKB export writes; zero-copy cuDF views over its WKB and bbox arrays |
| `interop/pairs.hpp` | `borrow_pairs` and `check_pair_view`: a pair page's row maps on a consumer stream under a lease owner; `gather_pairs`: payload columns gathered by them |
| `interop/columns.hpp` | `find_column_mismatch`: a table against its column types and nullability |
| `contracts/failure.hpp` | `error`, `check`, `throw_sdk`, and through `contracts/status_classes.hpp` `failure`, `classify` and `status_classes` |
| `contracts/` | plain types: `session_options` and its `semantic_profile`, `wkb_family`, `wkb_decode_options`, `wkb_decode`, `pair_projection`, `column_mismatch`, `byte_span`, `validity_bitmap` |
| [`runtime/coordinate_operation.hpp`](include/cugeo/geometry/cudf_interop/runtime/coordinate_operation.hpp) | in `cugeo::geometry_cudf_interop_coordinates` only: `coordinate_operation_cache`, which resolves a pair of CRS definitions through cugeo-proj and prepares its operation once per pair and CUDA context from the caller's RMM resource, and `coordinate_operation::transform` over strided device XY rows with per-row statuses and failure causes |

`copy_wkb_export` has separate limits for the combined WKB byte length and
for each row:

- With default bounds, a combined byte length at or below the 32-bit offset
  limit (`INT32_MAX`, 2³¹ − 1 bytes) uses Int32 offsets; above it uses Int64.
- Each row must be at most `INT32_MAX` bytes, even with Int64 offsets.
  An overlong row returns `CUGEO_GEOMETRY_CUDA_UNSUPPORTED` before building a column.
- Callers can lower these bounds through `wkb_copy_bounds`: `int32_payload`
  is the inclusive byte limit for Int32 offsets, and `row` is the inclusive
  maximum bytes per row. Neither bound can exceed `INT32_MAX`.
- The copy preserves bytes and NULL rows and does not wait for itself: it
  hands the export to the caller's `stream_retention`, which keeps it until
  the stream passes the copy. It waits for the stream only to read the row
  offsets on the host, when the payload exceeds the row bound and the caller
  measured no longest row. Releasing earlier exports the retention holds
  runs their destructors, which block when the SDK context frees
  synchronously.

For mixed effective SRIDs, pass a device `std::span<const int32_t>` to
`geometry_export::run` or `enqueue_wkb` with `CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB`.
Entry i labels the geometry at `first_row+i`, and the span has `row_count`
entries. An empty span retains the geometry's stored labels. Labels are
serialized directly; callers supply normalized values and represent a NULL
label with NULL geometry. Blocking calls borrow ready labels through return;
stream-ordered calls borrow them through export completion on the caller's
stream. Normalized and `CUGEO_GEOMETRY_CUDA_WKB` storage accept labels in both completion modes.
The SDK's `ewkb_effective_srids` installed capability is required.

Every function that allocates device memory takes the resource to allocate
from; a function that enqueues device work also takes the stream. Each
header states its inputs, outputs, ownership and stream rules.

The owners in `runtime/lifecycle.hpp` take a failure policy, a type whose
`[[noreturn]] static void raise(cugeo_geometry_cuda_status, const cugeo_geometry_cuda_diagnostic&, const char*)`
raises the engine's own error. The default, `throw_error`, throws
`cugeo::geometry::cudf_interop::error`. A page loop advances a pair cursor with
`next_pair_page`, then borrows and gathers each page:

```cpp
uint64_t capacity = options.page_rows;  // halved on a retryable refusal; keep it across pages
for (auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_pair_cursor_info>(); info.state != CUGEO_GEOMETRY_CUDA_CURSOR_DONE;) {
  cugeo_geometry_cuda_result* raw = nullptr;
  interop::check(interop::next_pair_page(cursor, capacity, &raw, nullptr, diagnostic, "join page"),
                 diagnostic, "join page");
  cugeo::geometry::cuda::result page(raw);
  auto rows = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_row_result_view>();
  auto lease = interop::make_device_lease_owner(
      interop::retained_device_leases().quarantine());
  if (interop::borrow_pairs(lease, page.get(), stream, &rows,
                            {std::nullopt, session->cuda_context(), session->device()}, "borrow page") !=
      interop::pair_view_fault::none) {
    throw std::runtime_error("the page's view breaks the SDK contract");
  }
  auto gathered = interop::gather_pairs(tables, rows, projections, stream, mr);
  lease.release("finish page");
  interop::check(cugeo_geometry_cuda_pair_cursor_get_info(cursor, &info, &diagnostic), diagnostic, "cursor state");
}
```

## Build and test

The library builds against stock libcudf 26.08 and later 26.x releases, and
against the patched libcudf of cuGeo's Velox closure. It is tested on stock
libcudf 26.10.02 (the conda environment from
`backends/cudf/dependencies/stock-libcudf-linux-64.lock`) and on the
patched libcudf 26.12. Configuration reads the version of the libcudf it
finds ([cmake/CudfApi.cmake](cmake/CudfApi.cmake)) and stops outside that
range. Two calls differ within it
([src/interop/cudf_compat.hpp](src/interop/cudf_compat.hpp)):

- Where libcudf has no `batch_null_count` overload that takes a resource
  (stock releases), `find_column_mismatch` counts NULLs with temporaries from
  `cudf::get_current_device_resource_ref()`.
- Where libcudf's `gather` takes one resource (before 26.10), `gather_pairs`
  allocates gather temporaries from that same current device resource; the
  output columns still come from the caller's resource.

Everything else allocates from the resource the caller passes.

Configure needs CMake 4.0 or newer, the floor of the libcudf and RMM package
configs it loads. `CMAKE_PREFIX_PATH` names libcudf, the CUDA 13 runtime that
libcudf was built with, and an installed cugeo-geometry-cuda SDK. The checks, built by
default in a top-level build, also need the SDK's `test_support` component,
which an SDK built with `BUILD_TESTING` installs, and a `Python3_EXECUTABLE`
that imports the uv project's groups, because `cugeo_geometry_cudf_interop_layers` runs a
repository tool; `-DCUGEO_GEOMETRY_CUDF_INTEROP_BUILD_TESTS=OFF` builds the library
alone:

```bash
.venv/bin/cmake -S backends/cudf-interop -B <build> -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$PWD/.venv/bin/ninja" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="<cudf-prefix>;<cuda-runtime-prefix>;<sdk-prefix>" \
  -DPython3_EXECUTABLE="$PWD/.venv/bin/python" \
  -DCMAKE_INSTALL_PREFIX=<prefix>
.venv/bin/cmake --build <build> --parallel 16
ctest --test-dir <build> --output-on-failure
.venv/bin/cmake --install <build>
```

`tools/build_native.sh --tests interop` runs these steps without the install
in `build/native/cugeo-geometry-cudf-interop-build`, against the stock environment and SDK
that its `env` and `sdk` steps create, with the uv project's
`.venv/bin/python`. The merge gate
(`tools/run_all_suites.sh`) runs that tree's ctests.

At run time, `LD_LIBRARY_PATH` must reach the same libcudf, CUDA runtime and
SDK libraries. `ctest -L gpu` runs the GPU tests, the two sanitizer checks
included. `cudf_interop_failure`, `cudf_interop_lifecycle` and
`cudf_interop_identity` test classification, the owners over fake operation
tables, and identity minting without a GPU.
`cugeo_geometry_cudf_interop_session_options_compile` checks which
`session_options` initializers compile.
`cugeo_geometry_cudf_interop_layers` runs the layer check, and `-L package` installs the build into a scratch
prefix and builds [tests/package_consumer](tests/package_consumer) against
it; none of these needs a GPU.

An engine can use the library in either of two ways:

- **Installed package.** `find_package(cugeo_geometry_cudf_interop CONFIG)` and link
  `cugeo::geometry_cudf_interop`. The package finds its dependencies, libcudf and
  `cugeo_geometry_cuda`, through `CMAKE_PREFIX_PATH`. It records the libcudf and RMM
  major.minor it was built against, which is the RAPIDS ABI namespace, and
  whether libcudf had cuGeo's patched `batch_null_count` overload. It accepts
  only a libcudf and RMM that match both, and otherwise fails configuration
  with the recorded and considered versions. Set
  `CUGEO_GEOMETRY_CUDF_INTEROP_MISMATCHED_PREFIX` to a libcudf and RMM install of
  another series to register `cugeo_geometry_cudf_interop_package_mismatch`, which checks
  that refusal.
- **Source.** A project that has already found libcudf and the SDK adds the
  directory with `add_subdirectory` and links `cugeo::geometry_cudf_interop`. Tests
  and install rules are built only when the directory is the top-level
  project, or when `CUGEO_GEOMETRY_CUDF_INTEROP_BUILD_TESTS` or
  `CUGEO_GEOMETRY_CUDF_INTEROP_INSTALL` is on.

`-DCUGEO_GEOMETRY_CUDF_INTEROP_WITH_CUGEO_PROJ=ON` also builds
`cugeo::geometry_cudf_interop_coordinates`, the coordinate operations of
`runtime/coordinate_operation.hpp`, over an installed cugeo-proj package with
CUDA support (`find_package(cugeo_proj CONFIG)`; [cugeo-proj's C++
guide](../../../cugeo-proj/docs/cpp-api.md#install-a-native-development-prefix)
installs one). The installed package then exports that target too and finds
cugeo-proj for its consumers. cugeo-geometry-cudf sets the option from
`CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ`.

### Sanitizer checks

`cudf_interop_wkb_column_initcheck` and `cudf_interop_pair_gather_initcheck`
run the WKB column and pair-gather tests under `compute-sanitizer --tool
initcheck` with Host API checks on. libcudf reads an SDK export's buffers,
the padding of a validity bitmap in 64-byte blocks included, so a byte the
SDK leaves unwritten fails them. They need compute-sanitizer 2026.3 or newer,
the first to record the `cudaMemcpyBatchAsync` writes librmm and libcudf copy
with; with an older one, or none configured
(`CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER`), they exit 77.

While another process uses the GPU, initcheck misses device writes and
reports libcudf's `count_set_bits_kernel` reading the pointer array that
`batch_count_set_bits` filled as uninitialized, so both checks fail. Both
carry the label `whole-gpu`, so they run with the GPU to themselves. The
merge gate's `ctest-cugeo-geometry-cudf-interop` suite leaves them out. After every lane
of the gate has ended, the gate releases the slots its lanes held, and its
`ctest-cugeo-geometry-cudf-interop-whole-gpu` suite waits for every slot of the device
(`tools/gpu_run --all`) and runs them one at a time
([run_all_suites.sh](../../tools/run_all_suites.sh)). That suite fails
unless each of them executes and passes: on a host without compute-sanitizer
2026.3 or newer, their exit 77 fails the gate. An on-demand request for
either cudf-interop suite runs the entries its expression matches in both,
these in the same whole-device phase. By hand:

```bash
tools/gpu_run --exclusive -- ctest --test-dir <build> -L whole-gpu --output-on-failure
```

The contributor rules, layers and validation gate are in [AGENTS.md](AGENTS.md).
