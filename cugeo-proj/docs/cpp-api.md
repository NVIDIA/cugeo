<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# C++ API

cugeo-proj provides a header-only C++20 adapter over its versioned C application
binary interface. Applications still link the cugeo-proj shared library.

## Install a native development prefix

Cargo remains the source-build owner. Build the shared library first. Then use
the packaging-only CMake project to stage the library, C headers, C++ headers,
and relocatable package metadata.

```bash
cargo build --release --locked --features cuda
cmake -S . -B /tmp/cugeo-proj-package \
  -DCUGEO_PROJ_LIBRARY_FILE="$PWD/target/release/libcugeo_proj.so" \
  -DCMAKE_INSTALL_PREFIX=/tmp/cugeo-proj-prefix
cmake --install /tmp/cugeo-proj-package
```

A consumer uses the package without a source-tree path.

```cmake
find_package(cugeo_proj CONFIG REQUIRED)
target_link_libraries(my_transform PRIVATE cugeo::proj_cpp)
```

The `cugeo::proj_cpp` target requires ISO C++20. It does not add an OpenUSD
dependency.

## Native CRS interpretation

Include `<cugeo/proj/crs.h>` and link the same cugeo-proj library to interpret
CRSs without constructing a transform. A host build needs no CUDA driver or
runtime for this service. It still requires PROJ, its database and matching
libtiff; [packaging](packaging.md) describes those prerequisites.

`cugeo_proj_crs_create` accepts a JSON request selecting authority, WKT,
PROJ parameters, mapping or admitted definition text. It copies the inputs
and returns one owned opaque handle. Release it exactly once with
`cugeo_proj_crs_release`. A failed creation initializes the output to NULL.
`cugeo_proj_crs_component` returns independently owned compound/bound components
that outlive their parent. Calls sharing a handle require caller serialization.

Metadata, runtime identity, identification and export use caller-buffer text
queries. Pass NULL and capacity zero to query the required byte count,
including NUL, then provide that capacity. A short buffer returns
`CUGEO_PROJ_BUFFER_ERROR` without writing into the buffer. Text copied into
your buffer outlives the handle. The installed header specifies each JSON
field, export format and typed failure.

`cugeo_proj_crs_equals` compares complete native definitions. Criterion 0
preserves declared axis order; criterion 1 ignores only geographic axis order
for format-specific admission. `cugeo_proj_crs_equivalent_epsg` returns a code
only after complete equivalence under that criterion, or zero when none exists.
Public Python equality uses criterion 0. Use full WKT2 or retained native handles between
components; legacy PROJ export is lossy. Identification confidence does not
establish equivalence or transform capability.

The public Rust `Crs` owns the same context and definition. Its constructors,
`info`, `identify`, `components`, `bound_crs`, `equals`, `to_wkt`,
`to_projjson`, `to_proj4` and `runtime` expose the service without unsafe
handle management.

## Host execution

For an existing selected native host, `cugeo::proj::prepare_inverse(host)`
returns a move-only owner of its inverse. It borrows `host` only during
preparation; the result outlives that host and its resolution. Use `inverse.get()`
with the native host execution interface or the borrowed-host rectangle helper.
For a host prepared from EPSG:4326 to EPSG:32631 in longitude/easting-first order:

```cpp
auto inverse = cugeo::proj::prepare_inverse(selected_host);
cugeo::proj::certify_rectangle(inverse.get(),
                             {500000.0, 4000000.0, 500000.0, 6000000.0});
```

Here `selected_host` is a live `cugeo_proj_host_transform*` already prepared in
the desired axis convention. The example's inverse input is a projected
vertical line in metres. Preparation selects no new operation, and its typed
refusals propagate as `cugeo::proj::error`. The
[inverse domain rules](rectangle-certification.md#inverse-execution) preserve
the original restrictions and require numerical row checks after certification.
`plan::native_handle()` returns a projection-plan pointer, not this host handle.

`cugeo::proj::plan` executes the operation that PROJ selects for a CRS pair. Use it
for every pair. Copies share the same native state. Buffer views preserve the
allocation base, extent, byte offset, positive byte stride, and row count. Host
and device views use different types.

```cpp
auto plan = cugeo::proj::plan::from_crs("EPSG:4326", "EPSG:32631");
plan.transform({
    cugeo::proj::host_input_buffer(longitude),
    cugeo::proj::host_input_buffer(latitude),
    cugeo::proj::host_output_buffer(easting),
    cugeo::proj::host_output_buffer(northing),
    cugeo::proj::input_validity(validity, validity_bytes, bit_offset, rows),
    cugeo::proj::output_validity(out_validity, out_validity_bytes, bit_offset, rows),
    cugeo::proj::status_buffer(status),
    cugeo::proj::failure_buffer(failures),
});
```

Call-level failures throw `cugeo::proj::error`. Its `code()` retains the exact C
error category; decide on the code, not on the message. `invalid_crs` means
the runtime PROJ refuses a CRS definition. `unsupported` means a valid request
that cugeo-proj does not execute: a computation it does not implement, a CRS
definition PROJ accepts that the entry point cannot take, or a resolution
record or recorded grid that the current PROJ database and resources do not
reproduce, such as a changed grid digest. `missing_resource` means a valid,
implemented request whose grid is absent, including a grid removed after
resolution. `proj_version_required` means CUDA preparation of a profile that
needs a newer runtime PROJ. `proj_error` is an unexpected PROJ or runtime
fault, including an unavailable PROJ database. Null, invalid, out-of-domain, and numerical row outcomes remain
values in `cugeo::proj::row_status`.

`host_transform_io` and `device_transform_io` end with an optional
`failure_buffer`. When it is present, each row receives its
`cugeo::proj::row_failure`: `none` for successful and null rows,
`invalid_input`, `outside_operation_domain`,
`outside_implementation_limits`, or `numerical`. A
two-dimensional pair has no grid stage, so its rows never report
`outside_grid` or `grid_nodata`. Requesting causes does not change the
coordinates, statuses, or validity.

`from_crs` accepts a `resolve_options` value and an `axis_order`:

| Option | Meaning |
| --- | --- |
| `area_of_interest` | `{west, south, east, north}` in degrees. It guides the operation choice. |
| `resource_directory` | The only directory searched for grids. |
| `operation` | Pins an operation authority code, such as `"EPSG:1173"`. |
| `epoch` | The decimal year of every row for a time-dependent operation. |
| `reference_epoch` | Uses the reference epoch of the frame. |

`axis_order::always_xy` is the default. It puts longitude or easting first.
`axis_order::native` uses the axis order of each CRS. `from_epsg(source,
target)` is `from_crs` with `"EPSG:"` codes.

Execution requires both CRSs to have the same number of ordinates, two or
three. After a usable operation resolves, a pair with different source and
target ordinate counts has no executor, so `from_crs` throws
`error_code::unsupported`. This includes an epoch-tagged three-dimensional
source into a two-dimensional projected target, such as
`EPSG:7912@2020.0` to `EPSG:32631`; the coordinate epoch does not change the
number of ordinates.

A two-dimensional pair runs on a registered projection plan when one executes
the operation that PROJ selected in `always_xy` order and that operation
serves every row; `native_handle()` then
returns it. Otherwise the pair runs as a route of typed datum, unit, and
projection steps, `native_handle()` returns null, and the two-dimensional IO
types still apply. When neither form executes the operation, `from_crs` throws
`error_code::unsupported`.

### Three-dimensional pairs

A pair of three-dimensional CRSs has `dimensions() == 3`. It takes a
`host_transform_io_3d` with `x`, `y`, and `z` inputs and outputs. The operation
can include vertical grids, datum shifts, and time-dependent frames.

```cpp
auto plan = cugeo::proj::plan::from_crs("EPSG:4979", "EPSG:4978");
plan.transform(cugeo::proj::host_transform_io_3d{
    cugeo::proj::host_input_buffer(longitude),
    cugeo::proj::host_input_buffer(latitude),
    cugeo::proj::host_input_buffer(height),
    cugeo::proj::host_output_buffer(x),
    cugeo::proj::host_output_buffer(y),
    cugeo::proj::host_output_buffer(z),
    {},
    {},
    cugeo::proj::status_buffer(status),
    cugeo::proj::failure_buffer(failures),
});
```

`failure_buffer` is optional. It receives one `cugeo::proj::row_failure` per row:
`none`, `invalid_input`, `outside_operation_domain`, `outside_grid`,
`grid_nodata`, `numerical`, or `outside_implementation_limits`. Null rows and
successful rows report `none`.
Passing a two-dimensional descriptor to a three-dimensional plan throws
`error_code::invalid_argument`. The reverse also throws.

### Records and resolutions

`record()` returns JSON that fixes the source and target CRS PROJ instantiated,
as PROJJSON with each definition's coordinate epoch, the selected operation, and
the content digest of each grid. `plan::from_record(record, resource_directory)`
loads and verifies it. Loading fails when PROJ no longer selects the same
operation, when a grid changed, when a coordinate epoch differs, or when PROJ
does not hold the recorded CRS equivalent to the one it instantiates now
(`proj_is_equivalent_to` with `PJ_COMP_EQUIVALENT`: axis order counts; names,
identifiers, remarks and datum-ensemble accuracy do not). A record keeps the checked region of the resolution
that wrote it, so the loaded operation fails the same rows with
`OUT_OF_DOMAIN`. A record of a pinned operation serves every row. A
resolution whose rows run different operations, because PROJ picks more than
one over them, has no record: `record()` throws `error_code::unsupported`.

`cugeo::proj::resolution` is an optional step for callers that inspect the selection
before they execute it. `resolution::resolve` takes the same options as
`from_crs`. `explain()` lists the selected operation, the skipped candidates,
the grids, and the epoch. `plan::from_resolution` executes it. The plan shares
ownership of the resolution.

## CUDA ownership

CUDA preparation uses an explicit caller-owned context. Enqueue uses an
explicit caller-owned stream. A prepared transform can serve concurrent calls
with separate workspaces.

```cpp
auto prepared = plan.prepare(cugeo::proj::cuda_context_ref(context_value));
auto workspace = prepared.make_workspace(maximum_rows);
cugeo::proj::resource_lease lease;
lease.retain(input_owner).retain(output_owner);
auto execution = prepared.enqueue(
    workspace,
    device_io,
    cugeo::proj::cuda_stream_ref(stream_value),
    std::move(lease));
execution.wait();
```

Device output validity must span the aligned 4-byte word around each partially
written byte. See
[Output validity padding](guide/reference/native-api-and-device-interchange.md#output-validity-padding).

Construct the lease before enqueue. A successful prepared enqueue performs no
wrapper allocation. `query()` observes completion. `wait()` is terminal. It
reports asynchronous errors, releases the native execution, and makes the
workspace reusable. Destroying an active execution waits through the C release
contract and never throws.

### Device memory

`prepare` allocates with `cudaMalloc` unless it is given a
`cugeo::proj::device_resource`. Then the prepared transform and its workspaces
take every device allocation from that resource: workspace scratch, uploaded
grids and tables, and temporary buffers of kernel preparation. Frame and
geocentric `prepare` take one too. Enqueue never allocates.

```cpp
struct stream_allocator {
  void* allocate(std::size_t bytes, std::size_t alignment, std::uintptr_t stream);
  void deallocate(void* pointer, std::size_t bytes, std::size_t alignment,
                  std::uintptr_t stream) noexcept;
};

cugeo::proj::device_resource resource(
    std::make_shared<stream_allocator>(),
    cugeo::proj::cuda_context_ref(context_value),
    cugeo::proj::cuda_stream_ref(stream_value));
auto prepared = plan.prepare(cugeo::proj::cuda_context_ref(context_value), resource);
```

`allocate` returns `bytes` of device memory aligned to `alignment` (256) and
usable in order on `stream`, the resource's explicit non-default stream. It
throws `std::bad_alloc` when it cannot supply them, and `prepare` or
`make_workspace` then throws `error_code::out_of_memory`; any other exception
becomes `error_code::cuda_error`. `deallocate` receives each pointer once,
after the work that used it has completed. Callbacks must not call
cugeo-proj. Construction runs on the resource stream and waits for it after
each allocation, so the memory is ready for enqueue on any stream. It
throws `error_code::capture_error` while that stream is capturing, and
`error_code::invalid_argument` when the resource belongs to another context.
Prepared transforms, workspaces and shared grids keep the resource, and with
it the allocator, alive. A resource can also be built from a
`cugeo_proj_device_resource_options` record; `include/cugeo/proj/proj.h`
states the C contract.

A three-dimensional plan prepares the same way. Its `enqueue` takes a
`device_transform_io_3d` with device buffers. Its `explain()` describes the
compiled CUDA stages.

{repo}`examples/cpp_cuda.cu <examples/cpp_cuda.cu>` shows caller-owned device
buffers, a non-default stream, a prebuilt lease, status inspection, and
explicit wrapper shutdown before CUDA context reset.

`plan_ref`, `prepared_transform_ref`, and `workspace_ref` are non-owning views
for integrations whose public interface already receives caller-owned C
handles. Enqueue through those views returns `borrowed_execution`. The caller
must keep the plan, prepared transform, workspace, context, stream, and raw
allocations alive until terminal completion.

The C++ wrapper does not claim CUDA graph-capture safety. Graph users must use
the C capture contract and retain its required resources across replay and
graph teardown.

## Specialized operations

### WGS84 local coordinates

Use `<cugeo/proj/local_frame.hpp>` to express an ECEF position relative to a
WGS84 geodetic anchor. Preparation returns a detached FP64 value containing the
anchor, its ECEF origin in metres, and the East/North/Up basis expressed in ECEF.
It runs synchronously on the host without initializing CUDA or PROJ, reading
files, or accessing the network. OpenUSD is not a dependency.

```cpp
#include <cugeo/proj/local_frame.hpp>
#include <array>
#include <cassert>

auto frame = cugeo::proj::wgs84_enu_frame::prepare({0.0, 0.0, -100.0});
auto local = frame.to_local({6378044.0, 2.0, -3.0});
assert((local == std::array<double, 3>{2.0, -3.0, 7.0}));
auto ecef = frame.to_ecef(local);
assert((ecef == std::array<double, 3>{6378044.0, 2.0, -3.0}));
```

The anchor uses longitude and latitude degrees and ellipsoidal height metres.
Longitude must be in `[-180,180]`, latitude in `[-90,90]`, and all three values
must be finite. Both antimeridian representations are admitted. Cardinal
angles have exact sine and cosine values; at a pole the supplied longitude
still defines East and North. Negative heights are admitted. Frame preparation
does not apply the registered geocentric conversion's execution bounds.

`frame.native()` exposes a const reference to the C value. Its nine basis
entries are three consecutive ECEF row vectors: East, North, Up. With column
vectors and basis `B`, `local = B * (ecef - origin)` and
`ecef = origin + transpose(B) * local`. A caller expressing an ECEF covariance
`C` in local coordinates uses `B * C * transpose(B)`; cugeo-proj does not infer
a sensor covariance or statistical model. For an OpenUSD row-vector
local-to-ECEF matrix, these basis vectors occupy rows 0 through 2 and the
origin is row 3's translation.

The frame and its copies own all their data. The Rust equivalents are
`Wgs84EnuAnchor`, `Wgs84EnuFrame::prepare`, `to_enu` and `to_ecef`. The
{repo}`C interface <include/cugeo/proj/local_frame.h>` provides
`cugeo_proj_wgs84_enu_frame_prepare`, `cugeo_proj_wgs84_enu_to_local` and
`cugeo_proj_wgs84_enu_to_ecef`. Initialize the frame's `abi_size` before
preparation and retain a successfully prepared value unchanged. Inputs,
outputs, status and optional error ranges must be disjoint.

The C call result reports descriptor errors; a successful call writes a row
status separately. Nonfinite or noncanonical anchors and nonfinite positions
produce `ROW_INVALID_INPUT`. Nonfinite intermediate or output arithmetic
produces `ROW_NUMERICAL_FAILURE`. Failed frame preparation fills every double
with quiet NaN; failed coordinate mapping writes three quiet NaNs. Rust returns
these statuses as `Err(RowStatus)`. C++ throws `std::invalid_argument` for
invalid values and `std::overflow_error` for numerical failure. ABI errors
throw `cugeo::proj::error`.

These host operations use natural FP64 arithmetic. Representing ENU axes
selects no datum realization, observation epoch, dynamic frame operation or
arbitrary CRS transformation. Use the registered geocentric operations for
geographic/ECEF coordinate batches. Device consumers can upload the small
frame during explicit preparation and apply their own caller-stream
arithmetic; these host functions enqueue no device work.

### Geocentric, frame and Helmert execution

Geocentric operations use `<cugeo/proj/geocentric.hpp>`. Frame operations use
`<cugeo/proj/frame.hpp>`. Helmert operations use `<cugeo/proj/helmert.hpp>`. Arrow
Device bindings use `<cugeo/proj/arrow.hpp>`. Each header preserves its native
ownership model. Frame execution takes `device_transform_io_3d` and accepts the
same optional `failure_buffer`. The stable umbrella header does not include these specialized
surfaces.

New Helmert code can call `helmert_plan::prepare()`, create a
`helmert_workspace`, and receive a `managed_helmert_execution`. This path uses
the same query, wait, release, workspace-exclusivity, and retained-lease model
as projection and frame execution. The earlier `helmert_plan::enqueue()`
overload remains available for source compatibility. That overload uses a
caller-owned event and returns the legacy `helmert_execution` wrapper.
The managed prepared path rejects stream capture before submission. A failed
explicit `wait()` or `close()` keeps the execution and retained lease available
for retry. Destruction after a failed implicit wait deliberately retains the
native handles and lease instead of releasing borrowed storage early.

## Experimental device-callable UTM

The experimental target is separate from `cugeo::proj_cpp`.

```cmake
target_link_libraries(my_cuda_target PRIVATE
  cugeo::proj_device_utm_experimental)
```

Include `<cugeo/proj/experimental/device/transform.cuh>`. Host code first selects
a fixed WGS84/UTM operation through the normal plan API. It then exports a
typed descriptor.

```cpp
namespace device = cugeo::proj::experimental::device_v1;
auto selected = cugeo::proj::plan::from_epsg(4326, 32631);
auto device_plan =
    device::utm_plan<device::direction::forward>::from(selected.ref());
```

A downstream CUDA kernel calls `device::transform(device_plan, coordinate)`.
The result contains two FP64 ordinates, a row status, and output validity.
Null and failed rows contain quiet NaN ordinates. A failed valid row remains
valid. A null row is invalid.

The device surface is source-level and versioned as experimental. It covers
fixed-zone WGS84/UTM only. It does not promise a stable device binary interface,
cross-toolchain linking, graph capture, or support for every registered
operation. Host selection never occurs inside device code.

The fused consumer and versioned measurement adapter live under
`experiments/cpp-device-utm`. The experiment is an unqualified research
fixture, not a supported surface.
