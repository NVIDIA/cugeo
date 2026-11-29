<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# cugeo-geometry-cuda

Standalone native CUDA C/C++ spatial execution. This package owns its sources,
headers, dependency lock and install contract. It requires no parent checkout,
Rust, Python or SQL parser to build or use. The C++ provider
is implemented but unqualified. Archived legacy qualification
does not qualify this implementation.

Build and install with CMake 3.28 or newer, any supported CUDA 13.x toolkit and
its supported host compiler. CMake uses a compatible CCCL package by default; pass an explicit
RAPIDS-compatible CCCL source root when the toolkit bundles an older release:

```bash
cmake -S backends/cuda -B build/cugeo-geometry-cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCUGEO_GEOMETRY_CUDA_CCCL_ROOT=/path/to/cccl
cmake --build build/cugeo-geometry-cuda -j2
ctest --test-dir build/cugeo-geometry-cuda --output-on-failure
cmake --install build/cugeo-geometry-cuda --prefix /path/to/install
```

Tests marked `gpu` need a working NVIDIA driver/device. The default builds
compiler-supported SASS for SM 80, 86, 89, 90, 100 and 120, plus compute_80 PTX.
`CUGEO_GEOMETRY_CUDA_ARCHITECTURES` selects another compilation target, which does not
grant numerical or hardware qualification. Set `BUILD_TESTING=OFF` to build only
the library/examples selected by the SDK options.

A source distribution consists of this directory, for example:

```bash
tar -C backends -czf cugeo-geometry-cuda-source.tar.gz cuda
mkdir -p /tmp/cugeo-geometry-cuda-source
tar -C /tmp/cugeo-geometry-cuda-source -xf cugeo-geometry-cuda-source.tar.gz
cmake -S /tmp/cugeo-geometry-cuda-source/cuda -B /tmp/cugeo-geometry-cuda-build \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCUGEO_GEOMETRY_CUDA_CCCL_ROOT=/path/to/cccl
cmake --build /tmp/cugeo-geometry-cuda-build -j2
```

The `region_union_launch_coverage` CTest profiles the paired full-corpus,
model and merge launch scopes with Nsight Systems. It compares each observed
kernel, block shape and dynamic shared-memory size against the merge union.
Empty, unresolved and missing configurations fail the check. The SQLite traces
and complete configuration sets remain in the build's `launch-coverage/`
directory. Configuration without `uv` or Nsight Systems registers a SKIP
and leaves coverage unchecked. A selected tool or trace failure fails the check.

## Dependencies and offline builds

Ordinary builds support CUDA `>=13.0,<14.0` and CCCL `>=3.3,<4.0`, matching the
RAPIDS 26.12 RMM floor. They perform no network access and use an explicit CCCL
root or a compatible CCCL CMake package. The exact CUDA, compiler, CCCL version, provenance and complete
CUB/Thrust/libcu++ header digest are recorded in every build identity.

To use a separately acquired CCCL >=3.3,<4 source tree or flattened public-header
directory, pass `-DCUGEO_GEOMETRY_CUDA_CCCL_ROOT=/path/to/cccl`. For a deliberately
reproducible qualification build, also pass the expected normalized closure as
`-DCUGEO_GEOMETRY_CUDA_CCCL_EXPECTED_SHA256=<digest>`. The default lock in
`contracts/dependencies.json` records the floor-version qualification archive;
it is evidence, not an ordinary-build exact-version pin.
`-DCUGEO_GEOMETRY_CUDA_FETCH_DEPS=ON` explicitly downloads that SHA-256-checked
reference archive. No public API includes CCCL. cugeo-geometry-cudf's configure step
requires the SDK to have been built against the same CCCL headers as libcudf
and RMM; pass that closure's CCCL package as `-DCCCL_DIR=<prefix>/lib/rapids/cmake/cccl`.
The header digest procedure is `cmake/CcclHeaderDigest.cmake`, installed into
`lib/cmake/cugeo_geometry_cuda` so that cugeo-geometry-cudf recomputes the digest the same way.

> NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

`cugeo_geometry_cuda_cccl_probe` compiles and executes radix sorting with a `uint64_t`
extent, stable duplicate-key row identity, composed Thrust iterators, libcu++ and
an explicitly streamed scan with caller-supplied scratch. Production scan
wrappers use a 64-bit extent with a conservative limit on CUB's internal signed
tile count.
This small probe does not establish a broad synchronization/allocation audit or
spatial performance qualification.

## Installed clients

```cmake
cmake_minimum_required(VERSION 3.28)
project(my_spatial_client LANGUAGES C CXX)
find_package(cugeo_geometry_cuda CONFIG REQUIRED)
add_executable(my_client main.c)
target_link_libraries(my_client PRIVATE cugeo::geometry_cuda)
```

Configure the client with `-DCMAKE_PREFIX_PATH=/path/to/install`. Use
`cugeo/geometry/cuda/api.h` from C11 and `cugeo/geometry/cuda/api.hpp` from C++17. CUDA handle
inspection is optional in `cugeo/geometry/cuda/cuda_interop.h`; only consumers of that
header need CUDA development headers. The ordinary SDK header has no CUDA or
CCCL dependency. The installed library requires the NVIDIA driver and CUDA 13
runtime shared libraries on the system loader path.

To build the shipped C11 and C++17 consumers against the SDK installed by
`tools/build_native.sh`, run this from `cugeo-geometry/` after its `sdk` step.
The script's conda environment supplies the same host compilers and the CUDA
runtime libraries the SDK uses. The link flags locate indirect shared-library
dependencies, including the installed driver library, while linking;
`LD_LIBRARY_PATH` locates them when the tests run. If `ldconfig` does not list
`libcuda.so.1`, set `driver_lib_dir` to the directory containing it before
running these commands.
The SDK prefix is the one the consumer's `find_package` checks, including its
installed header inventory:

```bash
native_env="$PWD/build/native/env"
sdk_prefix="$PWD/build/native/cugeo-geometry-cuda-sdk"
triplet="$(uname -m)-conda-linux-gnu"
if [ -z "${driver_lib_dir:-}" ]; then
  driver_library="$(ldconfig -p | awk '$1 == "libcuda.so.1" && !found {print $NF; found=1}')"
  test -n "$driver_library" || { echo "Find libcuda.so.1 and set driver_lib_dir" >&2; exit 1; }
  driver_lib_dir="$(dirname "$driver_library")"
fi
test -f "$driver_lib_dir/libcuda.so.1" || { echo "Find libcuda.so.1 and set driver_lib_dir" >&2; exit 1; }
"$native_env/bin/cmake" -S backends/cuda/tests/installed \
  -B build/native/sdk-client -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$native_env/bin/ninja" \
  -DCMAKE_C_COMPILER="$native_env/bin/$triplet-gcc" \
  -DCMAKE_CXX_COMPILER="$native_env/bin/$triplet-g++" \
  -DCMAKE_PREFIX_PATH="$sdk_prefix" \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,$native_env/lib -Wl,-rpath-link,$driver_lib_dir -L$native_env/lib"
"$native_env/bin/cmake" --build build/native/sdk-client
LD_LIBRARY_PATH="$sdk_prefix/lib:$native_env/lib:$driver_lib_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  tools/gpu_run -- "$native_env/bin/ctest" --test-dir build/native/sdk-client \
  -R '^installed_(c11|cpp17)$' --no-tests=error --output-on-failure
```

The installed-consumer project registers six default GPU tests, including
`installed_c11` (`direct_host.c`) and `installed_cpp17`
(`prepared_counts.cpp`). A device and driver are required to run them.
Set `CUGEO_GEOMETRY_CUDA_TEST_SELECTED_REGION_PAIRS=ON` to add the selected-pair
execution and C11 fixtures. They require `selected_region_pairs` and
`test_support`, plus CUDA development libraries and CCCL. Default and existing
CUDA interop consumers do not require `test_support`.

The SDK's own GPU test `sdk_installed_consumers`
(`tests/installed/CheckInstalledConsumers.cmake`) installs the build into a
fresh prefix and configures and builds this project against it, with the SDK
build's generator, compilers and CUDA toolkit, and runs `installed_c11` and
`installed_cpp17`.
The consumers link and run against the shared libraries the build's
`libcugeo_geometry_cuda` resolves its dependencies to, and run with `LD_LIBRARY_PATH`
set to the private prefix first and those libraries, never the caller's value,
so no other copy of the SDK is loaded. Its last line names the tests it selected
and the ones that passed. It fails when a dependency of the built library does
not resolve; when the install, the package's header inventory, a compile or
link, or a consumer program fails; and when the selection differs from those two
tests or a selected test did not pass. A skip counts as a failure.

`sdk_installed_selected_relate` checks the full stored relation capture and C11 ABI
against a fresh installed prefix requiring `selected_relate`. Configure the
consumer project with `CUGEO_GEOMETRY_CUDA_TEST_SELECTED_RELATE=ON` to select it.

`sdk_installed_filegdb` uses the same install-and-run check for
`installed_filegdb_c` and `installed_filegdb_cpp`. These clients require
`filegdb_admit_rejected` and check retained GDAL geometry, strict and admitted
row outcomes, and ownership. To select them in a separate installed-consumer
build, configure with `-DCUGEO_GEOMETRY_CUDA_TEST_FILEGDB=ON`.

`sdk_installed_ewkb_consumers` checks the installed
`ewkb_effective_srids` capability. It runs the C and C++ clients
`installed_ewkb_c` and `installed_ewkb_cpp`, plus
`installed_ewkb_families` for the supported geometry families.

### Header capabilities

An adapter that requires an interface listed below names it as a component. The
package fails at configure time, before any compile, when the install lacks it:

```cmake
find_package(cugeo_geometry_cuda CONFIG REQUIRED
  COMPONENTS wkb_decode_dimensions wkb_hex_input
  PATHS /path/to/install NO_DEFAULT_PATH)
```

| Capability | Interface |
| --- | --- |
| `point_geography_distance` | WGS84 Point witness for Distance and DWithin through `cugeo_geometry_cuda_measure_distance_pairs_device` |
| `line_geography_distance` | WGS84 LineString witness for the [geography pair operation](contracts/distance-pairs.md#wgs84-geography) |
| `per_pair_geography_distance` | Per-pair WGS84 sphere, spheroid or NULL mode bytes (`CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_PER_PAIR`, `modes`) for the [geography pair operation](contracts/distance-pairs.md#wgs84-geography) |
| `geometry_perimeter` | Polygon/MultiPolygon shell-and-hole planar perimeter through `cugeo_geometry_cuda_geometry_measure_device` |
| `geometry_npoints_omit_ring_closures` | NPOINTS counting no ring's closing vertex (`CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_OMIT_RING_CLOSURES` of `cugeo_geometry_cuda_geometry_measure_device`) |
| `geometry_centroid_empty_as_null` | CENTROID giving NULL for an EMPTY row (`CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_EMPTY_AS_NULL` of `cugeo_geometry_cuda_geometry_derive_device`) |
| `geometry_box_measure` | All four box ordinates of each row from one pass through `cugeo_geometry_cuda_geometry_measure_device` (`CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_BOX`) |
| `point_pair_metric_sphere` | The point-pair metric's unit-sphere central angle of lon/lat Points, of the Points as they are or cast to geography (`CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_SPHERE`, `CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_GEOGRAPHY`) |
| `geometry_constructors_device` | Exact planar XY/SRID0 Point and written-ring Envelope construction from nullable device Float64 columns, producing owned WKB |
| `contract_digest` | `cugeo_geometry_cuda_contract_digest()` and the generated `CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST` expected by `cugeo_geometry_cuda_context_create` |
| `wkb_decode_dimensions` | Device WKB decode keeps Z and M unless the column sets `CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY` |
| `wkb_explicit_srid` | WKB decode and row states use `identity.srid` for every present record, overriding root EWKB SRIDs and `CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID` (`CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID`) |
| `wkb_hex_input` | Device WKB decode of hexadecimal WKB/EWKB text (`CUGEO_GEOMETRY_CUDA_WKB_INPUT_HEX`) |
| `wkb_admit_rejected` | WKB decode returns a row rejected as a malformed record as a NULL row and reports it (`CUGEO_GEOMETRY_CUDA_WKB_ADMIT_REJECTED`) |
| `wkb_row_states` | The device WKB row-state scan `cugeo_geometry_cuda_geometry_wkb_states_device` |
| `selected_relate` | Selected finite XY Point/Point and Point/polygonal nine-cell matrices or canonical matches, exact shell-first parity and typed EMPTY, independent of validity assurance; [contract](contracts/selected-relate.md) |
| `selected_region_pairs` | Selected Intersects over Point or Region storage and Contains over Region layout as owned nullable Booleans, `cugeo_geometry_cuda_evaluate_selected_region_pairs_device` |
| `wkb_declared_family` | Device WKB decode preserves declared family/layout for NULL-only and zero-row sources through `declared_family_mask` |
| `ewkb_effective_srids` | Blocking and stream-ordered EWKB export with an optional local-row device Int32 SRID span (`cugeo_geometry_cuda_cuda_geometry_export_desc.effective_srids`) on normalized and `CUGEO_GEOMETRY_CUDA_WKB` storage |
| `geoarrow_declared_type` | A native GeoArrow export of a declared type, `cugeo_geometry_cuda_cuda_geometry_export_desc.geometry_type` |
| `geoarrow_stream_ordered` | The stream-ordered GeoArrow import and WKB export (`stream` of `cugeo_geometry_cuda_cuda_geoarrow_desc` and `cugeo_geometry_cuda_cuda_geometry_export_desc`) and `cugeo_geometry_cuda_stream_failure_status` |
| `geometry_export_wkt` | The WKT and extended WKT export of PostGIS's `ST_AsText` and `ST_AsEWKT` text (`CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKT`, `CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKT` and `cugeo_geometry_cuda_cuda_geometry_export_desc.decimal_digits`) |
| `ring_classification` | Device `cugeo::geometry::cuda::device::classify_ring_binary64` over a closed finite-XY ring accessor; [binary64 arithmetic and lifetime contract](contracts/ring-classification.md) |
| `filegdb_decode` | Bounded device FileGDB geometry fields with explicit quantization and row outcomes, `cugeo_geometry_cuda_geometry_decode_filegdb_device` |
| `filegdb_admit_rejected` | `CUGEO_GEOMETRY_CUDA_FILEGDB_ADMIT_REJECTED` preserves valid rows and reports bounded malformed geometry as marked NULL placeholders; positive row counts require writable row statuses |
| `index_retained_host_bytes` | The host bytes an index retains, `cugeo_geometry_cuda_index_info.retained_host_bytes` |
| `geometry_storage_evidence` | A geometry's storage view carries its published `family_mask` and `axes_mask` (`cugeo_geometry_cuda_cuda_geometry_desc`), and `cugeo_geometry_cuda_geometry_fill_device` reports a shape's masks as the filled geometry's evidence, refusing a row outside them |
| `geometry_wkb_storage` | `CUGEO_GEOMETRY_CUDA_WKB` fill/borrow/gather transport complete WKB records and sparse NONEMPTY NaN-Point facts; info reports exact payload bytes, and blocking Int64 Arrow export emits ISO/EWKB in either byte order |
| `region_pairs_device` | The row-aligned topology predicate over two prepared region indexes and device row maps, `cugeo_geometry_cuda_evaluate_region_pairs_device` |
| `make_valid_device` | The default linework repair of Polygon and MultiPolygon rows to WKB storage, `cugeo_geometry_cuda_geometry_make_valid_device` |
| `geometry_derive_boundary` | Planar XY Point/Polygon/MultiPolygon Boundary with exact copied XY and PostGIS types; `storage_facts` certifies EMPTY-only collection roots |
| `geometry_derive_unary_union` | The per-row areal `ST_UnaryUnion` of XY Polygon and MultiPolygon rows, `CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_UNARY_UNION` of `cugeo_geometry_cuda_geometry_derive_device` |
| `geometry_derive_intersects_operand` | Rows that `CUGEO_GEOMETRY_CUDA_INTERSECTS` reads as rows of any family, GeometryCollection rows of WKB storage included, each pair locating Points by PostGIS's rule for the two rows' input families, or, with `CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_STORED_ROWS`, Point, LineString, Polygon and MultiPolygon rows as stored for any operation, `CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_INTERSECTS_OPERAND` of `cugeo_geometry_cuda_geometry_derive_device` |
| `geometry_derive_convex_hull` | The per-row exact convex hull of rows without a Z ordinate, in PostGIS `ST_ConvexHull`'s form, `CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_CONVEX_HULL` of `cugeo_geometry_cuda_geometry_derive_device` |
| `collection_extract_device` | The Point, LineString or Polygon components of any rows, GeometryCollection rows included, to WKB storage, `cugeo_geometry_cuda_geometry_collection_extract_device` |
| `geometry_union_groups` | The grouped union of Polygon and MultiPolygon members, PostGIS's `ST_Union(geometry)` aggregate per group, `cugeo_geometry_cuda_geometry_union_groups_device` |
| `collection_extract_stream_ordered` | Extraction accepts pending input and publishes device totals and failures without a host read; stream-ordered WKB export consumes them |
| `geoarrow_wkb_stream_ordered` | Stream-ordered GeoArrow WKB import with an explicit accessible payload capacity, `cugeo_geometry_cuda_cuda_geoarrow_desc.wkb_payload_bytes` |
| `geometry_gather_wkb_mixed` | `cugeo_geometry_cuda_geometry_gather_device` gathers mixed WKB and decoded sources into owned WKB storage, retaining logical NaN-Point facts and EMPTY members |
| `geometry_gather_region_layout` | `cugeo_geometry_cuda_geometry_gather_device` gathers Point-layout and region-layout sources into one region-layout geometry (`CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT`) |
| `geometry_gather_point_layout` | `cugeo_geometry_cuda_geometry_gather_device` gathers the NULL and Point rows of Point-layout and region-layout sources into one Point-layout geometry (`CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT`) |
| `geometry_to_geography_device` | Normalize XY of Point, packed Region or WKB storage, preserving rows, dimensions and member structure, `cugeo_geometry_cuda_geometry_to_geography_device` |
| `geometry_source_label` | A geometry identity sharing immutable storage by reference, `CUGEO_GEOMETRY_CUDA_GEOMETRY_RELABEL_SHARE_STORAGE`; either handle may be released first |
| `geometry_relabel_device` | A stream-ordered copy of a geometry under a new identity that neither validates nor reads its rows, `cugeo_geometry_cuda_geometry_relabel_device` |
| `device_free_memory` | The free memory the SDK sizes its work from, with the driver's figures, `cugeo_geometry_cuda_device_free_memory_get` |
| `nearest_all_minimum` | Exact native binary64 minima and an optional inclusive cutoff through `cugeo_geometry_cuda_point_region_nearest_request`; planar XY Point and polygonal pairs, with demanded unresolved distances at or above `FLT_MAX` refused |
| `host_memory` | The host's total and available memory as /proc/meminfo reports it, `cugeo_geometry_cuda_host_memory_get` |

The SDK build writes the capabilities into
`<libdir>/cmake/cugeo_geometry_cuda/cugeo_geometry_cudaConfig.cmake`, and
`cugeo_geometry_cuda_CAPABILITIES` holds them after `find_package`. Building the
`cugeo_geometry_cuda` library first compiles each capability's witness. C interfaces
compile through `cugeo/geometry/cuda/cuda_interop.h`; `ring_classification` compiles
with CUDA through `cugeo/geometry/cuda/device/ring_classification.cuh`. A library
build fails when a witness names a declaration its headers lack. The package
reads only the capability list and never searches header text. A missing
capability ends configuration with:

```text
cugeo_geometry_cuda 0.1.0 at /path/to/install lacks the required capability: wkb_row_states (it provides: wkb_decode_dimensions, wkb_hex_input)
```

The install step also writes `cugeo_geometry_cudaHeaders.cmake` beside the package
configuration, with the SHA-256 of every header it installed. `find_package`
reports the package NOT FOUND, with the reason, when:

- a listed header is missing or its bytes differ, for example after a partial
  install or an edit in the prefix;
- `include/cugeo/geometry/cuda/` holds a file the
  install did not write. Reinstalling an older SDK over a newer one leaves the
  newer SDK's extra headers behind, so install into a fresh prefix;
- `cugeo::geometry_cuda` already exists with another include directory
  or library file, because the project found an SDK in another prefix first.

An inventory that lists no header, empty or never set, is reported the same
way.

The component `test_support` is not a header capability. It names
`cugeo::geometry_cuda_test_support`, the shared native test helpers of
`tests/support/` (stream gate, fault-seam lookups), which only a build with
`BUILD_TESTING` installs. Everything it installs lies under
`<datadir>/cugeo-geometry-cuda/test-support`: the headers in `include/`, their
inventory `cugeo_geometry_cudaTestSupportHeaders.cmake` and the exported targets in
`cmake/`, and in `src/` the sources of the two preloaded fault seams that a
component built against the installed SDK builds in its own tree. These are
the delayed host-to-device copies (`late_h2d_copies.cpp`) and the CUDA
runtime fault seam (`runtime_faults.cpp`, `runtime_faults.hpp` and the call
sites it fails by, `call_site.h`), with their export map
`injector-exports.map`. The functions that build them and register their
tests, `LateH2dTests.cmake`, `RunLateH2d.cmake` and `RuntimeFaults.cmake`,
are in `cmake/`. Requiring it checks that inventory the same way, and reports the
package NOT FOUND when the directory is absent. The rest of the install,
`cugeo_geometry_cudaConfig.cmake` and `cugeo_geometry_cuda_CAPABILITIES` included, is the
same with and without `BUILD_TESTING`, and the cugeo-geometry-cudf dependency
manifest (`tools/native/prebuilt_package_manifest.py`) inventories the
SDK prefix without that directory, so cugeo-geometry-cudf's build identity does not
depend on it either. The tests of cudf-interop and cugeo-geometry-cudf require
`test_support`.

The check covers the files inside the SDK prefix. It does not see a
`cugeo/geometry/cuda/` header in another directory that comes earlier on a
compiler's include path, such as a second SDK copy in an environment's
`include/`.

cugeo-geometry-cudf and cugeo-geometry-velox require their capabilities this way. An engine
that decodes WKB through these interfaces, such as Sirius, requires:

- `wkb_decode_dimensions`, for device WKB decode that keeps Z and M;
- `wkb_hex_input`, when it decodes hexadecimal WKB text;
- `wkb_row_states`, when it scans WKB rows for NULL and EMPTY without decoding;
- `wkb_declared_family`, when a source declares a family for NULL-only or zero-row WKB decode;
- `geoarrow_declared_type`, when it exports native GeoArrow of a type it
  declares;
- `geoarrow_stream_ordered`, when it imports GeoArrow or exports WKB without
  a host wait;
- `geometry_export_wkt`, when it exports geometry as WKT text.

`tests/installed/CheckInstalledInterface.cmake` (`sdk_installed_interface`)
checks a fresh install, relocation, repeated discovery, required capabilities,
header inventories and conflicting prefixes. The independent Rust binding in
`bindings/rust` consumes the C ABI without `cugeo-geometry-execution`. Its presence
does not imply Rust GPU kernels: the reserved cuda-oxide provider returns
unsupported.

## Contracts

`cugeo_geometry_cuda_capabilities` reports the implemented provider/profile/operation/family/
result tuples and their qualification state. The public headers own descriptor,
stream, handle and lease contracts. Operation contracts install beside this
README; supported cases and gaps are specified in each one:

- Geometry: [validity](contracts/validity.md),
  [coordinate constructor contract and capability gap](contracts/geometry-constructors.md),
  [measures and derivations](contracts/geometry-functions.md),
  [Point/Region predicates](contracts/point-region-semantics.md),
  [overlay](contracts/geometry-overlay.md), [union and buffer](contracts/region-union.md),
  [grouped region union](contracts/grouped-region-union.md),
  [MakeValid](contracts/makevalid.md),
  [CollectionExtract](contracts/collection-extract.md),
  [pair area](contracts/region-pair-area.md) and
  [grouped Point hull area](contracts/grouped-point-hull-area.md).
- Query results: [selected DE-9IM relations](contracts/selected-relate.md),
  [prepared fragments](contracts/query-fragments.md),
  [Point-to-Region reductions](contracts/prepared-point-region-reduction.md),
  [Point-to-Region classification](contracts/prepared-point-region-classification.md)
  and [signed count bounds](contracts/count-bound.md).
- Distance and proximity: [pair distances](contracts/distance-pairs.md),
  [DWithin semantics and provenance](contracts/proximity-semantics.md),
  [Point DWithin joins](contracts/point-dwithin-join.md),
  [WGS84 geography](contracts/distance-pairs.md#wgs84-geography),
  [aligned Point metric pages](contracts/point-pair-metric.md),
  [Point metric filtering](contracts/point-metric-filter.md),
  [nearest pairs](contracts/point-region-nearest.md) and
  [fixed-k bound certificates](contracts/point-region-knn-bound.md).
- Private preparation and candidates: [prepared bounds and grouping](contracts/prepared-tree.md),
  [pruning proofs](contracts/proximity-index-proof.md),
  [lazy index selection](contracts/proximity-index-selection.md),
  [Morton ranges](contracts/proximity-morton-range.md) and the
  [point-quadtree strategy](contracts/quadtree-candidate-index.md).
- Resources: [allocation accounting](contracts/allocation-accounting.md) and
  [stream failure retirement](contracts/resource-retirement.md).
- WKB transport: [SRID policy](contracts/wkb-srid.md).

`cugeo_geometry_cuda_geometry` and `cugeo_geometry_cuda_index` handles support in-process reuse within
their owning context. The [prepared input ownership contract](contracts/prepared-tree.md#prepared-input-ownership)
describes their lifetime and the experimental scope of persisted restoration.

Machine-readable contracts record [status classes](contracts/status-classes.toml),
[capabilities](contracts/capabilities.json), the [numerical profile](contracts/profile.json),
[dependency provenance](contracts/dependencies.json) and the
[archived qualification baseline](contracts/qualified-baseline.json).

`libcugeo_geometry_cuda.so` is the SONAME. Public headers are under `cugeo/geometry/cuda/`;
internal C++ and CCCL symbols are excluded from the ELF export surface.
SDK descriptors carry `struct_size`. Before interpreting any descriptor, each
compiled owner compares its generated `CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST` with the free
scalar `cugeo_geometry_cuda_contract_digest()`. Pass that expected digest as the first
argument of `cugeo_geometry_cuda_context_create`; a null or different digest returns
`CUGEO_GEOMETRY_CUDA_UNSUPPORTED`, clears the context output and leaves the options and
diagnostic untouched.

The general descriptor check accepts a larger structure when its extension
bytes are zero. A short structure or nonzero extension returns
`CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR`. The `cugeo_geometry_cuda_capabilities` output array requires
exact-size records at the current fixed stride. The installed-header inventory
rejects missing, changed and extra SDK headers, including the generated
`cugeo/geometry/cuda/contract_digest.h`.
These are mismatch checks, not a compatibility promise;
interface changes follow the repository's
[direct-interface rule](../../../AGENTS.md#architecture-rules).

`cmake/ContractDigest.cmake` hashes the sorted public `.h` paths and contents,
normalizing CRLF to LF, and configures the digest header in the build tree.
The generated header is installed with the source headers and excluded from
its own inputs. `cugeo_geometry_cuda_CONTRACT_DIGEST` exposes the same value to CMake
consumers. The public-header digest is separate from the whole-SDK source
identity, which also covers implementation, contracts and CMake files.

## Image residency

`libcugeo_geometry_cuda.so`, cugeo-geometry-cudf's `libcugeo_geometry_cudf.so` and its test-support
module are linked with `-z nodelete`, so `dlclose` never unmaps them. This works
around a CUDA 13.1 shared-runtime defect (libcudart 13.1.80, driver 580): after
an image is unloaded, libcudart keeps the host-stub registrations of kernels that
were registered but never launched or queried. If libcudart stays loaded and an
image is later mapped at the same address, the first launch or
`cudaFuncGetAttributes` of such a kernel follows the stale registration: it
faults in `cuLibraryLoadData`, spins, or fails with `cudaErrorSymbolNotFound`,
depending on how the heap and address space were reused. Image size does not
matter; a one-kernel nvcc library reproduces it. Images that embed a private
static runtime are not affected, and libcudf and librmm (static runtimes, and
`STB_GNU_UNIQUE` symbols) are already resident.

Residency is applied in two layers, deliberately:

- Link time, `-z nodelete` (primary): covers every host, including C/C++,
  Python and foreign `dlopen` callers. The `cugeo_geometry_cuda_dso_residency` and
  `cugeo_geometry_cudf_dso_residency_test` ctests enforce it and that the images use
  the one shared libcudart.
- Load time, `RTLD_NODELETE`: the Rust binding's
  `cugeo_geometry_cuda::open_resident_image` opens every SDK and cugeo-geometry-cudf image
  the Rust crates load, so images built without the flag are also safe.
  Hosts that `dlopen` such images themselves should pass `RTLD_NODELETE`.

Consequences: static destructors run at process exit instead of at `dlclose`;
a later `dlopen` of the same path returns the resident image and its static
state, so a file replaced at that path is not reloaded until the process
restarts; and a transient name such as `/proc/self/fd/N` must stay unique for
the process lifetime (the approved-image loader keeps each sealed memfd open for
that reason, one retained image per approved load).

## Identity and qualification

The generated `contract.json` and `build-manifest.json` record a transitive native
source/helper/header/spec/build-file hash, complete CCCL closure, compiler versions,
architectures, numerical/compile/link flags, definitions and measured C11 public
ABI sizes/alignments/offsets. The manifest also records the actual dependency root
as provenance; installed CMake interfaces contain no source-tree include path.
CMake watches all hashed inputs and additions/removals, so incremental builds
regenerate the identity after drift, or reject changed dependency content.

`cugeo_geometry_cuda_build_info` returns the build identity in `cugeo_geometry_cuda_build_info_t.build_contract_json`.
`contracts/qualified-baseline.json` is archived evidence for a five-source
implementation. The generated identity reports `implemented-unqualified`;
compiler admission must fail closed until qualification for this exact
implementation is recorded. Source/build identity is a trusted-code
declaration, not a signature. Release evidence additionally records exact library
and consumer binary hashes plus driver/GPU state and all required execution gates.

The package license is in `LICENSE`; the pinned dependency license and provenance
are under `third_party/cccl/`.
