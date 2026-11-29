# spatial-cudf

`spatial-cudf` validates and executes Rust stage programs over libcudf tables,
composing the installed spatial-cuda SDK for spatial work. It owns the
`scudf_*` C ABI, CPU admission, stage runtime, file sources and GeoParquet
writing, context memory routing and accounting, build identity, and libcudf
patches. Rust owns SQL meaning, selection and retry decisions; libcudf owns
dataframe primitives and the SDK owns spatial computation.

Read the [README](README.md) for builds, installed dependencies and the
descriptor-validation build, and the [stage contracts](contracts/README.md)
for stage semantics and refusals. [Where things go](../../docs/implementation/where-things-go.md#cugeo-geometry-cudf)
maps code, tests, fixtures and tools.

Before changing kernels, device memory, streams, spill or numerics, load the
[cugeo-geometry-gpu-engineering skill](../../.agents/skills/cugeo-geometry-gpu-engineering/SKILL.md)
and follow the [spatial-cuda validation gate](../cuda/AGENTS.md#validation-gate)
with the deltas below.

## Key concepts

- **Admission**: validators decide whether a stage program meets an
  implementation's contract and name the stage, implementation, operation
  and reason when it does not.
- **Status taxonomy**: the [status contract](contracts/statuses.md) and
  [status-class table](contracts/status-classes.toml) define refusal,
  evaluation, resource and internal errors, SQLSTATE and retry behavior.
  Host allocation failures include a context allocator refusal, exhausted
  libcudf staging memory and `SCUDA_HOST_ALLOCATION_FAILED` from the SDK;
  raise this backend's own failures as `HostAllocationFailed`.
- **Stage roles**: breaker, streamed, resident, paged, partitioned.
- **Materialized stage**: a delivery property of a stage's output relation,
  part of the program digest.

## Admission and execution

- Decide program admission from CPU-available facts in native validation and
  `StagePlan`, before device work. Keep those sources CPU-only and list them in
  `cmake/cpu-admission-sources.txt`, which `crates/cases/build.rs`
  also compiles. Runtime data and SDK capabilities can still cause refusals.
- Change native validators, Rust validation and Select together. The program
  records are in `include/spatial_cudf/api.h`, validation in
  `src/program_validation*.cpp`, and planning and runtime in
  `src/stage_plan/`; the Rust ABI mirror and validators are in
  `crates/execution/src/data/c_abi/`.
- Use the [status contract](contracts/statuses.md) and
  [status-class table](contracts/status-classes.toml) for refusal classes,
  SQLSTATE, retry and SDK-status mapping. For an SDK status, update the table
  and use the `map_<context>_status` the build generates into
  `status_classes.hpp`.
- Put shared cuDF-to-SDK column layouts, WKB descriptors, geometry exports,
  pair-page borrows and lifecycle helpers in
  [cudf-interop](../cudf-interop/AGENTS.md), and extend SDK helpers at their
  owner. Add missing dataframe or spatial capability to libcudf or the SDK.
- Each stage contract states semantics, differences from PostgreSQL,
  nonclaims and its enforcing implementation.

## Memory, streams and the C boundary

- Allocate with the context or query resource and execution stream, not the
  process current resource. The device router installs only over RMM's
  initial resource and leaves an application's current resource alone.
- Classify CUDA runtime and driver out-of-memory errors through
  `src/cuda_status.hpp`; use `require_cuda` in `src/cuda_failure.hpp` for
  runtime calls and `cuda_status_class` for driver results. Limit and pool
  refusals raise `rmm::out_of_memory` so spill and retry can run.
  `src/api_boundary.hpp` and `src/cuda_exhaustion.hpp` classify exhaustion
  raised by libcudf, Thrust and CCCL. Check kernel launches before the next
  CUB call, which can otherwise report a pending launch error as
  `cudaErrorInvalidDevice`.
- The fallible core listed in `cmake/CheckCoreAllocationPolicy.cmake` uses PMR
  owning containers and avoids raw `new`, `make_unique` and `make_shared`.
  Check materialization row counts against `INT32_MAX` before allocation or
  narrowing for libcudf.
- Keep host buffers alive and unchanged until any asynchronous device read
  has passed. Fix lifetime at its owner rather than hiding its effects.
  Do not call nullable `cudf::merge` while libcudf's own host-source lifetime
  is unsafe; report the defect upstream. Consult and maintain the
  [host-source audit](#host-sources-of-device-reads): add each new host source
  of a device read and why it outlives the read.
- Convert exceptions to `scudf_status` at `src/api_boundary.hpp`; publish
  output handles only after success.

## Interfaces

- Keep `api.h` C99. For ABI changes, update callers, validators and exports;
  the builds generate the Rust mirror and the descriptor layout pins.
  A new enumeration follows a typedef of its narrowest fixed-width carrier;
  fields and parameters use that typedef. The generator does not check this
  convention. Installed C and C++ clients are in `tests/installed-client/`.
- Follow [BUILD_IDENTITY.md](BUILD_IDENTITY.md) for serialization and fixture
  regeneration. The [README](README.md#dependency-manifest) describes the
  installed dependency roots, SDK prefix and manifest. A libcudf patch needs
  an ID in `patches/patch-ids.json`, a manifest entry and a validator or
  contract test.
- `patches/` holds explicit-resource routing patches and fixes of libcudf
  defects that change a result, leak or fail the build, each with a removal
  condition. A libcudf defect that fails only a sanitizer run is not patched:
  a `spatial_cudf_libcudf_defect_*` ctest reproduces it on the linked libcudf
  and fails once libcudf fixes it, and a sanitizer ctest that reaches it turns
  off only the check it trips, naming that ctest as the condition to turn the
  check back on. A build-system-only defect is handled by the build, never by
  a patch.
- Use the SDK's `SpatialCUDA::test_support` for stream gates and seam lookups,
  cudf-interop's `tests/support/` for lifecycle fakes, and
  `tests/support/failing_resource.hpp` for a failing PMR resource.

## Host sources of device reads

On CUDA 13 libcudf copies host data with `cudaMemcpyBatchAsync` and
`cudaMemcpySrcAccessOrderStream` on any non-default stream, pageable sources
included, and so does RMM from 26.12 (`rmm::device_buffer` from a host
pointer, `rmm::device_uvector::set_element_async`, `rmm::device_scalar`
values): the source is read when the stream reaches the copy, which may be
after the call returns. A plain `cudaMemcpyAsync` from pageable memory reads
its source before it returns; one from pinned memory reads it in stream order.
Each reason below holds for every supported libcudf and RMM.

Each production call in spatial-cudf, cudf-interop and cugeo-velox that hands
host memory to a libcudf API or to such a copy, and why the source outlives
the read. Files are under `backends/`; a call is named by its function or the
subject of its error.

| Call | Host source | Reason |
| --- | --- | --- |
| `spatial-cudf/src/arrow_table_import.cpp` "copy Arrow buffer to the device" (`Registration::copy_bytes`) | the caller's CPU Arrow buffers (possibly pinned), a CUDA array's host buffer-pointer table or final view-size metadata, or `HostViewBuffers` | owned until a stream sync: the survey or completion of each batch/slice synchronizes after the copies; `HostViewBuffers` stays live through completion, with a wait-on-unwind guard destroyed before it; caller buffers and pointer tables stay live until registration returns |
| `spatial-cudf/src/arrow_table_import.cpp` "initialize an Arrow batch's facts" (`Registration::survey`) | `BatchFacts::host` | owned until a stream sync: the survey's, "read an Arrow batch's facts"; a pageable `cudaMemcpyAsync` besides |
| `spatial-cudf/src/arrow_table_import.cpp` "initialize EWKB SRID words" (`SridScans::scan`, the first scan) | `SridScans::host_` | owned until a stream sync: `SridScans::complete`'s; a pageable `cudaMemcpyAsync` besides |
| `spatial-cudf/src/cudf_compat.hpp` `ascending_lower_bound`, `ascending_upper_bound`: every `cudf::lower_bound` and `cudf::upper_bound` (`stage_aggregate.cpp`, `stage_carried_geometry.cpp`, `stage_knn_candidates.cpp`, `stage_knn_join.cpp`, `stage_member_grouping.cpp`, `stage_region_pair_areas.cpp`, `stage_spool_set.cpp`, `stage_values_frame.cpp`) | order and null-order vectors | `static const` |
| `spatial-cudf/src/cudf_compat.hpp` `sorted_order` (`ordered_limit.cpp`, `point_region_knn_average_top_k_drain.cpp`, `point_region_knn_average_top_k_execute.cpp`, `stage_frame_ops.cpp`, `stage_knn_candidates.cpp`, `stage_knn_join.cpp`, `stage_window.cpp`, `stage_window_exact.cpp`) and the strict build's `cudf::sorted_order` in `ordered_limit.cpp` | the caller's order and null-order vectors | synchronizing API: libcudf reads one key's policies, and copies those of nested keys, on the host; for several keys, and in the strict 26.12 build, libcudf synchronizes after its upload |
| `spatial-cudf/src/csv_source.cpp` "CSV upload" | file bytes | owned until a stream sync |
| `spatial-cudf/src/fgb_properties.cu` "FlatGeobuf property upload" | property vector | pageable `cudaMemcpyAsync` |
| `spatial-cudf/src/filegdb_columns.cu` "FileGDB field metadata upload" (`read_columns`) | `fields` vector | owned by `read_columns` until its stream sync, on success and failure; pageable `cudaMemcpyAsync` |
| `spatial-cudf/src/flat_key_groups.cu` "stage flat key grouping" | key column descriptors | pageable `cudaMemcpyAsync` |
| `spatial-cudf/src/flatgeobuf_source.cpp` "FlatGeobuf feature staging" and the offsets after it | feature bytes and offsets | owned until a stream sync |
| `spatial-cudf/src/geopackage_decode.cu` uploads of row, fragment and type maps | selected row/fragment vectors and the source plan | owned through the staging stream sync, including its failure retirement; KvikIO futures retire before device staging buffers |
| `spatial-cudf/src/geojson_source.cpp` "GeoJSON staging copy" | file bytes | owned until a stream sync |
| `spatial-cudf/src/kml_structure.cu` "KML layer map" and "KML field map" | compact layer bindings and field-key map | owned until the structure publication stream sync, with an explicit stream retirement before unwinding on failure |
| `spatial-cudf/src/osm_pbf_decode.cu` Blob descriptor buffer constructor | `Catalog::blobs` | owned by the open state through decode completion; inflation's status check synchronizes before any later allocation or return |
| `spatial-cudf/src/osm_pbf_decode.cu` "OSM PBF block metadata upload" and "OSM PBF block extents upload" | `blocks` vector | pageable `cudaMemcpyAsync`; vector also stays live through survey/record status synchronization |
| `spatial-cudf/src/parquet_source_filtered_read.cpp` "upload Parquet row gather map" | a batch's row positions | owned until a stream sync, on failure too |
| `spatial-cudf/src/file_staging.hpp` (`FileStager::copy`), pageable branch, Shapefile/FileGDB callers | staging vector | pageable `cudaMemcpyAsync` |
| `spatial-cudf/src/file_staging.hpp` (`FileStager::copy`), pinned slots, Shapefile/FileGDB callers | pinned slot | owned until a stream sync: a slot is refilled or freed only after the event recorded behind its copy, or the stream, completes |
| `spatial-cudf/src/filegdb_source.cpp` "FileGDB row-map upload" (`stage`) | `rows` vector | owned until the "FileGDB row-map upload retire" stream sync; pageable `cudaMemcpyAsync` |
| `spatial-cudf/src/spill_store.cpp` "copy spill from host" | spilled host extents | owned until a stream sync |
| `spatial-cudf/src/spill_store.cpp` "copy spill file read" | file staging buffer | owned until a stream sync, per batch and on failure |
| `spatial-cudf/src/stage_plan/stage_aggregate_finish.cpp` "upload aggregate Numeric text" | offsets, chars, mask | owned until a stream sync |
| `spatial-cudf/src/stage_plan/stage_arithmetic.cpp` "Float64 program upload" | program vector | pageable `cudaMemcpyAsync` |
| `spatial-cudf/src/stage_plan/stage_exact_numeric.cu` "numeric to float8 status" and "write numeric float8" | status words, values | owned until a stream sync |
| `spatial-cudf/src/stage_plan/stage_geometry_functions.cpp` "upload geometry type names" | `chars` through `rmm::device_buffer`; `offsets` | `static const` (`type_name_table`) |
| `spatial-cudf/src/stage_plan/stage_hull_vertices.cpp` "hull group offsets" and `spatial-cudf/src/stage_plan/stage_member_grouping.cpp` "keyless member group offsets" | offsets | owned until a stream sync |
| `spatial-cudf/src/stage_plan/stage_row_errors.cpp` "write row error names" | packed remapped codes and witness maps | owned until the batch stream sync after all device slices and witness gathers; a wait-on-unwind guard retires queued uses before staging is released on failure; recursive witness frames have their own compaction boundaries |
| `spatial-cudf/src/stage_plan/stage_spool_set.cpp` "hash span bounds" | bounds | owned until a stream sync |
| `spatial-cudf/src/stage_plan/stage_values_geometry.cpp` "upload constant coordinate row" | the row | owned until a stream sync |
| `spatial-cudf/src/stage_plan/stage_window_kernels.cu` "window group offsets" | offsets vector | pageable `cudaMemcpyAsync` |
| `spatial-cudf/src/table_materialization_ops.cpp` `copy_host_to_device` (`native_table_state.cpp` host columns and masks) | the caller's Arrow buffers, internal masks | owned until a stream sync: the import synchronizes before it returns and while unwinding |
| `rmm::device_scalar` initial values (`stage_exact_arithmetic.cu`, `stage_exact_numeric.cu`, `stage_exact_sums.cu`, `stage_numeric_group_keys.cu`, `stage_numeric_keys.cu`, `stage_window_kernels.cu`, `stage_window_range.cu`, all under `spatial-cudf/src/stage_plan/`) | `exact::kNoError` (`stage_exact_columns.cuh`), `kOneBlock`, `clear` | static storage: `inline constexpr` or function-local `static constexpr` |
| `spatial-cudf/src/geojson_properties.cu` `set_value_to_zero_async` | none | a memset |
| `cudf::*_scalar` values (spatial-cudf, `cugeo-velox/src/exec/function.cpp`, `cugeo-velox/src/interop/function_values.cpp`) | the value | read before the constructor returns: before libcudf 26.10 by RMM's pageable `cudaMemcpyAsync`, from 26.10 into the scalar's own pinned buffer |
| `spatial-cudf/src/stage_plan/stage_window_aggregates.cpp` `running`: `cudf::groupby::groupby::replace_nulls` | the replace-policy vector | read on the host: libcudf picks each column's fill direction from it |
| `cudf-interop/src/interop/columns.cpp` `batch_null_count` | the mask pointer | synchronizing API: it returns the counts on the host |

libcudf's own host vectors (`cudf::detail::make_host_vector` and the
factories over it) are pageable above its allocate-host-as-pinned threshold.
When a visible device reads pageable memory through the host's page tables
(`cudaDevAttrPageableMemoryAccessUsesHostPageTables`),
`src/pinned_host_fallback.hpp` raises that threshold to
`kStreamOrderedHostVectorBytes` (16 MiB) at context creation and at the start
of every call, so those host vectors are pinned and freed in stream order.
That covers libcudf host vectors up to 16 MiB released before their copy, the
class the contiguous split's fault on GB300 belonged to. It does not cover
libcudf host vectors above 16 MiB, nor pageable sources that are no host
vector, such as `preprocessed_table::create`'s policy vectors below; each of
those needs its own reason in this section.

Calls that pass only device columns, scalars and empty policy vectors
(`cudf::gather`, `cudf::scatter`, `cudf::sort` and `cudf::sorted_order` with
`{}`) pass no host memory a copy reads. No production code calls
`cudf::merge`: in libcudf 26.10.02 its nullable case uploads a block-local
null-order copy and launches the merge without a synchronization.

`preprocessed_table::create`, which orders several keys and sorts a groupby's
keys, and `cudf::concatenate` synchronize the uploads of the host vectors
they release ([rapidsai/cudf#23718](https://github.com/rapidsai/cudf/pull/23718)).

## Adding a stage implementation

Update the ABI codes and records, CPU validation and `StagePlan`, runtime,
Rust mirror and Select, and stage contract together. Add its cases to the
stage oracle (`tests/fixtures/stage_oracle/oracle_*_cases.py`, stored answers in
`stage_oracle.inc`) and regenerate program pins via
[spatial-cases](../../crates/cases/AGENTS.md); exercise the stage
resident and streamed in a `gpu`-labelled live test.

## Registering a test

Register a test in files beside its source, never in a shared module:
`tests/<stem>.native.cmake`, `tests/<stem>.runtime.cmake` and
`tests/<stem>.sanitizer.cmake` hold the ctest entries and sanitizer entries of
the source `tests/<stem>.cpp`, `.cu` or `.py` (`tools/` for a script under
`tools/`). The `Native`, `NativeRuntime` and `Sanitizer` modules in `cmake/`
load their kind's files in sorted order through
`spatial_cudf_include_registrations`, and keep only what several tests share.
Configure fails on a registration file with no source beside it or that adds
no target and no test, and on any `.c`, `.cpp`, `.cu` or `.py` under `tests/`
or `tools/`, nested directories included, that no target compiles and no
registered script command names. A source that is neither, such as a helper
module or a fixture generator, is listed with its reason at the
`spatial_cudf_check_test_sources_registered` call in `CMakeLists.txt`; an entry
there that does not exist, or that a target compiles or a command runs, fails
configure. A script runs in an entry registered through
`spatial_cudf_add_test_command` or `spatial_cudf_add_test`.

## Validation gate deltas

Check ABI, descriptor and install changes with the dependency-free build
before native GPU runs. Label device tests `gpu`. For allocation and spill
changes, include `tests/failure_injection_test.cpp`,
`tests/native_memory_test.cpp` and `tests/spill_store_test.cpp` in the focused
run.
