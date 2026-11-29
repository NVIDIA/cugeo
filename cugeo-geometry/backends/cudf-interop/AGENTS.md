# cudf-interop

`cudf-interop` is the shared C++ bridge between libcudf columns and the
spatial-cuda SDK. It owns sessions over caller resources, SDK handle and lease
lifetimes, stream ordering, geometry identities, WKB column conversion, pair
gathers, column checks and SDK failure classification. It owns neither spatial
meaning and computation nor engine operators, resources or error types.

The [README](README.md) describes the API, contracts, supported libcudf
builds and test commands. [Where things go](../../docs/implementation/where-things-go.md#cudf-interop)
maps code, tests and shared test support.

## Rules

- Keep the library independent of engines, frontends and Rust. Use only
  installed SDK headers. [interop-layers.toml](interop-layers.toml) defines
  the include boundaries, engine-free contracts and source coverage; assign
  covered new sources to layers. From `cugeo-geometry`, run
  `uv run python tools/adapter_layers.py --root backends/cudf-interop` after
  edits. This checks structure, not correctness.
- The caller chooses session options, geometry assurance and SRID. SDK
  sessions allocate device memory from the caller's resource on the stream
  supplied by the SDK; managed memory is refused with `SCUDA_UNSUPPORTED`.
  Keep failed lease releases retained for retry.
- Functions that allocate device memory take a resource; functions that
  enqueue device work also take a stream. Process-current resources are used
  directly only in tests. Route libcudf calls whose temporary-resource
  parameters differ across supported releases through
  [cudf_compat.hpp](src/interop/cudf_compat.hpp), and document the exception
  in the calling function's contract.
- Return SDK statuses and typed mismatch facts, not engine errors or
  message-based classifications. Consumers map failures to their own codes.
  Preserve the exception contracts in the headers. A new SDK status needs a
  row in both [spatial-cuda's table](../cuda/contracts/status-classes.toml)
  and [spatial-cudf's table](../cudf/contracts/status-classes.toml);
  the build generates `contracts/status_classes.hpp` from them.
- Place helpers shared by cuDF-based adapters here and use the SDK's
  `spatial_cuda::descriptor` and handle types. Reuse shared test support from
  `tests/support/` and `SpatialCUDA::test_support`.
- Check changes against both the stock libcudf environment and the patched
  closure described in the [README](README.md#build-and-test).

## Engine adapters

- Prove GPU pass-through using the host engine's ordinary operators before
  adding spatial operators; the [Velox-cuDF smoke check](../velox/examples/cudf_smoke.cpp)
  is an existing validation entry point.
- Disable CPU fallback in adapter tests and assert that the intended operators
  executed on the GPU. Check the resulting rows as well as operator selection.
- Compile spatial fragments through [spatial-execution-c](../../crates/execution-c/README.md).
  Use cudf-interop for WKB binding, pair gathers, leases and allocator bridging.
- Carry geometry across host operators as a declared WKB or GeoArrow column.
- Keep each SDK pair page's result handle alive through construction of the
  gathered output batch for publication to the engine. The
  [Velox probe](../velox/src/exec/join_probe.cpp) releases the row lease
  after gather reads complete and retains the result handle through
  `CudfVector` construction.
- Identify each dependency closure by source commits, ordered patch series and
  hashes; see the [Velox-cuDF manifest](../velox/patches/manifest.json).
- Keep nested CPU timing ranges and GPU spans separate; do not add them to
  compute latency. The [Velox measurement guide](../velox/DEVELOPMENT.md#matched-benchmark-validation)
  names the current ranges and timing boundary.

## Validation

Before changing device interop, resource handling or streams, load the
[GPU engineering skill](../../.agents/skills/cugeo-geometry-gpu-engineering/SKILL.md)
and follow the [spatial-cuda validation gate](../cuda/AGENTS.md#validation-gate).
Also run `ctest -L gpu` in the standalone build and the GPU ctests of every
adapter that links the library; see the [README](README.md#build-and-test)
and [cugeo-velox focused checks](../velox/DEVELOPMENT.md#focused-checks).

For interop buffer changes, run compute-sanitizer `memcheck` and `initcheck`
on `cugeo_cudf_interop_bytes_test`, `cugeo_cudf_interop_wkb_column_test`
and `cugeo_cudf_interop_pair_gather_test`, and `memcheck` on
`cugeo_cudf_interop_stream_order_test`. The stream-order test's host gate
prevents its `initcheck` run from finishing.
`cudf_interop_wkb_column_initcheck` and `cudf_interop_pair_gather_initcheck`
are the `initcheck` runs of the WKB column and pair-gather tests. A test
that needs the GPU to itself carries the label `whole-gpu`, which the merge
gate runs after its lanes ([README](README.md#sanitizer-checks)); run
such tests by hand under `tools/gpu_run --exclusive`.
