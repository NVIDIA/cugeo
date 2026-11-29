---
name: cugeo-raster-new-gpu-path
description: Add a new cugeo-raster GPU operation or backend end to end across native implementation, Rust ownership, the C ABI, Python bindings, tests, benchmarks, and documentation. Use for a new sampler, resampler, layout transform, reprojection stage, codec path, or promoted cuTile/cuda-oxide/NPP experiment.
---

# New cugeo-raster GPU Path

Use this checklist when the change is larger than a local kernel correction.
Read `docs/pixel-contract.md`, `docs/architecture.md`, `Cargo.toml`, `build.rs`,
and the closest existing path first.

## 1. Classify ownership

Name the operation and keep it in the correct layer:

- raster sampling, grid transforms, source-window planning, masks, nodata, and
  future orthorectification orchestration belong to cugeo-raster;
- standard CRS parsing and coordinate operations belong to cugeo-proj;
- production metadata/container semantics belong to cugeo-raster; GDAL is an
  external test/benchmark oracle only and must never be a runtime fallback;
- accelerated decode/encode belongs behind an explicit codec adapter;
- NPP, cuTile, and cuda-oxide remain optional comparisons until measured and
  promoted.

Do not add orthorectification without a named use case and fixtures. Do not add
xarray or a new tensor runtime merely to expose Python convenience.

## 2. Freeze the operation contract

Specify:

- input/output grids and pixel-center convention;
- dtype and band behavior;
- accepted row/pixel/band strides or a documented packed restriction;
- interpolation footprint, edge policy, masks, nodata, fill, and status;
- physical work shape and source halo;
- caller-owned allocations and exact scratch estimate;
- context, stream, completion, cancellation/error, and release semantics;
- portable oracle and GPU/backend comparison.

Update `docs/pixel-contract.md` only if stable public behavior changes. Put
roadmaps, investigations, benchmark scratch, and bring-up records in the
tracker: milestones, issues and notes on the issue.

## 3. Implement all required surfaces

- **Every line of code is a line of maintenance.**
  ([AGENTS.md](../../../../AGENTS.md#architecture-rules), "Keep it simple")

For an owned compute path, normally touch:

1. `kernels/cuda/` for device code;
2. a Rust module for validated plans/prepared state/execution ownership;
3. `src/ffi/` plus `include/cugeo/raster/raster.h` for the versioned ABI;
4. `cugeo/raster/_core.py` and `cugeo/raster/__init__.py` only when Python exposure is
   useful;
5. `build.rs`, `Cargo.toml`, `setup.py`, and `pyproject.toml` for an optional,
   narrowly named feature/dependency.

For a foreign CUDA library, keep a minimal C or C++ adapter in `kernels/io/` or
`kernels/cuda/`. Rust owns validation and lifetime policy; the adapter owns
only the foreign handles and API-specific cleanup sequence. Dynamically link
large NVIDIA libraries rather than embedding them, and update
`THIRD_PARTY_NOTICES.md` when adoption changes.

Every compiled feature must still expose safe unsupported stubs through the C
ABI when absent. Adding a symbol is compatible with ABI v1; changing an
existing struct or semantic contract requires deliberate ABI analysis.

## 4. Add acceptance evidence

At minimum cover:

- exact host/reference agreement for successful pixels;
- empty/zero, overflow, bad ABI size, null pointer, insufficient extent,
  unsupported dtype/bands/layout, and out-of-bounds window failures;
- non-default stream and current-context behavior;
- query, wait, release-before-wait, and partial-submission cleanup;
- concurrent prepared objects when the path promises concurrent use;
- mask/nodata/status and unused bitmap bits when applicable;
- whole versus tiled agreement and a partial final tile;
- a real redistributable raster fixture plus synthetic analytic cases.

For codec paths, also use the matrix in `$cugeo-raster-accelerated-io`. For kernel
work, apply `$cugeo-raster-cuda-writing` and review with
`$cugeo-raster-gpu-code-review`.

## 5. Prove performance shape

Correctness promotes a path to usable, not to default. Measure kernel-only and
end-to-end boundaries, warm and cold behavior, allocations, transfers, peak
device/host memory, and layout conversion. Compare identical inputs against the
owned CUDA baseline and relevant NPP/cuTile/cuda-oxide/codec candidate. Use
`$cugeo-raster-performance-baselining`; do not infer a win from device residency.

## 6. Verify packaging and feature isolation

Run the narrow feature alone, no-default, default, and all-feature builds as
applicable. Confirm ordinary installation does not require experimental
compilers or optional codec packages.

```console
cargo check --locked --no-default-features
cargo check --locked --no-default-features --features FEATURE
cargo test --locked --all-features --all-targets
cargo clippy --locked --all-features --all-targets -- -D warnings
tools/test-native.sh
tools/test-wheel.sh
tools/test-gpu.sh --compile-only
```

Run the relevant host-executed GPU harness before claiming runtime support.
Report remaining matrix gaps precisely; never turn unsupported GPU behavior
into a silent GDAL/CPU fallback.
