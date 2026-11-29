---
name: cugeo-raster-cuda-writing
description: Write or modify cugeo-raster CUDA kernels, CUDA-facing Rust/C ABI code, stream lifetimes, device raster layouts, or GPU dispatch. Use for kernels/cuda, src/cuda/, CUDA portions of src/ffi/ and cugeo/raster/_core.py, cugeo-proj device composition, and CUDA build architecture changes. Do not use for codec-only work; use cugeo-raster-accelerated-io.
---

# cugeo-raster CUDA Writing

Build GPU code that preserves cugeo-raster's public raster semantics and caller-
owned execution model. Read `docs/pixel-contract.md`, `docs/architecture.md`,
the nearest existing implementation, and its tests before editing.

## Declare the physical workload

Before choosing a kernel shape, record in the working notes or result note:

- operation and reference semantics;
- work unit: output pixel, source sample, physical codec tile/strip, scheduled
  raster tile, coordinate row, or byte range;
- dtype, band count, positive byte-stride support, and required packed layout;
- source footprint and halo for interpolation;
- validity, nodata, fill, and pixel-status behavior;
- caller-owned buffers, scratch bytes, context, stream, and completion owner;
- expected memory traffic and the smallest meaningful saturation case.

Keep these meanings distinct: TIFF/COG storage tiles, cugeo-raster scheduler tiles,
CUDA thread blocks, and cuTile compile-time tiles.

## Preserve the v1 contract

- Pixel transforms use corner coordinates and evaluate centers at `+0.5`.
- Nearest selects `floor(source_x), floor(source_y)`.
- Bilinear subtracts `0.5`; only neighbors with nonzero weight contribute.
- A clear LSB-first validity bit or nodata in any band invalidates that source
  pixel. Imagery bilinear rejects an invalid mapped pixel, excludes other
  invalid neighbors and normalizes surviving weights. Terrain retains its
  strict contributor rule. Fill every band of invalid output and write its status.
- Preserve unused high bits in the final destination-validity byte.
- Integer bilinear output clamps and rounds ties to even. Do not enable fast
  math, FMA contraction, or reduced precision unless a new tested contract
  explicitly permits it.
- Tile origins must produce bitwise-identical output to whole-grid execution.
- Coordinate failure, outside-source, and source-nodata remain distinct.

Use `size_t`/checked arithmetic for extents and offsets. Validate the entire
positive-stride address range on the Rust side before launch. A kernel may
specialize for packed memory only when its public entry point rejects other
layouts explicitly.

## Execution and ownership

- Accept the caller's explicit CUDA stream; do not create a hidden global
  stream or synchronize the device.
- Bind preparation to the explicit current CUDA context. Reject context drift.
- Queue dependent stages on the same stream instead of inserting host waits.
- Return an execution handle for asynchronous work. `query`, `wait`, and
  `release` must have defined error and completion behavior.
- Retain leases/owners for every foreign allocation until completion. Rust
  ownership alone does not make a raw device pointer safe.
- On partial submission failure, obey the underlying API's completion rule
  before destroying scratch, events, decoder state, or source handles.
- Release may wait, but only for the supplied work/stream; avoid a device-wide
  barrier.

Python remains a thin CUDA Array Interface adapter. Validate shape, dtype,
strides, writability, and producer-stream compatibility without copying or
inventing a second tensor abstraction.

## Choose the implementation layer

- **Every line of code is a line of maintenance.**
  ([AGENTS.md](../../../../AGENTS.md#architecture-rules), "Keep it simple")
- `kernels/cuda/warp.cu`: contract-complete owned CUDA sampling.
- `src/cuda/`: CUDA Driver API preparation, launch, context, event, and lease
  ownership.
- `src/ffi/` and `include/cugeo/raster/raster.h`: versioned C ABI validation and opaque
  handles.
- `cugeo/raster/_core.py`: thin host/CUDA Array Interface bindings.
- `src/cugeo_proj/`: standard CRS device composition; cugeo-raster owns grids,
  source windows, sampling, and raster statuses.
- `kernels/cuda/npp.cu`: restricted comparison adapter, not an automatic
  substitute for the full pixel contract.
- `experiments/cutile` and `experiments/rust-simt`: independent experiments;
  do not make their compilers normal installation requirements without a
  measured promotion decision.

Prefer a small, typed kernel interface behind Rust validation over embedding
policy in CUDA. Mark read-only pointers `const` and `__restrict__` when aliasing
rules actually guarantee it. Optimize coalescing for the declared layout, then
measure before adding shared-memory tiling, vector loads, launch bounds, fusion,
or architecture-specific paths.

## Build architecture

`build.rs` owns CUDA compilation. `CUGEO_RASTER_CUDA_ARCHS` is a comma-separated SM
list; the default emits native `sm_75` and `sm_89` plus `compute_75` PTX. Keep
native SASS for tested targets: a driver may reject PTX produced by a newer
toolkit even when the hardware is supported. Do not silently raise the package
floor when experimenting with CUDA Tile C++ or another newer compiler.

## Verification

Start narrow, then run the applicable matrix:

```console
tools/check-rust-format.py
cargo clippy --locked --all-features --all-targets -- -D warnings
tools/test-native.sh
tools/test-gpu.sh --compile-only
tools/test-gpu.sh --skip-nvimagecodec
```

GPU runtime is hidden in the normal sandbox on the bring-up machine. Use
approved host execution for runtime tests and record `nvidia-smi`, driver,
toolkit, compiled SMs, and feature/library versions. A no-device sandbox result
is not GPU evidence. Add analytic identity, translation, scale, rotation/shear,
edge, nodata/mask, stride, tiled/whole, and non-default-stream cases in
proportion to the change.
