---
name: cugeo-raster-gpu-code-review
description: Review cugeo-raster CUDA kernels, GPU I/O adapters, Rust/C ABI device-pointer code, Python CUDA Array Interface bindings, cugeo-proj composition, NPP, cuTile, or cuda-oxide changes. Use for correctness, lifetime, stream, layout, numerical, build, packaging, and performance-risk review; do not implement fixes unless requested.
---

# cugeo-raster GPU Code Review

This skill extends [cugeo-code-review](../../../../.agents/skills/cugeo-code-review/SKILL.md); load both.

Review from the public contract inward. Read the complete changed path and the
nearest reference tests; do not review an isolated `.cu` file without its Rust,
C ABI, Python, build, and cleanup callers.

## Deep-path and standard examples

Paths are relative to `cugeo-raster/`.

- **Wrong results:** sampling and compute kernels (`kernels/cuda/warp.cu`,
  `orthorectify.cu`, `composite.cu`, `sample_minimum.cu`), codec decode into
  result pixels (`kernels/io/nvtiff.cpp`), and the Rust plans that choose
  source windows, masks, nodata and statuses (`src/warp.rs`).
- **Standard:** memory and layout plumbing (`kernels/cuda/memory_resource.cu`,
  `rmm_adapter.cu`, `layout.cu`), storage transport (`kernels/io/cufile.cpp`),
  CUDA context and event handling (`src/cuda/`), tests, benchmarks, and code
  moved without a behavior change.

## Review order

- **Every line of code is a line of maintenance.**
  ([AGENTS.md](../../../../AGENTS.md#architecture-rules), "Keep it simple")

### 1. Contract correctness — blocking

- Does behavior match `docs/pixel-contract.md` for pixel centers, nearest and
  bilinear footprints, exact-edge behavior, ties-to-even conversion, validity,
  any-band nodata, all-band fill, statuses, and tiled/whole agreement?
- Are source/destination dimensions, dtype, bands, strides, pointer, extent,
  bitmap lengths, scratch alignment, window bounds, and every multiplication/
  addition validated without overflow before device access?
- Does a packed-only backend reject nonpacked layouts instead of decoding into
  the wrong addresses?
- Are coordinate failure, outside coverage, nodata, unsupported format, and
  runtime failure still distinguishable?
- Are source and destination alias rules explicit and enforced?

### 2. CUDA context, stream, and lifetime — blocking

- Preparation binds to the intended current context; enqueue detects drift.
- All stages use the caller's explicit stream. No hidden default-stream work or
  device-wide synchronization was introduced.
- Same-stream dependencies rely on ordering; host waits exist only at an API
  boundary that requires completed data or finalized file output.
- Query handles `not ready` separately from error. Wait propagates asynchronous
  failure. Release of outstanding work is defined and safe.
- Rust/Python retain foreign buffers, plans, prepared state, scratch, codec
  streams, decoders, and events through completion.
- A failed foreign decode that may have submitted work is synchronized as its
  API requires before cleanup. Partially constructed handles are released once.
- One-workspace/one-in-flight restrictions are enforced rather than raced.

### 3. ABI and language boundaries — blocking

- No Rust panic or C++ exception crosses the C ABI.
- Every exported function clears and fills `cugeo_raster_error`; null outputs are
  initialized before fallible work.
- Opaque handles use matching create/release ownership. Optional-feature stubs
  remain callable and report `Unsupported`.
- C structs retain exact size/version checks. Existing fields or enum values
  were not reordered or reinterpreted accidentally.
- Python ctypes signatures match the header exactly, and CUDA Array Interface
  validation does not dereference or copy device memory on the host.

### 4. Numerical and memory behavior — high

- Coordinate math remains binary64 where the contract requires it. Fast math,
  FMA, denormal policy, or lower precision requires reference evidence across
  consumer and datacenter GPUs before adoption.
- Thread and byte indexes cannot truncate to 32 bits for realistic large
  rasters.
- Adjacent threads have a plausible coalesced path for the declared interleaved
  or planar layout. Gather-heavy resampling is evaluated as such; do not demand
  an SoA conversion that costs more than it saves.
- No raw allocation/free, synchronous memcpy, scalar device read, or host loop
  appears in a hot per-tile/per-band path without measurement.
- Atomics, shared-memory bank layout, register pressure, launch dimensions,
  branch divergence, and partial tiles are inspected when present.

### 5. Backend and packaging claims — high

- “GPU output” is not described as GPU-only or zero-copy unless storage,
  parsing, compressed-byte transfer, decode, conversion, and output residency
  were instrumented.
- external GDAL oracle work, direct nvTIFF decode, nvImageCodec plugin work,
  and storage transport are reported separately.
- Unsupported/corrupt input does not silently fall back. Backend diagnostics
  report the path actually used.
- `build.rs` emits appropriate native SASS plus PTX for the supported driver/
  toolkit matrix. Optional libraries and experimental compilers do not leak
  into default builds or wheels.
- New dependencies have notices.

### 6. Evidence — high

Require tests proportional to risk: analytic transforms, edge footprints,
strides, masks/nodata/status, tiled/whole agreement, real imagery, non-default
stream, release-before-wait, and independent reference comparison. Runtime
must be exercised outside the sandbox when the GPU is hidden. Compile-only
success is not runtime evidence, and identity-only success is not a complete
sampler qualification.

Performance claims need the identity packet and measurement boundaries from
`$cugeo-raster-performance-baselining`. Treat occupancy, vectorization, fusion,
shared memory, and lower precision as hypotheses until profiled.

## Output

Report findings in the
[cugeo-code-review format](../../../../.agents/skills/cugeo-code-review/SKILL.md#findings-format).
Distinguish blocking correctness/lifetime defects from missing evidence or
optional optimizations. If no findings remain, state the paths and tests
examined plus any residual qualification gaps.
