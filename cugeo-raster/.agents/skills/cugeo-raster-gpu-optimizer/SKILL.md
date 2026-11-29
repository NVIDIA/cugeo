---
name: cugeo-raster-gpu-optimizer
description: Profile and optimize an existing cugeo-raster CUDA compute or accelerated-I/O path. Use for kernel tuning, tile/workload shape, launch geometry, memory traffic, synchronization, allocation, codec throughput, cugeo-proj composition, or comparisons among owned CUDA, NPP, cuTile, cuda-oxide, nvTIFF, and nvImageCodec.
---

# cugeo-raster GPU Optimizer

Optimize the end-to-end raster path before polishing an isolated instruction.
Read the target implementation, caller, ownership layer, fixture/reference,
and current benchmark evidence completely.

## Establish the measurement boundary

Name every stage that matters:

```text
storage read -> container parse -> compressed-byte transfer -> decode
-> layout conversion -> source-window/coordinate generation -> reprojection
-> sampling/mask/status -> output transfer or encode -> file finalization
```

For compute-only work, explicitly exclude I/O rather than leaving the boundary
ambiguous. Measure cold compilation/initialization separately from warmed
steady state. Use CUDA events on the caller stream for device stages and a host
monotonic clock for end-to-end/file boundaries. Synchronize once at the stated
boundary, not between same-stream stages.

Use `$cugeo-raster-performance-baselining` before citing deltas.

## Optimize in this order

- **Every line of code is a line of maintenance.**
  ([AGENTS.md](../../../../AGENTS.md#architecture-rules), "Keep it simple")

### 1. Physical raster shape

- Is work scheduled by output pixel/tile while source windows include the
  precise interpolation halo?
- Are tiny tiles causing launch, parse, or allocation overhead? Are huge tiles
  exceeding the declared memory budget or losing pipeline overlap?
- Are storage tiles/strips decoded repeatedly across neighboring output tiles?
- Does rotated/sheared reprojection cause sparse source gathers that need a
  different source-window or cache strategy?
- Are bands fused appropriately for strict any-band nodata and interleaved
  output, or would a measured planar stage improve access enough to repay the
  conversion?

Fix a wrong workload shape before changing block size or arithmetic.

### 2. Host/device boundaries and synchronization

- Remove D2H decisions that feed back into GPU work. Keep status/counts on
  device until the API boundary.
- Remove waits between same-stream decode, coordinate, and sample operations.
- Replace per-tile `cudaMalloc`/`cudaFree` with caller scratch, reusable arenas,
  or stream-ordered pooling when lifetime semantics are clear.
- Use pinned transfers only when overlap is demonstrated; pinned allocation can
  itself synchronize and must not be placed in the hot loop.
- Use separate streams only for genuinely independent work. Establish cross-
  stream dependencies with events; do not rely on the legacy default stream.

### 3. Memory traffic and locality

- Calculate bytes read/written per output pixel and compare achieved bandwidth
  with the device's measured bandwidth, not a marketing peak alone.
- Check coalescing for status/validity and destination bands. Inspect source
  gather locality for nearest and four-neighbor bilinear access.
- Consider vector loads/stores only with proven alignment and scalar tails.
- Consider shared-memory source tiles only when reuse survives halo, transform,
  and divergence costs. Check bank conflicts and occupancy.
- Reduce repeated coordinate materialization or layout conversion across
  adjacent consumers; keep cugeo-proj scratch and sampler ordering on-device.

### 4. Launch and kernel behavior

- Profile launch duration and achieved occupancy. Occupancy is a constraint,
  not the objective; do not replace a measured block size merely because an
  occupancy calculator chooses another.
- Batch kernels whose useful work is comparable to launch overhead.
- Use grid-stride loops when they improve saturation and preserve pixel/status
  indexing. Guard partial final tiles.
- Inspect register spills, branch divergence at edges/nodata, instruction mix,
  and memory stalls with Nsight Compute/System tools when available.
- Add `const __restrict__`, launch bounds, ILP, warp primitives, fusion, or
  cache hints only where aliasing and profiling justify them.

### 5. Algorithm/backend choice

Compare identical contract subsets:

- owned CUDA is the correctness baseline;
- NPP is valuable only for its supported packed valid-interior cases;
- cuTile must include JIT/AOT/cache and runtime packaging costs;
- cuda-oxide must include compiler isolation and artifact/runtime costs;
- direct nvTIFF and nvImageCodec must be compared end to end, not merely by
  decode kernel time;
- GDAL is an independent external oracle only, never a portable runtime path.

Do not tune a backend that cannot express the required masks, nodata, statuses,
layouts, or stream ownership unless it remains an explicitly narrower fast
path with visible selection.

## Correctness rail

Every candidate run must reproduce the same pixel/status/validity hashes or
tolerance contract before its timing is usable. Include awkward sizes, partial
tiles, edge centers, fractional interpolation, padded strides, and real
imagery. Re-run GPU measurements through approved host execution when the
sandbox hides the device.

## Deliverable

Report findings by expected end-to-end impact. Include current evidence,
measurement boundary, concrete rewrite, predicted mechanism, observed result,
and regressions/capacity changes. Never invent a speedup. Record rejected
experiments as notes on the tracker issue only when the evidence will help the
next iteration, in the [terse style](../../../../docs/site/agent-workflow.md#terse-tracker-text).
