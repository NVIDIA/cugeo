---
name: cugeo-geometry-gpu-engineering
description: Rules for designing, implementing, and reviewing GPU-native algorithms and CUDA code in cuGeo. Use when writing or changing kernels, device passes, CCCL calls, memory, pool, or stream handling, exact or robust predicates, spatial joins and indexes, constructive geometry (overlay, union, buffer, clip, hull), or GPU aggregation and numerics, and when deciding how a PostGIS, GEOS, or PostgreSQL operation runs on the GPU.
---

# cuGeo geometry GPU engineering rules

The reference engines define cuGeo's answers (see the mission in the
repository's [AGENTS.md](../../../../AGENTS.md)). cuGeo designs its algorithms
for the GPU, starting from the data.

Before you start, read [cugeo-geometry/AGENTS.md](../../../AGENTS.md), the `AGENTS.md` of the
component you are changing ([spatial-cuda](../../../backends/cuda/AGENTS.md),
[spatial-cudf](../../../backends/cudf/AGENTS.md) or
[cugeo-velox](../../../backends/velox/AGENTS.md)),
[the geometry engine architecture](../../../backends/cuda/architecture.md)
and the `contracts/` file of the operation you are changing. Contract-first
design, the engine layering and the validation gate (correctness before
performance, sanitizers, evidence) live in the component `AGENTS.md`.

- **Every line of code is a line of maintenance.**
  ([AGENTS.md](../../../../AGENTS.md#architecture-rules), "Keep it simple")
- **Pointers.** Each rule names its canonical implementation. Read that code before you
  write similar code.
- **Paths.** Paths that start with `src/`, `tests/`, `cmake/` or `contracts/` are under
  `cugeo-geometry/backends/cuda/`. Other paths are under `cugeo-geometry/`.
- **Changes.** When a rule changes, replace it in place under the same name.

## Answer contract

- **Reference algorithms are specifications.** Read a reference algorithm for its
  meaning and design the computation from the data and the GPU.
- **Exact topology.** Predicates, containment, noding and validity are exact or
  certified. Constructed coordinates carry a declared tolerance or grid (the "Numerics"
  section of `contracts/geometry-overlay.md`).
- **Explicit order.** Output order comes from an explicit key, or the contract declares
  it unspecified. Ring and part order is one parameter, `region_union::OrderingPolicy`
  (`src/device/region_union.h`), applied in the L5 assembly
  (`src/device/region_union_order.cu` and its helpers in
  `src/device/region_union_internal.cuh`).
- **Bits where cheap or required.** Match the reference's last bits when that is cheap,
  for example `ST_Length`'s segment lengths summed in vertex order
  (`src/device/geometry_functions.cu`). Where matching would cost
  parallelism, state a tolerance against an exact model instead, as `ST_Area` does
  (`src/geometry/ring_area.cuh`, `contracts/geometry-functions.md`, "Area").
  - Pay for reference ring order or vertex parity only where a consumer is
    order-sensitive or semantics require it. Otherwise keep the GPU algorithm and
    document the difference in the contract.
  - A topology difference is a defect.
- **One quantity, one engine.** Compute a quantity with one engine whatever the plan, so
  that its bits do not depend on the plan. Pair overlap areas, for example, run through
  the union engine's area sink (`OutputSink::row_areas`,
  `src/device/region_overlay_areas.cu`).

## Decomposition and work items

- **Smallest work item.** Make the work item an edge, a segment, a candidate pair or an
  edge block, so that no single item is as large as the input. See the segment pieces
  of `segments::clip_count` in `src/device/segments/ring_clip.cu` and the candidate-pair
  tests in `src/device/region_union_noding.cu`.
- **Count, scan, write.** Each item counts its outputs. A scan, segmented by owner
  offsets, gives positions, and a second pass writes, so no item needs a capped
  per-thread output array. Use `segments::exclusive_scan` and `segments::select_flagged`
  (`src/device/segments/primitives.cuh`).
- **Facts once per column.** Compute per-ring and per-row facts (box, orientation,
  counts, chunk boxes) once per column with warp or segmented reductions, and have every
  consumer read them. See `segments::RingFacts`, `segments::ring_chunks` and
  `segments::ring_chunk_facts` (`src/device/segments/ring_facts.cuh`).
- **Index, then refine.** Turn "for each A, for each B in the row" into an index query
  that yields candidate pairs, then exact refinement per pair, then a fold per owner. See
  `src/device/region_union_holes.cu` over the per-row tree in
  `src/device/region_union_index.cu`.
- **Parallel inside a large row.** Give a large row more parallelism inside the engine: a
  per-row index, a thread or warp per candidate pair, a warp per ray. A column past the
  index width runs by ranges of whole rows (`Options::max_points`,
  `src/device/region_union_ranges.cu`).
- **Warp for fan-out, thread for chains.** Give an item a warp when its inner work fans
  out (tree children, 32 edges, a ballot over blocks). Give it a thread when the inner
  work is a dependent chain. See `src/fragments/point_region_group.cuh`.
- **Device-wide queue for skewed items.** When item cost varies by orders of magnitude,
  put items in one device-wide queue that resident warps or lanes claim. See `run_items`
  in `src/device/region_pair_relate.cu`, and `run_persistent_lane` in
  `src/fragments/persistent_lanes.cuh`.
- **Measured small-item path.** A per-thread sequential path for small items is valid
  when its threshold comes from a measured sweep (`segments::kStreamPoints` in
  `src/device/segments/ring_clip.cuh`).
- **Reported locality.** A locality ordering, such as the Morton order of
  `src/geometry/morton_code.h`, keeps output positions from the original order and
  reports when it declines (`point_order_declines`,
  `contracts/prepared-point-region-classification.md`).

## Filters, exact refinement and exact arithmetic

- **Filter, then refine exactly.** A cheap pass (boxes, outward-rounded FP32 boxes,
  coverage cells, bound certificates) discards only what it proves irrelevant. The exact
  evaluator decides the rest. See `src/geometry/point_region_coverage.cuh` and
  `contracts/point-region-knn-bound.md`.
- **Conservative in the refinement's arithmetic.** A filter bound must cover what the
  exact path actually computes, rounding included, in the same number format. For
  example, round the probe through `geometry::point_box` and compare box to box. See also
  `src/device/point_region_knn_witness.cuh`.
- **Named predicates.** Decide geometry with the named L0 predicates, chosen by name:
  `orient_exact` and `orient_finite` (`src/geometry/region_region.cuh`), `orient_unbounded`
  (`src/geometry/unbounded_orientation.cuh`), the planar primitives
  (`src/geometry/planar_numerics.cuh`) and `geometry::grid`
  (`src/geometry/grid_predicates.cuh`). A new tolerance constant is a design change.
- **Exact representation over iteration.** When floating construction cannot be
  certified, move the computation to a representation where it is exact. Do not iterate
  or widen tolerances. Snap rounding uses a per-row power-of-two integer grid
  (`geometry::grid`, `src/device/region_union_snap.cu`,
  `src/device/region_union_pixels.cu`).
- **Associative exact accumulators.** When a result must not depend on reduction or
  batch order, use an exact, associative accumulator that existing primitives merge,
  decide each value alone, and round once at the end. See `finalize_exact_float8`
  (`backends/cudf/src/stage_plan/stage_exact_float8.cu`), `stage_exact_sums.cu`,
  and the narrow and wide tiers in `stage_exact_number.cuh` and `stage_exact_wide.cuh`.
- **Monotone verdicts.** A search spread over items with early exit uses a verdict that
  the deciding outcome wins whatever the visit order. In `run_items`, a pair settled
  false skips its remaining items.

## Fast paths and row status

- **Shortcut by proof and differential.** Admit a shortcut by a proof over prepared facts
  (boxes, `RingFacts`, candidate pairs, one exact point test), never by a tolerance. A
  differential test runs the general path with the shortcut off. See the far-block
  skipping in `src/device/segments/ring_clip.cu` and `tests/geometry/ring_clip_differential.cu`.
- **Shortcuts in the operation layer.** Shortcuts and operations leave engine state
  to the engine layers.
- **Status per row.** Every pass that can fail records a status per row, and the driver
  decides the outcome by contract (`OutputSink::row_status`, `OnFailure`,
  `src/device/region_union.h`).
- **Rerun only failing rows.** Escalate by gathering the failing rows, running them once
  with a stronger method, and merging them back by row id. Passing rows keep their bytes.
  See `Options::renode` and `Noder::kSnapRounding`, and
  `src/device/region_union_renode.cu`.

## CCCL primitives, layout and hardware range

- **CCCL by default.** Use CCCL for bulk steps: scan, select, reduce, sort, segmented
  reductions and `cuda::atomic_ref`. Call it through the wrappers in
  `src/device/segments/primitives.cuh` (`cub_call`, scans, selects) or the SDK bridge in
  `src/primitives/`.
- **Custom kernels where the work is spatial.** Write a kernel for spatial predicate
  evaluation, topology decode and gather, cooperative cursor traversal, multi-stage
  geometry construction, or a fusion that avoids materializing a large intermediate.
  A loop alone is no reason to replace one. Zero bytes with `cudaMemsetAsync`. A
  kernel that does a generic step (fill, sequence, pointwise transform, validity mask,
  compaction) states its one reason in a comment: a semantics CCCL lacks, a required
  fusion, a measured gain, or an ownership constraint.
- **Radix sort on encoded keys.** Encode composite or geometric orders as integer keys
  and radix sort them. The encoding preserves the comparator's ties and signs of zero.
  See `node_hash` in `src/device/region_union_propagate.cu` and the composite keys in
  `src/device/region_union_holes.cu`.
- **Segmented sort for many small segments.** Sort many small or ragged segments with
  `cub::DeviceSegmentedSort` (`src/device/grouped_point_hull.cu`). With 64-bit offsets it
  sizes each segment with 64 bits, so no segment size is bounded at INT32_MAX. Where its internal host
  synchronization would sit on a critical path, use a radix sort over a composite key
  instead.
- **SoA geometry.** Store coordinates as structure-of-arrays with row, part and ring
  offsets (`GeometryColumn`, `src/geometry/geometry_column.h`). Find owners with
  `segments::last_at_most`.
- **Budgeted registers.** Read the `-Xptxas=-v` report before and after a change (enabled
  in `backends/cuda/CMakeLists.txt`). Give call-heavy kernels the registers they
  need with `__launch_bounds__`. Where the best minimum blocks per SM differs
  between devices, compile one variant per value and launch the one
  `KernelResidency` (`src/fragments/kernel_residency.cuh`) picks from the
  device's attributes, as `run_items` does; no `__CUDA_ARCH__` check picks a
  tuning value. Keep rare exact tails
  `__noinline__`, as `orient_unbounded` is, because a kernel's registers cover every
  callee it can reach.
- **Design for the whole NVIDIA range.** FP64:FP32 ratio, memory size and bandwidth, SM
  count, and register and shared-memory budgets vary widely, so performance must not
  depend on any one part.
  - Spend FP64 where exactness requires it. Classify and filter with integer,
    exponent-bit or provably safe FP32 checks, such as `unbounded_detail::rounded_normally`
    (used in `src/geometry/region_region.cuh`) and the outward-rounded FP32 boxes in
    `src/fragments/point_region_group.cuh`.
  - Size launches and lane counts from queried device properties, as `fold_resident_lanes`
    does with `cudaOccupancyMaxActiveBlocksPerMultiprocessor`.

## Memory, pools, budgets and host readback

- **Exact sizes, fixed caps.** Size every allocation from an exact count pass and fixed
  chunk caps, so that results are identical for any chunk size (`Options::chunk_pairs`;
  stage-scoped allocation in `src/device/workspace_scope.h`).
- **Budgets from actual memory.** Measure admission and partitioning against the device's
  actual free memory and the configured limit. Never measure them against constants,
  fixed per-domain shares or worst-case products. See `contracts/allocation-accounting.md`.
- **Exhaustion is the signal.** A fit estimate is a hint. On real allocation failure
  the caller releases, repartitions from measured memory, and retries the same unit
  (`crates/execution/src/file_query/attempt.rs`).
- **Stream-ordered pool.** Allocate device memory from the stream-ordered pool, with
  library temporaries routed into it (`DevicePool`,
  `backends/cudf/src/device_memory_pool.cpp`;
  `backends/cudf/src/device_memory_router.cpp`). Do not call `cudaMalloc` or
  `cudaFree` inside loops.
- **Tuning from the device.** Tile widths, work per launch, page rows and budgets
  come from queried device properties and measured free memory. Callers pass no
  hand-picked constants.
- **Batched readback.** Passes write sizes, totals and failure words into one block. The
  host reads it in one download when it needs the next size (`segments::Readback`,
  `src/device/segments/readback.h`).
- **Control on the device.** Keep cursors, claim loops and progress on the device. The
  host checks once per batch, never with a `<<<1,1>>>` control kernel or a fence per
  tile.
- **Failure-atomic spill.** Spill, split and merge write their output before they remove
  input, so a failure leaves the state whole
  (`backends/cudf/src/stage_plan/stage_keyed_spool.cpp`,
  `stage_merge_spool.cpp`).

## Device correctness

- **Full-warp collectives.** Call a warp collective only where all 32 lanes arrive, with
  warp-uniform loop bounds and identity values from inactive lanes. Never take a mask from
  `coalesced_threads()` or from the lanes that happen to arrive. Inside data-dependent
  loops, use per-thread atomics (`reserve_below`, `src/fragments/pair_slots.cuh`). See
  `full_warp` in `src/device/warp_aggregate.cuh`, tested by `tests/device/warp_aggregate.cu`.
- **Claim loops tested past residency.** Every persistent, grid-stride or claim loop has
  a test with more items than resident lanes, checked against an oracle
  (`fragment_pair_lanes_*` in `cmake/FragmentTargets.cmake`;
  `SCUDA_TEST_REGION_PAIR_GRID_BLOCKS` in `tests/sdk/*.cmake`).
- **Acquire and release across blocks.** Publish a handoff between blocks through
  `cuda::atomic_ref` with an explicit memory order (the arrival counter in
  `src/device/region_union_index.cu`).
- **Fixed floating-point model.** SDK CUDA code defaults to
  `--fmad=false --ftz=false --prec-div=true --prec-sqrt=true`
  (`backends/cuda/CMakeLists.txt`). The `floating_point_source_overrides`
  in `backends/cuda/contract.json` permit FMA in `point_pair_metric.cu`:
  point-pair Length uses natural contraction; Distance retains explicit `_rn`
  arithmetic. Code requiring separate rounding outside those defaults uses
  explicit intrinsics (`__dadd_rn`, `__dmul_rn`), as
  `backends/cudf/src/postgres_float8_accum.cuh` does. Host oracles disable
  contraction. Trigonometry that feeds constructed vertices uses the device
  functions within the operation's stated coordinate tolerance, an exact
  multiple of pi through `sincospi` (`arc_point` in
  `src/geometry/buffer_curve.cuh`).
- **Full binary64 range.** Predicates are exact for every finite input, subnormal
  products and huge ordinates included, or they refuse explicitly. See
  `underflow_safe_sign`, `orient_finite` and `orient_unbounded`.
  - Keys, folds and comparisons state how they treat ±0 and NaN, because `fmin` and
    `fmax` order -0 below +0 (see `node_hash`).
- **Deterministic reductions where needed.** A non-associative operator in a scan or
  reduce is not run-to-run deterministic. Where the contract needs stable bits, fix the
  tree shape (`backends/cudf/src/stage_plan/stage_window_blocks.cu`) or use an
  exact accumulator.
- **Stream-ordered lifetime.** A device buffer, host staging source or pageable upload
  stays alive until its last queued use, on exception paths too (the `Buffer` release in
  `src/providers/live_pages.hpp`).

## Testing

- **Frozen sequential reference.** When you parallelize a sequential algorithm, keep the
  sequential form as a test oracle and require byte identity, not area or fingerprint
  equality (`segments::clip_ring` run on one thread against the batch clip in
  `tests/geometry/ring_clip_differential.cu`; `tests/geometry/hole_placement_oracle.cu`).
- **Independent oracle per layer.** Test each layer against an oracle that shares no code
  with it: exact rationals for L0 predicates (`tests/geometry/grid_predicates.cu`,
  `tests/device/unbounded_orientation.cu`), a CPU reference for L1 primitives, GEOS for
  noding and assembly, PostGIS for operations, and the engine itself for shortcuts. The
  engine architecture document has the full table.
- **Strategy equality.** Alternative strategies behind one interface give identical bits,
  and a test compares them (`tests/geometry/region_union_strategies.cu`).
- **Adversarial corpora.** A corpus for a predicate or construction includes coordinates
  off the integer grid, magnitudes from the smallest subnormal to near `DBL_MAX`, NaN, Inf
  and ±0, one giant row and many tiny rows, many holes, spikes, and coincident edges
  (`tests/geometry/ring_corpus.hpp`).
- **Path reached.** A test of a threshold-triggered path (compaction, paging, rerun,
  decline) shows that the path fires.

## Measuring

- **Interleaved A/B.** On a shared GPU, alternate A and B runs, take the median of at
  least three warm runs, report the spread, and label the result as from a shared GPU.
- **Configuration is part of the result.** Every timing records batch and page
  widths, the device and pinned pool settings, the GPU model and the timer's start and
  end points.
- **First and later queries apart.** Report the first query in a process separately
  from later ones, each preparing fresh state unless reuse is what is measured.
- **Kernel-level evidence.** Read nsys kernel times as well as wall clock. Record what
  moved: kernel time, host syncs and device-to-host copies, allocation calls, registers
  and spills, and peak memory.
- **General fast paths.** Show the fast path is also taken by structurally equivalent
  inputs: renamed columns, other k or thresholds, and data that is not benchmark-shaped.
  Time it there.
- **Advice is a hypothesis.** Adopt a profiler or audit suggestion (`__restrict__`,
  traversal order, layout) only when a measurement shows the gain.
