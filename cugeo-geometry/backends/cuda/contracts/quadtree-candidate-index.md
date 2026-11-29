<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Private point-quadtree candidate contract

The prepared Region pair cursor runs the point-quadtree strategy over a right
index whose rows are all Points only when
`CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE=quadtree` forces it (`cugeo_geometry_cuda_candidate_strategy`
in `api.h`); candidate selection never chooses it
(`contracts/candidate-index-selection.md`). In the candidate cost rows
(`benchmarks/index-traversal/cost-model/rows.parquet`) it is the fastest
strategy in a minority of cold `ST_DWithin` Point cells, by at most 1.4x:
mostly 8,388,608 Points under 262,144 probes of one or fewer candidates each,
on the GB10, Thor, RTX 6000 Ada and GB300 MIG slice; warm, with every overlay
built, packed STR or the BVH is faster in all but two cells. The
candidate-query benchmark (`cugeo_geometry_cuda_index_traversal_benchmark`) measures
it too; neither measurement is a qualification claim.

In the Region pair cursor the right index retains one quadtree until its
release. It indexes the min corner of each present row's binary32 box, with
the bounds of those corners as root, depth 16 and leaf capacity 16, and
records the largest side of those boxes. Each query box extends its min sides
by that side, so it holds the min corner of every row box it meets; the
cursor's candidate screen, the BVH's leaf test, then admits exactly the BVH's
candidates.

The index partitions finite, active point rows inside a caller-supplied closed
root rectangle. Construction computes one Morton key per original `uint64_t`
row, assigns inactive rows a reserved key, and uses the central CCCL radix-pair
bridge for one stable key/row ordering pass. The configured maximum depth is
0--31 and leaf capacity is nonzero. Invalid states, nonfinite active points,
points outside the root, cancellation, checked-size overflow, or insufficient
storage make the transaction unpublishable. Empty input has a canonical empty
view. Publication occurs only after stream completion, error and cancellation
checks, and download of the exact active-row count; failure leaves the prior
immutable view unchanged.

CCCL requirements report logical spans. Before publication, the provider must
install its allocator's physical retained page-union and physical build peak
in the immutable payload; selector and telemetry accounting use those physical
values and never infer them from `16 * original_rows`. The retained owner keeps
the address-stable payload descriptor and both selected device arrays alive,
not merely a reference count detached from their storage. After retention and
before the first kernel, its validation callback authenticates that descriptor,
both complete spans, the current CUDA context/device, and the supplied stream;
a forged host or wrong-owner span therefore fails before device traversal.

The implicit hierarchy is the sorted key range: a prefix with at most the leaf
capacity is a leaf; an over-capacity prefix splits in Morton quadrant order
until the maximum depth. Equal maximum-depth keys remain one leaf and preserve
original-row order. No explicit node array or second spatial authority exists.

The common candidate-index cursor snapshots and retains the complete immutable
view identity; the quadtree continuation stores only its validated finite
closed query grid and traversal state. A changed view fails closed and the
query cannot be replaced between pages. Enumeration visits overlapping prefix
cells in stable Morton order and emits original `uint64_t` row IDs. One node
examination or one emitted candidate consumes one work unit. A cooperative
grid of up to 16 CTAs advances the cursor. Each round tests a window of
pending prefix cells in parallel, one per thread: up to 256 cells on one CTA
while the others wait, and up to 4096 across the grid while more are pending.
It publishes whole leaves that precede the window's first internal cell and
replaces every other cell in place by its ordered children. The published
sequence therefore equals a sequential depth-first walk's for every window
and grid width, and once the cursor is done so do its cumulative node, leaf
and candidate counters. A device without cooperative launch, and a grid the
driver refuses as too large, advance the cursor on one CTA. A launch that
fails returns `DeviceError` and leaves no CUDA error pending on the calling
thread; an earlier, unrelated error is neither reported nor cleared.
Each call stops starting new rounds once it has consumed 65,536 work units;
where the quantum, not the capacity, ends a page, the row it ends at depends
on the window and grid width. A
zero-row active slice returns common `Progress`, so the caller can checkpoint
cancellation between bounded slices; it is never hidden by an internal
repeat-until-output loop. With the default quantum `Progress` is practically
unreachable: a descent visits at most four cells per level (at most 125 at
depth 31) before its first leaf publishes rows. Callers must still accept it;
a test-only quantum override (`quadtree::testing::set_cursor_work_quantum`)
keeps the path covered, and the test-only grid override both single-query
cursors share (`cursor_grid_testing::set_cursor_grid`) forces one CTA, the
too-large retry or a failed launch. A stack-bound violation is an internal invariant
failure and returns `DeviceError`.

Cursor storage (`operations->requirements`) is 1,024 bytes of control block
and grid exchange plus 32 bytes per stack slot. The build records the CTAs of
the widest page its device can launch (1 to 16; 1 without cooperative
launch), and the slots are `3 * (max_depth + 1) + 1` plus the smallest of
32,768 (eight windows of 4096), `1,024 * CTAs * (max_depth + 1)` (four
children per window item on each level) and four times the internal cells
the tree can hold (the sum over levels `l < max_depth` of `min(4^l,
active_rows / (leaf_capacity + 1))`): at most 1.01 MiB at any depth (from
20,000 points up at depth 16 and leaf capacity 16, 1.0 MiB on a 16-CTA
device and 547 KiB on a one-CTA device; 100 KiB for 1,000 points). A window
shrinks to the stack room left, so the bound changes window widths, never the
sequence. Callers that hold many
concurrent cursors must budget for it; the batch cursor is the many-query
path. Output capacity bounds each call without duplicating or skipping a
row. Node boxes and query bounds are compared in their common integer grid
so floating reconstruction cannot shrink a boundary.

The optional batch cursor pages many query boxes at once. Its (query, row)
pairs are, in ascending query index, exactly each query's single-query cursor
sequence. The continuation is (next query, candidates already published for
it); the straddling query's suspended walk is saved on device so the next
page resumes it without re-walking. Each cursor carries its own
`CandidateBatchSchedule` (walk form: one thread or one warp per query, and
the chunk size from which queries are processed in Morton order of their
centers); the defaults come from measured crossovers, stated in the
device's resident lanes and the index size, and every schedule publishes
identical pages, so a cursor may switch forms between pages.

The plain walk's default uses one warp per query for chunks of at most
max(lane_scale(L) / 8, 4096) · (N / 2^20)^(1/4) queries
(`batch_cooperative_limit` in `src/index/quadtree.h`); the floor of 4096 is a
measured constant, not a hardware property. A known miss is a measured
point (2^18 and 2^20 to 2^23 points) where the limit lies outside the
device's crossover bracket (the two measured power-of-two query counts
around the crossover), or is more than 1.25 times the crossover interpolated
within it. The GB10 and Thor have none. The known misses:

- the RTX 6000 Ada at 2^23 points: the limit, 27554, is below the bracket,
  so chunks of 27,555 to 32,768 queries take the thread walk although the
  warp walk wins at 32,768;
- the A16 at 2^18 points: the limit, 2896, is inside the bracket
  [2048, 4096) but 1.27 times the crossover interpolated within it, from one
  sweep;
- the A16 at 2^20 points: the limit, 4096 (the floor), is above the bracket
  [2048, 4096) and 1.07 times the crossover, from one sweep;
- the A30 at 2^21 to 2^23 points: the limits, 9742, 11585 and 13777, are
  below the brackets [16384, 32768), [16384, 32768) and [32768, 65536), from
  one sweep. The A30's crossover grows faster than the fourth root of N.

`tests/index/traversal_differential.cu` proves the single-query and batch
cursors equal the retained single-thread traversal
(`tests/index/reference_traversal.cuh`) under every schedule, page capacities
down to one row, and per-page form switches; the single-query cursor also on
one CTA, on the full grid, on a grid that changes per page and on pages the
work quantum ends.

A batch cursor created with planned paging (`CandidateBatchPaging::Planned`,
`Candidates` result only) publishes the same pairs without a host read per
page. `candidate_batch_cursor_plan` counts every query of a range of at
most `candidate_batch_plan_limit` (2^20) queries once, compacts the queries
with candidates and scans their counts on device, and returns the range's
page count from one read; the cursor's storage holds one range, so it is
bounded whatever the query count, and a caller plans a larger domain range
by range. Each
`candidate_batch_cursor_page` then writes the rows at fixed output slots
`[index * capacity, ...)` of the plan; a thread finds its query by binary
search of the scanned starts, and the query straddling a page boundary
saves its walk for the next page. A page sets the caller's device fault word,
and its rows are then unreliable, when a query it walks yields fewer
candidates than the plan counted for its slots on that page, or yields more
than its planned count (seen on the page holding its last planned slot), or
when the straddling query's saved walk does not match the candidates
published before it. Queries the plan counted as having no candidates are
not walked again.
The packed-STR batch cursor implements the same pair of operations.

An owner may install an optional point directory in the payload
(`directory_requirements` / `build_directory_async`, then
`Payload::directory`). It shares the tree's sorted codes and rows and adds
4^level + 1 sorted offsets (the first sorted position of every
depth-`level` Morton cell) and the active points' coordinates in sorted
order: about 8 MiB + 16 bytes per point at level 10 (the automatic level
targets eight points per cell and is clamped to `max_depth`). An explicit
level must lie in [1, min(`max_depth`, 11)]; any other level is rejected
rather than clamped. Level 0 is the absent sentinel, so a `max_depth` 0 tree
cannot have a directory. The build fails closed on inputs that are not the
tree's: it recomputes every point's Morton code from the supplied
coordinates and sets its device error word
(`directory_error_coordinates`) when a coordinate is nonfinite, outside the
root, or quantizes to a different code (a different array, or more active
rows than the tree has); the owner installs the directory only if the word
is zero. The directory records its active-row count, and a view whose
active rows differ rejects it (`BadView`). Coordinates that differ from the
build input only within one maximum-depth cell are not detectable this way;
the directory then refines against the coordinates it was given. It never changes the strategy's candidate
sequence; batch cursors over a directory view read node ranges from it in
O(1) instead of searching, and offer two more results
(`CandidateBatchQueries::result`):

- `ExactPoints`: the subsequence of the candidate sequence whose point lies
  in the closed query box (exact refinement fused into the traversal).
  Blocks strictly inside the query grid are emitted whole (monotone
  quantization puts all their points inside the box); each point of a
  touched boundary cell is tested in exact double order through integer
  keys. Boundary cells holding more than 256 points are refined below the
  directory level, so skewed data never tests a dense cell wholesale.
- `CellSuperset`: every point of every directory cell the (clamped,
  quantized) query grid touches, in ascending Morton order, a whole-cell
  superset of `ExactPoints`.

Both decompose the query window into aligned blocks without reading memory
above the directory level, starting at the deepest node containing the
window. For small and mid batches a cover form splits each query across a
warp: the deepest directory level at which the window touches at most 32
cells gives one cell per lane, lanes walk their cells' subtrees
independently and place their output in Morton order by counting the lanes
with smaller cell codes, and single-range lanes are copied by the whole
warp. Each page quantizes its queries once (four threads per query, an
integer-assisted bisection whose midpoints and decisions equal
`make_cursor`'s). A view without a directory rejects both results with
`BadQuery`. The differential proves
each against an independent host oracle at the automatic, coarsest and
deepest directory levels, including depth-31 chains, exact-count page
boundaries and duplicates.

Measurement nonclaims (`benchmarks/index-traversal/traversal_benchmark.cu`):
rows under 0.1 ms are dominated by launch and host-synchronization latency and
vary by several percent between runs; `ExactPoints` and `CellSuperset` timings
exclude the directory build, which is untimed index preparation (at 6M points: level 10, 99.6 MiB, 1.35 ms
including coordinate verification, on an RTX 6000 Ada).

Enumeration is conservative, not exact. Bbox and outward-rounded DWithin boxes
may use its row IDs only as candidates and must retain their existing exact
predicate/distance authority. Nearest, region indexing, unbounded traversal,
and every operation other than the Region pair cursor's candidates are
unsupported and run their existing path.

The inspected donor is cuSpatial commit `126ef134`, notably
`detail/point_quadtree.cuh` and the quadtree bbox/PIP join
tests. Those sources informed the point-key, stable-sort, prefix-hierarchy
shape; this implementation does not copy their public API or exact predicate.
