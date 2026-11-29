<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Prepared Point-to-Region reductions

The prepared Point-to-Region reducer is a standalone cugeo-geometry-cuda composition
primitive. It fuses exact topology or DWithin evaluation against one immutable
prepared Region index with a small, typed reduction vocabulary. It does not
materialize pair pages, implement dataframe grouping, interpret SQL columns,
or name any query.
Rust remains responsible for semantic planning and libcudf remains responsible
for general dataframe operations.

## Phase-one domain

`cugeo_geometry_cuda_cuda_point_region_reduction_desc` embeds the ordinary
`cugeo_geometry_cuda_prepared_request`. It admits topology operations and scalar `DWithin` in
`CUGEO_GEOMETRY_CUDA_POINT_REGION` orientation with `CUGEO_GEOMETRY_CUDA_COUNT_ROWS` metadata. DWithin is
limited to planar XY Point/Region geometry and, for successful evaluated pairs,
a finite nonnegative scalar radius; this reduction has no geography execution mode,
and higher-dimensional inputs are rejected instead of being silently projected.
A NULL radius produces zero updates. Negative radius and mixed-SRID precedence
is canonical and is resolved before nonfinite-profile decline and output
initialization. Per-pair radii remain unsupported. The declared
Point interval may be empty or sliced. The Region side must be the complete
prepared physical domain: region begin zero and region count equal to the
prepared index row count. A Region-left slice/orientation is rejected rather
than shifting accumulator cells or source lineage.

The outer request binds the exact immutable Point identity. The embedded
request independently binds the prepared Region identity and group-key version.
The key binding detects a stale plan, but keys do not affect reduction: equal,
duplicate, and NULL keys never collapse physical Region occurrences. Every
result has one row per physical prepared Region row, including NULL and empty
geometry rows and rows with no match. `region_rows` publishes the prepared
index's original source-row mapping, including selected-index lineage.

The existing prepared semantic preflight remains authoritative for CRS, NULL,
empty, operation, and declared-domain error ordering. Exact evaluation is not
copied. Topology's fixed edge ranges (32-edge blocks behind 1,024-edge
superblocks) and optional per-part Y directory both
enter `point_region_traversal_step`, whose only exact ring/part transition is
`geometry::point_region_step`. DWithin's canonical pair cursor enters
`proximity_traversal_step`, which alone owns the existing proximity-index
policy and `proximity::step` distance/boundary authority. Over retained
proximity flags and a spatial Point order (point-quadtree groups) the reducer
walks the BVH once per Point group (`fragments/proximity_group.cuh`) and
decides every candidate row per Point with that step's leaf rejection,
coverage decision and `proximity::pruned_step` refinement. The group's
walking Points refine a row together: the warp splits each ring's edge
blocks across its lanes and reduces each Point's winding, Boundary and
minimum distance, and every Point keeps the step's own transitions and
verdict. A node is skipped for the whole group only by the finite-bounds
proof of `contracts/proximity-index-proof.md`: a node that misses the reach
of the group's widened envelope is skipped, and one within it is skipped
only when it also misses each active Point's own reach, so the group
excludes no row a lone Point would keep. A part, and
an edge superblock or edge block of the distance pass, is skipped only when
that proof, for the group's envelope or for each Point's own pruning test,
shows it changes no Point's result; an edge superblock or edge block of the
membership pass is skipped only when the step's own Y-band test, for the
group's Y extent or for each Point, shows that no edge in it can cross or
touch the Point's horizontal line. A distance-pass edge is not evaluated for
a Point when that proof, for the outward binary32 box of the edge's two
endpoints, places its rounded metric above the radius. The per-Point part,
block and leaf tests are first decided in binary32 with every operation
rounded toward the side its bound needs (`proximity_index::decide`), and in
binary64 where binary32 cannot tell. The edge skip uses only that binary32
decision: an edge it cannot decide is evaluated. Without flags,
or when the Point order is omitted or declined for a domain of more than one
Point, the reducer enters `proximity_traversal_step` one lane per Point: a
group of consecutive input rows can span the whole domain, and its walk would
visit nearly every leaf. The DWithin pair cursor selects between the group
walk and per-Point lanes by the same rule. Cursor and reduction consumers
differ only in which rows reach those tests and in what they do after a
match.

## Accumulator states

Accumulator descriptors are a copied host array whose device spans remain
immutable and live through blocking completion or job terminal completion. A
descriptor is aligned with the complete Point geometry, even when the declared
Point interval is sliced. Validity may be all-valid, byte-per-row, or an Arrow
LSB-first bitmap with a bit offset.

Phase one admits at most eight independent states:

- `COUNT_VALID` increments once for each exact match whose aligned measure is
  valid. It accepts no value span. The published value equals its valid count,
  and its result validity is always true, including zero.
- `SUM_VALID_I64` adds each valid aligned signed Int64 value and separately
  publishes its valid count. Its result validity is `valid_count != 0`; an
  invalid result has deterministic zero payload.

The three output matrices are accumulator-major with
`accumulator_count * region_count` cells. Concurrent Point matches use CCCL
atomic references for per-cell count and sum updates. Finalization is a
separate device pass, so no partially finalized state is published.

This vocabulary deliberately supplies reusable classification-local state,
not arbitrary grouping. A dataframe caller can consume the dense states by
physical region row, join source lineage to its own columns, and perform its
own deterministic grouping. Two Point columns can reuse the same prepared
index in two reducer calls and compare their per-region or per-row-derived
states without adding query-specific dispatch or another point-in-polygon
implementation.

## Overflow and fail-closed admission

No reduction wraps silently. Before any output-state mutation, the provider
requires the declared Point count to fit signed Int64, which proves every
physical Region `COUNT_VALID` fits. Rejection reports
`CUGEO_GEOMETRY_CUDA_POINT_REGION_REDUCTION_DECLINE_SIGNED_COUNT_OVERFLOW` and
`CUGEO_GEOMETRY_CUDA_CAPACITY`.

Each `SUM_VALID_I64` first runs one CCCL/CUB reduction over the declared Point
interval and its validity. It independently bounds the sum of nonnegative
magnitudes by `INT64_MAX` and negative magnitudes by `2^63`; therefore every
Region subset is representable regardless of overlap, duplication, or atomic
update order. This is intentionally conservative: opposing signs do not cancel
for admission. `INT64_MIN` alone is admitted. A failed proof reports
`CUGEO_GEOMETRY_CUDA_POINT_REGION_REDUCTION_DECLINE_SIGNED_SUM_OVERFLOW` and `CUGEO_GEOMETRY_CUDA_CAPACITY`
before initialize or traversal launches, so the engine can fall back to its
existing bag/dataframe path.

An empty pair domain has no accumulator cells or updates. In that case SUM
proof scratch and passes are skipped, including for an overflowing input
column, and the empty result completes without a traversal branch.

## Bounded execution, cancellation, and ownership

The provider allocates dense output proportional to
`region_count * accumulator_count`, fixed control/specification storage,
optional index-owned proximity flags, and CCCL reduction scratch. It never
allocates storage proportional to candidate or
matching pair count. Native Points run as one persistent-lane pass over the
whole prepared Point domain. WKB Points run one persistent-lane pass per
contiguous window, reusing normalization storage. The window is the whole
remaining domain when its normalization storage fits half the device room
measured when the first window is sized, and otherwise the share of the domain
that half holds, never below `point_tile` rows; the other half is left to the
Point order and lanes sized after it. A window that cannot be
allocated is halved, with every later window, down to `point_tile` rows before
`CUGEO_GEOMETRY_CUDA_CAPACITY`. The room measured for the first window leaves out an output
whose size the request fixes, such as the scalar-Region Boolean mask. A
selection is admitted after the last window is released, and classification's
multi-match lists after a window wider than `point_tile` rows is released;
their paged rereads admit a window of at most `point_tile` rows before the
extras that fit beside it. The same windows serve classification, the
existence fragments, the count fragment other than a whole-domain Intersects
count (which keeps windows of at most `point_tile` rows) and the scalar-Region
count. The first window reserved before optional accelerators is reused for
traversal; selected-row rereads decode their current selection afresh.
DWithin without proximity flags keeps the 80-byte
per-Point continuation state of the prepared pair cursor. Point groups keep one
warp state per 32 lanes plus one per-lane winding (topology) or 56-byte region
refinement state (DWithin). DWithin allocates the larger of its two layouts,
80 bytes per lane, so either kernel runs in the admitted state. Cursor
publication, classification and dense reduction share one persistent-lane
scheduler (`fragments/persistent_lanes.cuh`); only their match sinks differ.

Each resident lane owns at most one Point from claim to completion. When that
Point completes, the lane claims the next unstarted Point from a device
counter with a per-thread atomic and spends the rest of its work budget there.
A Point-group warp claims a whole group (a point-quadtree leaf of at most 32
Points) the same way and holds it until every Point of it completes.
Every Point is therefore traversed by exactly one lane, and the result does
not depend on which lane or launch traversed it. Each kernel advances every
lane by a bounded quantum, capped to 8,192 transitions privately by this
reducer, for both topology and DWithin.

The lane count is the device's resident-thread capacity for the reducer step
kernels, bounded by the Point domain, one grid of single-state threads, and the
state rows admitted from free spatial capacity. The resident-thread capacity is
the SM count times the resident threads per SM of the least-occupant step
kernel variant the device launches, so it varies with the device and the build;
a configured tile at or above it is not widened. Lanes beyond one resident wave
of the launched step kernel (its SM count times resident blocks per SM times
block size) would run as a partial further wave on every launch, so a tile
larger than one wave runs the largest whole number of waves it holds. The lane
count is sized after mandatory storage and optional prepared accelerators have
settled. The configured Point tile's state remains allocated; it holds those
lanes and is a transactional fallback: a
`CUGEO_GEOMETRY_CUDA_CAPACITY` refusal of the wider optional lane state runs the same pass
with the configured tile's lanes, and cannot fail the query or starve index
publication.

The provider parks every lane for each pass. One checkpoint ramp spans all
passes, starting at one launch and doubling after each progress read up to 64.
A pass's first batch is capped at the launches needed when every lane completes
one Point per launch. Later batches use the shared ramp. The work quantum bounds each launch, so
it also bounds cancellation latency, and a long tail pays O(log) host fences.
Launches after the domain completes see only parked lanes and an exhausted
claim counter. The pass never materializes pair pages. The existing control
block's output counter reports completed Points exactly once, including
initially NULL/empty Points, so checkpoint telemetry is not completion-only.
The pending flag is reset for each kernel; cumulative exact metrics and
completion counts are not. A lane whose live Point returns before spending its
budget has stalled. The reduction sink never defers a match, so a stall is an
invariant violation: it sets the control fault word and the operation fails
with `CUGEO_GEOMETRY_CUDA_DEVICE_ERROR`. The provider drains submitted work before
returning. SUM admission has one scalar bound read per SUM state; normal
execution has one scalar control read per progress round plus a final
full-control read.

Blocking execution and submitted jobs share the same provider callback. Submit
copies and charges the request and accumulator descriptors, retains Point/index
resources, and retains caller-owned device spans only by contract until
terminal completion. Successful results support blocking host export and a
typed CUDA lease with consumer-stream ordering. The lease pins result/context
storage after original handles are released. Provider failures that return a
malformed or non-null private lease are cleaned up and never publish that lease.

## Telemetry and checks

Dedicated telemetry reports the admitted Point interval, the persistent-lane
passes (`point_tiles` is one for a nonempty evaluated native domain and
counts evaluated windows for WKB Points; `admitted_point_tile_rows` is the
maximum Points in flight in a pass), continuation launches, progress reads,
and the largest number of progress rounds in any one pass
(`maximum_continuation_rounds`), and optional wide lane-state bytes,
fixed, Y-directory, dynamic DWithin, or DWithin Point-group branch
and fallback, candidates, exact
refinements and matches, edge visits/skips, accumulator updates, CCCL overflow
passes, custom kernel launches, bounded progress scalar reads, and
logical/physical workspace peaks including continuation state.
`completed_point_rows` advances from the device completion counter at every
provider checkpoint. Index reuse is recorded only after successful completion.
This does not enlarge either public ABI.

Callers decide on these telemetry fields, and they are part of the
contract:

- `decline_reason` names an overflow decline, which a caller routes to its
  own fallback;
- `point_count`, `region_count` and `accumulator_count` equal the declared
  Point interval length, the prepared Region row count and the accumulator
  count of the request;
- `completed_point_rows` advances as stated above and equals `point_count`
  on success;
- `exact_match_pairs` is the number of exact matching Point-Region pairs, the
  pairs the canonical pair cursor publishes for the same request.

`point_tiles` is zero when no Point traversal is evaluated. Ordering pages
and declines sum over the passes: `point_order_pages == 1` means one ordered
page, which covers the whole domain only for a single-pass domain. Multiple
WKB windows can therefore report multiple ordering pages even when each
window's whole ordering fits. Within a window, ordering may still page or
decline for lack of memory. Wide lane-state bytes are nonzero when an
optional wider lane allocation succeeds. The other fields (candidate and
refinement pairs, edge visits and skips, updates, launches, reads, rounds,
state and workspace bytes) report the work performed; they are diagnostics,
and a change that keeps every result may change them.

`sdk_point_region_reduction` differentially aggregates the canonical prepared
pair cursor over duplicate and overlapping Regions, boundary points, NULL and
empty geometries, nullable U8/Arrow measures, point slices, reordered
accumulators, renamed/nullable index keys, and scalar DWithin without pair
publication. It also covers typed leasing,
async completion, cancellation behind a producer dependency, empty Point input,
conservative overflow decline, selected-index source lineage, an all-false
zero-region selection, CRS error precedence over overflow decline, and
`INT64_MIN` admission. The retained
million-vertex `sdk_point_region_y_directory` fixture calls the same reducer and
proves the Y-directory specialization against its exact cursor bag; the small
differential exercises the fixed-range specialization. Provider-double and C11
ABI tests cover pre-dispatch validation, malformed lease cleanup, structure
layout, and null result publication.

This is an implemented standalone SDK/provider candidate. It does not claim
cugeo-geometry-cudf/query integration, performance qualification, or production
approval.
