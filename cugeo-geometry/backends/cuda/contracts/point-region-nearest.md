<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Exact nearest pairs

The nearest cursor (`cugeo_geometry_cuda_point_region_nearest_cursor`) is a query-independent
spatial composition primitive. It binds an immutable decoded query geometry of
any family in either layout and an immutable prepared index of any indexable
family (a Point column's index included), scans a declared query row interval
or explicit device row-ID selection, and emits bounded pages of
`(original query row, original target row, exact binary64 distance)`.

For fixed-k selection, three strategies share the cursor, its pages and its
ranking. Point-layout queries against an index of Point rows with `k <= 128`
take "Filter then refine" below; Point-layout queries against an index of
Polygon/MultiPolygon rows take the radius-round search of "Bounded indexed
execution"; every other pairing takes the general search of "General search".

## All-minimum selection

`selection=CUGEO_GEOMETRY_CUDA_NEAREST_ALL_MINIMUM`, `k=0` admits planar XY Point and
Polygon/MultiPolygon pairs in the existing layouts. Every original target
occurrence at the exact native binary64 minimum below `FLT_MAX` is emitted.
`CUGEO_GEOMETRY_CUDA_NEAREST_HAS_CUTOFF` applies finite nonnegative `max_distance`
inclusively (`minimum <= max_distance`). Without that flag max_distance is
zero. Equality and cutoff are exact; neither uses the reference band.
Query positions retain source order; partners within a query form an unordered
bag. Selected domains retain their existing strictly increasing row-ID rule.
The cursor checks the profile of nonempty queries it evaluates. It does not
measure out-of-profile targets. Such a target causes `CUGEO_GEOMETRY_CUDA_UNSUPPORTED` when
its conservative box lower bound is no greater than the smaller of the final
supported minimum and cutoff, using `FLT_MAX` when no supported minimum was
found and infinity when no cutoff was supplied. This can refuse a target whose
actual distance is farther but whose box does not prove exclusion. Rows outside
the query/index selections and NULL/EMPTY values do not cause a profile refusal.

NULL and EMPTY on either side give no pairs. A nonempty query with nonempty
targets but no distance below `FLT_MAX` is unresolved: `next` fails terminally
with `CUGEO_GEOMETRY_CUDA_UNSUPPORTED` (missing capability), unless a cutoff strictly below
`FLT_MAX` proves exclusion. This includes exactly `FLT_MAX` and its successor;
its predecessor is bounded. A bounded closer minimum decides the query despite
other saturated pairs. Coincident huge coordinates can still give zero.
DWithin at or above `FLT_MAX` is not an exclusion or membership certificate.
A failed page publishes no partial result, including when other queries in
that page are resolved.

The existing binary64 evaluator and prepared BVH count exact minima per query.
A scan assigns output ranges; publication resumes a conservative BVH traversal
at its saved node, including equal-bound leaves, across page boundaries. Storage
is proportional to the query tile and output page, never the pair product.
The cursor, retry, cancellation, ownership and telemetry rules below apply.
Fixed-k dispatch and algorithms are unchanged.

The inclusive cutoff bounds both BVH traversal and exact row-distance work;
only a strictly greater proved lower bound excludes a candidate. A query whose
box is proved farther than the cutoff from the whole target tree refines no
target rows. Unproved bounds do not exclude work or suppress typed refusals.

For `Q` rows in a query tile and `P` output positions in its page intersection,
when every query in the tile has the same count greater than one, integer
division of the first and last output positions identifies the contributing
query range. Publication visits only that range when it covers fewer than
`Q` queries. The general path visits `Q` query lanes directly or searches the
scanned output ranges on the device. Range search makes at most `P` binary searches,
each checking at most `B = bit_width(Q)` offsets, and skips zero-count gaps.
The cursor uses range search only when `P * B < Q`, evaluated without overflow;
otherwise it uses direct query lanes. Query-dispatch work is therefore bounded
by the smaller of `Q` lane visits and `P * B` offset checks, with launches
rounded to CUDA blocks. Each query has one traversal owner for its page
intersection, including resumed ties. Emission needs no host read to locate
query ranges.

Solve and publication use 128-thread blocks with one query or output slot per
warp. Each grid launches one block per four logical warps, rounding up and
capped by the current device's maximum CUDA grid X dimension.

Each output page collects cumulative emission counters and the typed failure
word in one transfer, completed by the page's final checked stream retirement.
A page on an already ready decoded query tile therefore makes one control
transfer and one host wait. Additional query tiles and WKB normalization retain
their own metadata reads and waits. Telemetry counts the performed work across
all tiles contributing to a page.

For independent-reference qualification, membership may differ only within
`2^-45 S + 2^-510` of the reference minimum or cutoff, with S the pair's largest
finite coordinate magnitude. Emitted distances compare within that band.
Native membership, original positions and duplicate multiplicity remain exact:
an extra in-band reference tie, a lost native tie or a farther partner fails.
For symmetric rotated triangles, reference ties can split into adjacent native
binary64 values; only exact native minima are returned. Full-range distance and
additional geometry families are outside this mode's capability.

## Admitted semantics

The fixed-k profile admits only positive `k <= INT32_MAX` and
`CUGEO_GEOMETRY_CUDA_KNN_PLANAR`. `CUGEO_GEOMETRY_CUDA_KNN_SPHEROID` is the explicit unsupported spelling
of the fourth `ST_KNN` argument; it is not a tie flag. Both geometry identities
must match the exact immutable source/index versions. The query and prepared
target SRIDs must match when both sides contain an eligible row.

A non-NULL, nonempty query emits exactly `min(k, eligible targets)` pairs.
NULL and empty queries emit none. NULL and empty target rows are ineligible
(a Multi row whose every member is EMPTY is empty; PostGIS ranks such rows
after every distance, with a NULL `<->`), and so is a pair whose exact distance reaches the binary32 maximum, where
`ST_Distance` is NULL (nonfinite distances included), on both searches.
Duplicate target occurrences remain distinct. Every
emitted distance has a clear sign bit: the evaluator never publishes `-0`
(`distance-pairs.md`).
Rows are emitted in original-query-row order and, within a query, exact
distance then original target row identity. The same key selects the set: of
several targets at the `k`-th distance, the ones with the smallest original
target rows are emitted. PostgreSQL's `ORDER BY distance LIMIT k` leaves that
choice to the engine, and a query that projects a target column observes it;
this contract fixes it, so the result does not depend on index layout, paging
or tiling.

The selected-device create entrypoint accepts the existing CUDA row-selection
descriptor. It waits the same-context producer stream, copies the row IDs into
cursor-owned device storage, then completes a selection-only validation launch
before submitting any query- or target-geometry state scan. That validation
proves every ID is in range and the sequence is strictly increasing. This makes
the selected domain sparse but duplicate-free, preserves its original row IDs,
and gives deterministic source order without host materialization. Selected
mode requires `first_query=0` and `query_count == selection.count`; a successful
blocking create permits immediate caller mutation or release of the original
allocation. Empty selections omit the row pointer and complete without output.
The ordinary create entrypoint retains its original contiguous-interval
behavior.

For WKB queries, creation borrows immutable source row states for preflight.
An empty index evaluates no query/target pairs, so Collection queries raise
no geometry-family refusal. `next` normalizes at most `point_tile` query rows
per step through the shared operand owner, in the whole-handle Point or Region
layout. Only the
current normalized window is retained; replacing it retires its work and
preserves original query IDs, selected-row order, NULL and EMPTY states.
Normalization workspace depends on the window size and its geometry payload.
Original input storage, copied selections, the prepared index and immutable
output pages have separate charges. Each WKB window completes its metadata
read and stream retirement; a page may span several windows. Normalized
inputs use their existing views.

For Point queries against Polygon/MultiPolygon targets the exact metric is the
shared planar Point-to-Region binary64 evaluator without the DWithin radius
short-circuit. Its component, shell, hole, segment, and
rounding order remain fixed. Candidate indexing can never publish a distance or
ranking result.

## Bounded indexed execution

One prepared target BVH is retained and reused across every query tile and
radius round. A capacity-admitted tile owns one resumable lane and a sorted
size-`k` set per query. The workspace is proportional to
`query_tile * (lane + k)` plus an output page, the selected row-ID vector when
present, and the already-prepared index; no allocation is proportional to the
full query-target product.

The query tile is `point_tile` widened to the queries the strategy's search
holds resident on the current device: one per thread for the radius schedule,
one per warp for the general search and all-minimum, and for
filter-then-refine the fewer of its coarse step's (one per warp) and its
refine's (one per warp, or one per block for `k > 32`). The widened tile is
bounded by the query domain and by the workspace that fits a quarter of the
admitted capacity. When its allocation is refused for capacity, the tile is
`point_tile`, which capacity may shrink further. WKB queries keep
`point_tile`. Pairs, distances and their order, and so every nonempty page, do
not depend on the tile; only whether an empty DONE page follows the last pair
does.

When conservative proximity flags are available, a lane starts from a private
radius estimated from the prepared root extent, eligible-target density, and
requested `k`, with a minimum radius of one. It then expands: to the exact kth
retained distance when `k` candidates are already held and that distance is
finite and larger than the current radius, and otherwise by doubling. The jump
is a schedule choice only. Every radius below the kth distance is guaranteed to
fail the completion test, and the shell rule below requires only a strictly
increasing radius, so jumping removes rounds and never removes a refined leaf.
With fewer than `k` candidates there is nothing to jump to, so the doubling
schedule and the minimum that preserves the admitted 130-round bound through
the final `FLT_MAX` round are unchanged. A request whose `k` exceeds the
eligible target count starts directly at the exhaustive round. The estimate
affects work only.

The searched radius inside a round is the round radius, further reduced to the
exact kth retained distance once `k` candidates are held. That reduction is a
branch-and-bound step, not a change to the admission domain: the conservative
lower bound is strict, so a subtree it rejects at the kth distance holds only
targets strictly farther than the current kth and can never enter or displace
the retained set, and the kth distance never increases, so such a subtree stays
non-viable in every later round even though the shell rule will not revisit it.
The reduction is derived from the retained top-k, so a suspended lane resumes
with exactly the bound it had. The exhaustive `FLT_MAX` round stays fully
unpruned. The private BVH policy rejects a node only when its proved lower
bound is strictly greater than the searched radius; equality descends.
Unproved policies visit rather than prune. Within a round the walk is a fixed
preorder; the order in which admitted nodes are visited is unobservable in the
output, which is ranked by `(exact distance, original target row)`.

The sorted bounded top-k set is retained across expansions. A leaf is refined
in a later round only when the same conservative predicate admits it at the
current radius and rejected it at the previous radius. This predicate reuse is
the shell-novelty authority: equality is not recomputed, and the general guard,
unproved-policy behavior, and exact-distance arithmetic remain unchanged. A
query completes only when its kth exact distance is no greater than the fully
searched radius. A final unpruned `FLT_MAX` round admits every leaf not already
covered and proves completion when fewer than `k` eligible targets exist or an
exact distance exceeds that radius. Missing root/query proof starts directly at
that exhaustive fallback.

The cursor privately scales the context work quantum by eight, capped at 1024
lane steps per kernel. This nearest-only policy amortizes its per-step control
copy and stream fence without changing the context quantum seen by other
operations. The existing limit of 64 step-kernel launches/iterations per next
and the cancellation checkpoint between step kernels remain unchanged.

All cardinality, byte, node-visit, refinement, round, and output bounds are
checked before execution. Node-visit, candidate, refinement and round counters
report the work actually performed and are not part of the result contract; a
tighter searched radius lowers them without changing any emitted row. Original source-row mapping from a selected prepared
index is applied before ranking and publication.

## General search

Every other pairing measures `ST_Distance(query, target)` exactly as
`contracts/distance-pairs.md` does, with the query as the SQL-left operand,
and a pair whose accumulator stays at the binary32-maximum sentinel (an
`ST_Distance` of NULL) is ineligible. One warp searches one query: a
nearest-child-first preorder over the prepared target BVH (children ranked by
their fp32 box gap to the query's box). A node whose proved lower bound,
`distance::lower_bound` of the query's exact bounds and the node's outward fp32
box (nothing proved when either box is unbounded, nonfinite or at the
binary32 clamp), is strictly greater than the retained kth distance holds no
target that can enter the set; a leaf at exactly that bound is measured only
when its original target row is smaller than the kth row's. Each other target
is measured with the kth distance as the metric's pruning bound, which keeps
every value at or below it exact, and enters the sorted size-`k` set by
`(exact distance, original target row)`.

A query tile runs to completion in launches of at most 16384 queries, with a
cancellation checkpoint before each, then one pack of its retained pairs. The
workspace per tile is one lane record and `k` retained pairs per query. The
radius-round and exhaustive-round counters stay zero for this search; node
visits, candidates, refinements and finite distances report its work.

## Filter then refine

**Selection.** The cursor chooses the strategy once, at creation, from the
request alone: filter-then-refine runs when the query geometry has the Point
layout, the index's rows are Points (its family mask names Point alone; NULL
and EMPTY rows are allowed) and `k <= 128`. Any other request, `k > 128`
included, takes the search above that its pairing names. Test controls, read
at creation, exist for tests and measurement only, and are read only for a
request the rule would give filter-then-refine:
`CUGEO_GEOMETRY_CUDA_TEST_NEAREST_STRATEGY=binary_bvh` forces the general search,
`morton_leaves` keeps filter-then-refine, and any other value fails creation
with `CUGEO_GEOMETRY_CUDA_UNSUPPORTED`; `CUGEO_GEOMETRY_CUDA_TEST_NEAREST_SPILL_RANGES=<n>`, at most 64,
sets the pool ranges per lane below.

**Results.** Pairs, distances and order are byte-identical to the general
search's: a pair's distance is the binary64 Point/Point value that search
measures, a pair is eligible when that value is below the binary32 maximum,
and a query retains its `k` smallest eligible pairs by (distance, original
target row). A NULL, EMPTY or nonfinite query and a nonfinite target have no
eligible pair. Binary32 appears only in pruning bounds, never in a rank key.

**Overlay.** The first filter-then-refine cursor over an index builds its
Morton leaf overlay from the index's finite NONEMPTY Points: the Points sorted
by 64-bit Morton code in the frame of the index's present-row bounds; leaves
of 4 Points, cut at the first Point at or after each fourth that starts a run
of identical Points, so a leaf never splits such a run; a binary32 box per
leaf relative to the centre of those bounds, each corner rounded outward from
the leaf's exact binary64 bounds; and fanout-32 parent levels of box unions up
to a top level of at most 32 nodes. The build reads the index's present-row
bounds (once per index, shared with candidate selection) and then the
overlay's Point and leaf counts. The overlay stays with its index, charged to
the context and counted in the index's retained bytes until the index is
released, as the packed STR and proximity overlays are ([candidate-index
selection](candidate-index-selection.md), [proximity-index
selection](proximity-index-selection.md)); later cursors reuse it at no build
cost.

**Coarse step.** One warp per query bounds it in binary32 with directed
rounding: the query's coordinates relative to the box origin as an interval
rounded outward, a box's near bound (the squared gap between the box and that
interval) rounded down and its far bound rounded up. The threshold `T2` is the
smallest leaf far bound at which the Point counts of a window of leaves
around the query's Morton position reach `k` (32, 64 or 128 leaves as `k`
needs), or +infinity. The query admits every leaf whose near bound is at most
`T2 * (1 + 2^-20)`, rounded up, visiting only the subtree of the lowest common
ancestor of the leaves whose codes can hold a Point within that radius. When
the admitted Points exceed `8 * (k + 32)`, the query lowers `T2` from the
occupancy of the admitted parent-level nodes and then of the leaves (two
1024-bin histograms of the far bounds' binary32 bits) and admits again.

Every `T2` bounds the exact squared distance of at least `k` distinct finite
Points, or is +infinity. A Point outside the admitted leaves is farther than
`sqrt(T2 * (1 + 2^-20))`; its Point/Point value, within `2^-50` relative of
its exact distance, therefore exceeds each of those `k` Points' values. It is
not among the query's `k` smallest pairs, and every pair tied at the kth
distance is admitted.

**Refine.** The admitted Points' exact values are ranked by (distance,
original target row): one warp per query for `k <= 32`, one 128-thread block
for `k <= 128`. A chunk of candidates is merged into the retained set only
when one of them precedes its kth pair.

**Resources.** A query's admitted leaves are ranges of consecutive Points:
its first 32 ranges in its lane, the rest in its tile's pool of 64 ranges per
lane, claimed atomically. The coarse step and the refine run back to back per
launch slice of at most 16384 queries, with a cancellation checkpoint before
each slice and no host synchronization between them; the tile's one control
read after its assemble reports the pool's claims. The workspace adds a lane
record and 96 ranges per query to the general search's, so it stays bounded
per query tile, and the cursor's paging is the general search's.

**Refusal and fallback.** Each of these is a resource-limit decline after
which the general search runs, reported as decline `CAPACITY`: the overlay
and its build scratch do not fit the context's room or their allocation is
refused for capacity (the index keeps nothing); the filter-then-refine
workspace does not fit; or a tile's lanes claim more ranges than its pool
holds. That tile publishes nothing from filter-then-refine: the cursor
discards its results and runs the general search for it and every later
tile. No query's candidates are truncated. Cancellation and device errors
propagate and never fall back.

**Telemetry.** `candidate_strategy` (`cugeo_geometry_cuda_candidate_strategy`) reports
`MORTON_LEAVES` while filter-then-refine runs, `BINARY_BVH` for the BVH
searches and `NONE` when the cursor searched no pair; `candidate_decline`
reports `CAPACITY` after a decline. Node visits count the overlay boxes
tested and the admitted Points, conservative candidates the admitted Points,
refinements and finite distances the refine's values, so each counter bounds
the next as in the BVH searches. A declined tile's work is counted in its
page.

## Cursor, ownership, and telemetry

The cursor retains the context, query geometry, and prepared index. Positive
capacity is required for `next`. An ACTIVE page may be empty while bounded
radius work remains; only DONE ends the pair bag. A capacity failure allocating
the page or loading its first WKB window before nearest work starts is
retryable at the same logical position. Failure or accepted
cancellation after submission is terminal and publishes no partial page.

Every page is an immutable `CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_NEAREST_PAIRS` result.
Host export writes three parallel arrays. The typed CUDA lease exposes the same
nonnullable device arrays with consumer-stream ordering. Results and leases own
their storage and may outlive the cursor, input handles, and caller's context
handle. Failed blocking lease release remains retryable.

Telemetry distinguishes prepared-index construction and reuse, admitted query
tile size, query tiles, radius and exhaustive rounds, node visits, conservative
candidates, exact refinements, finite distances, emitted pairs, inactive input
rows, logical/physical workspace peaks, and the strategy that ran with its
decline. Page counters reconcile with the ordinary `cugeo_geometry_cuda_stats` counters and
cursor info. Index reuse is recorded only after successful cursor
establishment; rejected admission and failed creation do not claim reuse.
