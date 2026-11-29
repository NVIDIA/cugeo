<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Prepared query fragments

The provider-neutral C11 request separates predicate, operand orientation,
evaluated pair domain and terminal consumer. The C++ provider implements these
capabilities without qualification. The CUDA oxide provider is unavailable.
Provider factories own private index, cursor and result resources through
callbacks in the private provider table. No Rust compiler, Rust runtime or C++
object layout is required by direct C/C++ consumers.

## Domain and errors

`cugeo_geometry_cuda_prepared_request` identifies the expected **region index** geometry version
and separately identifies the group-key version. These checks, request shape and
SQL-left offset/count range validation precede empty-domain shortcuts. The right
operand ranges over its complete original input. Grouping always uses region
keys, independently of which operand is SQL-left. Topology requests require an
inactive zero radius descriptor. DWithin cursors require one exact scalar
binary64 value plus explicit validity; per-pair cursor radii are unsupported.

Before traversal or first cursor batch, a bounded device scan preflights the
entire declared pair domain for cross-CRS semantic errors. Strict NULL wins;
Covers handles typed empty before CRS; the other operations handle CRS before
empty. Empty opposite domains contain no evaluated pair and produce no semantic
CRS error. Index pruning and existence early exit cannot suppress a declared-domain
error. These requests report semantic CRS errors as `CUGEO_GEOMETRY_CUDA_CRS_MISMATCH` (12)
and SQLSTATE XX000. `cugeo_geometry_cuda_evaluate_pairs` and
`cugeo_geometry_cuda_evaluate_pairs_submit` instead admit CRS at the column level and
report a mismatch as `CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR`; the submitted call reports it
through job completion. The shared evaluator preserves all
operation-specific coarse guards and original directed ring/part arithmetic in
`point-region-semantics.md`.

## Consumers

The dense physical-region reduction path is specified separately in
[prepared Point-to-Region reductions](prepared-point-region-reduction.md). It
reuses the same exact traversal while deliberately remaining outside grouped
key/dataframe semantics. Per-Point match counts and region occurrences are
specified in [prepared Point-to-Region classification](prepared-point-region-classification.md).

After all request/domain/version checks, full-domain matching-CRS Intersects
CountRows reuses the existing proven count execution path in either orientation.
Other operations, slices and mixed-CRS guard cases retain the operation-aware
evaluator. CountRows uses the retained BVH, original region row map, dense nullable Int64
key codes and overflow-safe signed-Int64 counters. Duplicate region occurrences count
independently and equal keys aggregate. CUB selects nonzero counters; count
addition fails rather than wrapping. There is no intermediate pair relation.
Candidate/match telemetry uses a checked Cartesian-domain upper-bound proof:
when point_count times region_count fits uint64, every original pair is visited
at most once and hardware atomic additions cannot wrap. Resumed classification
retains active/pending state, and capacity-only retries execute no traversal;
neither recounts a candidate. Domains without that proof retain checked CAS.
Pair-batch match telemetry is additionally bounded by admitted output capacity.
Grouped counts use a separate signed bound on the complete declared domain.
When `point_count * region_count <= INT64_MAX` is proven without forming the
product, fresh zeroed counts admit one atomic increment per original pair.
Domains without that proof retain checked CAS and report capacity failure before
wraparound. This bound covers all tiles and resumed work, and is independent of
the wider uint64 telemetry proof. See [count bound](count-bound.md).

EXISTS and NOT_EXISTS allocate one device flag per declared SQL-left row and use
CUB selection to produce sorted unique original left IDs. Point-left traversal
stops at the first TRUE; region-left traversal skips an already selected region.
Nonexistence inverts flags over the complete declared left range, including NULL
and empty left rows with no TRUE partner. It is not nullable NOT(predicate) or
NOT IN. Retained output/host export budgets charge the actual selected count,
while temporary flags/selection arrays are charged against the physical device
budget. `matched_pairs` for existence reports observed TRUE witnesses, not the
full join cardinality.

Operation-aware CountRows, EXISTS and NOT_EXISTS traverse Points on persistent
lanes, a window at a time; a window is the whole Point domain, or one WKB
window. In Point-to-Region order a warp claims the next unstarted group of up
to 32 Points of the window's Point-quadtree order and walks the BVH, parts and
edges of each candidate region once for the whole group; an EXISTS or
NOT_EXISTS hit retires its Point from the group, and the group completes when
every Point has retired or exhausted its candidates. A window whose order is
omitted or declined forms groups of 32 consecutive Points, which is exact with
wider group envelopes. In Region-to-Point order each lane walks one Point and
claims the next unstarted Point when it completes, so one heavy Point holds one
lane rather than a tile. The lane count is the configured `point_tile`
widened to the device's resident-thread capacity for the step kernel, bounded
by the window (32 lanes per Point for groups) and the admitted spatial
capacity, and falls back to the configured tile when the wider state cannot be
admitted. A per-Point launch debits at most `work_per_launch` units per lane,
so a widened launch is no longer than a configured-tile launch; a group launch
debits at most the dense reducer's group quantum (`work_per_launch` times 64,
capped at 8,192) per warp. Progress is read once per launch
batch: the batch doubles within a window up to
`kPointRegionMaxLaunchesPerCheckpoint` (64), and the next window starts from
the launches that ran before the previous window's final read, at least one.
A window therefore idles at most as many launches as the previous one did
work. A lane that stops with a live Point fails the call with
`CUGEO_GEOMETRY_CUDA_DEVICE_ERROR`.

Prepared CountRows, EXISTS and NOT_EXISTS support blocking calls and
`cugeo_geometry_cuda_execute_prepared_submit`. Jobs copy and charge the request, retain both
inputs through completion, and share the established cancellation/drain/final
release contract. Geometry/key-version and semantic-domain failures are reported
by job completion. General pairing requests are blocking.

## Pair cursor state machine

A cursor owns bounded per-Point or per-Point-group traversal lanes and control
scalars. It retains
public point/index wrappers outside its provider-private state. Its destructor
releases those wrappers outside the context mutex. Each `next` reserves all
immutable batch output storage before mutating continuation. Allocation-only
CAPACITY failures remain ACTIVE and retryable at the same pair. Any failure after
work starts marks FAILED; status alone does not determine retryability.

A TRUE pair that cannot claim an admitted output slot remains pending in its
lane; a Point group keeps the region row open with its unpublished lanes. The
next batch emits that original point/region occurrence exactly once.
Capacity one therefore preserves the complete bag, including duplicate geometry
and key occurrences. Pair ordering is unspecified, and output is in SQL operand
order. No Cartesian pair array, host-side geometry scan or hidden full pair list
is allocated.

Topology cursors use the retained BVH predicate traversal. DWithin cursors use
the prepared proximity traversal and its lazily retained pruning metadata; they
do not synthesize a Cartesian pair array or delegate aggregation to this SDK.
Scalar NULL and zero domains are immediately DONE after descriptor/range/version
validation. Negative radius, CRS, and typed-empty ordering follows
`proximity-semantics.md` before any optional pruning metadata is built.

Lanes are persistent: a lane whose Point completes claims the next unstarted
Point of the domain on the device, so one slow Point never idles the rest of a
tile. The lane count is the configured `point_tile` widened to the device's
resident-thread capacity for the step kernel (bounded by the Point domain and a
quarter of the admitted spatial capacity, falling back to the configured tile).
Every launch still debits at most `work_per_launch` units per lane, and because
widening never exceeds resident capacity a launch is no longer than a configured-tile
launch. A `next` repeats bounded launch batches until its page is full or the
cursor is DONE, and reads progress once per batch rather than after every
launch. A batch is sized from the measured pair yield per launch (or grows
geometrically while launches emit no pairs), under a limit that starts at one
launch and doubles per batch within one `next`, up to
`kPointRegionMaxLaunchesPerCheckpoint` (64) launches between progress checks.
Point claims and pair slots are reserved per thread (a relaxed pre-check plus
one atomic add), because lanes reach them from divergent traversal loops; the
page length is clamped to its capacity, and slots below capacity are written
exactly once. Warp-aggregated telemetry and the pending flag are published only
at warp-uniform points (see `src/device/warp_aggregate.cuh`).
A DWithin cursor that walks Point groups
([prepared Point-to-Region reductions](prepared-point-region-reduction.md))
schedules warps instead: a warp whose group completes claims the next group
with one atomic from lane 0, and its lane count is widened up to 32 lanes per
Point under the same resident, capacity and tile bounds. It reserves the pair
slots of one decided region row with one atomic add of the row's hit count
from lane 0, at a warp-uniform point, and writes each hit at its rank among
them. The cursor holds lane state only for the traversal it runs: with
proximity flags it admits group lanes and keeps them when the Point order lays
out the domain or the domain is one Point. Group lanes that do not fit, or an
order that is omitted or declined, leave the cursor per-Point lanes in their
place. Proximity flags the cursor built itself are optional: when the
per-Point lanes do not fit beside them, the cursor withdraws them from the
index and admits the lanes again, so it fails for capacity only when the
per-Point lanes do not fit with no optional state of its own held.
Cursor creation initializes every lane to idle with one `idle_lanes` kernel,
which is counted in the create call's `cugeo_geometry_cuda_stats.kernel_launches` (and hence
in the cursor's `cursor_launches` receipt).

`next` has no fixed launch count: it returns when its page is full or the
cursor is DONE. An ACTIVE batch, even an empty one, is **not EOF**. DONE is
independent of batch length. A subsequent DONE call returns an empty result.
Prior batches are immutable matches and can outlive the cursor, but the
complete query bag is available only on DONE;
CANCELLED or FAILED means incomplete output. Retained batches consume context
budgets until their final handle/lease release.

Concurrent `next` calls serialize on one cursor. Cancel only sets the atomic
provider token under a short completion lock, never the context/next lock. A
completion snapshot uses that same short lock and can be queried while device
work is outstanding. The `submitted_launches` field counts cancellation/submission
checkpoints, including non-kernel boundaries; per-call `cugeo_geometry_cuda_stats.kernel_launches`
is the actual custom-kernel launch count. Cancellation accepted while ACTIVE
prevents the next batch from publication and drains queued work before returning.
Cancellation after DONE is a no-op.

## Prepared Region self-join cursor

`cugeo_geometry_cuda_region_pair_cursor` reuses one immutable prepared Region index as both
sides of a self join. Creation retains the decoded Region view, conservative
outward-rounded bounds, BVH, original source-row map and copied nullable Int64
keys already owned by the index; it does not decode again or build a second
index. The request's identity and key-version fields bind those retained bytes
to the semantic plan. The left range is expressed in index-local rows, while
emitted pair IDs always use original source rows, including for selected
indices.

The keyed self-join admits every operation with `left_key < right_key`. Key order is
evaluated from values before exact geometry work: NULL and equal keys are
rejected, and physical row order is never substituted for value order. This
means a qualifying pair is found in its key-directed orientation even when the
input keys are duplicated or nonmonotonic. Inclusive conservative bbox overlap
only removes impossible candidates; the established exact Region/Region
Intersects classifier remains authoritative for open LineStrings, boundary
contact, collinear overlap, holes and multipart areal inputs. Line/line,
line/areal and areal/line pairs use exact segment contact plus family-aware
containment. NULL/EMPTY rows do not participate.

ST_DWithin (`CUGEO_GEOMETRY_CUDA_DWITHIN`, `radius`) pairs rows whose PostGIS planar
accumulator (`distance-pairs.md`) is at most the radius. Candidates are the
right rows whose outward-rounded fp32 box lies within the radius of the left
row's box: the directed-down binary64 box gap less `64 * DBL_EPSILON *
magnitude`, so no pair the accumulator admits is pruned; a box at the
binary32 clamp (a coordinate of magnitude `FLT_MAX` or more) proves nothing,
and a radius at or above `FLT_MAX` (infinity included) takes every nonempty
pair. Refinement is one warp per candidate running the accumulator in SQL
argument order (`CUGEO_GEOMETRY_CUDA_REGION_PAIR_RIGHT_FIRST` measures
`ST_DWithin(right, left)`), stopping once it reaches the radius; it needs no
cursor topology and has no numeric refusal. A NaN radius pairs nothing. A
radius below zero (`-0` is zero) fails creation with `CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS`
before the SRID check whenever the left domain and the right index each
hold a non-NULL row (EMPTY included). An incompatible evaluated pair fails
with `CUGEO_GEOMETRY_CUDA_CRS_MISMATCH`; Covers answers FALSE for an EMPTY pair before
checking labels. For DWithin, the text names `LWGEOM_dwithin`, followed by
each operand's family and SRID in SQL argument order. Uniform inputs name
each side's first non-NULL row (first nonempty under Covers). Per-value
inputs name an incompatible pair without a witness ordering guarantee.

`CUGEO_GEOMETRY_CUDA_REGION_PAIR_FIRST_MATCH` (ST_Intersects under `KEY_NONE`) emits one
pair of each left row that has any; creation counts no candidates. Batches
are runs of at most a budget of left rows: one warp per left row walks the
right BVH as candidate filling does and refines each candidate as it is
found, in lane order, until the row's first match, then the matched rows'
pairs are compacted in left-row order. `refinement_pairs` counts the pairs
refined. A numeric refusal never fails a page: a row with no match and a
refused candidate is counted in `refused_left_rows`; with the request's
`refused_left_ids` / `refused_right_ids` arrays of `refused_capacity`
entries, the batch that refuses it also writes its refused pair's source
rows there, behind the same next's earlier batches, at no host round trip
beyond the batch's control readback. Each next starts the arrays over once
the caller's stream has passed its reads, batches hold at most
`refused_capacity` rows, and a next ends before a batch that could overflow
them, so the arrays follow the caller's budget rather than the domain, and a
consumer that splits the right input decides the row only after every
part.

Creation counts the bbox candidates of every left row on device. Pages then
drain batches: each is the longest run of whole left rows whose candidates fit
a budget bounded by the result row bound and free device memory (never less
than one row), materialized, refined exactly and compacted on device. The
cursor never materializes an all-pairs relation, and its continuation is the
next unbatched left row plus the unemitted matches of the current batch. A
page's result capacity is the smaller of the requested capacity and what the
cursor can still emit (those unemitted matches plus every candidate no batch
has refined), so a request larger than the work allocates only for the work; a
request above the result row bound is still a capacity failure. Page order follows the existing
PAIRS result contract and is unspecified. Capacity-only failure cannot advance
continuation. ACTIVE empty pages, DONE pages, cancellation/drain, retained
result/device-lease lifetime follow the pair cursor state machine above. A
`next` checks a batch/emission step budget before starting another batch;
packed-STR paging contributes variable work per batch. Custom-kernel launches
and primitive calls are counted separately. Telemetry distinguishes BVH visits,
bbox candidates, NULL-key and key-order rejection, exact refinements/matches, emission and
inactive left rows, and reports one retained index preparation plus cumulative
reuse. Creation proves Cartesian-candidate and complete-tree visit bounds fit
the telemetry counters, cumulative host additions are checked, and malformed
descriptors or arithmetic bounds fail closed.

## Prepared point/region telemetry

The shared prepared index and pair cursor expose query-independent execution
receipts. `cugeo_geometry_cuda_index_info` reports one preparation for every published index,
the currently retained index bytes on the device and the host descriptor
bytes the context charges for its shared pages, the number of successful prepared
consumers/cursors, and the selected point/region branch. Reuse increments only
after a consumer or cursor is successfully established; a rejected descriptor,
semantic preflight, allocation, or cancelled preparation is not reuse. The
monotone counter never wraps: saturation rejects the next consumer with
`CUGEO_GEOMETRY_CUDA_CAPACITY` and leaves the published count unchanged.

`cugeo_geometry_cuda_pair_cursor_get_telemetry` is a coherent cumulative snapshot of committed
batches. It reports the index facts above together with the largest successful
requested and allocated pair-page capacity, maximum emitted page rows,
candidate leaves, exact refinements, exact TRUE matches, emitted pairs, custom
cursor kernel launches, exact edge visits, and conservative edge skips. A
candidate has reached an in-domain prepared BVH leaf. A refinement has also
passed the operation-specific coarse guard and entered the authoritative exact
classifier. A TRUE match is counted when exact classification completes, while
emission is counted only when that occurrence claims an output slot. Thus a
capacity-stalled pending match can temporarily make exact matches exceed emitted
pairs without either value being counted twice.

`PREPARED_BVH_EDGE_RANGES` names the normal topology branch. If the optional
edge-range directory is unavailable for a nonempty topology domain, the exact
unpruned classifier remains authoritative and telemetry reports
`PREPARED_BVH_UNPRUNED` plus `EDGE_RANGES_UNAVAILABLE`. Empty pair domains report
`NONE`, not a fallback. Prepared DWithin reports `DWithin_MORTON_RANGE` when a
complete optional center-key overlay was available when that cursor was
created, and otherwise reports its existing dynamic branch. A cursor snapshots
that choice and its borrowed overlay for its full lifetime. Its point-local
policy may still select Morton range or canonical BVH traversal and its
topology edge counters remain zero. Optional capacity decline is retryable for
a later cursor and is reported explicitly on the dynamic branch.

Per-call `cugeo_geometry_cuda_stats` carries the same candidate/refinement/match metrics. Edge
visit/skip accounting is intentionally limited to `EMIT_PAIRS` cursor batches;
those fields are zero and unavailable for selection and grouped-count consumers,
including the legacy full-domain Intersects fast path. Cursor telemetry adds the
already-read control-block values on the host after a batch commits. Pair-cursor
edge totals are reduced once per active warp before a checked global update;
context admission bounds `work_per_launch` so that intermediate reduction cannot
wrap. This adds no device read, event, or synchronization;
the cursor still performs only the control/result synchronization required by
ordinary execution. Allocation-only retries and calls after DONE do not enlarge
the successful capacity receipt, and no rejected batch contributes work or
emission totals.

The SDK checks `struct_size`, zero extension bytes and reserved fields before writing
`cugeo_geometry_cuda_index_info` or `cugeo_geometry_cuda_pair_cursor_telemetry`.

## Row-ID exports and leases

SELECTION results export unsigned original IDs through
`cugeo_geometry_cuda_result_copy_selection_host`; PAIRS export unsigned left/right IDs through
`cugeo_geometry_cuda_result_copy_pairs_host`. Neither has nullable IDs. The
`cugeo_geometry_cuda_cuda_row_result_view` exposes typed `const uint64_t*` pointers; selection
has null `right_rows`. The original Boolean/count lease view rejects row-ID
results. Readiness, immutable storage, consumer-stream ordering and blocking
lease release are identical to the existing lease contract. A lease retains its
result and context after all original input/cursor/context handles are released.

## Independent checks

`tests/fragments/postgis-rows.bin` preserves 20 independently acquired PostGIS
datasets and 580 operation/orientation/left-domain answers. The source JSON and
binary sidecar bind original EWKB, 3,970 expected selection IDs and 16,653 pair
rows, including numerical multipart/order and coarse-filter witnesses. The
offline converter copies row IDs verbatim and preserves directed coordinates;
no predicate is computed by the converter or native fixture loader. Analytic
rectangle tests independently cover duplicate rows, NULL/empty states, slices,
capacity-one output, retained-budget retry, concurrent next, cancellation,
request copies and typed lease lifetime. A 100-million-pair declared domain is
exercised under a 64 MiB owned-device limit without materializing its bag.
