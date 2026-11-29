<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Aggregate state and spill

[Stage contract index](README.md). Paths in code references are relative to
`cugeo-geometry/`; unprefixed `src/` and `tests/` paths are relative to
`backends/cudf/`.

## Generic AGGREGATE state memory

An `AGGREGATE` has at least one grouping key or one aggregate. One with
keys only (`GROUP BY` with no aggregate) yields each distinct key tuple once,
NULL keys forming one group, as PostgreSQL's grouping does; its state is the
keys alone (the generic stage counts rows internally, and SPATIAL_JOIN's
[region reduction](region-reduction.md) reduces a COUNT(*) whose state it
drops).

`COUNT(x)` reads only `x`'s validity, so every argument type is admitted:
Binary as stored, a NUMERIC as any value column, and a geometry by its SQL NULL
rows (an EMPTY geometry is a value and counts, as in PostgreSQL).
The region reduction reduces value arguments only: a run with a geometry
argument is its join's DEFAULT run. SUM and AVG over a Decimal of at most 18
digits sum its 64-bit coefficients exactly in 128 bits. Over a wider Decimal (a
product such as `numeric(15,5) * numeric(15,5)`, Decimal(30,10)) they sum each
coefficient's parts below and above 10^19 apart, exactly, and return NUMERIC;
the region reduction declines such an argument and its join runs DEFAULT.

A SUM or AVG state over an Int32, Int64, Decimal or interval argument is a
DECIMAL128 sum, but a grouped frame's group-by sums no DECIMAL128 value: it sums an
Int32 argument, and an interval AVG's whole days, as INT64, and every other
value as two INT64 limbs (`sum_limbs`, `src/stage_plan/stage_exact_sums.hpp`),
exact over the at most 2^31 - 1 rows of a frame. Each group's sums then form
its DECIMAL128 state. libcudf adds 64-bit values with native atomics, and
128-bit values with a compare-and-swap loop that the rows of one hot group
serialize on. A keyless frame has no group-by and splits nothing: each such
SUM is one reduction of its values widened to DECIMAL128 (`valid_sum`). A
merge of states still sums DECIMAL128, over one row per group per piece.

The generic `AGGREGATE`'s running state (`src/stage_plan/stage_aggregate.{hpp,cpp}`,
`stage_aggregate_finish.cpp`) is one row per group (the keys, then each
aggregate's mergeable state), plus one exact digit table per Float64 SUM/AVG
(keys, bin, digit sum). Each is a merging spool
(`src/stage_plan/stage_merge_spool.{hpp,cpp}`) over a keyed spool, and all of
them are partitioned by group-key hash and spilled together, by the
[partition and spill rules](#partition-and-spill) below:

- **Build-side keys by label.** When the Aggregate reads an EQUI_JOIN stage's
  pairs (or a Project of them in that stage) while the join's other input
  moves, each grouping key that is a field of the join's resident (build)
  input and groups as it is (not Float64 or NUMERIC) is held by label
  (`StageRuntime::build_keys`, `src/stage_plan/stage_runtime_breakers.cpp`;
  never with an ORDERED aggregate). The labels number the distinct tuples of
  those keys' values, NULLs equal (`KeyDictionary`,
  `src/stage_plan/stage_key_dictionary.{hpp,cpp}`), so two build rows with
  equal keys are one group. The state rows and side tables then carry one
  INT32 label in place of those keys: the label, then the other keys in key
  order. A page whose keys
  are the join's lazy gathers of its build input is labelled by gathering
  the build rows' labels, computed once for every build row while that
  build input stays, when that labelling fits the device memory a join
  page may plan on; otherwise, and for other keys, each page's keys are
  looked up, their new tuples added first, so the dictionary holds only
  the tuples pages carried. The dictionary's tuples are key levels
  (`src/stage_plan/stage_key_levels.{hpp,cpp}`, shared with the ORDERED
  state below): a page's new tuples are a new level, merged with the
  level before it while it holds at least half that level's rows, so with
  G tuples a page probes at most 2 (⌊log₂ G⌋ + 1) levels. A merge grows
  the level a tuple is in by at least half, so a tuple first added in a
  level of s tuples is copied into at most 1 + log₃⸝₂(G / s) levels. The
  finalized groups' labelled keys are lazy gathers of the dictionary's
  values by label, so a HAVING Filter or a TopK above them gathers only
  the values of the groups it keeps. The dictionary and the build rows'
  labels (one INT32 per build row) stay device resident while they are
  held; they do not spill. When a page's new tuples would take the
  dictionary (its tuples, and 16 bytes a tuple for its index) past the
  device memory a join page may plan on (a quarter of the relational
  budget or of the measured headroom, whichever is smaller), the
  Aggregate holds those keys by value for the rest of the execution. The
  new state's spools and the dictionary's values (one column per key, no
  index) are made first, under the same spill-and-retry, and a failure
  there leaves the state as it was; then every state row, resident or
  spilled, moves range by range into state keyed by the values, which
  partitions and spills as below, and the dictionary is dropped. Each
  looked-up page reads the host once, for its new tuples' count. A move
  step that runs out of device memory once
  the new state and the ranges not yet moved have spilled fails the
  execution with `CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED`. More
  distinct tuples than INT32 labels is `CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED`.
- Each frame's per-group states are added as they come. A range merges (an
  exact per-group fold: sums and counts by SUM, extremes by MIN/MAX, digits
  by SUM per bin) only once it holds more resident pieces than its last
  merge left (and at least two), and then when its rows added since that
  merge reach twice what it kept, when its pieces added reach 64, or when
  its resident bytes added pass a tenth of the device headroom (a piece of
  a few rows costs whole allocations, counted at the allocation alignment
  per buffer, so under a small budget the pieces merge before they fill
  it). A range whose resident bytes pass the merge limit (the device
  headroom over 5, never below 8 MiB) merges in row slices of the limit,
  and no table it merges passes the limit as `KeyedSpool::bytes_of` counts
  a table (a single row wider than the limit stays unmerged). Ranges within
  the limit merge whole, together as their resident bytes fit it, and their
  concatenation can pass the limit as `bytes_of` counts it: by at most the
  allocation alignment (256 bytes) for each of its buffers, which a packed
  piece does not count, and by what concatenating adds (a null mask over
  every row of a column some of whose pieces hold nulls and others no mask,
  and 64-bit string offsets past libcudf's large-strings threshold). Bytes
  added count from what the range's last merge left, so a range whose state
  passes a tenth of the headroom is not merged again for each frame it adds.
  After a merge in slices the pieces added count from what it left as well,
  and pieces and bytes added must reach what it left, so a range that keeps
  growing merges a logarithmic number of times. After a whole merge the
  pieces count from zero. Merges are batched and, short of device memory,
  leave their rows as they were. Each trigger is multiplied by the range's
  back-off,
  which doubles (up to 2^20) when a merge of the range fails alone or when
  a merge keeps more than half its rows: a merge in slices, or any merge
  of a hull-member side table (whose merge removes the rows a hull does not
  need rather than folding a key's rows into one). Any other merge that
  completes resets it to 1. A batch that
  fails is retried in halves; a single range whose merge still fails backs
  off, and the batch continues with the other ranges.
- A frame folds in one step: its grouping, its digit rows and their routing
  into every spool are built first and held only once all are built, so a
  step that runs out of device memory (or that the spatial SDK refuses past
  its capacity) spills ranges and runs again, and one that fails with
  nothing left to spill leaves the state as it was. A grouping, or its
  routing into the spools, that still does not fit folds the frame in halves
  (row slices, recursively); if a
  later half then runs out of device memory, the earlier halves are in the
  state and the execution fails with `CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED` (not
  retryable as that frame); any other error, such as a value out of range
  (22003, `CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE`), fails it as it is. Routing a table into ranges halves it when it runs out of device
  memory. The streamed and partitioned inputs' reclaim spills the state
  too, through each breaker's `ReclaimableState`
  (`src/stage_plan/stage_reclaimable.hpp`): the generic AGGREGATE's;
  a breaker whose state cannot move stays as it was and the later breakers still spill.
- A partition that runs out of device memory leaves the state unpartitioned.
  When the state must spill, it spills as one range and partitions again
  from the host, one blob at a time; failing that, it stays one range. A
  finish step whose range cannot be split spills that range and splits it
  again from the host, and otherwise finishes the range unsplit.
- The finish takes a batch of ranges at a time, merges and finalizes it
  under the same spill-and-retry (a failed batch puts its rows back), and
  concatenates the batches column by column. A finish step that runs out
  of device memory (or that the spatial SDK refuses past its capacity)
  once it has spilled what it could is narrowed and run again
  (`SpoolSet::finish_next`): later steps load at most half its bytes, a
  step of one range splits that range one key-hash bit at a time until its
  rows divide, and a range past the deepest split whose groups were
  counted is finalized in twice as many parts, its groups apart by a
  second key hash: the range is taken once, each of its tables is hashed
  and ordered by part once, and each part that holds a row is finalized
  from its rows. A failing step or part of one group, or one the
  narrowing cannot divide (its split runs out of device memory, its groups
  were not counted past the deepest split because it failed before
  finalizing or counting them ran out of device memory, or 32 part bits
  leave its groups together), fails as it failed (`CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED`
  or `CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED`). A parted finish keeps the range's rows
  until its parts are concatenated, so a failure up to then retries. A
  FILTER or PROJECT that is the aggregate's only reader (a HAVING), and
  each resident FILTER or PROJECT that is the only reader of the one before
  (the aggregate's part chain), run on each finalized batch under the same
  spill-and-retry, before the concatenation: the aggregate's and the
  intermediate stages' outputs are held one batch at a time, and the
  chain's last stage concatenates its outputs into its whole output. A
  resident
  generic AGGREGATE that is the aggregate's only reader folds each
  finalized batch into its own state under the same spill-and-retry, and
  the finish holds no batch, nor anything per batch, once it is folded
  (`src/stage_plan/stage_runtime_breakers.cpp`). A resident TOP_K over the
  aggregate, or over its part chain's last stage, folds each finalized
  batch through the chain into its winners (`StageRuntime::top_k_of_parts`),
  by the streamed TOP_K's merge, so it holds fewer than twice its limit in
  rows and never the aggregate's whole output. Before a chain runs on any
  batch, its stages are qualified from the last down as reading them
  would; at a stage a parameter qualification rejects, the chain does not
  run, the rejected stage yields no row and nothing below it is evaluated
  (`StageRuntime::chain_qualifies`). A group's keys, state and
  digits always share a range, so the result is the same whatever the
  chunking, partitioning or spilling; the output row order is not
  specified.
- A keyless aggregate is one range and always yields exactly one row. A
  frame, and a merge of its pieces, reduces to that row without grouping:
  COUNT(\*) adds the frame's row count, COUNT(x) its non-NULL values, and
  the other state columns are libcudf reductions. Its exact side tables
  carry a constant key and merge as above.
- **Exception: an ORDERED Float8 AVERAGE.** Its `{N, Sx, Sxx}` state is a
  fold in input order
  ([ADR](../../../docs/implementation/ordered-aggregate-state-adr.md), `src/stage_plan/stage_ordered_groups.{hpp,cpp}`).
  The Aggregate's mergeable states (keys and the other aggregates' states)
  and its exact digit tables stay one device-resident range each, merged as
  above but never partitioned or spilled. The `{N, Sx, Sxx}` states are
  carried apart from them, in FLOAT64 buffers indexed by a group id that is
  dense and fixed from the group's first frame. Immutable key levels map
  keys to ids, each with a `cudf::distinct_hash_join`. A frame probes the
  levels with its g groups' keys, adds a level of its new keys, merges
  adjacent levels while the newer holds at least half the older's rows,
  gathers its groups' states into g-row scratch columns, folds its rows into
  them, and writes them back by id. With G groups the levels number at most
  2 B(G), B(G) = ⌊log₂ G⌋ + 1: a level merge that runs out of device memory
  is skipped only while the frame leaves at most that many. The buffers grow
  to max(G + n, 2 C) rows when the frame's n new groups pass their capacity
  C, or to G + n rows when that runs out of device memory; more than
  2^31 - 1 groups return `CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED`. A frame whose groups all
  recur adds no level, runs no level merge, and reads and writes only its
  own groups' states.
  The frame's update is prepared inside the commit's retry, while its rows
  are staged in the spools, and installed with them once nothing can fail,
  so a frame folds whole or not at all; a commit that still runs out of
  device memory folds the frame in halves as above, and a finite overflow
  raises `CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE` with the state as it was. The finish
  merges the running state, probes the levels with the merged keys, gathers
  the carried states and finalizes them; it runs under the same retry, on the
  device pool's returned reserve, the spools' rows put back when it fails.
  Under a device memory limit below this state the
  execution fails with `CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED`.

### Partition and spill

The keyed spools (`src/stage_plan/stage_keyed_spool.{hpp,cpp}`) of a stage's
state share one partition, spill and finish-step policy
(`src/stage_plan/stage_spool_set.{hpp,cpp}`):

- A range is every group-key hash (murmurhash3, then the Fibonacci mix of
  `src/grouped_point_member_bucket.hpp`) whose top `depth` bits are its
  prefix; ranges tile the hash space in order and may have different depths
  (at most 16 bits, the CUB bucket kernel's limit).
- Once the state reaches half the device headroom (the relational envelope's
  headroom or the device's free bytes plus the device pool's free reserve,
  whichever is smaller; the reserve counts because allocations outside the
  pool get it back: the spatial SDK trims the pool before its own
  allocations, and the CUDA driver trims it when another allocation of the
  process would otherwise fail), or must spill, it is partitioned into at
  least 256 ranges, one packed piece per range per frame (CUB radix
  ordering).
- The range limit is a sizing target: the headroom over the state's working
  factor (4 for the generic AGGREGATE, `stage_aggregate.cpp`), never below
  8 MiB (`kRangeBytesFloor`). It is not a peak memory cap, and a transiently
  tiny headroom cannot cut the state into thousands of ranges finished one
  at a time.
- A range whose bytes pass the range limit is split by more hash bits (at
  most 8 at once), as frames arrive and again when the finish reaches it. Its
  pieces are split one at a time; a spilled piece is read back, split and
  spilled again. The new ranges nest inside the old one, so groups stay whole
  and target keys route by hash alone. A part that kept over 7/8 of the
  bytes (one heavy group) is not split again until it has doubled.
- While the headroom is below a working reserve (eight frames' state, and an
  eighth of the headroom plus the state, plus twice the chunk read size,
  following the current reading with a quarter's hysteresis), whole ranges
  are merged and spilled to the host from the last range down (`SpillStore`:
  host memory while both the host's available memory and every cgroup v2
  `memory.max` over the process leave a reserve, else an anonymous file), in
  blobs of at most a quarter of the range limit (1 to 256 MiB), until the
  headroom holds twice the reserve.
- The chunk read size is the device bytes of the largest chunk the producer
  has returned, whatever produced it (Parquet, an import, a custom
  `cugeo_geometry_cudf_table_chunk_next_fn`): its CUDA-resident column buffers and what the
  spatial SDK reports for its geometry objects; after a Parquet read on the
  context, at least that read's decoded table, which holds the WKB the
  decode later releases and so exceeds the published chunk.
- A streamed input's next chunk is read outside the execution's resources,
  into the headroom the reserve kept. A pull any producer refuses with
  `CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED` spills ranges (partitioning first) until twice
  the chunk read size (at least 256 MiB) has left the device, returns the
  device pool's reserve, and pulls the same chunk again; it fails only when
  nothing more can spill.
- The finish takes as many ranges at once as the range limit allows (at least
  one). `SpoolSet::finish_step` tries splitting, spilling and splitting
  again before finishing an oversized range in batches. `KeyedSpool::take`
  always takes its first piece, even when that piece exceeds the batch
  target; the range limit is not a strict residency bound, and an allocation
  can still fail. Row counts are 64-bit throughout.
- Spills, partitions and re-splits are failure-atomic: one that runs out of
  device memory part way leaves every range with the bounds, rows and
  resident rows it had (`src/stage_plan/stage_keyed_spool.cpp`). A spill
  writes every resident piece of a range to the host before any leaves the
  range. A split replaces the range's pieces one at a time by their parts,
  so the device holds at most one piece twice; one that fails merges the
  parts it made back into the range (its rows as they were, cut into more
  pieces). A partition or re-split of several spools splits one spool after
  another and merges the earlier spools back when a later one fails. The
  host bytes a failed spill or split wrote stay in the append-only spill
  store until the state is dropped. A range one spool cannot spill stays
  resident there while the other ranges still spill (a reclaim seeks the
  bytes a failed spill kept in the ranges before it), and a partition or
  re-split that fails during relief does not keep relief from spilling. A
  step's retry counts only what did leave the device (and then fails, or its
  caller halves the work, over the unchanged state); relief after a frame
  that fails so is skipped.

## ST_Union(geometry) aggregate (generic AGGREGATE)

`CUGEO_GEOMETRY_CUDF_AGGREGATE_UNION_GEOMETRY` with a `CUGEO_GEOMETRY_CUDF_RECORD_UNION_GEOMETRY` record
runs in the generic `AGGREGATE` over a GEOMETRY argument, keyless or grouped,
beside any other aggregate. Each group's answer is PostGIS 3.6.4's
`ST_Union(geometry)` aggregate as
[the grouped region union](../../cuda/contracts/grouped-region-union.md)
computes it:

- NULL members are ignored; a group with no member that is not NULL is NULL,
  and so is the one row of a keyless aggregate over no input row.
- Members that are all EMPTY give the EMPTY of the highest type among them
  (`MULTIPOLYGON EMPTY` over `POLYGON EMPTY`).
- One nonempty polygon among a group's members comes back unchanged, as a
  Polygon, unchecked and with its ring orientation.
- Otherwise the result is the union of the members' regions, a Polygon or
  MultiPolygon with clockwise shells and counterclockwise holes. Ring
  starts, part and hole order may differ from PostGIS, as the grouped region
  union states.
- The result carries its members' SRID, EMPTY members included. Groups may
  carry different SRIDs; a column of several is labelled per value, which
  ST_SRID and EWKB read and a published CRS refuses as for any per-value
  column. Members of one group with different SRIDs raise
  `CUGEO_GEOMETRY_CUDF_MIXED_SRID` (`XX000`), whether or not a HAVING keeps the group.

**State.** The members are a side table of the aggregate's state (the group
keys, then the member as EWKB and its SRID; NULL members dropped as they arrive,
`src/stage_plan/stage_geometry_aggregate.{hpp,cpp}`). It shares the ranges of the
running state and is partitioned, spilled and taken back by the rules above,
but it is never merged: a group's members are kept until the finish, so this
state holds every member that is not NULL, resident or spilled. The finish
groups each batch's members by exact key equality, checks each group's
SRIDs (least and greatest), decodes them, unions each group on the device (`cugeo_geometry_cuda_geometry_union_groups_device`) and keeps the
result as carried geometry of the finished rows. Its ranges and finish
batches start at the 4 device bytes per stored byte of every state; the
decode and the union's noding and overlay need more, by how much the
members cross, so under a device cap a finish step that does not fit is
narrowed as above, down to one group. One group's members are unioned in
one call, so a group whose union does not fit the device alone is
`CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED`.

**Refusals.** A member that is not an XY Polygon or MultiPolygon, where
PostGIS answers a collection, or that the engine cannot node, is
`CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH` (missing capability). A member whose rings overlap
each other (an invalid polygon) contributes the region of positive winding
depth, which PostGIS may answer otherwise or refuse. The plan refuses an
argument with per-value CRS or non-XY axes, and the aggregate over a window.
A finish batch's mixed-SRID group raises before its members are decoded, so
before that batch's refusals; another batch's refusal may come first.
The fused aggregates do not reduce it: their admission refuses a plan that
holds one, and the region reduction declines an AGGREGATE that holds one.

## ST_Collect(geometry)

`CUGEO_GEOMETRY_CUDF_AGGREGATE_COLLECT_GEOMETRY` with its `CUGEO_GEOMETRY_CUDF_RECORD_COLLECT_GEOMETRY`
record runs as an ordinary Aggregate, keyless or grouped and beside other
aggregates. Each group owns geometry that any admitted scalar may consume,
directly or through subquery fields and later stages. Consumer demand can
permit an optimization; it never restricts admission.

NULL members are omitted; no present member gives SQL NULL, including the one
keyless group over zero rows. Other members retain occurrences, copied
coordinates, typed EMPTY members, nesting and SRID. Common simple Point,
LineString or Polygon members give the corresponding Multi type; mixed simple
families and Multi members give GeometryCollection without flattening. Member
order is unspecified. GeometryCollection inputs, Z/M members and ordered
collection remain capability gaps. A scalar applied to the collected result
retains that scalar's own family capabilities.

Groups may carry different SRIDs, as for ST_Union above. Members of one group
with different SRIDs, EMPTY members included, raise PostGIS's
`CUGEO_GEOMETRY_CUDF_MIXED_SRID` (`XX000`) ST_Collect error, naming both SRIDs in either
order and the member family when the argument holds one, whether or not a
HAVING keeps the group.

**Member state.** The shared geometry member helper
(`src/stage_plan/stage_geometry_aggregate.{hpp,cpp}`) keeps each group's
members as EWKB with their SRIDs, preserving EMPTY Multi parts. NULL members
are dropped. The side table shares the generic Aggregate's partition, spill,
retry and finish rules, as ST_Union does. Observable members are never
deduplicated. Finish aligns members with the completed group keys, raises a
group whose members' SRIDs differ, and calls
`cugeo_geometry_cuda_geometry_collect_groups_device`; each output is owned carried geometry
labelled with its group's SRID. The SDK's
[grouped collection contract](../../../backends/cuda/contracts/grouped-collect.md)
states its layout, ownership and resource limits.

**Hull-members strategy.** Native admission's strategy rule table
(`src/stage_plan/stage_strategy.cpp`) runs a generic AGGREGATE stage under
HULL_MEMBERS (`src/stage_plan/stage_hull_members_rule.cpp`) when, for at least
one CollectGeometry aggregate, every read of its output in the program is an
`ST_ConvexHull` of it, each such call is the consumer of a VALUE demand term
of the stage naming its Aggregate, and its members are not declared without
Point; otherwise the stage runs DEFAULT, which keeps complete members. Under
HULL_MEMBERS that collection keeps only the Point members its hull depends on.
A frame whose members are all NULL or XY Point adds them as x, y, row-state
and SRID rows (`hull_member_points`); the merging spool's merge step, and its
reduction of a raw first piece before spilling it, are the SDK's grouped
hull-vertex selection (`cugeo_geometry_cuda_select_grouped_point_hull_vertices_device`,
through `reduced_point_hull_rows`), which checks each group's member SRIDs
before it drops a row. A frame holding a member of another family or with
Z or M, an undeclared family checked per frame, adds its complete members to a
second side table, never merged. When every read is an `ST_Area` of an
`ST_ConvexHull` of the collection and no frame added complete members, each
finish part publishes every group's kept Point rows as one
`LIST<STRUCT<x, y, state>>` row in place of the collection (an empty list for
a group without one), raising for a group whose SRIDs differ as the collection
would, and `ST_Area(ST_ConvexHull(·))` in the reading stage is the SDK's
grouped hull area (`grouped_hull_areas`) of the rows that reach it, after its
FILTERs. The side table records, per frame and before the frame's rows enter
it, whether its argument's geometry carries one uniform SRID and whether every
frame so far carried the same one. While they all did, the frames' rows take
that SRID without reading per-member labels, and the merge step and the lists
check no group's labels: no group can mix them. The first frame with
per-value labels or another SRID ends that for the rest of the query, so the
merge step and the lists check every group as above, the rows of the earlier
frames included. Otherwise finish
publishes the collection of the kept Point members, rebuilt as EWKB once, and
the complete members, whose
`ST_ConvexHull` is that of every member, so the reading stages compute each
hull, and its `ST_Area`, only over the groups their FILTERs keep. The forced-generic route
carries the same terms and so the same strategy; `CUGEO_GEOMETRY_CUDF_STRATEGIES=default`
in the process environment makes every stage run DEFAULT. A fused stage carries
no terms; the generic aggregate state of one whose Aggregate collects reduces
the same way wherever every read of the collection is an `ST_ConvexHull` of
it. Conditional consumers retain their
normal row-local demand and errors; reduction does not evaluate the final scalar.
If every read is a hull area, homogeneous Z/M Point members may be projected to XY
after their original dimensions are recorded. Each group's dimension minimum and
maximum merge beside the members, ignoring NULL. A mismatch attaches
`CUGEO_GEOMETRY_CUDF_GEOMETRY_EVALUATION_FAILED` / `XX000` to that group's collection; a consumer
raises it only when the result demands that group. This follows cuGeo's demand
contract where PostgreSQL constructs an erroneous aggregate before a guard.

With exclusively envelope readers, the bounds strategy merges the
members' minima/maxima and their SRIDs by MAX and by MIN, retaining only EMPTY
members in its side table. Groups with nonempty members publish their box
labelled with the group's SRID; all-EMPTY groups publish their
member-preserving collection, which ST_Envelope preserves.
The side table shares the Aggregate's partition and spill rules. Other
readers use complete member state. A member with unsupported dimensions or family is a classified
missing capability; exhausted device capacity is a resource limit.
