<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Nearest-neighbor joins

[Stage contract index](README.md). Paths in code references are relative to
`cugeo-geometry/`; unprefixed `src/` and `tests/` paths are relative to
`backends/cudf/`.

## KNN_JOIN (`CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN`)

Region: exactly one `KnnJoin` relation, the stage's join. Output kind: `PAIRS`,
each pair also carrying its distance. Code:
`src/program_validation_records.cpp` (descriptor validation),
`src/stage_plan/stage_plan_relations.cpp` (relation validation),
`src/stage_plan/stage_plan_regions.cpp` (`knn_join_region`,
`check_value_terms`, `bind_knn_distances`), `src/stage_plan/stage_knn_join.{hpp,cpp}` (execution),
`src/stage_plan/stage_knn_fill.{hpp,cu}` (the ranked pages),
`src/stage_plan/stage_join_source.cpp` (`point_domain`).

### All-minimum selection

The same typed KNN operation also carries explicit all-minimum selection and an
optional positive finite inclusive cutoff. Its semantic record has k=0,
`arguments[5]=CUGEO_GEOMETRY_CUDF_KNN_ALL_MINIMUM`, a has-cutoff Boolean in argument 6 and the
binary64 cutoff bits in argument 7 (zero when absent). Fixed-k records retain
zero in arguments 5 through 7. All-minimum requires the skips-NULL/EMPTY contract.

Execution uses the SDK's all-minimum cursor as the only matching and distance
owner. Every original target occurrence at the exact native minimum below
`FLT_MAX` survives, including repeated target frame rows. Pair order in this
mode is query-major, with an unordered bag of partners per query. NULL/EMPTY
never matches. A demanded unresolved distance raises `CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH`,
SQLSTATE `0A000`, missing capability. A bounded closer minimum or a cutoff below
`FLT_MAX` preserves the answer already determined. The independent-reference
band is defined by the SDK nearest contract and is used only in tests.

All-minimum uses resident targets and the generic KNN stage, without fixed-k
aggregate fusion or partition merging. The eager frontend completes left rows
from actual pair ranks and composes payload with public cuDF operators.

### Admission

- Descriptor validation requires a planar (`CUGEO_GEOMETRY_CUDF_KNN_DISTANCE_PLANAR`),
  `CUGEO_GEOMETRY_CUDF_JOIN_INNER` record. Fixed-k requires `1 <= k <= INT32_MAX` and zero
  selection/cutoff words in arguments 5 through 7. All-minimum requires `k=0`,
  a cutoff flag of 0 or 1, zero cutoff bits when absent, and a positive finite
  cutoff when present. A malformed record returns `CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT`
  before stage planning. An all-minimum operation paired with rank-last
  NULL/EMPTY handling returns `CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH` from the descriptor's
  operation cross-contract check.
- A `KnnJoin` relation runs only as the join of a `KNN_JOIN` stage, and a
  `KNN_JOIN` stage owns exactly one.
- The query side is the op's `input0` (left), the target side its `input1`
  (right), regardless of the stage's input order.
- The query operand must read only the left input and the target operand only
  the right, and both must be per-row geometries (not row-invariant). A
  zero-or-one side (`LIMIT 1`, `LIMIT 0`) is a per-row side: its fields are
  evaluated pair by pair (`relation_fields`). An empty side (`LIMIT 0` on the
  query or the target side) pairs nothing: each run emits one empty page and
  no target index is prepared.
- The query operand may be of any family in either layout. The target
  operand's rows must be ones a prepared cugeo-geometry-cuda index holds: a Point
  column, or Point, LineString, Polygon or MultiPolygon rows. This is decided
  at run time from the observed families; otherwise 25 "a target index holds
  Point, LineString, Polygon or MultiPolygon rows" (MultiPoint and
  MultiLineString targets are a missing index capability). The SDK nearest
  cursor chooses its strategy
  (`backends/cuda/contracts/point-region-nearest.md`): Point queries
  against Point targets (NULL and EMPTY rows allowed) whose cursor k (see
  "Cursor k") is at most 128 take filter-then-refine over a Morton leaf
  overlay of the target index; Point queries against Polygon/MultiPolygon
  targets take the radius-round search; every other pairing, and a cursor k
  above 128, takes the per-query BVH search. All return the same pairs.
- The target side is resident or partitioned. A streamed target, or one fed
  by an upstream join's pages (see EQUI_JOIN's build side) that is not
  materialized, is 25 "stream contract: the target side must be resident",
  before any chunk runs (`stage_roles.cpp` classify_stages); Select
  materializes a paged target.
- A partitioned target side is a Read whose rows reach the join through
  FILTER, PROJECT and the row side of a CONSTANT_JOIN only. A partitioned
  query side, a query side that is an upstream join's pages, a partitioned
  input another partitioned consumer also reads, and a CONSTANT_JOIN over
  partitioned rows whose constant side derives from a stage that reads a
  partitioned input are 25 (`classify_partitioned`); Select partitions no
  such input (`StagePlan::partitionable`).

### Semantics

- Each query row whose geometry is neither NULL nor EMPTY pairs with its `k`
  nearest eligible target rows by exact planar distance
  (`ST_Distance(query, target)`). NULL and EMPTY targets, non-finite
  distances, and pairs whose `ST_Distance` is NULL are ineligible. A query with fewer
  eligible targets pairs with all of them, so it emits `min(k, eligible)`
  pairs. This is PostgreSQL's
  `CROSS JOIN LATERAL (... WHERE ST_Distance(q, t) IS NOT NULL ORDER BY
  ST_Distance(q, t) LIMIT k)`; without the filter PostgreSQL would sort the
  ineligible targets last and emit them when fewer than `k` are eligible.
  Both searches apply the rule: a pair at or beyond the binary32 maximum is
  ineligible whatever the target's family.
- Under `CUGEO_GEOMETRY_CUDF_NULL_KNN_RANKS_NULL_EMPTY_LAST` (the capability record's null
  contract, `KnnJoinRegion::rank_absent_last`; Rust emits it for the
  PostgreSQL `CROSS JOIN LATERAL (... ORDER BY q <-> t LIMIT k)`), a NULL
  distance ranks after every distance instead, as an ascending PostgreSQL
  `ORDER BY` puts NULL last. A distance is NULL when either operand is NULL
  or EMPTY or when it is not below the binary32 maximum (NaN included), as
  PostGIS's `<->` and `ST_Distance` return NULL. Each query row, NULL or
  EMPTY included, pairs with `min(k, target rows)` targets: its `c` eligible
  pairs, then `min(k, target rows) - c` targets at NULL distance, first NULL
  or EMPTY targets and then present targets it has no eligible pair with,
  each in ascending frame position. These pairs' distance is NULL.
  PostgreSQL leaves which NULL-distance rows fill the places unspecified. A
  query side whose geometry evaluates as a NULL constant (a page of a LEFT
  join's NULL-extended rows) pairs the same way. Each query's NULL-distance
  pairs follow its eligible pairs and precede the next query's: each cursor
  batch closes the queries below its last query (the last query's eligible
  targets carry to the next batch), and the closed queries' pairs, eligible
  and NULL-distance, are written on the device into pages of the page
  capacity in query order (`src/stage_plan/stage_knn_fill.cu`). A present
  NULL-distance place finds its target with one binary search over its
  query's eligible targets, sorted once per batch, and a query's carried
  targets are joined once, in the batch that closes it. Each batch waits on
  the host once, to read its query rows back; the pages' consumers may wait
  more. The pair order below therefore holds in both modes.
- A query and a target of two SRIDs raise `CUGEO_GEOMETRY_CUDF_MIXED_SRID` when the run
  holds a nonempty query row and a nonempty target row (the search refuses
  the two geometries). The message is PostGIS's, `ST_Distance: Operation on
  mixed SRID geometries (<family>, <srid>) != (<family>, <srid>)`, naming the
  first query row and the first target row PostgreSQL raises on: non-NULL
  under the ranking contract, which ranks every non-NULL target, and
  nonempty under the eligibility filter. Under a LIMIT's row-error scope
  ([row limits](limit.md)) the error is recorded there instead, and those
  query rows have no pair; a ranked NULL query row keeps its NULL-distance
  pairs.
- Duplicate target rows (equal geometries, or one geometry row repeated by an
  upstream breaker over pairs) are distinct targets.
- SQL leaves which of several equidistant targets fill the `k`-th place to
  the engine; cuGeo takes the smallest target geometry row, then frame
  position (the SDK's stable choice, `contracts/point-region-nearest.md`).
- The distance is the SDK's binary64 value. It is carried with each page as a
  frame-level column (`Frame::distance`), not as a program field. Every
  `ST_Distance` of the join's two operands over those pairs reads it (see
  "Distance binding").
- **Pair order is defined:**
  - pairs come out in **query frame-row order** (query-major), across pages,
    streamed chunks and page capacities;
  - within one query frame row, pairs are in ascending distance;
  - equal distances are ordered by target geometry row, then by target frame
    row.

  This holds when the query side is compacted: a filtered, sorted or repeated
  query side (for example, a sort over an upstream join's pairs). Such a side
  is gathered into a fresh Point geometry in frame order, repeats kept, so the
  cursor's query order is the frame's (`DomainShape::kFrameOrder`). A repeated
  query Point is therefore searched once per frame row that reads it. An
  order-sensitive consumer, such as an ORDERED Float8 AVERAGE, sees the pairs
  in PostgreSQL's LATERAL order over the query side (see [Ordered Float8
  AVERAGE](ordered-average.md) for when the stage plan admits one).

### Distance binding

`spatial:distance` over two per-row geometry operands reads the join's
distance column only where a VALUE demand term (`cugeo_geometry_cudf_stage_demand`) binds
it to the join: Select emits the term when the call's operands are the join's
query and target operands, in either argument order (the same occurrences, or
the same fields by lineage), and the call's stage is reached from the join's
stage along single-consumer, non-materialized edges through PROJECT and
FILTER stages only; program validation binds the term, and StagePlan
refuses (`CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT`) a VALUE term whose call reads other
operands. Any other
`ST_Distance` between two per-row operands, in any stage and over rows or
PAIRS, is generic: two Point-layout operands take the point-pair distance
(the [point-pair SDK metric and Distance semantics](point-pair-metric.md#semantics),
`point_pair_distance`); operands of any other family take the any-family
distance evaluator (`stage_distance_pairs.cpp`, see [Distance and DWithin of
any family](carried-geometry.md)).

### Execution and resources

- **Filter-then-refine overlay.** The first filter-then-refine cursor over a
  target index builds the index's Morton leaf overlay, which the index keeps,
  charged to the SDK context and counted in its retained bytes, until it is
  released; later cursors over the same index (every run of an execution)
  reuse it. When the overlay, its workspace or a query tile's range pool does
  not fit, the cursor declines to the BVH search (a resource limit) with the
  same pairs, and no refusal reaches the stage.
- **Target index.** The target frame's regions are indexed once per execution
  (dense, or the selected rows of a filtered target), and every run shares the
  index. A target frame dense over a prepared geometry object's geometry
  uses the index the object retains, and prepares it for the object when it
  has none ([prepared geometry objects](../README.md#prepared-geometry-objects)).
  Another dense target frame takes the index any other join of the execution
  prepared over every row of the same geometry version, as SPATIAL_JOIN's
  region side does (`src/stage_plan/stage_region_index.hpp`).
  A run over a target frame other than the one the index was prepared over
  fails with `CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE`; the stage runtime keeps a stage's
  resident target for all of its runs.
- **Target operand.** The target operand is evaluated once per target frame
  and held with the index, so a computed target (`ST_Centroid`,
  `ST_Transform`, ...) runs once, not once per query batch
  (`Env::KnnJoins::target_evaluations`). The cached column holds its own
  references to its geometry, independent of the frame, and is released with
  the last join state that shares the preparation. A partitioned target
  evaluates it with each partition search, as it prepares that partition's
  index. A join state serves one target frame: a run over another frame, or
  over one at the same address with other row ids, fails with
  `CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE`.
- **Query domain.** A query frame that is a contiguous range of its Point
  geometry is used in place. Otherwise the frame's Points are gathered in
  frame order into a fresh geometry (`cugeo_geometry_cuda_geometry_gather_device`, rows
  copied exactly; `knn_join.compacted_query_runs`).
- **Cursor k.** The SDK nearest cursor is asked for
  `min(k, indexed target rows)`, because its workspace scales with its `k`.
  `k` itself still trims a target side that repeats geometry rows: the
  cursor's nearest distinct geometry rows are expanded to their frame rows,
  and the first `k` per query are kept, counted across batches.
- **Paging.** The page capacity is `Env::knn_join_page_capacity` if it is set.
  Otherwise it is `Env::page_bytes` (as for EQUI_JOIN, read when the run
  opens) divided by the per-pair bytes, clamped to [1, 2^31 - 1]. The cursor asks for the capacity divided by
  the target repetition, and a larger expansion is split into consecutive
  pages.
- **Capacity.** A cursor capacity failure that published nothing halves the
  capacity while the cursor is still active. A failure at one pair is 4.
- A run with no pairs emits one empty page.
- **Target partitions.** Over a partitioned target side, each run (the query
  frame: the resident query side, or one streamed chunk) searches every
  target partition in turn, each with its own target index, released with
  the partition. A later run whose query frame has no row searches no
  partition and emits no pair; the first run searches every partition
  whatever its rows, so the target side is evaluated, and its index refusals
  raised, as over a resident target. Each partition's pairs (its run as
  above, the NULL-distance places of the ranking null contract included) are
  merged page by page into at most `k` candidates per query row
  (`src/stage_plan/stage_knn_candidates.hpp`), ranked by distance, then
  target source row, which over a contiguous range of the source is the
  order of geometry row and frame position; the NULL-distance places rank
  NULL or EMPTY targets first. The retained candidates keep a copy of their
  target rows, so they outlive the partition; when the target geometry of
  two partitions decodes in different layouts (a partition of only NULL or
  Point rows beside Polygon rows), the kept rows take the region layout
  ([merged layouts](carried-geometry.md#streamed-geometry-across-a-stage-breaker-every-implementation)).
  Only after the last partition are the selected pairs emitted, in pages of the
  page capacity: the pairs, distances and pair order are those over the
  resident target. A query side that streams scans the partitions once per
  chunk (`src/stage_plan/stage_knn_partitions.{hpp,cpp}`). The run holds the
  retained candidates and their target rows (at most `k` per query row), one
  partition's index and search, and one page of candidates. While a page
  merges, it also holds copies of target rows beside the retained ones: the
  page's target rows, their concatenation with the retained target rows, and
  the rows it retains, gathered from that concatenation. The gathered rows
  become the retained target rows, which later merges and the emission read;
  the page's rows, the concatenation and the superseded retained rows are
  released when the merge ends. The group bound does not run over a
  partitioned target.

### Group bound (strategy `KNN_GROUP_BOUND`)

A strategy of the KNN_JOIN stage (native admission's rule table,
`src/stage_plan/stage_strategy.cpp`; the
[design record](../../../docs/implementation/consumer-demand-adr.md),
"Strategies"). It returns to the AGGREGATE the pairs DEFAULT returns of every
group the TOP_K above can keep, each group whole. It may also return other
groups, each whole too (frames delivered whole, and the replay's
repeated-key groups once they outgrow the kept bound, below), and never part
of a group. Every delivered pair is DEFAULT's, delivered once (from the
branch-and-bound's exact search, or from DEFAULT's own search), so the
TOP_K keeps DEFAULT's rows. Code: `src/stage_plan/stage_knn_group_bound_rule.{hpp,cpp}` (admission),
`src/stage_plan/stage_knn_group_bound.{hpp,cpp}` (the frame protocol),
`src/stage_plan/stage_knn_group_bound_fast.cpp` and
`src/point_region_knn_average_top_k*` (the branch-and-bound, specified in
`backends/cuda/contracts/point-region-knn-bound.md`),
`src/stage_plan/stage_knn_group_bound_replay.{hpp,cpp}` (key sets), and
`StageRuntime::bound_run` and `finish_bounds`
(`src/stage_plan/stage_runtime_joins.cpp`).

- **Admission** (CPU, from the stage's records and terms): a REDUCE term naming
  an AGGREGATE stage's first relation and a BOUND term naming a TOP_K, with
  only PROJECT relations between the join, the AGGREGATE and the TOP_K; a
  fixed-k join that skips NULL and EMPTY operands, neither input over another
  join's PAIRS; exactly one aggregate, AVG (either rounding contract), MAX or
  MIN of a Float64 that is the join's distance (an `ST_Distance` a VALUE term
  binds to the join, read through the PROJECT items); one or more group keys,
  each a query-side field of type Boolean, Int32, Int64, Text, Timestamp or
  Duration; TopK keys the aggregate, then every group key once; every TOP_K
  input field the aggregate or a group key; a query operand not declared
  without Points and a target operand not declared without Polygons or
  MultiPolygons. Otherwise the stage runs DEFAULT, and the strategies record
  names the reason.
- **Per frame.** The branch-and-bound returns the frame's TopK groups and their
  aggregate, pruning query rows whose certified bound cannot beat the running
  limit-th aggregate. A frame whose groups cannot outnumber the room left in
  the running TopK (its row count, or for one integer key the span of its
  key values, bounds them; hashed keys may count fewer), a frame with
  deferred row errors, Points of another family or regions of another
  family, and a frame the kernel or its index preparation declines (a
  missing capability or resource limit, nothing published), is delivered
  whole instead: DEFAULT's pairs of its rows are paged to the AGGREGATE at
  once (`knn_top_k_generic_frames`), in slices of at most
  ⌈rows / min(k, target rows)⌉ query rows, so one search's pairs number
  about the frame's rows. A frame without rows contributes nothing.
- **Held groups.** The exact search's pairs (query row, target row, distance,
  in the provider's order: query row, distance, target row; DEFAULT's pairs
  and order, ties included) are kept as the kernel folds them, up to one
  KNN_JOIN page of pairs per frame. Of a selected frame the strategy holds
  the AGGREGATE's input rows of its TopK groups, built from those pairs as a
  PAIRS page through the PROJECTs before the AGGREGATE: one piece per
  frame, compacted to the running TopK's groups whenever the held rows
  double, never concatenated. A frame whose pairs pass the page bound holds
  its TopK groups' query rows instead, which DEFAULT searches at finish,
  over the branch-and-bound's target index. The running TopK merges each
  frame's TopK in slices within the frame-row bound.
- **Delivery.** At the end of the input (over a stream, after the pass's last
  chunk, before the AGGREGATE finalizes) each held piece's rows of the
  running TopK's groups fold into the AGGREGATE's state, and query rows held
  past the page bound are paged through DEFAULT. A frame delivered whole is
  paged when it is read; during a replay pass, repeated-key rows past the
  kept bound are paged as they are read, before the held groups. Each
  group's pairs arrive in DEFAULT's order (query order, then each query
  row's), so an ORDERED AVG folds each group as DEFAULT does; the order
  across groups is not DEFAULT's.
- **Group completeness.** A group is pruned only once no unread frame can add
  to it. Over a streamed input, the chunks' group keys must be disjoint (a
  key-disjointness certificate over the chunks read so far, NULL keys one
  key). On a key repeated across chunks, the rest of the pass only records
  keys and the strategy asks for one replay pass over the rewound stream
  (`input_replay_passes`): every chunk again except those the first pass
  delivered whole (a rewound stream repeats its chunks and their
  boundaries), with the repeated keys' rows kept whole for one TopK at the
  end of the pass while they hold at most the largest chunk's rows, and
  otherwise, or once a first-pass chunk was delivered whole, paged unpruned
  with every later repeated-key row (`knn_top_k_replay_kept_rows`,
  `knn_top_k_replay_folded_rows`). A stream that cannot be rewound, and a
  partitioned target, run DEFAULT for every frame
  (`knn_top_k_full_state_frames`, `knn_top_k_generic_reason`).
- **Target index.** The branch-and-bound's target index is prepared on the
  first frame that reaches the kernel and held for the rest of the pass, so
  every later frame over the same target frame and target geometry identity
  reuses it; a frame over another target frame, or over a target geometry
  with another identity, prepares it again and releases the old one. It is
  the strategy's own index, never a prepared geometry object's retained one.
  Its device memory, which the cugeo-geometry-cuda child owns, counts as
  bytes in use while the strategy holds it ([device memory
  limit](device-memory.md#device-memory-limit-every-implementation), "What
  counts"). When the pass pages query rows held past the page bound through
  DEFAULT, the strategy shares it with DEFAULT's join over the same target
  frame and geometry identity, which then prepares no index of its own
  (`knn_join_index_preparations` does not count it), and releases it
  after the delivery. It also releases it at the end of the pass, when the
  runtime reclaims device memory (a later frame prepares it again; nothing
  is freed while the join shares it), and before a frame is delivered whole,
  since that join prepares its own index. `knn_top_k_index_preparations`
  counts the preparations.
- **Memory.** The strategy holds the certificate (one bit per key over the key
  range, or 8 bytes per key), the running TopK, the held pieces, the query
  rows held past the page bound and the replay's kept rows. Reclamation
  releases the certificate's spare words, spills held pieces of plain values
  to the host (also while a frame runs, except while finish or a compaction
  walks them; a piece that finds no device memory to pack stays), and
  releases the index; the rest stays.

### Nonclaims (KNN_JOIN)

- **Conservative distance binding.** An `ST_Distance` that computes the same
  value as a bound one does not read the join's distance column when no
  VALUE term binds it:
  - its stage is reached through any stage other than a PROJECT or FILTER (a
    SORT, TOP_K, LIMIT, AGGREGATE, another join, or a CONSTANT_JOIN, whose
    run-time frame also drops `Frame::distance`), or through a relation with
    more than one consumer or a materialized relation;
  - an operand is wrapped in any other expression.
- Only planar distance.
- No bound-pruned cursor. The generic path's throughput is the SDK nearest
  cursor's.
