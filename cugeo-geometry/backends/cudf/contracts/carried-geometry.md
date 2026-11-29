<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Geometry across stage breakers

[Stage contract index](README.md). Paths in code references are relative to
`cugeo-geometry/`; unprefixed `src/` and `tests/` paths are relative to
`backends/cudf/`.

## Streamed geometry across a stage breaker (every implementation)

A breaker (SORT, TOP_K, LIMIT, a fused TopK) over a streamed input keeps its
rows after the chunk that decoded them is released. Its geometry columns
follow these rules (`own_relation`, `carry_geometry` and `merge_geometry` in
`src/stage_plan/stage_carried_geometry.cpp`):

- **Kept fields.** `StagePlanBuilder::field_liveness` marks every field
  published by the final RESULT live and propagates uses back through
  FILTER, SORT, TOP_K, LIMIT, WINDOW, RESULT and join inputs. It computes
  two sets: `field_live_` for precise projection evaluation and
  `field_kept_` for breakers. The precise sweep ignores a Project item that
  only forwards a field when nothing reads that item's output. The breaker
  sweep includes every Project item's reads, even those of an unread
  forwarding item, because fused evaluators evaluate every item.
  `StagePlan::kept_field_live` combines this coarser kept set with
  `key_read_`: fields read by the breaker's SORT or TOP_K keys, or WINDOW
  keys and function arguments, are kept too. Geometry outside that combined
  set is dropped from kept rows, resident or streamed. Geometry decoded
  only for an earlier stage costs nothing when it is outside that set;
  an unused forwarded Project field can still occupy carried storage.
- **Point and region geometry is carried.** The breaker keeps each kept row's
  decoded geometry once per distinct aligning row id, gathered on the device
  into one owned CugeoGeometryCuda geometry (`cugeo_geometry_cuda_geometry_gather_device`): a
  Point keeps its exact XY bits and its NULL / EMPTY / non-empty state; a
  Polygon or MultiPolygon keeps its exact coordinates, parts,
  rings, family and state. A later KNN_JOIN, SPATIAL_JOIN (as either side),
  literal predicate, point-pair metric or ST_X/ST_Y reads
  exactly the rows a resident run reads.
- **Merged layouts.** A breaker merging parts of one geometry column (SORT's
  final concatenation, a TOP_K merge, a KNN_JOIN's retained target rows over
  partitions) keeps them in one geometry. Parts of one layout merge in that
  layout, with no conversion. A column decoded with `CUGEO_GEOMETRY_CUDA_ANY` lays out
  each chunk or partition on its own, Point when its rows are Points or NULL
  and region otherwise; parts of both layouts merge in the region layout
  (`CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT`), where each NONEMPTY or EMPTY Point row is
  a Point row of the region layout with its exact XY bits, state and
  dimension, and each NULL Point row takes the family and XY dimension a
  decode of the merged rows gives a NULL row. Two Point rows differ: a
  NONEMPTY Point whose X and Y are NaN becomes an EMPTY row, as PostGIS
  reads `POINT(NaN NaN)` from WKB, and a Point with one NaN or an infinite X
  or Y has no region row, so the merge fails with 19 (`CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH`,
  from the SDK's `CUGEO_GEOMETRY_CUDA_UNSUPPORTED`). The merged column's families
  are those the merged geometry publishes for its rows. A NULL row the merge
  adds for a NULL constant part (`CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW`) is an XY Polygon
  whatever the other rows are, so beside MultiPolygon rows the families
  include Polygon where a resident decode publishes MultiPolygon alone.
  After a merge into the region layout, a Point consumer reads the merged
  column as "Point consumers over region-layout rows" below states. A
  `point` or `region` column decodes in its one layout in every part and
  never converts.
- **Pages without rows.** A chunk whose kept rows are none carries a
  geometry of no row, gathered from its chunk's geometry, and a breaker
  whose parts have no row merges those into one of no row. A gather of no
  row keeps its sources' present-row masks (`cugeo_geometry_cuda_geometry_info`), so the
  merged geometry holds the families and dimensions of every chunk's rows
  that are not NULL, as the resident geometry of the same read does; a
  zero-row GeoArrow result whose type the facts leave open takes its type
  from them ([Geometry output](geometry-results.md)).
- **Constants are one geometry per execution.** A constant geometry column
  (a literal, a scalar subquery's value, the value a CONSTANT_JOIN
  broadcasts from its zero-or-one side, or geometry computed from
  constants: the overlay of two constants, a constant's ST_Centroid,
  ST_Envelope or ST_Buffer) holds one handle in every chunk: a literal is
  materialized once, and computed geometry is computed once per execution
  for its expression, call parameters and operand rows when no operand is a
  streamed chunk's geometry (`constant_geometry_key` in
  `src/stage_plan/stage_geometry_rows.cpp`). A breaker keeps such a column
  as that constant. Parts whose constants differ, and a non-NULL constant
  part beside carried or resident rows, are 25 ("a geometry column differs
  across the chunks a breaker merges"). A field of any other zero-or-one
  relation (a `LIMIT 1`, an Aggregate without keys) is a per-row value of
  at most one row, not a constant (`Expr::constant` in
  `src/stage_plan/stage_plan.hpp`).
- **Point consumers over region-layout rows.** ST_X and ST_Y and the
  point-pair metric (contracts/point-pair-metric.md) read a Point-layout
  operand and have no general path. Grouped hull area uses the ordinary geometry path, keeping only hull
  candidates of Point members under the
  [hull-members strategy](aggregate-state.md#st_collectgeometry). The fast paths read a Point-layout
  operand only when its families are the Point family alone, and over a mixed
  column run their general path with
  no gather: `ST_DWithin` of per-row rows against a constant Point or
  Polygon/MultiPolygon, a topology predicate of per-row rows against a
  constant Polygon/MultiPolygon and `ST_Distance` of two per-row operands
  or of per-row rows and a constant (their any-family evaluators), a
  topology predicate of two per-row operands (its region-pair evaluator),
  the fused `ST_DWithin` count and TopK, SPATIAL_JOIN's region reduction
  and KNN's AVG TopK (their generic frames), the Point x
  Point `ST_DWithin` join (the strategy its observed families select) and a
  join's indexed residual (per pair). A region-layout operand they read (a
  merged column, or a `CUGEO_GEOMETRY_CUDA_ANY` chunk whose rows are all NULL under a
  declared family mask holding a region family; for the consumers with no
  general path also a mixed column) is read in the Point layout over the
  rows the operator evaluates, the frame's rows or a constant's row, when
  each of them is NULL or a Point (`point_operand` in
  `src/stage_plan/stage_values_geometry.cpp`): one SDK gather
  (`CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT`) checks the rows' families on the device and
  reads one status block back, and keeps each Point's exact coordinates,
  state and dimension; NULL stays NULL and EMPTY stays EMPTY. A Point-layout
  operand needs no layout-conversion gather; a constant-operand predicate
  over a frame whose rows are not its rows copies them by position (topology
  predicates against a constant region, below). `ST_Distance` reads its two
  Point operands together (`point_operands`): one geometry both operands
  read, the same rows of it (`same_geometry`), is gathered once.
  `ST_Distance` gathers neither operand unless each is in the Point layout
  or a region-layout operand of the Point family alone. The Point x Point `ST_DWithin` join and the point-pair metric gather
  each operand on its own. When an evaluated row is neither
  NULL nor a Point, the consumers with no general path refuse with
  `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`. For the fast paths, a gather that fails with a
  status the API boundary reports (`in_flight_failure` in
  `src/api_boundary.hpp`) as a missing capability (`CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH`)
  or exhausted device or host resources (`status_exhausts_resources`) leaves
  their general path to answer (`point_operand_or_decline`); any other
  failure, a device fault included, propagates. The Point x Point join reads
  both operands in the Point layout before it decides its strategy, also in
  a run with no non-EMPTY row, so that its grid cursor checks the non-NULL
  EMPTY pairs, and each later chunk of its Point side; a partitioned side is
  never converted, as its grid is prepared for every partition after the
  decision. When a later chunk's conversion declines, that run and every
  later one take the region-pair strategy over the unconverted operands, the
  gridded side indexed instead; the pairs of earlier runs stand. A
  SPATIAL_JOIN run that ends with no pair and no cursor still raises the
  cursors' errors from the rows' states and SRIDs, whether or not a
  conversion succeeded: with a non-NULL row (EMPTY included) on each side,
  a non-NULL constant operand counting as one in every run whose side has
  rows, an `ST_DWithin` at a negative radius raises
  `CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS`, else differing SRIDs of the two operands,
  columns or constants, raise `CUGEO_GEOMETRY_CUDF_MIXED_SRID` with PostGIS's message,
  which names the predicate, whatever the operands' families and layouts.
  A NULL radius or a NULL constant operand raises nothing, nor does
  `ST_Covers` over an EMPTY operand, which PostGIS answers FALSE before its
  SRID check. Every residual participates in result-dependent error
  absorption ([expressions](expressions.md)). A run whose radius or SRIDs
  would raise evaluates its residuals over candidate pairs of present
  operands, nonempty under `ST_Covers`, in bounded pages. Rejected pairs
  raise nothing; unresolved pairs retain the operation's SQLSTATE. No
  PostgreSQL cost determines which errors are demanded. LIMIT does not
  replace an unresolved pair with a successful pair. The pair
  strategy's own reads are apart from these. A later Point-side chunk
  whose families are not the Point family alone refuses with
  `CUGEO_GEOMETRY_CUDF_REASON_OBSERVED_FAMILY_REFUSAL` when a row of it the join
  evaluates is not NULL. When every such row is NULL (a NULL-only chunk
  under a declared family mask holding a region family), the chunk adds
  no pair and raises nothing, as the predicates are strict; finding that
  costs one device search for the first present row and one host read.
  No pair strategy evaluates a
  non-NULL constant operand (a literal, a scalar subquery's geometry or a
  CONSTANT_JOIN's broadcast geometry). A run with one holds no pair, after the
  radius and SRID checks above, when it would evaluate no pair with it: a
  NULL radius, an EMPTY constant, frame rows of the other side that are
  all NULL or EMPTY (the rows the program's filters select, whatever else
  the geometry holds), or residuals that keep no pair of nonempty rows.
  Any other such run refuses with
  `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE` (missing capability), in every delivery mode.
  It decides a NULL or
  EMPTY constant before it reads any column operand. A non-NULL constant's
  row state is read once per execution, on the first run that needs it,
  which synchronizes the host twice (its own read and one in
  cugeo-geometry-cuda's row-state access); later runs reuse it. Each run then
  synchronizes, per column operand, in libcudf and cugeo-geometry-cuda while
  forming the nonempty flags of the rows its frame selects, and once to
  read the first flagged row. With residuals, keeping the nonempty rows
  synchronizes twice more per column operand, before the search above over
  their pairs.
- **Storage scales with the rows held.** TOP_K and LIMIT carry their bounded
  rows and a fused or generic TOP_K shrinks its carried rows back to its
  winners after every merge; SORT carries every row it sorts. A carried row
  costs an 8-byte id plus its CugeoGeometryCuda row: 34 bytes for a Point (about
  42 bytes per row), 11 bytes plus 8 per part, 8 per ring and 32 per vertex
  for a region, beside the value columns the breaker already holds. Merging
  a breaker's parts (SORT's final concatenation, every TOP_K merge) holds
  the parts, the merged ids with their sources (20 bytes per row, twice that
  only when a join fan-out repeats ids across parts) and the new geometry at
  once: about 104 bytes per Point row at the peak of those payloads.
  These estimates exclude allocation alignment and temporary buffers
  (`Layout::slot` in the SDK gather). The storage is
  provider-owned, from the spatial envelope the decoded chunks also use; it
  fails only when that envelope or device memory is actually exhausted (4),
  never on an estimate.
- **A live geometry merged with null-extended rows.** A breaker over a LEFT
  join's pages that keeps a live geometry of the null-extended side merges
  the matched pages' rows (carried, or the resident geometry) with one NULL
  row for the null-extended pages' sentinel id, resident or streamed, so a
  later read of that geometry sees NULL exactly where PostgreSQL does.
- **Spatial join profile.** With `CUGEO_GEOMETRY_CUDF_QUERY_PROFILE=1`, the `stage_program`
  event reports `candidate_pairs`, `refinement_pairs` and `exact_match_pairs`
  summed over completed SPATIAL_JOIN SDK cursors and classifications, including
  indexed spatial residuals. Relational filtering and fan-out do not change work
  already completed. Row-wise constant-geometry predicate evaluation is excluded.
  Cursor snapshots are counted once at DONE;
  cancelled or failed cursors contribute nothing. Each successful classification
  contributes once, including a slice reclassified after exceeding its pair
  budget. Region-pair candidates come from `bbox_candidate_pairs`. The Point
  grid's `candidate_pairs` counts exact evaluations, including reevaluations
  across pages, so it supplies both candidate and refinement counts; its
  `emitted_rows` supplies exact matches. An execution that runs no such work
  reports zero. Failed executions publish no successful `stage_program` event.
- **Point x Point `ST_DWithin` joins.** When both observed operands of a
  DWithin SPATIAL_JOIN are Points, the resident side (the input that does
  not stream, else the right one) is gridded once per execution
  (`cugeo_geometry_cuda_point_grid_prepare` over its frame-order rows, radius-sized
  cells) and every run probes it with the SDK join cursor
  (`cugeo_geometry_cuda_point_dwithin_join_cursor_*`, contracts/point-dwithin-join.md):
  exact PostGIS predicate (inclusive boundary, EMPTY never matches),
  NULL point or radius yields no pair, a negative radius
  (`CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS`) or mixed SRID pair is the SDK error in SQL
  operand order. Pages, residuals and LEFT
  null extension are the SPATIAL_JOIN's; a capacity failure halves the
  page. The grid side may instead arrive in row-range partitions (a
  partitioned input; never a LEFT, SEMI or ANTI join's preserved side, and
  in such a join never beside an upstream join's page): each run of the
  join (per streamed frame of the other side, per pass of a resident one,
  or per upstream page of an INNER join) scans every partition, grids it
  and probes it with that frame, so each pair is emitted once and the grid
  holds one partition at a time; a LEFT join's preserved frame emits its
  unmatched rows after its last partition. A partition stream with no
  partition (an empty input) runs the join once against the input's empty
  descriptor table, as the resident empty side would. The region side of an
  INNER Point x region join is partitioned the same way (see the point x
  region region side below). Admission refuses, with 25 before any device work, a partitioned
  side of a LEFT, SEMI or ANTI SPATIAL_JOIN whose predicate is not
  `ST_DWithin`; a partitioned input that is a side of one SPATIAL_JOIN and
  read by another partitioned consumer (a second join's side, or a fused
  region stage's region input); and a partitioned side whose other side
  derives from a stage that reads a partitioned input. The runtime binds
  one partition scan at a time, and a join's pages can reach a consumer
  that runs the other scan, which would rebind the input mid-scan; a scan
  begun while another partition is bound fails with 18 rather than
  rebinding. Any other observed family pair over a partitioned side (a
  region pair, or a region side of a LEFT, SEMI or ANTI join) is 25 with
  reason `CUGEO_GEOMETRY_CUDF_REASON_OBSERVED_FAMILY_REFUSAL` when observed, and the join
  may run with that input resident.
- **Region x region topology joins.** When both observed operands of an
  `ST_Intersects`, `ST_Contains`, `ST_Within`, `ST_Covers`, `ST_CoveredBy`
  or `ST_Touches` SPATIAL_JOIN are region-layout geometries whose rows are Points (of a
  mixed column), LineStrings, Polygons or MultiPolygons, or Point-layout
  geometries (indexed as one-vertex rows, so Point x Point and Point x
  LineString joins run here; two Points relate by coordinate equality and
  never touch), the resident side
  (the input that does not stream, else the right one) is indexed once per
  execution (`cugeo_geometry_cuda_index_prepare`), and every run indexes its probe frame
  (the streamed chunk, the other resident input, or a page of an upstream
  join's PAIRS whose operand column the join reads, as in a three-way
  join) and pairs it with the resident index through the SDK region-pair
  cursor
  (`cugeo_geometry_cuda_region_pair_cursor_*` with `CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE`). The
  cursor evaluates `probe op resident`, so a resident first SQL operand
  takes the converse operation (Contains <-> Within, Covers <-> CoveredBy;
  Intersects and Touches are their own converses).
  The cursor uses [exact XY topology](../../cuda/contracts/region-pair-predicates.md#xy-topology),
  including the zero-length LineString rule. A Polygon that fills a hole
  touches the holed row. The join emits one pair per qualifying
  row pair, NULL and EMPTY rows never pair, and a mixed-SRID pair is the
  SDK's CRS error. A containment pair holding a coordinate outside the
  exact envelope (non-finite, or magnitude outside [2^-380, 2^400]) is the
  SDK's numeric refusal. Pages, residuals and LEFT null extension are the
  SPATIAL_JOIN's; a capacity failure halves the page. Either side may
  stream; a later chunk whose operand decodes to a family the cursor does
  not take is 25, unless the chunk has no rows, which pairs nothing. `ST_DWithin(a, b, r)` with a literal radius pairs two
  region operands through the same cursor: candidates are the rows whose
  boxes lie within `r` (a directed-down box gap with a magnitude guard, so
  no qualifying pair is pruned), refined by the exact PostGIS accumulator
  in SQL argument order (`radius >= accumulator`; NaN pairs nothing,
  `FLT_MAX` or more every nonempty pair); a NULL radius pairs nothing, and
  a negative one is the SDK's "Tolerance cannot be less than zero" error
  (`CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS`, before the SRID check) once both sides hold
  non-NULL rows, EMPTY rows included. Region operands
  holding MultiPoint or MultiLineString rows (no prepared index holds
  them) are 25 ("the operands must hold only the Point, LineString, Polygon
  and MultiPolygon rows a region index holds"), and a partitioned side of a
  region pair is 25 with reason `CUGEO_GEOMETRY_CUDF_REASON_OBSERVED_FAMILY_REFUSAL` when
  observed (the index is built whole). An operand whose
  declared families hold only MultiPoint, MultiLineString or
  GeometryCollection is refused earlier, at physical lowering, naming the
  column and its declaration, and so is one whose Parquet geometry-type
  statistics cover every row group and hold only those families ("holds
  only <mask> (<families>) by the Parquet statistics of every row
  group"), when the plan provably decodes every row of the column's Read
  (the proof under [Statuses and refusals](statuses.md); a semi-join, a filtered side or
  a LIMIT above plans and leaves the rows to the decode); this is a type-scope refusal of a missing capability, so it
  also refuses such a declared column that holds only NULLs, where PostGIS
  returns no pairs. Statistics that also allow an executable family (a
  bound, never proof a family occurs) leave the rows to the decode, which
  refuses such a row with 25. A self-join of one region column under any
  of these predicates (keyless, keyed or LEFT) runs here. The two inputs of a region x region
  join cannot both be pages of other joins' PAIRS: one side must be
  resident, else physical lowering refuses the join. Containment refinement splits each
  candidate pair into work items (one per 32-vertex block of either row
  meeting the other's box, which also locates the rings starting in it)
  that warps claim across the device, so one pair of large rows does not
  serialize on one warp; an item finds its block through a box hierarchy
  through `region_relate_plan::seek_blocks` and `seek`. A search may open
  every hierarchy node before its first matching block, so per-item search
  is worst-case linear in the row's blocks. The plan bounds the number of
  searched items per row to keep aggregate search work linear in that row. Touches refinement uses the same items:
  candidates are the pairs whose boxes meet, and a pair is settled FALSE
  by any interior contact an item finds (a proper crossing, a boundary
  piece of one row inside the other, a collinear run of two lines) and
  TRUE by a boundary contact witness otherwise.
- **Join-condition strategies.** The strategy rule table
  (`src/stage_plan/stage_strategy.cpp`) lists a SPATIAL_JOIN's rows in
  order: KEYED_SELF_PAIRS, POINT_EQUALITY, REGION_REDUCTION (a Point side
  beside a region side, under REDUCE; `stage_region_reduction.hpp`),
  DEFAULT. The first two read the operands' planned decodes, which a region
  reduction cannot run (two region-layout or two Point operands), so they
  come first. Native admission records
  the first row whose facts hold as the stage's one strategy before any
  device work, with each declined row's reason (the query profile's
  strategies record; the cugeo-geometry-cases CPU bridge,
  `native_stage_strategies`, and the keyed orientation through
  `native_stage_facts`). A row reads a fact of the join's own condition
  (`SpatialJoinRegion::keyed` and `point_equality`,
  `src/stage_plan/stage_plan_pairs.cpp` and `stage_plan_regions.cpp`) and
  the operands' planned layout: the decode Select chose for each operand's
  Read field from its declared, observed or derived family (READ_FIELD
  `geometry_family_mask`, `CUGEO_GEOMETRY_CUDF_READ_DECODE_REGION`), or a Point-only
  expression (`StagePlan::points_only`). An operand whose decode takes its
  layout from the records admits neither row. A run takes the recorded
  strategy when its run-time facts hold, and the pairs above otherwise, with
  the same result; no run takes another row's strategy.
  `StageFaults::default_join_strategies` forces the pairs above in tests.
  Both strategies need an INNER join whose inputs are resident (not streamed
  or partitioned); the profile's `spatial_join_keyed_runs` and
  `spatial_join_point_equality_runs` count the runs that took them.
  - **Keyed self-pairs.** The predicate's operands are two copies of one
    geometry column (through PROJECT `FIELD` items and `geom_from_wkb`,
    or two Reads of one source column), and one conjunct compares two
    copies of one integer key column of the two inputs strictly: `<`, `>`,
    or `<>` under a symmetric predicate (`ST_Intersects`, `ST_Touches`). The
    record names the orientation (ascending, descending, unequal) or why the
    join is not keyed. At run time both inputs must be the same rows of one
    geometry, unrepeated, and the key Int64 or Int32 (widened exactly);
    rows of region layout. One index of the left input, with the key as its
    group keys, pairs each unordered pair of distinct non-NULL keys once
    (`CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_STRICT_ASCENDING`), the smaller key first; the
    pairs take the comparison's orientation, both orders for `<>` side by
    side (so one page holds both orders of a pair but at a page boundary),
    and the comparison leaves the residuals. The cursor evaluates the predicate (its
    converse, or `ST_DWithin` in SQL argument order through
    `CUGEO_GEOMETRY_CUDA_REGION_PAIR_RIGHT_FIRST`) from the smaller key's row.
  - **Point equality.** The predicate holds exactly at equal coordinates of
    two Points (`ST_Intersects`, `ST_Contains`, `ST_Within`, `ST_Covers`,
    `ST_CoveredBy`). At run time both operands must decode as Points (a
    region-layout column of NULL or Point rows converted to the Point
    layout), of one SRID, every coordinate finite. Each input's (x + 0,
    y + 0) over its present, nonempty rows (so -0 equals +0) joins by key:
    the right input's keys are sorted, each left key finds its equal range,
    and one host read per run takes the pair count. Pages hold at most the
    page bound of pairs, so one coordinate's matches span pages; residuals
    apply per page.
- **Region-pair cursors.** The `stage_program` profile event reports, per
  execution and summed over every region-pair cursor
  (`cugeo_geometry_cuda_region_pair_cursor_create`) the execution opens, a region x region
  SPATIAL_JOIN's (keyed or not) and a topology predicate's against a
  constant region alike: `region_pair_cursors`, the cursors opened;
  `region_pair_cursor_strategies`, an object counting the cursors whose
  telemetry reported each `cugeo_geometry_cuda_candidate_strategy`, keyed `none`,
  `binary_bvh`, `packed_str` and `quadtree`; `region_pair_cursor_declines`,
  an object counting the cursors whose telemetry reported each
  `cugeo_geometry_cuda_candidate_decline`, keyed `none`, `nonfinite`, `capacity`, `empty`,
  `degenerate_extent` and `construction_failed`; and `region_pair_cursor_ms`,
  the host milliseconds of their create and advance calls. Every key is
  present, and each object's counts sum to `region_pair_cursors`.
- **Topology predicates against a constant region.** A FILTER, PROJECT or
  residual value `P(g, c)` or `P(c, g)` for a topology predicate P
  (`ST_Intersects`, `ST_Contains`, `ST_Within`, `ST_Covers`,
  `ST_CoveredBy`, `ST_Touches`) between a per-row region-layout geometry
  `g` (Points of a mixed column, LineStrings, Polygons, MultiPolygons) and
  a constant region `c` (a literal or a broadcast value) pairs every
  geometry row with the constant through one region-pair cursor in the
  call's operand order (an index of the geometry rows, a selected index of
  the constant's row), with the join's exact semantics above. NULL rows
  are NULL; an EMPTY row or an EMPTY constant is FALSE; a NULL constant
  makes every row NULL. `ST_Intersects` against a constant Polygon takes
  the literal filter (`cugeo_geometry_cuda_filter_literal_region_intersects`) instead.
  A constant Point is indexed as a one-vertex row, so a per-row region or
  Point column against a constant Point pairs the same way. Per-row Point-layout rows against a constant
  Polygon/MultiPolygon use the Point kernels for every topology predicate,
  `ST_Touches` included (TRUE exactly on the region's boundary). They run
  the constant's one-region evaluation
  (`cugeo_geometry_cuda_evaluate_scalar_region_points`) over the frame's
  rows in frame order, whatever filter, join or sort produced the frame: a
  frame whose rows are not the geometry's rows first copies its Points by
  position (`gather_positional`), so no row is paired with the constant.
  The copy is transient device memory of about 34 bytes per kept Point
  (32 of coordinates, a state and a dimension byte) plus 4 per row for
  per-value SRID labels, and its SDK gather reads one control block back
  per frame (row-range, family and axes validation). `ST_DWithin` of
  per-row Points against a constant Point or region copies the same way
  for its constant-operand kernels.
  Before either constant or per-row dispatch, `spatial_predicate` normalizes
  WKB operands of every topology predicate through `topology_operand`
  (`CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_INTERSECTS_OPERAND`, with
  `CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_STORED_ROWS` for every predicate but `ST_Intersects`). Constants retain their
  selected-row broadcast; the resulting Region operands use the routes above.
- **Topology predicates of two per-row operands.** A FILTER, PROJECT or
  residual value `P(a, b)` for a topology predicate P whose operands are
  both per-row geometry of one frame (one column against itself, two
  columns of one row, or the two sides of a pair) runs one SDK call over
  the frame's rows when an operand is not a Point beside a Point or
  Polygon/MultiPolygon operand (those keep the Point kernels, a
  region-layout operand whose families are the Point family alone read as
  Points, as "Point consumers over region-layout rows" above states). Each
  operand is mapped to its geometry row on the device, and each pair has
  the join's exact semantics above. `ST_Intersects` over Point or Region
  storage and `ST_Contains` over two Region operands are one
  `cugeo_geometry_cuda_evaluate_selected_region_pairs_device` call over the operands' own
  geometry, which reads only the mapped rows (cugeo-geometry-cuda
  `contracts/region-pair-predicates.md`); every other pair indexes each
  operand over every row of its geometry for
  `cugeo_geometry_cuda_evaluate_region_pairs_device`. Either operand may be computed (a
  derived `ST_Buffer`, carried or projected through breakers), and the
  selected call evaluates only the rows the frame holds. Boolean demand and
  selective CASE decide which row errors can affect the result. NULL operands are NULL; an EMPTY operand
  is FALSE; differing SRIDs on a pair of two non-NULL rows are the SDK's
  CRS error (`CUGEO_GEOMETRY_CUDF_MIXED_SRID`), and a demanded pair outside the exact
  numeric envelope is refused with `CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH`. Operand
  storage must be Point or Region, with families within Point, LineString,
  Polygon and MultiPolygon. The per-pair dispatcher rejects other layouts or
  families with 25 (`CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`, `missing_capability`). Intersects WKB
  conversion owns the refusals of values it cannot normalize; it includes GeometryCollection rows in the resulting
  Region operand. Intersects accepts computed operands without a polygonal
  result-type bound and normalizes each demanded WKB row, including overlay
  results with line and point contacts. A GeometryType filter does not narrow
  that result type.
- **Distance and DWithin of any family.** `ST_Distance(a, b)` and
  `ST_DWithin(a, b, r)` (a nullable row-aligned FLOAT64 radius, from a
  column, literal or admitted expression) between operands of any family the SDK decodes
  (Point, LineString, Polygon, MultiPoint,
  MultiLineString, MultiPolygon, mixed columns), each per-row or constant,
  in a FILTER, PROJECT or residual, over rows or PAIRS, are the pinned
  PostGIS's planar values
  ([reference pin](../../../tests/fixtures/reference-environment.json);
  cugeo-geometry-cuda `contracts/distance-pairs.md`): one
  `cugeo_geometry_cuda_measure_distance_pairs_device` call over the frame's rows, each
  per-row operand mapped to its geometry row on the device, a constant
  operand read at its row. Column radii and their validity are evaluated
  over the demanded frame rows, including gathered and repeated pairs.
  NULL geometry operands or radii give NULL; an EMPTY operand gives a
  NULL distance and FALSE; a negative radius with a non-NULL pair is the
  SDK's radius error (`CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS`), differing SRIDs its CRS
  error with PostGIS's text. Negative and column radii use guarded
  evaluation, so errors apply only to values demanded by the result.
  At a non-negative, NaN or NULL literal radius it keeps its qual order.
  Two Point operands under `ST_Distance`, per-row or
  per-row and constant, and Point rows against a constant Point or
  Polygon/MultiPolygon under `ST_DWithin` with a literal radius, keep the
  Point kernels, a region-layout operand whose families are the Point family alone read as
  Points ("Point consumers over region-layout rows" above); the values are
  the same. `ST_DWithin` between two
  per-row operands runs here whatever their families. Point rows against a
  constant Point under `ST_DWithin` with a NaN radius or one of at least
  `FLT_MAX`, which the point metric cursor does not take, run here
  instead (`stage_values_geometry.cpp`).
- **A FILTER's ST_DWithin distance, handed to ST_Distance.** A FILTER stage
  whose condition has a top-level conjunct `ST_DWithin(a, b, r)` over planar
  geometry, one operand per-row and one constant, with a literal radius,
  and a VALUE demand term (`cugeo_geometry_cudf_stage_demand`) binding a later
  `ST_Distance(a, b)` or `ST_Distance(b, a)` to it, runs the
  `POINT_METRIC_SCAN` strategy (`src/stage_plan/stage_strategy.cpp`): where
  that conjunct runs the point metric cursor of Point rows against a
  constant Point over the frame's rows, the frame the FILTER keeps carries
  each kept row's distance, and the bound `ST_Distance` in a PROJECT or
  FILTER stage reached through PROJECT and FILTER stages reads it instead of
  measuring the rows again; in a fused segment
  (`src/stage_plan/stage_segment_run.hpp`) the FILTER's selection carries it
  to the PROJECT and the TOP_K's candidates. Both values come from the same point metric
  arithmetic, so they are bit-identical. StagePlan binds only a call of the
  conjunct's two operands (the same fields by lineage, equal constants),
  and refuses (`CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT`) a VALUE term whose call reads
  other operands. A frame publishes no distance, and the call measures its
  rows as above, where the conjunct takes another path (another family, a
  NULL constant, a NaN or huge radius, rows that are not the geometry's
  rows), where the condition leaves a kept row's membership pending a row
  error, or where the FILTER's input already carries a distance (a KNN
  join's). The forced-generic route plans no VALUE term and runs DEFAULT.
  The query profile's `point_metric_published_frames` and
  `point_metric_reused_distances` count the frames that published and the
  calls that read a published distance
  (`tests/live_stage_fused_differential_test.cpp`, `distance_handover`;
  `tests/stage_program_builder_join_test.cpp`).
- **A point x region join's region side is never streamed.** A SPATIAL_JOIN
  of one Point and one Polygon/MultiPolygon operand whose region input is
  the streamed one is refused with 25 ("stream contract: the region side
  must be resident"); a breaker between the streamed regions and the join
  (for example a SORT) carries them and makes the join executable. In an
  INNER join the region side may instead arrive in row-range partitions:
  each run of the join (per frame of the Point side, whether streamed,
  resident or an upstream join's page) scans every partition, indexes it
  and probes it with that frame, so each pair is emitted once and the
  index holds one partition at a time; a partition without region rows
  matches nothing and the scan goes on. Admission refuses the partitioned
  sides the Point x Point grid paragraph above names. A partitioned side
  the observed families make the Point side is 25 with reason
  `CUGEO_GEOMETRY_CUDF_REASON_OBSERVED_FAMILY_REFUSAL`, and the join may run with that
  input resident.
