<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Expression evaluation

[Stage contract index](README.md). Paths in code references are relative to
`cugeo-geometry/`; unprefixed `src/` and `tests/` paths are relative to
`backends/cudf/`.

## Geometry input labels

Within an operation's admitted family/type scope, equal input SRIDs use its
existing planar computation. Different labels reach the evaluated operation's `CUGEO_GEOMETRY_CUDF_MIXED_SRID`/XX000 check;
binding does not compare labels between operands. NULL propagation, EMPTY
precedence, guarded evaluation and negative-radius precedence belong to
each operation. A row that contradicts its column's declared SRID remains
a decode error, distinct from mixed operands. See
[native typed inputs](geometry-inputs.md#native-typed-geometry-inputs) and
[statuses](statuses.md).

## SRID labeling records (every implementation's expression evaluator)

`spatial:set_srid` (detail `geometry_srid_literal`) carries two ordered
occurrence references, Geometry and an Int32 literal label (or typed NULL),
and one Geometry result with `CANONICAL_STRICT` NULL behavior. The operand is
any geometry value: a decoded source, a computed geometry, a constant or
another label. The literal is the written signed int4; the evaluator stores
PostGIS's normalization of it (`canonical_postgis_srid`: 0 for a nonpositive
label, 999000 + label % 999 above 999999), which is the result's CRS in the
canonical type. Admission in `src/stage_plan/stage_plan_functions.cpp`
requires the label to be a literal; Rust Select admits the call in every
relational position (`select/analysis.rs`). Code:
`src/stage_plan/stage_set_srid.cpp`.

- A NULL label or a NULL operand gives NULL for every row. The call's body
  raises no row error, as PostGIS `st_setsrid(geometry, integer)` raises none:
  it neither validates nor
  inspects coordinates, so a row with non-finite coordinates (an `ST_Centroid`
  that overflows to infinity) is relabeled. Errors in a demanded operand
  retain their codes; allocation can fail at a resource limit.
- The result keeps the operand's rows, row order, NULL and EMPTY states,
  families, dimensions, part and ring structure and every coordinate bit,
  including Z and M. Only the SRID changes. An operand already carrying the
  stored label is returned as is. A literal label over a Binary source binds
  through explicit-SRID WKB decode. Over a retained Geometry source,
  `cugeo_geometry_cuda_geometry_relabel_device` with `CUGEO_GEOMETRY_CUDA_GEOMETRY_RELABEL_SHARE_STORAGE`
  publishes an independent identity referencing the immutable source storage.
  Original and labeled bindings retain their own SRIDs and source capabilities;
  either may be released first. Projected source fields keep this behavior.
  For computed geometry, `cugeo_geometry_cuda_geometry_relabel_device`
  copies the operand's device storage into a new SDK geometry with the label
  as its identity's SRID. WKB storage retains every byte except an embedded
  root EWKB SRID word, which the SDK updates on the GPU. The copy and label
  update run in stream order without a host synchronization, aligned exactly
  as the operand. Where the context
  allocates the SDK's device memory through an allocator (an application
  allocator, or the device's memory pool), releasing a computed operand
  after the call does not wait for the copy either: the SDK frees its
  storage in stream order after the copy. Without either, the SDK maps its
  own memory, and a release that unmaps the operand's storage waits for the
  copy (cugeo-geometry-cuda `cuda_interop/common.h`). A constant operand is
  relabeled once per execution.
- Consumers read the label from the geometry: EWKB results write it, ORDER BY
  keys order under it, and predicates and measures raise their mixed-SRID
  errors on operands whose labels differ, as for any input label above.

## Generic Float64 arithmetic (every implementation's expression evaluator)

The calls `core:add`, `core:subtract` and `core:multiply` (detail `float64`), `core:divide`
(`float64_nonzero_literal`, `float64_nullif_zero`, `float64_checked`),
`core:floor` (`float64`), `core:null_if`
(`float64_equality`) and `core:case_when` (`searched_float64`,
`searched_float64_guarded_nonnull`), wherever a stage evaluates expressions.
Code: `src/stage_plan/stage_arithmetic.{hpp,cpp,cu}`; admission in
`StagePlanBuilder::check_arithmetic` (`src/stage_plan/stage_plan_expressions.cpp`).

### Admission
- Operands and results are Float64; a CASE condition is Boolean. Any other
  detail, arity or type is `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE` "arithmetic overload".
  (A CASE over another value type is `searched_value`: see "Boolean
  vocabulary and typed CASE" below.)
- A guarded divisor (`float64_nonzero_literal`, `float64_nullif_zero`) is
  proved nonzero from its structure, never from the detail: a valid Float64
  literal other than ±0, or `core:null_if(v, ±0 literal)`. Anything else under
  those details is `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE` "division needs a nonzero literal or
  NULLIF(v, 0) divisor". Any other divisor binds `float64_checked`, which
  raises division by zero at run time.

### Semantics (PostgreSQL float8)
- `+`, `-`, `*`, `/` are IEEE binary64 round-to-nearest, with no contraction or
  reassociation. NaN propagates, ±Inf are kept, zero signs follow IEEE. NULL on
  either side gives NULL.
- `float64_checked` division raises `CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO` "division by zero"
  (PostgreSQL 22012, `float8div`) for a present divisor equal to ±0 unless the
  dividend is NaN, on the rows the division is evaluated over; the overflow
  and underflow rules below apply otherwise.
- `FLOOR(x)` is IEEE `floor` (NaN, ±Inf and -0 kept); it never raises.
- `NULLIF(a, b)` is NULL when `a = b` under float8 equality (NaN equals NaN,
  -0 equals +0), else `a`; a NULL `b` gives `a`.
- `CASE WHEN c THEN t ELSE e`: TRUE selects `t`; FALSE and NULL select `e`; the
  selected bits are copied exactly. A multi-WHEN CASE is a CASE nested in the
  ELSE arm.
- Errors are `CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE` (PostgreSQL 22003) with the message
  `value out of range: overflow` or `value out of range: underflow`:
  add/subtract/multiply overflow when the result is infinite and neither operand is;
  multiply underflows when its result is zero and both operands are nonzero;
  divide overflow when the result is infinite and the numerator is not; divide
  underflow when the result is zero, the numerator is not, and the divisor is
  finite. NULL rows and NaN never raise.
- CASE, AND and OR are lazy for these errors: an overflow or underflow
  counts only on rows where the node that raised it is evaluated. A CASE's
  condition is evaluated wherever the CASE is; its THEN arm where the
  condition IS TRUE; its ELSE arm elsewhere. An AND skips its right operand
  where its left is FALSE, an OR where its left is TRUE. A call that can
  raise on a row (see "Which calls raise" below) under a CASE arm or a right
  operand is evaluated only over the rows that reach it (see the guarded
  evaluation of exact numeric arithmetic below). Other calls in
  an arm are evaluated over the whole frame, so a
  refusal that depends on the frame's rows rather than the selected ones (for
  example ST_X or ST_Y over a frame holding a non-Point row) applies even when
  no row selecting that arm holds such a value. A point-pair metric slot is measured for every
  row of its Project's frame.
- A `searched_float64_guarded_nonnull` CASE (or any CASE typed non-nullable)
  that yields NULL is `CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE`: the planner's proof broke.

### Deliberate differences from PostgreSQL
- **Which error.** If several demanded values raise, selection among their
  statuses and messages is unspecified. Evaluation order and batching can
  change which demanded error is reported.
- **Literal-only expressions.** Normalize folds successful constant values.
  Faults remain executable calls and raise only when the result demands them,
  including through CASE, filters and LIMIT. PostgreSQL can raise those faults
  during planning even when the result does not need the value.

## Fused segments (FILTER and PROJECT chains)

A chain of generic FILTER and PROJECT stages between a READ and a TOP_K
above 0 or a keyless AGGREGATE runs over a narrowing row selection, once per
chunk of a streamed READ and once over a resident READ's rows
(`src/stage_plan/stage_segments.{hpp,cpp}`, `stage_segment_run.{hpp,cpp}`).
Formation is native admission's, from the stage graph; the strategy pin
(`crates/cases/tests/stage_strategies.tsv`) and the query profile's
`strategies` record label each chain's stages.

- A FILTER's condition is evaluated by the evaluator above over the
  selected rows; its TRUE rows become the next selection and value columns
  are gathered at them only when read. A PROJECT evaluates only the items a
  later condition, a later item or the consumer reads. A keyless AGGREGATE
  folds the selected rows; a TOP_K evaluates its keys over them, selects
  its candidates, and evaluates the last PROJECT's other items over the
  candidates' rows alone, gathering the items the chain already evaluated
  without row errors.
- A FILTER and the FILTERs after it whose conditions cannot raise select
  once, their conditions evaluated over the same rows; a condition that can
  raise is evaluated only over the rows the earlier FILTERs keep.
- Results, NULLs and row errors are those of the chain's stages: a FILTER's
  conjuncts absorb each other's errors on a row one rejects (FALSE or
  NULL), AND FALSE and OR TRUE absorb, a CASE evaluates only its selected
  arm, and a PROJECT item nothing reads is not evaluated. An item no sort
  key reads raises only on a retained row ([limit](limit.md), "Row-level
  errors").
- A chunk runs the chain's stages one by one instead, which raise or carry
  its errors, when a FILTER's condition defers a row error, when the chunk
  carries deferred row errors of its own (a decode's rejected rows, a
  column's error names), or when a column cannot follow a selection
  (positional geometry, a deferred value).

## Coordinate constructors

`spatial:make_point` (`float64_float64`) takes two Float64 ordinates and
`spatial:make_envelope` (`float64_float64_float64_float64`) four. Each
returns planar XY geometry with SRID 0, nullable if any ordinate is.
`ST_MakePoint` and `ST_Point` use the first call, `ST_MakeEnvelope` the
second. Scalars broadcast over the evaluated rows. The shared cudf-interop
constructor bridge forwards sliced column values and validity to
`cugeo_geometry_cuda_geometry_construct_device`; the stage publishes its owned WKB with
fresh positional IDs. Coordinate bits, NULL, the NONEMPTY state of an
all-NaN Point and the Envelope's written, unsorted five-vertex ring follow
the [SDK constructor contract](../../cuda/contracts/geometry-constructors.md).
CASE and breaker gathers that include WKB use the SDK's lossless WKB owner
for decoded and constructed rows together.

## Point-pair LineStrings

`spatial:make_line` (`point_point`) constructs one ordinary planar XY
LineString for each demanded pair through `cugeo_geometry_cuda_geometry_make_line_device`.
Its operands may be per-row geometry, computed Points or constants. Ordered
device row maps preserve each operand's relation association across filters,
joins, reorders and constant broadcasts. NULL is strict. EMPTY endpoints
contribute no vertices; one gives a one-vertex line and two give LINESTRING
EMPTY. Nonempty endpoints copy coordinate bits in argument order, retaining
duplicates. Present pairs require equal SRID, including EMPTY pairs.

The stage publishes SDK-owned WKB through the binary-geometry value owner;
results and supported consumers read the same geometry carrier. Existing
row-error masks retain strict NULL, CASE, conjunct and LIMIT demand. The
[SDK contract](../../cuda/contracts/make-line.md) defines spans,
publication and refusal statuses. A direct `Length(MakeLine(a,b))` retains
its [point-pair metric](point-pair-metric.md).

## Per-row geometry functions (every implementation's expression evaluator)

The calls `spatial:area` (detail `geometry`; of an intersection, see
[Overlap areas](#overlap-areas-every-implementations-expression-evaluator)), `spatial:perimeter` (detail `geometry`: every shell,
hole and part of polygonal rows in planar XY source units, Point/line/EMPTY
zero and NULL strict; no topology-validity refusal), `spatial:length` (detail `geometry`, when its
argument is not a `spatial:make_line`), `spatial:npoints`, `spatial:geometry_type`,
`spatial:st_geometry_type`, `spatial:xmin`/`ymin`/`xmax`/`ymax` (detail
`geometry`), `spatial:centroid`, `spatial:envelope`, `spatial:convex_hull` and `spatial:boundary`
(`planar_geometry`),
`spatial:buffer` (`geometry_float64`, `geometry_float64_int32` or
`geometry_float64_text`), `spatial:collection_extract`
(`geometry_polygon_literal`), `spatial:srid` (`geometry`) and
`spatial:as_binary` / `spatial:as_ewkb` (`geometry`, or `geometry_text`
with a non-NULL Text literal byte order), wherever a stage evaluates
expressions. Code: `src/stage_plan/stage_geometry_functions.cpp` over
`cugeo_geometry_cuda_geometry_measure_device`, `cugeo_geometry_cuda_geometry_derive_device` and
`cugeo_geometry_cuda_geometry_collection_extract_device`
(cugeo-geometry-cuda `src/device/geometry_functions.cu` and
`src/device/collection_extract.cu`; convex hulls
`src/device/geometry_hull.cu`; buffers
`src/providers/geometry_buffer.cpp` over the buffer curve passes and the
region union engine); admission in
`src/stage_plan/stage_plan_functions.cpp` and Rust Select
(`select/analysis.rs`).

ST_SRID is Int32: the SRID the geometry carries (0 for none) on every row
whose geometry is not NULL, NULL otherwise. ST_AsBinary and ST_AsEWKB are
bytea (a cudf STRING column, Int32 offsets when the rows hold at most
2^31 - 1 bytes): the row's ISO WKB, or PostGIS EWKB with the SRID when it is
not 0, as `src/stage_plan/stage_geometry_output.cpp` writes them through the
SDK export (`CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB`); NULL for NULL. The byte order is
XDR (`CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BIG_ENDIAN`) when the literal's text starts with
`xdr` or `XDR` and NDR otherwise, as PostGIS reads it. Every family and
EMPTY member is written as PostGIS writes it; a record with Z or M refuses
at its decode (`geometry-results.md`).

### Areal unary union

`spatial:unary_union` (detail `planar_geometry`) has one Geometry operand
and one Geometry result, with `CANONICAL_STRICT` nullability. The evaluator
calls `cugeo_geometry_cuda_geometry_derive_device` with
`CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_UNARY_UNION` over the demanded rows. Each XY Polygon
or MultiPolygon is dissolved independently, retaining its CRS and row
association; NULL stays NULL and typed EMPTY stays as stored. Other families
are capability gaps. Computed coordinates follow the SDK's
[areal unary-union contract](../../cuda/contracts/areal-unary-union.md).
A non-selected CASE arm reads no geometry row and raises no body error.

### Geometry text

`spatial:as_text` and `spatial:as_ewkt` (detail `geometry`, or
`geometry_int32` with a `maxdecimaldigits` operand) return Text,
`CANONICAL_STRICT`: a NULL geometry or NULL digit count yields NULL. The
stage writes the whole column through the CugeoGeometryCuda WKT export
(`CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKT`, with `CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKT` for
`as_ewkt`) as a libcudf strings column: one pass sizes every row and a second
writes it, with no per-row host step. A constant geometry is written once as a
scalar. A negative digit count writes as 0. The digit count must be constant
over the rows; `check_function_call` refuses any other operand with
`CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`, as Rust Select does first. Code:
`src/stage_plan/stage_geometry_functions.cpp` and
`src/stage_plan/stage_geometry_output.cpp`. A stage's geometry inputs are
planar XY: Rust Select marks the operand's column as keeping Z and M
(`select/requirements.rs`), so its load refuses a Z or M record with
`CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE` rather than writing it flattened.

### Coordinate transformation (ST_Transform)

`spatial:transform` (detail `geometry_target_literal`) carries two ordered
occurrence references: Geometry and an Int32 literal target (or typed NULL),
and one Geometry result with `CANONICAL_STRICT` NULL behavior. The target is
the exact signed int4 value, without SRID normalization or catalog lookup.
The output preserves geometry facts except for CRS, which is the target's
PostGIS SRID (absent for zero or a NULL target). Native record validation and
`StagePlanBuilder::check_function_call` admit this structure independently of
coordinate transformation availability. Code:
`src/stage_plan/stage_transform.cpp` (guards, row selection, assembly),
`src/coordinate_transforms*.cpp` (the SRID catalog, the status mapping) and
cudf-interop's `runtime/coordinate_operation.hpp` (cugeo-proj operations).

Availability. `check_runtime_capabilities` refuses a program with a
Transform call as `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE` (missing capability, SQLSTATE
`0A000`) at compile, before any row is read, when the image was built
without `CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ` or the context has no SRID catalog
(`cugeo_geometry_cudf_context_desc.crs_definitions`; the Rust runtime supplies the
pinned `spatial_ref_sys` capture, each SRID as `auth_name:auth_srid`).
Malformed records keep their structural diagnostic priority, and a NULL
call normalized to a typed NULL has no Transform call to refuse.

Guards, in PostGIS's order, on the rows the evaluating relation reads (a
filtered row or an unselected CASE arm is not read; a NULL row is never a
guard's subject; an EMPTY row is), each `CUGEO_GEOMETRY_CUDF_TRANSFORM_SRID` (XX000) with
PostGIS's message:

1. A NULL target: every row NULL, no guard.
2. Target 0: "ST_Transform: 0 is an invalid target SRID".
3. Source SRID 0: "ST_Transform: Input geometry has unknown (0) SRID".
4. Equal SRIDs: the operand, unchanged.
5. The source, then the target, resolves: below 999000 through the catalog
   ("Cannot find SRID (n) in spatial_ref_sys"); 999000..999062 and
   999101..999282 are PostGIS's reserved projections; 999283 is "Unknown
   yzone encountered!"; any other is "Invalid reserved SRID (n)".

A relation of zero rows, or one whose read rows are all NULL, raises no
guard. A resolved SRID whose catalog row has no definition, or a reserved
projection (PostGIS builds those definitions itself), is
`CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`.

Execution. A loaded cugeo-proj library whose ABI (`cugeo_proj_abi_version`)
is not the one the image was built against is `CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH`
before any operation is looked up or prepared, so no row outcome is read
from it. The CRS pair runs as the projection plan or typed route
cugeo-proj selects for always_xy order; a pair cugeo-proj does not execute
(unsupported, a CRS the runtime PROJ refuses, a missing grid, a newer PROJ
required, three ordinates) is `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`. Each context prepares
an operation once per CRS definition pair, on its CUDA context, and keeps it
until retirement; executions that need an unprepared pair at once share one
preparation. The operation and each call's workspace take their device
memory from the context's limited RMM resource on its execution stream;
exhausted memory is `CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED`, and any other cugeo-proj
failure (`CUDA_ERROR`, `PROJ_ERROR`, `INTERNAL_ERROR` included) is
`CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE`, never a resource limit. The XY of every vertex of
the read nonempty rows is transformed on the device; a NULL or EMPTY row's
storage, such as a Point column's placeholder vertex, never reaches
cugeo-proj and raises nothing. No coordinate is copied between host and
device; the host reads a 32-bit union of the vertices' failure causes, and
a second one in row-error mode when a row raises a coordinate error.

Row outcomes, over the read rows only:

- Each failed vertex carries the cause cugeo-proj reports for the check
  that failed it. A vertex PROJ rejects (`OUTSIDE_OPERATION_DOMAIN`,
  `OUTSIDE_GRID`, `GRID_NODATA`) raises `CUGEO_GEOMETRY_CUDF_TRANSFORM_COORDINATE` (XX000,
  "transform: Invalid coordinate"). That holds in any stage and in a
  projection that also has a narrower bound, such as Web Mercator at a
  latitude beyond a pole. A vertex outside a cugeo-proj implementation bound
  narrower than PROJ's (`OUTSIDE_IMPLEMENTATION_LIMITS`) is
  `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`, where PostGIS may answer or raise. Web Mercator's
  |latitude| <= 85.0511 degrees is one such bound. A vertex an earlier
  stage's bound refuses never reaches the later stages, so it is refused
  even where a later stage would reject it. When PROJ has several
  operations for the pair, it retries a vertex its pick fails with other
  operations and its last resort; the vertex keeps PROJ's rejection only
  when cugeo-proj prepares every operation of that retry and each rejects it
  too. Otherwise it is `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`, as is a vertex outside the
  region where PROJ picks a pair's selected operation ([cugeo-proj's
  operations](../../../../cugeo-proj/docs/operations.md) state each check's
  cause and the retry). A row with
  a vertex PROJ rejects raises the coordinate error whatever its other
  vertices' outcomes.
- A numerical failure is `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`; a non-finite input vertex,
  which geometry storage never holds, is `CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE`.
- Otherwise the result has the operand's structure, rows, NULL and EMPTY
  rows and the target SRID, with the transformed XY. Execution binding binds
  only planar XY geometry sources (`src/execution_binding.cpp`), and a WKB
  record with Z or M that ST_Transform would keep is refused before the
  stage ([geometry results](geometry-results.md)).
  Each transformed vertex is within one micrometre of horizontal error of
  the runtime PROJ's (cugeo-proj's numerical contract), not bit for bit.

Transform's call contract declares row errors as `kAlways`, so guarded
demand and qual ordering hold. Both errors are row errors
([limit](limit.md)): in row-error mode (`src/stage_plan/stage_row_errors.hpp`)
the stage marks the rows that raise one, every non-NULL row (EMPTY included)
for a failed guard and the rows holding a vertex PROJ rejects for a
coordinate error, and leaves their values unspecified; a capability,
allocation or internal failure of another row still raises at once. A LIMIT that discards a
marked row, or an AND or OR whose other operand decides it, raises nothing;
a kept or evaluated one raises its error. Not provided, each
`CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`: reserved SRIDs, and an operand in WKB storage (a GeometryCollection row, or
ST_MakeValid's result) with a demanded nonempty row. Also not provided:
SRIDs above 999999 (normalized by cugeo-geometry-plan), the text projection
overloads, and workspace reuse across calls.

### Admission
- Operand and result types as the catalog binds them. ST_Buffer's distance
  must be constant over the rows: a constant, or any value over a
  zero-or-one relation (25 "ST_Buffer distance must be constant over the
  rows"); its operand may be of any family.
- Buffer's default `geometry_float64` call has two operands: Geometry and
  Float64. The other overloads have exactly three. `geometry_float64_int32`
  requires a nonnullable Int32 literal in [1,65536], with valid payload and
  empty name/detail. `geometry_float64_text` requires the nonnullable Text
  literal `invalid`, with valid payload, zero bits and empty detail. Admission
  resolves the actual literal producer, not just its input type record. The
  result is Geometry, nullable iff the geometry or distance is nullable.
- Spatial-plan classifies SQL literal styles; default-equivalent styles and
  q=8 retain the two-operand call. Reference-invalid styles select the closed
  Text option; valid unsupported styles receive a capability refusal. Native
  admission parses no style string.
  Literal NULL style or distance becomes typed NULL geometry after argument
  constant folding. A strict NULL result does not demand faults in the
  removed call or its arguments.
- A decoded column read only by these functions (and ST_IsEmpty) loads
  MultiPoint and MultiLineString rows (region layout) and GeometryCollection
  rows (WKB storage); a column any other operation reads refuses them at
  load. GeometryType, ST_GeometryType, ST_IsEmpty, ST_CollectionExtract and
  a result column read a GeometryCollection row; every other function refuses
  one it reads with
  `CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH` (a missing capability). Over a column holding a
  GeometryCollection row, that refusal is guarded like a call that raises
  (`kCollectionOperand`): a row the relation does not read (one a filter
  removed) or that an AND / OR right operand, a CASE arm or a later qual
  keeps the function off is never read. Over any other column these
  functions cannot raise, so the qual order is unchanged. GeometryType over a column
  whose records include XYM ones is refused at load ("GeometryType of an XYM
  record is not computed"): the column is decoded as planar XY.

ST_CollectionExtract publishes a stream-ordered SDK handle without a host read
or wait inside the extraction call. Nested extraction keeps this guarantee.
The output merge reads and waits at most once per pending page before the SDK
gather. Other blocking consumers inspect a pending handle before using it.
A paged join keeps one live page.

### Semantics (PostGIS 3 over GEOS)
- Measures are computed once per geometry row and aligned with the relation.
  NULL gives NULL. ST_NPoints counts the stored vertices (EMPTY and an EMPTY
  member: 0). ST_XMin..ST_YMax are NULL for EMPTY.
  GeometryType names the family in upper case with an `M` suffix for an XYM
  record; ST_GeometryType is `ST_<Family>`. ST_Area is the planar area
  per part, shell minus holes, parts added, 0 for points and lines, within
  the tolerance B of the exact area and so within 2B of PostGIS's
  (cugeo-geometry-cuda `contracts/geometry-functions.md`, "Area"); a filter or
  ORDER BY on it may resolve either way within B of a threshold or tie.
- ST_Centroid is the SDK CENTROID (`cugeo-geometry-cuda/contracts/geometry-functions.md`):
  over XY, area-weighted when the area is nonzero (shells add and holes
  subtract their absolute area), else length-weighted over every segment,
  else the mean of each sequence's first vertex, within that contract's
  CENTROID tolerance of the exact centroid; EMPTY gives POINT EMPTY.
- ST_Envelope is the exact XY box: a Point, a two-vertex LineString or the
  closed Polygon ring; an EMPTY row is returned as stored, EMPTY members
  included.
- ST_ConvexHull is the exact convex hull in PostGIS's form (cugeo-geometry-cuda
  `contracts/geometry-functions.md`): from every vertex, but only the shell
  of a Polygon (a MultiPolygon's holes count), a Point for one distinct
  point, a LineString for two (in input order) or for collinear points
  (from the lowest point, least Y then least X), else the Polygon ring of
  the strict extreme points clockwise from the lowest. It is PostGIS's
  hull bit for bit wherever that is the convex hull; where GEOS's is not
  (overflowing or underflowing orientations, reflex vertices kept past 50
  points), or GEOS reads past its input, it is the convex hull. An EMPTY
  row is returned as stored, EMPTY members included. PostGIS keeps a Z ordinate in the hull, so the column a hull
  geometry reaches the result from refuses Z and M records at load, as for
  any geometry the result keeps; a hull read only by a measure is computed
  over the planar XY decode.
- ST_Boundary uses the SDK BOUNDARY derivation over planar XY Point,
  Polygon and MultiPolygon, including columns mixing those families. Point
  gives POINT EMPTY; Polygon without rings gives MULTILINESTRING EMPTY;
  MultiPolygon without surviving rings gives GEOMETRYCOLLECTION EMPTY.
  One surviving ring gives LineString, multiple give MultiLineString, in
  source part/ring order with exact copied coordinates, closure and repeats.
  NULL stays NULL and the result retains the input SRID. The shared scalar
  evaluator passes selected rows to the SDK. Unselected CASE arms and rows
  filtered before the projection are unread. Other demanded XY families,
  including EMPTY values, return `CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH` (`MissingCapability`,
  SQLSTATE `0A000`). The geometry loader can refuse sources with Z or M
  before projection. The owned geometry remains exportable after source and
  Session release.
- ST_Buffer(g, d) uses quad_segs 8 and round caps and joins. The Int32 option
  sets quad_segs to q with the same caps and joins. Buffer runs
  over every family, from GEOS 3.14's offset curves (cugeo-geometry-cuda
  `contracts/geometry-functions.md`): a Point's circle (4q+1 vertices from
  (x + d, y) clockwise), a line on both sides, a closed line's outer ring
  side and, unless the distance erodes it, its inner one, a polygon grown
  or eroded (`d < 0`), the curves of a row noded and unioned into a Polygon
  or MultiPolygon. `d <= 0` for points and lines, an eroded-away polygon
  and EMPTY give POLYGON EMPTY; a NULL `d` gives NULL. Against the
  reference GEOS 3.14.1 vertex counts, ring directions and polygon
  structure are exact and coordinates lie within the BUFFER tolerance
  2^-46 max(S, |d|) (S the row's largest finite ordinate magnitude), not
  bit for bit; a right-side reversal (a spike or crack) is buffered around
  its tip on either side, where GEOS's answer depends on ring direction; a
  ring whose signed area overflows binary64 is oriented by the exact turn
  at its highest vertex, where GEOS can answer a wrong POLYGON EMPTY; rings
  may start elsewhere. A row GEOS's
  floating path cannot node but the engine nodes consistently is buffered
  in floating point, where PostGIS answers from its snap-rounding retry
  (a different area, or EMPTY). A row the engine's floating noder cannot
  node is snap-rounded on the GPU on its own grid (cugeo-geometry-cuda
  `contracts/region-union.md`, "Snap-rounding noder"): PostGIS's answer up
  to the coarser of the two grids, not coordinate for coordinate.
- A derived geometry is computed only for the geometry rows the evaluating
  relation reads (the others derive NULL), and of a constant (a scalar
  subquery's value) only for its one row, so a buffer never refuses a row a
  filter or join removed or another row of the constant's source. The
  buffer of a constant by a per-row distance (a field of a zero-or-one
  relation) is a per-row value: the constant's buffer repeated on each row
  of the relation (`positional_constant_geometry`). A row
  whose offset curves no grid holds (a non-finite ordinate or one of at
  least 2^1023) is 19 "buffer of row N: <reason>, even snap-rounded". After
  argument evaluation, a NULL geometry or distance gives NULL; otherwise
  EMPTY gives POLYGON EMPTY before style or distance errors. The closed
  Text option raises 37 (`CUGEO_GEOMETRY_CUDF_INVALID_BUFFER_STYLE`, XX000) only for a
  demanded non-NULL, nonempty row, before distance error 34 on that row.
  It is neither a refusal nor a resource error. A NaN
  or infinite distance is 34 (`CUGEO_GEOMETRY_CUDF_NON_FINITE_DISTANCE`, XX000, PostGIS's
  message) when a row read is neither NULL nor EMPTY; over only NULL and
  EMPTY rows it answers NULL and POLYGON EMPTY, as PostGIS does. ST_Buffer
  carries body errors until result demand is known. A FALSE AND or TRUE OR
  operand absorbs them in either order; CASE selects its arm. Output-only
  values follow the rows a filter or LIMIT keeps. Required predicates, ordering
  keys and aggregate inputs retain their demand. Source, capability and resource
  failures retain their own classification.

## Per-row overlays (every implementation's expression evaluator)

The calls `spatial:intersection`, `spatial:difference`, `spatial:union` and
`spatial:sym_difference` (detail `geometry_geometry`), wherever a stage
evaluates expressions; under `spatial:area` an intersection is measured
without being written ([Overlap areas](#overlap-areas-every-implementations-expression-evaluator)).
Code: `src/stage_plan/stage_geometry_overlay.cpp` over
`cugeo_geometry_cuda_geometry_overlay_device` (cugeo-geometry-cuda `contracts/geometry-overlay.md`);
admission in `src/stage_plan/stage_plan_expressions.cpp` and Rust Select
(`select/analysis.rs`).

### Admission

- Both operands are geometry; the result is geometry, nullable when either
  operand is. The SQL frontend binds the two-argument forms; ST_Union's
  aggregate and an overlay with a grid size are refused there.
- An operand column declared, or bound by the Parquet statistics of every
  row group, to hold no Polygon or MultiPolygon, or observed Point-only, is
  refused at planning when the plan provably evaluates the overlay on every
  row of that column's Read (the proof under [Statuses and refusals](statuses.md); Rust
  Select, `select/analysis.rs` and `select/demand.rs`). Any other overlay
  plans (under a guard, a filter, a LIMIT, a window function argument), and
  a non-polygonal row it evaluates is 19 at run time. The refusal lives in Select only: the stage program
  gives a `geom_from_wkb` operand no family for admission to read, and
  native binding receives the column's `geometry_family_mask` and
  `statistics_family_mask` (`cugeo_geometry_cudf_table_cuda_column_view`) without refusing
  on them, so a program submitted without Rust planning reaches the SDK
  (19). An operand stored as WKB (a computed result such as an
  ST_MakeValid, ST_CollectionExtract or overlay result) overlays row by
  row: the SDK copies EMPTY rows and refuses a nonempty row that is not a
  Polygon or MultiPolygon (19). An operand that decodes as
  Points at run time is 25 "<function> overlays Polygon and MultiPolygon
  rows; an operand decodes as Points".

### Semantics (PostGIS 3.6.4 over GEOS 3.14.1)
- Row i overlays the operands' rows of relation row i; a constant operand
  pairs with every row, two constants are overlaid once per execution
  ([carried geometry](carried-geometry.md), constants). NULL gives NULL;
  an operand column without a present row (every row NULL) gives NULL
  rows, and a relation without rows overlays nothing, whatever layout the
  operands decoded to. Operands of two SRIDs raise `CUGEO_GEOMETRY_CUDF_MIXED_SRID` with
  PostGIS's message (`lwgeom_intersection_prec: Operation on mixed SRID
  geometries (0 != 4326)`, likewise `lwgeom_difference_prec`,
  `lwgeom_union_prec` and `lwgeom_symdifference_prec`) when a row holds two
  non-NULL operands; with no such row, every row is NULL.
- The result is GEOS's in floating precision: its parts, rings and order,
  operand vertices bit for bit, crossing vertices computed in double-double
  within 4 eps x S of GEOS's (S the largest operand coordinate magnitude;
  cugeo-geometry-cuda `contracts/geometry-overlay.md`, "Numerics"). A
  nested overlay re-nodes those crossings, so its vertex count can differ
  from PostGIS's where they do (none does in `region-overlay`). A
  row the floating noder cannot node (where GEOS retries with snapping) is
  snap-rounded on its own grid: GEOS's answer up to the coarser grid. A
  row the SDK refuses (operand rings overlapping each other by more than
  that grid's pixel, whether PostgreSQL raises XX000 on such operands or
  answers them, cugeo-geometry-cuda `contracts/geometry-overlay.md`; ordinates no
  grid holds; a non-polygonal operand row, named with its family; Z/M) is
  19 with the SDK's reason.
- A result row holds GEOS's lines and points too (operands that touch, an
  operand's spike): a result with such a row is WKB storage, and every
  other row keeps its polygonal result. ST_Area and ST_IsEmpty of an overlay
  read the polygonal parts and a flag per row for lines or points instead:
  the area is the polygonal area (the area of GEOS's result) and the row is
  empty only when the polygonal part is EMPTY and the flag is clear. A
  stage breaker that keeps chunks of the result in region storage beside
  chunks in WKB storage is refused (19).
- The overlay is guarded like a call that can refuse a row (`kRefusesRow`);
  selective CASE and Boolean demand restrict the rows it evaluates.

### Execution
- The result is positional geometry: row i of the derived geometry is row i
  of the relation that evaluated it, with fresh ids. A frame that keeps it
  past a Project, a fused region or a hull TOP_K stores those ids as a
  lineage slot, so later gathers, filters and joins carry it like any
  decoded geometry. The plan decides the result's form on every page: an
  overlay whose operands vary by row (any operand reads a row-varying
  field, a LEFT join's null-extended right fields among them) is positional
  on every page. Where its operands have no present row over a relation (a
  null-extended page, an all-NULL page, a page without rows), every row is
  NULL and the result still carries fresh ids for that slot; where each
  operand holds one row on a page (a LIMIT 1 side, a constant projected
  through a LEFT join), that pair is overlaid once and repeated for every
  row. A stage breaker therefore concatenates its pages. An overlay of
  constant operands is one constant, computed once per execution.

## Overlap areas (every implementation's expression evaluator)

`spatial:area` (detail `geometry`) whose operand is `spatial:intersection`,
the area of each row's overlap, measured by
`cugeo_geometry_cuda_measure_region_pair_areas_device` (cugeo-geometry-cuda
`contracts/region-pair-area.md`) without writing the intersection. Code:
`overlap_area` in `src/stage_plan/stage_geometry_overlay.cpp`; StagePlan
marks the call (`Expr::overlap_area`, `src/stage_plan/stage_plan.cpp`), and
the cugeo-geometry-cases CPU bridge lists the marked calls per stage
(`native_stage_facts`). Rust Select admits the intersection under the area
over every family a decode holds (`select/analysis.rs`).

### Admission
- Every Point, LineString, Polygon and MultiPolygon operand row is measured:
  only an operand declared, or bound by the Parquet statistics of every row
  group, to hold none of those families is refused at planning ("measures
  the overlap area of Point, LineString, Polygon and MultiPolygon operands,
  but ..."), under the same proof as the overlay's refusal.

### Semantics (PostGIS 3.6.4 over GEOS 3.14.1)
- The value is `ST_Area(ST_Intersection(a, b))`: the same bits as the
  overlay's area of the same row pair (cugeo-geometry-cuda
  `contracts/region-pair-area.md`, "Exact overlap area"), in either operand
  order.
- NULL where either operand is NULL; +0 where either is EMPTY, a Point or a
  LineString (a Point or a line bounds no area), or where their envelopes
  are separated or meet with zero width or height. Operands of two SRIDs
  raise as the overlay does, where a row holds two non-NULL operands.
- A row pair the geometry engine cannot answer (operand rings overlapping by
  more than the pair's snap-rounding pixel) is refused as the overlay
  refuses it; it is guarded like the overlay (`kRefusesRow`), so selective
  CASE and Boolean demand restrict the rows it measures.
- A zero-length LineString is its vertex: its overlap area is +0, as are
  those of every line.

### Execution
- One SDK call per frame over the operands' rows (a constant operand's row
  for every row); the result is a Float64 column with a null mask. Operands
  of one geometry measure each unordered pair of rows once, and every row
  of the pair reads that measurement. A call refused for its workspace
  (`CUGEO_GEOMETRY_CUDA_CAPACITY`) is released and its range measured again
  in halves; a single pair's refusal is the SDK's resource error. An
  operand in the Point layout makes no SDK call: its rows overlap with +0,
  or NULL.
- An operand stored as WKB (a computed geometry), a pair of constant
  operands and a frame without rows take the overlay, then `ST_Area`
  ([Per-row overlays](#per-row-overlays-every-implementations-expression-evaluator)).
- Under `CUGEO_GEOMETRY_CUDF_QUERY_PROFILE=1` the `stage_program` event reports
  `overlap_area_calls` and `overlap_area_pairs`: the SDK calls and the row
  pairs they measured.

## Per-row repair (every implementation's expression evaluator)

The call `spatial:make_valid` (details `geometry` and `geometry_text`),
wherever a stage evaluates expressions.
Code: `repaired_geometry` in `src/stage_plan/stage_geometry_functions.cpp`
over `cugeo_geometry_cuda_geometry_make_valid_device` (cugeo-geometry-cuda
`contracts/makevalid.md`); admission in `src/stage_plan/stage_plan_functions.cpp`,
`src/stage_plan/stage_plan_expressions.cpp` and Rust Select
(`select/analysis.rs`).

### Admission
- The operand is geometry; the result is nullable geometry of any family.
  `geometry_text` adds a non-NULL Text literal `invalid`: the SQL frontend
  binds every parameter string PostGIS rejects to it, refuses every string
  PostGIS accepts, and folds a NULL string to a NULL result.
- Every call reads the result as a computed geometry stored as WKB: a
  topology predicate through its region operand (`topology_operand`), any
  other call row by row under its SDK operation's admission, which refuses
  a row it does not execute (a GeometryCollection row, or a non-polygonal
  row of an overlay or repair operand) with 19. The result is also
  published, carried, sorted past and gathered.
- Rust Select refuses an operand declared, or bound by Parquet statistics,
  to hold no Polygon or MultiPolygon. A projected repair carries body errors
  until consumers determine which output rows are required.

### Semantics (PostGIS 3.6.4 over GEOS 3.14.1)
- Row i of the result repairs row i of the relation that evaluated it,
  with PostGIS's default linework method; only the relation's rows are
  repaired, the others are NULL. A constant operand is repaired once per
  execution. NULL gives NULL; POLYGON EMPTY and MULTIPOLYGON EMPTY keep
  their type; the SRID is kept. The SDK contract states the result's
  families, nesting, coordinates and the order it leaves open.
- `geometry_text` raises 41 (`CUGEO_GEOMETRY_CUDF_INVALID_MAKEVALID_PARAMETERS`, XX000)
  when a row it evaluates is not NULL, EMPTY included. Over only NULL rows,
  or no rows, it answers NULL rows.
- A present row that is not an XY Polygon or MultiPolygon (a Point, line or
  collection of an undeclared column) is 19 with the SDK's reason. A Z or M
  record of an operand whose repair is published is 25 at decode.
- The call carries body errors (`kAlways`) until result demand is known.
- `spatial:intersects` (a filter, a join condition or residual, or an
  EXISTS) reads a repair, or any other operand stored as WKB, through
  `CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_INTERSECTS_OPERAND`: each row becomes one
  Point or region row with PostGIS's ST_Intersects answers, so every row keeps its
  identity, its NULL and EMPTY answer and its multiplicity, and a pair is
  emitted once. Each pair locates the Points of a Point or MultiPoint row by
  the ring rule in a Polygon or MultiPolygon row and by the region rule in
  any other row, as PostGIS locates Points against a Polygon and against a
  collection.
- `spatial:contains`, `spatial:within`, `spatial:covers`,
  `spatial:coveredby` and `spatial:touches` read such an operand through
  the same derivation with `CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_STORED_ROWS`: Point,
  LineString, Polygon and MultiPolygon rows as stored, under the
  predicate's own admission. Any other row the GPU reads (a
  GeometryCollection, MultiPoint or MultiLineString row, EMPTY included) is
  19 (`CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH`, missing capability).
- A computed operand is derived once per batch and flags value, over all
  its rows, and every page and run that reads it (a join's driving
  predicate, each page's residual, a filter) shares the result. A resident
  input's imported WKB geometry is derived so once per execution, and every
  streamed chunk read against it shares the result. Where that
  derivation refuses a row, each relation derives the rows it reads, so a
  row is refused only when the GPU reads it.

## Topological equality (every implementation's expression evaluator)

The call `spatial:equals` (detail `geometry_geometry`), PostGIS's
`ST_Equals`, wherever a stage evaluates expressions. Code: `spatial_equals`
in `src/stage_plan/stage_values_geometry.cpp`; admission in
`src/program_validation_functions.cpp`, `src/stage_plan/stage_plan_expressions.cpp`
and Rust Select (`select/analysis.rs`).

### Admission
- Two geometry operands, at most one constant; the result is Boolean.
- Each operand is read as `spatial:covers` reads it: Point, LineString,
  Polygon and MultiPolygon rows, a computed operand stored as WKB through
  `CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_STORED_ROWS`. Any other row the GPU reads is a
  missing capability: 25 at the decode of a source column (a MultiPoint or
  MultiLineString row), 19 in a computed operand (a GeometryCollection,
  MultiPoint or MultiLineString row). The call is never a join's driving
  predicate.

### Semantics (PostGIS 3.6.4 over GEOS 3.14.1)
- TRUE where the operands are identical: the same EWKB (type, axes, SRID
  and every ordinate bit for bit, as PostGIS compares its serialized
  operands before GEOS runs), with no NaN ordinate. PostGIS's float box
  test, which runs first, fails a NaN box, so such a row is not identical;
  where PostGIS's running box skips a leading NaN it answers TRUE, and
  cuGeo reads the row through `spatial:covers`, which refuses it.
- Otherwise TRUE where each operand covers the other (`spatial:covers` in
  both orders): the same XY point set, DE-9IM `T*F**FFF*`, whatever the
  vertex order, ring starts, ring orientation, repeated or collinear
  vertices, and hole and part order. Z and M are ignored, except that two
  rows decoded to XY with equal XY are identical.
- Every row also runs the `spatial:covers` evaluation, so a pair it
  refuses refuses the query (19, missing capability) even when identical:
  a Point with a NaN or infinite ordinate (PostGIS 3.6.4: FALSE for a NaN,
  TRUE for an identical infinite one), or a row outside its numeric
  envelope (a magnitude beyond [2^-380, 2^400]; PostGIS: TRUE when
  identical).
- Two EMPTY operands, of any families, are TRUE; one EMPTY operand is
  FALSE. A NULL operand gives NULL.
- Differing SRIDs raise PostGIS's XX000 (`CUGEO_GEOMETRY_CUDF_MIXED_SRID`, "ST_Equals:
  Operation on mixed SRID geometries ...") on every evaluated row with two
  non-NULL operands, EMPTY ones included.
- An invalid polygon that is not identical to the other operand is read
  as `spatial:covers` reads it (`docs/site/guide/explanation/why-a-geometry-can-have-bounds-and-still-fail-a-predicate.md#coincident-edges`);
  where that differs from GEOS's relate, the answer differs from PostGIS.
  MultiPolygon parts that share an edge are not equal to their union here
  (PostGIS 3.6.4: equal), the `spatial:covers` difference that page lists.
  A zero-length LineString is the point it repeats, so it equals that
  Point, as in PostGIS.

## EXTRACT and date_part (every implementation's expression evaluator)

The calls `core:extract` and `core:date_part` (detail `text_timestamp`) over
a millisecond or microsecond timestamp and a literal field. Code:
`src/stage_plan/stage_extract.cu` (field names `stage_extract_field.hpp`,
calendar arithmetic shared with DATE_TRUNC in `date_trunc_calendar.hpp`).

- The fields are PostgreSQL 18.6's `timestamp_part_common`: microsecond(s),
  millisecond(s), second(s), minute(s), hour(s), day(s), dow, isodow, doy,
  week, month(s), quarter, year(s), isoyear, decade(s), century(ies),
  millennium(s), epoch and julian (`j`, `jd`), with PostgreSQL's BC
  adjustments for year, decade, century, millennium and isoyear.
- EXTRACT returns NUMERIC text: scale 6 for second and epoch, 3 for
  millisecond, 0 otherwise; julian is the Julian day number plus
  `numeric_div(time of day in microseconds, 86400000000)`, at that division's
  display scale (20, 24 or 28, by the magnitude of the time of day). date_part
  returns the binary64 PostgreSQL computes (no contraction); for julian, the
  day number plus the time of day in seconds over 86400.
- NULL gives NULL. A millisecond timestamp beyond the microsecond range is
  `CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED` up to 294276-12-31 (PostgreSQL answers), and
  `CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE` "timestamp out of range" past PostgreSQL's
  timestamp range.
- A date operand never reaches these calls: the SQL frontend lowers
  `date_part(field, date)` to the call over `core:to_timestamp(date)`, as
  PostgreSQL's SQL function does, and `EXTRACT(field FROM date)` (PostgreSQL's
  `extract_date`) to the call over the midnight timestamp for the date fields
  (whole numbers, scale 0) and to `core:to_numeric((date - DATE
  '1970-01-01')::int8 * 86400)` for epoch and `core:to_numeric((date - DATE
  '1970-01-01')::int8 + 2440588)` for julian (scale 0, unlike a timestamp's).
  EXTRACT of hour, minute, second, millisecond or microsecond from a date is
  refused as unsupported; PostgreSQL raises `unit "..." not supported for type
  date` for every present row, so only an input without present rows differs.

## Null-safe equality and typed NULL literals (every implementation's expression evaluator)

`core:not_distinct(a, b)` is SQL `a IS NOT DISTINCT FROM b`: TRUE when both
operands are NULL, FALSE when exactly one is, else `a = b`. Its overloads and
operand normalization are `core:equal`'s (every detail, including `numeric`
and `float64`, where NaN equals NaN and -0 equals +0 as PostgreSQL's float8
`=`); its result is a non-nullable Boolean and its null contract is
`SQL_THREE_VALUED`. Columns use libcudf's `NULL_EQUALS`; the Float8 stack
program evaluates `(a = b AND a, b non-NULL) OR (a IS NULL AND b IS NULL)`.
The SQL frontend lowers `IS DISTINCT FROM` to its negation, `x IS [NOT]
TRUE/FALSE` to `core:not_distinct` against a Boolean literal (`core:equal`
when `x` is non-nullable), and `x IS [NOT] UNKNOWN` to `core:is_null`.

A NULL literal (`value_valid = 0`) may carry any admitted logical type,
including Geometry (no WKT) and Decimal of precision above 18, which is
evaluated as a NULL Decimal128 scalar. A non-NULL Decimal literal of any
precision carries its unscaled coefficient as the signed 64-bit
`value_bits`; above precision 18 it is evaluated as a Decimal128 scalar with
that coefficient. This admits the constants PostgreSQL coerces to a wide
aggregate result, such as the 0 of `COALESCE(sum(int8), 0)` at
Decimal(38,0). A coefficient outside signed 64 bits has no encoding: the Rust
planner refuses it at selection (`NotExecutable{LITERAL}`, a missing
capability) before the program is described, and never truncates it.

## Exact numeric comparisons (every implementation's expression evaluator)

`core:equal`, `core:in_list`, `core:less_than` and `core:less_equal` with
the `numeric` overload compare PostgreSQL numerics: each operand is a
Decimal(p,s) or a NUMERIC value (AVG over Int32/Int64/Decimal, numeric
division, or exact arithmetic over a NUMERIC operand, each published as its
exact PostgreSQL text), at least one NUMERIC. When an operand is NUMERIC,
every row compares the two values it holds exactly, each at its own display
scale (`stage_exact_numeric.hpp`), so the outcome of a row never depends on
the other rows of its batch. NULL operands give NULL. A NUMERIC text whose
coefficient needs more than 154 decimal digits is `CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED`
(PostgreSQL compares it), never a wrapped or rounded comparison.
Decimal-only comparisons keep the `decimal` overload; one whose common scale
could carry a coefficient past 38 digits (for example SUM(int8), a
Decimal(38,0), against a `numeric(15,5)`) compares each row's two values
exactly, as the `numeric` overload does, instead of rescaling to Decimal128. An Int32/Int64 operand
compared with a numeric one is converted by `core:to_numeric` first (exact).
A numeric operand compared with a Float64 is converted by `core:to_float64`
(detail `numeric_to_float64`, which also admits NUMERIC) and compared as
PostgreSQL's float8 comparison.

ORDER BY a NUMERIC sorts by the printed value through two key columns per
row (`stage_numeric_keys.hpp`): the sign and decimal exponent, then the
coefficient's leading 38 digits, left-aligned. When a value of the batch
needs more than 38 digits, a third STRING column carries every row's
remaining digits (trailing zeros dropped; nines' complement and a closing
`~` when negative), whose byte order continues the value order. Equal values
at different scales (`1.5`, `1.50`) tie and the next key decides; the keys
of a row depend on that row alone, so any batching orders the same way.

ORDER BY a GEOMETRY (SORT, TOP_K and window ORDER BY keys) orders as
PostGIS 3.6's btree operator class for geometry: each row's key is
the SDK's `CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_ORDER_KEY` (one STRING row, NULL for NULL;
`stage_geometry_output.hpp`), whose byte order is EMPTY first, then the
sortable Hilbert hash of the box center rounded to binary32 (with PostGIS's
4326 and 3857/3395 tweaks, under the geometry's SRID), then Z/M and the
serialized geometry. Equal keys are peers (window ranking) exactly when
PostGIS's `=` holds. A source column a geometry ORDER BY key reads keeps
its Z and M in PostGIS, so its records with Z or M are refused when the
column is decoded as planar XY (as for a result geometry); MultiPoint and
MultiLineString rows are ordered (the key is computed for every family).
The key orders a row by every member its geometry holds, EMPTY members
included; which EMPTY members a decoded geometry holds is stated in
[Geometry results](geometry-results.md).
The SDK contract's deliberate difference, the order of Z/M flags, does not
arise in a planar-XY stage.
A libcudf string's length is Int32, so a key longer than 2^31 - 1 bytes (a
row of about 134 million points) raises `CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED`; the keys
of a frame may total more.
It does not claim PostGIS's order for a computed geometry with a NaN
ordinate (from overflowing coordinates): PostGIS orders those by the NaN
bits of its host's arithmetic, the key by the device's. Known gap: the
columns that ST_Buffer, ST_Centroid and ST_Envelope read are exempt from
the Z/M refusal because PostGIS returns their results in planar XY, but
ST_Centroid and ST_Envelope of a Z or M EMPTY record return an EMPTY with
that Z or M in PostGIS and an XY EMPTY here, so such a key orders (and such
a result geometry outputs) as the XY EMPTY. Partition and grouping keys over GEOMETRY are not admitted (a missing
capability: no grouping contract for geometry).

## Exact integer and numeric arithmetic (every implementation's expression evaluator)

`core:add`, `core:subtract`, `core:multiply`, `core:divide` and
`core:modulo` with detail `int32_int32`, `int64_int64`, `decimal_decimal` or
`numeric_numeric`; `core:to_decimal` (`integer_to_decimal`);
`core:to_numeric` (`integer_to_numeric`); and `core:to_float64` over a
NUMERIC operand. Code: `src/stage_plan/stage_exact_arithmetic.{hpp,cpp,cu}`
(integers, guards), `src/stage_plan/stage_exact_numeric.{hpp,cu}` and
`src/stage_plan/stage_exact_number.cuh` (numerics); overload rules in
`src/exact_arithmetic_contract.hpp`, mirrored from
`crates/plan/src/arithmetic.rs`; admission in
`StagePlanBuilder::check_call`.

### Admission
- Integers: both operands and the result have one integer type (Int32 or
  Int64); the SQL frontend widens int4 to int8 with `core:to_int64` when the
  operands differ, as PostgreSQL's int48/int84 operators do.
- Numerics: each operand is a Decimal(p,s) (p <= 38) or NUMERIC. The SQL
  frontend converts an integer operand beside a numeric one with
  `core:to_decimal` (Decimal(10,0) for int4, Decimal(19,0) for int8:
  PostgreSQL's exact int4/int8 to numeric cast), and integer or NULL literals
  to Decimal literals.
- `decimal_decimal` (two Decimal operands, Decimal result):
  `+ -` give Decimal(max(p1-s1, p2-s2) + max(s1,s2) + 1, max(s1,s2));
  `*` gives Decimal(p1+p2, s1+s2); `%` gives
  Decimal(min(p1-s1, p2-s2) + max(s1,s2), max(s1,s2)); each only when that
  precision is at most 38, so the result always fits.
- `numeric_numeric` (NUMERIC result): `/` always (its scale depends on the
  values), `+ - *` whose Decimal result would need precision above 38 (for
  example `numeric(15,5)` cubed, precision 45), and any operation with a
  NUMERIC operand.
- Any other detail, arity or type is `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`.

### Semantics (PostgreSQL int4/int8/numeric)
- Integer `+ - *` are exact (`int4pl`, `int8mi`, ...); `/` truncates toward
  zero (`int4div`/`int8div`); `%` has the dividend's sign and `MIN % -1` is 0
  (`int4mod`/`int8mod`).
- Numeric `+ -` are exact at the larger operand scale, `*` exact at the sum
  of the scales, `%` is `x - trunc(x / y) * y` exactly at the larger scale
  (`numeric_add/sub/mul/mod`). `/` is `numeric_div`: the quotient rounded
  half away from zero at `select_div_scale` (from each operand's weight and
  leading base-10000 digit: `16 - 4 * quotient weight`, at least either
  operand's display scale, within [0, 1000]). Results print as PostgreSQL
  prints them (display scale kept, no negative zero).
- Each value is decided at its own display scale, independently of the
  other rows. A column is computed with 38-digit coefficients
  (`stage_exact_number.cuh`, 256-bit intermediates) and, when any row needs
  more, recomputed with 154-digit coefficients (`stage_exact_wide.cuh`,
  512-bit values, Knuth division). Both tiers give identical text wherever
  the narrow one answers, so resident and streamed runs, and any chunking,
  give the same values and errors.
- NULL on either side gives NULL and never raises.
- Errors carry PostgreSQL's message: `CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO` `division by
  zero` (22012) for a present zero divisor, and
  `CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE` `integer out of range` / `bigint out of
  range` (22003) for an integer result outside its type
  (`MIN / -1` included). A numeric result outside the capacity below is
  `CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED` ("numeric value needs more than 154 digits").
  Within one evaluated call the first raising row's error is reported,
  except that any row's PostgreSQL error precedes a capacity row.
- `core:to_decimal` and `core:to_numeric` are exact. Decimal(p,s) (any
  precision and scale) and NUMERIC to float8 are the nearest binary64 value
  of the exact decimal, ties to even, on the device (PostgreSQL
  `numeric_float8`, which goes through `strtod`), at either tier; values
  whose scale stays above 38 after dropping trailing zeros are converted on
  the host with `strtod`.
- **Which calls raise.** Whether a call can raise a data error on a row is
  declared once, with its plan name, in
  `src/stage_plan/stage_call_contracts.hpp` (a new call without an entry
  does not compile), and the guarded evaluation below reads only that
  declaration: exact `+ - * / %`, Float64 `+ - * /` (overflow, underflow,
  division by zero), NUMERIC to float8, the Date and Timestamp calls of the
  next section, and EXTRACT and date_part over a millisecond Timestamp
  (widened to microseconds), and WKB decode of a raw Binary field. A decode
  fulfilled by adapter-predecoded geometry is a pass-through and cannot raise.
  Raw WKB decode therefore observes CASE and Boolean demand, including source
  declaration checks on those same rows. Comparisons never raise. A comparison, IN list
  item or equi-join key pair between a millisecond and a microsecond
  Timestamp or Duration compares at milliseconds: each microsecond operand,
  literal or per row, is folded to milliseconds so the outcome is
  PostgreSQL's microsecond one (`v < u` is `v < ceil(u)`, `v <= u` is
  `v <= floor(u)`, `u < v` is `floor(u) < v`, `u <= v` is `ceil(u) <= v`,
  and `=`, `IS NOT DISTINCT FROM`, `IN`, NULLIF and equi-join keys never
  match a microsecond value with a sub-millisecond part to a millisecond
  one), so a millisecond value past the microsecond range (to PostgreSQL's
  294276-12-31) compares exactly. A raising call that a Float64 program
  evaluates itself (its `+ - * /`) is skipped there on decided rows, so it
  needs no guard inside that program.
- **Result-dependent row errors.** A scalar row error is observable only
  when an output, aggregate input, ordering key or unresolved membership
  decision requires the value. PostgreSQL/PostGIS define values and SQLSTATEs;
  evaluation order and batching belong to cuGeo.
- **AND / OR.** FALSE absorbs the other AND operand's error, and TRUE absorbs
  the other OR operand's error, in either written order. Thus both
  `b <> 0 AND a / b > 1` and `a / b > 1 AND b <> 0` reject zero divisors
  without error. In a Boolean value, NULL alone absorbs neither error:
  `NULL AND error` and `NULL OR error` remain unresolved. A WHERE, HAVING or
  ON condition needs only TRUE versus rejection, so NULL can reject an AND
  condition even when another operand raises.
- **Relational demand.** Computed Project values carry positional error
  names through filters, gathers, joins, sorting and limits. A field read
  consumes its retained errors; an unselected CASE arm does not read its
  fields. Filters retain unresolved membership in input order until a
  consumer requires it. LIMIT keeps that order and never substitutes a
  successful row for a required error. Sort keys and aggregate inputs retain
  their own demand. An unordered join's delivery may require a pair predicate
  before emitting an independently known unmatched row; LEFT joins promise
  no preserved-side prefix. LIMIT cannot select a different prefix because
  a required pair errors. See [row limits](limit.md).
  `src/stage_plan/stage_row_errors.hpp` owns error capture,
  propagation and consumption; `stage_call_contracts.hpp` declares which
  operations can raise. Source, capability and resource failures retain
  their separate status classes.
- **Qual evaluation.** Conditions preserve three-valued Boolean semantics
  and error absorption across every conjunct. Join residuals are evaluated
  together. No PostgreSQL cost or Sort-target timing determines demand.
  Order-only differences from the reference are recorded with its original
  error and expected full rows from an independent input-based model.
  Where unordered delivery permits either completion or an error, the
  model names the complete rows and specific error codes for those inputs.
- **Guarded CASE.** A searched CASE whose THEN or ELSE arm contains a call
  that can raise (or whose value is not Float64 or Boolean) evaluates its condition, then the THEN arm only over the
  rows where the condition IS TRUE and the ELSE arm only over the others, so
  `CASE WHEN d <> 0 THEN CAST(c / d AS float8) ELSE 0 END` and
  `CASE WHEN a < 100 THEN CAST(a + b AS float8) ELSE 0 END` raise nothing,
  as in PostgreSQL. Inside a Float64 program a guarded CASE, AND or OR is
  evaluated this way as one of the program's leaves, so the selection holds
  at any depth. The row selection is per row, so it never depends on the
  batch.
- **Guarded COALESCE.** Every COALESCE evaluates an operand that can raise
  only over the rows every earlier operand leaves NULL, so `COALESCE(a, 1 / b)`
  raises nothing on a row where `a` is present, as in PostgreSQL. An earlier
  operand's deferred error is not SQL NULL and does not select a fallback.
  It remains observable when the result requires the COALESCE value.

### Deliberate differences from PostgreSQL
- **154-digit capacity.** PostgreSQL's numeric is unbounded (up to 131072
  digits before the point). A stage numeric value has a coefficient of at
  most 154 decimal digits (any display scale up to 1000); a result needing
  more (for example `numeric(15,5)` to the 11th power near its maximum, 165
  digits, or a quotient above 10^154 at its division scale) raises
  `CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED` where PostgreSQL answers. The overflow is
  decided per row, so it is never batch-dependent.
- **Evaluation order.** A query can return rows when PostgreSQL raises on
  a value those results do not need. Neither engine's expression order is
  imposed on the other. If every admissible evaluation raises, the reference
  SQLSTATE is retained. Selection among several demanded errors is unspecified.
- **Literal-only arithmetic.** Successful values fold during normalization;
  arithmetic faults remain calls and obey the same demand as row-dependent
  arithmetic. PostgreSQL may raise these faults while planning, even over no rows.

## Exact numeric aggregates and grouping (generic AGGREGATE)

SUM, AVG, MIN and MAX over Decimal(p,s) of any precision up to 38 and over
NUMERIC (per-row display scale, coefficients up to 154 digits), and
grouping keys of either type
(`src/stage_plan/stage_exact_sums.hpp`, state layout in
`src/stage_plan/stage_aggregate.hpp`):

- **SUM/AVG over Decimal wider than 18 digits.** Each coefficient c is kept
  as two parts, c = high * 10^19 + low, each summed exactly as a DECIMAL128
  state column (every part is below 10^19, so no row count below 1.7e19
  wraps). The finish combines them in 256 bits. SUM is NUMERIC (its total
  may pass 38 digits), printed at the argument's scale; SUM over a Decimal
  of at most 18 digits stays Decimal(38,s), which no row count below 9.2e18
  can overflow.
- **SUM/AVG over NUMERIC.** One side row per value keyed by (group keys,
  bin) holds the low and high part sums. A coefficient of at most 38 digits
  is one row at bin = its display scale; a wider one is one row per 38-digit
  block p at bin = display scale - 38p (up to five). The finish adds each
  group's rows exactly at its largest bin, which is its largest display
  scale, so the sum prints at that scale as PostgreSQL's numeric_add does.
- **MIN/MAX over NUMERIC.** One side row per (group keys, display scale)
  holds the MIN or MAX coefficient at that scale; the finish compares the
  values across scales.
- **AVG over Int32/Int64/Decimal/NUMERIC** is PostgreSQL numeric_div of the
  exact sum by the count (select_div_scale, ties away from zero), finalized
  on the device for every group at once.
- **GROUP BY a Decimal or NUMERIC key** groups by value: 1.5 and 1.50 form
  one group. A NUMERIC key groups by its text at the smallest display scale
  and prints the largest display scale among the group's rows.
- **GROUP BY (or DISTINCT) a Float64 key** groups under PostgreSQL's float8
  equality, through its total-order key: NaN equals NaN and -0 equals +0.
  A zero group prints +0, even when every row in it is -0 (PostgreSQL prints
  the representative its executor met first, so -0 for a group of only -0
  rows). An aggregate DISTINCT over float8 (`SUM(DISTINCT x)`), which the
  planner groups below the aggregate, therefore sums +0 for such a group.

Every state merges exactly by SUM, MIN or MAX per (keys[, display scale]),
so each result is a function of the group's multiset of values: it does not
depend on chunking, partitioning, spilling or input order. SPATIAL_JOIN's
[region reduction](region-reduction.md) declines these aggregates: the join
runs DEFAULT.

### Deliberate differences from PostgreSQL
- **Representative display scale.** Among equal values at different display
  scales, MIN/MAX and a NUMERIC group key print the largest display scale.
  PostgreSQL prints the last value it scanned (numeric_smaller and
  numeric_larger keep the second argument on a tie) or, for a group key,
  the first (HashAggregate) or an arbitrary one (sort order among ties), so
  its display depends on the scan order.
- **154-digit capacity.** A SUM, the sum an AVG divides, or an AVG quotient
  whose coefficient at its scale needs more than 154 digits raises
  `CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED`; PostgreSQL answers. An AVG whose quotient fits
  but whose sum does not raises too, and so does a group whose terms,
  each rescaled to the group's largest display scale, pass 1024 bits
  (a value of 150 integer digits next to one of display scale 160), even
  when they cancel to a sum that fits.
- **NUMERIC MIN/MAX past 38 digits.** The MIN/MAX state holds a 38-digit
  coefficient, so a MIN or MAX argument value whose coefficient needs more
  raises `CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED` (an implementation gap; the
  arithmetic, comparisons, ORDER BY, grouping keys, SUM and AVG accept it).

## Boolean vocabulary, typed CASE and COALESCE (every implementation's expression evaluator)

Code: admission in `src/stage_plan/stage_plan_expressions.cpp`; evaluation in
`src/stage_plan/stage_guarded_eval.cpp` (CASE and COALESCE; a geometry CASE's gather and
publication in `src/stage_plan/stage_carried_geometry.cpp` and
`src/stage_plan/stage_geometry_rows.cpp`),
`src/stage_plan/stage_values_scalar.cpp` (`is_empty`, `is_null`) and
`src/stage_plan/stage_wkb_emptiness.cpp` (`is_empty` over raw WKB).

### Admission
- `core:case_when` with detail `searched_value`: three operands, a Boolean
  condition, and two arms of the result's exact type: Boolean, Int32, Int64,
  Decimal (same precision and scale), NUMERIC, binary-comparison Text,
  Date, Timestamp or Duration (same unit). The result is nullable exactly when
  either arm is. A Float64 CASE stays `searched_float64` (above).
- `core:case_when` with detail `searched_geometry`: three operands, a Boolean
  condition and two Geometry arms; the result is Geometry, nullable exactly
  when either arm is. The arms' families, axes and interpretation properties
  and the result's geometry type are the planner's capability contract
  (`case_geometry_type`: the union over the arms that are not a NULL
  literal). The library builds only against an SDK installed with the
  capability `geometry_gather_region_layout`.
- `core:coalesce`, two or more operands, with detail `coalesce_value`
  (operands of the result's exact type, from the `searched_value` types),
  `coalesce_float64` (Float64 operands) or `coalesce_geometry` (Geometry
  operands; the result's geometry type is the capability contract's
  `case_geometry_type` folded over the operands in order). The result is
  nullable exactly when every operand is. It is always evaluated lazily and
  is never a Float64 program node: a program holds a COALESCE as a leaf.
- `spatial:is_empty` with detail `geometry`: one Geometry operand of any
  family; the result is Boolean, nullable exactly when the operand is.
- `core:is_null` admits every orderable type, NUMERIC, Geometry and Binary.
- `core:to_numeric` with detail `decimal_to_numeric` converts a Decimal to
  NUMERIC text at the Decimal's scale (as PostgreSQL's numeric(p,s) to
  numeric cast keeps the display scale); `integer_to_numeric` gives scale 0.
  The SQL frontend uses it where CASE or COALESCE values are exact numerics
  of different types, whose PostgreSQL common type is unconstrained numeric.
- MIN/MAX admit a Boolean argument (FALSE < TRUE) and a Binary argument,
  ordered as PostgreSQL's `byteacmp`: by unsigned bytes, a proper prefix
  first.
- Anything else is `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`; Rust selection refuses the same
  shapes before lowering.

### Semantics (PostgreSQL)
- `CASE WHEN c THEN t ELSE e` over a non-Float64 type evaluates `c`, then `t`
  only over the rows where `c` IS TRUE and `e` only over the others (FALSE or
  NULL); the selected value is copied exactly (Decimal scale, NUMERIC display
  scale, Text bytes). A CASE without ELSE has a typed NULL ELSE arm. A
  multi-WHEN CASE is a CASE nested in the ELSE arm. A Boolean CASE runs in
  the Float64 program (its non-program arms are leaves computed over every
  row) unless an arm can raise, in which case it selects rows as above.
- A `searched_geometry` CASE selects rows the same way: an arm whose row
  subset is empty does no work, THEN is evaluated before ELSE, and geometry
  never passes through a scalar column. Its rows are gathered by original
  position with `cugeo_geometry_cuda_geometry_gather_device` (a row whose selected arm is
  a NULL constant gives `CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW`), so order and duplicate rows
  are preserved. When any selected arm has WKB storage, arms gather into WKB
  with flags 0, including mixes of WKB and decoded arms. Otherwise arms of one
  layout gather with that layout, and each row keeps its exact coordinates,
  state, family and dimension. Point and region arms gather with
  `CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT`, which converts each Point row as
  [merged layouts](carried-geometry.md#streamed-geometry-across-a-stage-breaker-every-implementation)
  states. The result is published as owned
  positional geometry with fresh row identities and the kind and family mask
  the SDK reports; where its arms select no geometry row, every row is NULL.
  A decoded column an
  arm reads is consumed by the operations reading the CASE result, so a
  MultiPoint or MultiLineString row is executable through a CASE exactly
  where it is executable directly.
- `COALESCE(a, b, ...)` of any width evaluates `a` over every row, then each
  later operand that can raise only over the rows every earlier one leaves
  NULL and each that cannot over every row, and stops once no row is NULL;
  each row takes the first present value, copied exactly. A geometry COALESCE selects and gathers rows as a
  `searched_geometry` CASE does (an EMPTY geometry is present), and a decoded
  column an operand reads is consumed by the operations reading the
  COALESCE result.
- The SQL frontend lowers `a IS NOT DISTINCT FROM b` to `(a = b AND a IS NOT NULL AND b IS NOT NULL) OR (a IS
  NULL AND b IS NULL)` (a non-nullable side drops its NULL test), `IS
  DISTINCT FROM` to its negation, `bool_and`/`every`/`bool_or` to Boolean
  MIN/MAX, and `SELECT DISTINCT` to an aggregate keyed by every output with
  no aggregate. So these need no stage-level call of their own and take
  every route their parts take, including streamed input.
- `ST_IsEmpty(g)` is TRUE for an EMPTY geometry row (any family), FALSE for a
  nonempty one and NULL for a NULL row, read from the SDK's per-row states;
  no coordinate is read and no interpretation property is inspected.
- `ST_IsEmpty(geom_from_wkb(FIELD))` over a field bound to its WKB (an
  [emptiness-only Read field](geometry-inputs.md)) reads emptiness from the record headers
  through `cugeo_geometry_cuda_geometry_wkb_states_device`, with no decode: every WKB
  family, GeometryCollection nested to any depth, XY/Z/M/ZM and both byte
  orders. A collection or multi geometry is EMPTY when it has no member or
  every member is (recursively) EMPTY; a Point is EMPTY when its X and Y are
  NaN, whatever its Z and M. Rows are validated as the decoder validates
  them (SRID 0, no PostGIS SRID mapping, as the adapter decode of the same
  column), so a row the decode would refuse fails the query here too, a
  malformed record with its record's error ([Rejected
  records](geometry-inputs.md)), except that GeometryCollection rows are
  admitted (PostGIS reads them). Under a LIMIT that decides its row errors,
  a malformed record is one ([LIMIT](limit.md)).
- Boolean group and sort keys order FALSE before TRUE; NULL keys group
  together and sort per NULLS FIRST/LAST, as for every key type.

### Deliberate differences from PostgreSQL
- Declared nullability is conservative: `IS [NOT] DISTINCT FROM` over two
  nullable operands and `COALESCE` with a non-nullable last argument are
  declared nullable, though they never return NULL. Values are unaffected.

## GREATEST and LEAST (every implementation's expression evaluator)

Code: admission in `src/stage_plan/stage_plan_expressions.cpp` and
`src/program_validation_functions.cpp`; evaluation in
`src/stage_plan/stage_arithmetic.{cpp,cu}` (Float64, a program node) and
`src/stage_plan/stage_values_scalar.cpp` (`min_max`, every other type). Rust
selection (`capability/validate.rs`) and the C-ABI validator
(`validate_calls.rs`) admit the same overloads.

### Admission
- `core:greatest` and `core:least` with detail `int32`, `int64`, `float64`,
  `decimal`, `numeric`, `date`, `timestamp` or `duration`: two or more
  operands of the result's exact type (Decimal precision and scale,
  Timestamp or Duration unit), with the SQL three-valued null contract. The
  result is nullable exactly when every operand is.
- Anything else is `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`; Rust selection refuses the same
  shapes before lowering.

### Semantics (PostgreSQL `MinMaxExpr`)
- Every operand is evaluated on every row the call is evaluated on. NULL
  operands are skipped; a row is NULL only when every operand is.
- The operands fold left to right: a later operand replaces the value so far
  only where that is NULL or the later one is strictly greater (LEAST:
  strictly less) under the type's btree order: float8's total order (NaN
  equals NaN and is above every number, -0 equals +0), exact numerics by
  value, Dates and Timestamps by time, Durations by length. So the earliest
  of equal operands is returned with its own value: its Float64 sign of zero
  or its NUMERIC display scale.
- The call never raises.
- The SQL frontend drops NULL constant arguments and writes a call left with
  one argument as that argument.

## Integer to text (every implementation's expression evaluator)

Code: admission in `src/stage_plan/stage_plan_expressions.cpp` and
`src/program_validation_functions.cpp`; evaluation in
`src/stage_plan/stage_exact_arithmetic.cpp` (`to_text`, libcudf's
`cudf::strings::from_integers`). Rust selection (`capability/validate.rs`)
and the C-ABI validator (`validate_calls.rs`) admit the same overload.

### Admission
- `core:to_text` with detail `integer_to_text`: one Int32 or Int64 operand
  and a Text result whose nullability is the operand's. Anything else is
  `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`.

### Semantics (PostgreSQL `int4out` / `int8out`)
- A present value becomes its decimal digits, with a leading `-` when it is
  negative and no sign, padding or leading zeros otherwise, so `0` is `"0"`
  and each type's minimum keeps its full magnitude. NULL gives NULL.
- The call never raises.

## Text concatenation and replace (every implementation's expression evaluator)

Code: admission in `src/stage_plan/stage_plan_expressions.cpp` and
`src/program_validation_functions.cpp`; evaluation in
`src/stage_plan/stage_text.cpp` (libcudf's `cudf::strings::concatenate` and
`cudf::strings::replace`). Rust selection (`select/analysis.rs`) and the
C-ABI validator (`validate_calls.rs`) admit the same overloads.

### Admission
- `core:text_concat` with detail `text_text`: two Text operands.
- `core:replace` with detail `text_text_text`: three Text operands.
- Both have a Text result that is nullable when any operand is. Anything
  else is `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`.

### Semantics (PostgreSQL `textcat` and `replace_text`)
- `text_concat` is the left operand's bytes followed by the right operand's.
  A chain of nested calls is concatenated in one pass.
- `replace` replaces every non-overlapping occurrence of the second operand
  in the first, found left to right, with the third; an empty second operand
  returns the first unchanged. Matching compares bytes, which for valid
  UTF-8 is matching characters.
- NULL in any operand gives NULL. Neither call raises.

## Dates, timestamps and intervals (every implementation's expression evaluator)

Code: admission in `src/stage_plan/stage_plan_expressions.cpp` and
`program_validation_calls.cpp`; evaluation in
`src/stage_plan/stage_calendar.cu` (Date calls) and
`src/stage_plan/stage_values_scalar.cpp` (`subtract_timestamp`); the
Parquet read in `src/parquet_source.cpp`, `src/parquet_source_read.cpp`
and `src/parquet_timestamp_rounding.cu`. Rust selection
(`capability/validate.rs`) and the C-ABI validator (`validate_calls.rs`)
admit the same overloads.

### Representation
- A Date (`CUGEO_GEOMETRY_CUDF_TYPE_DATE`) is a signed 32-bit count of days since
  1970-01-01 (libcudf `TIMESTAMP_DAYS`). A Date literal carries the count in
  `value_bits` and must fit 32 bits. A Timestamp is a signed 64-bit count of
  its unit since 1970-01-01 00:00:00 with no time zone. An interval is a
  Duration; the SQL frontend produces microsecond Durations only.
- Date, Timestamp and interval literals are folded by the SQL frontend from
  PostgreSQL input text (`'2024-01-02'::date`, `DATE '...'`, `TIMESTAMP
  '...'`, `INTERVAL '2 hours'`), including inside IN lists. Interval input
  is limited to day-time quantities (a day is 24 hours, as PostgreSQL
  compares intervals); months and longer have no exact duration and are
  refused as values. A RANGE frame offset is not a value and does admit
  them (see the [window contract](window.md)). A typed NULL with a type modifier (`NULL::timestamp(3)`,
  `NULL::numeric(10,2)`, `NULL::varchar(5)`, and PostgreSQL 15's
  `NULL::numeric(5,6)` or `NULL::numeric(3,-1)`) is a typed NULL literal of
  the modified type; a non-NULL value is admitted only where it already
  satisfies the modifier, and a value cast to a numeric typmod beyond
  Decimal (precision above 38, or a scale outside 0 to the precision) is
  `Unsupported`.
- Date and Timestamp literal text is read as PostgreSQL's datetime input
  reads it: ISO dates (4 or more year digits, ` BC`), `T` or space before the
  time, `24:00:00` (the next midnight), a leap second `:60`, more than 6
  fraction digits rounded to microseconds as PostgreSQL rounds them (half to
  even of the binary value), `epoch`, and a numeric or `Z`/`UTC`/`GMT` time
  zone suffix, which a timestamp without time zone ignores. A Date literal
  ignores a time part. `infinity` and `-infinity` are `Unsupported` (no
  infinite value is represented); `now`, `today`, `tomorrow` and `yesterday`
  are `Unsupported` (their value depends on the transaction time), as are
  named time zones other than UTC, GMT and Z. A field out of range
  (`TIMESTAMP '2100-02-29'`) or a value outside the type's range is
  `LimitExceeded`, as for Date literals.
- An untyped literal or NULL operand resolves as PostgreSQL resolves it:
  `date + '1'` and `date + NULL` are `TypeMismatch` "operator is not unique",
  `date - '2024-01-01'` is `date - date`, `-'1'` is not unique, and `-d` over
  a Date, Timestamp, Boolean or text is `TypeMismatch` "operator does not
  exist".

### Admission
- `core:to_timestamp` with detail `date`: one Date operand, result
  Timestamp(microseconds). The SQL frontend inserts it wherever PostgreSQL
  casts a date to timestamp implicitly: a comparison, BETWEEN or IN between
  a Date and a Timestamp, a join key, CASE/COALESCE arms, and `timestamp -
  date`.
- `core:add_days` / `core:subtract_days` with detail `date_int32`: a Date
  and an Int32 day count, result Date (`date + integer`, `integer + date`,
  `date - integer`).
- `core:subtract_date` with detail `date_date`: two Dates, result Int32 days
  (`date - date`).
- `core:subtract_timestamp` with detail `timestamp_timestamp`: two
  Timestamps of any units; the result must be a microsecond Duration.
- `core:date_trunc` with detail `text_timestamp`: a canonical unit literal
  and a millisecond or microsecond Timestamp operand of any form (a column,
  a literal, a typed NULL or another call such as a nested `date_trunc`,
  CASE or COALESCE), result Timestamp(microseconds)
  (`src/date_trunc.cpp`, `admit_date_trunc_operation`).
- Comparisons (`date` overloads of `core:less_than`/`less_equal` and the
  equality family), MIN/MAX, group and sort keys, DISTINCT, equi-join keys
  and `searched_value` CASE admit Date.
- Arithmetic with an interval operand (`timestamp + interval`, `date -
  interval`, ...) is `Unsupported`. Pairings PostgreSQL has no operator for
  (`date + date`, `text < integer`) are `TypeMismatch`, as PostgreSQL's
  "operator does not exist".

### Semantics (PostgreSQL)
- Each call is strict: a NULL operand gives a NULL row. The SQL frontend
  folds a non-Boolean call with a NULL literal operand to a typed NULL;
  predicates keep their call.
- `date + n` and `date - n` raise `CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE` "date out
  of range" when the result leaves PostgreSQL's date range (4714-11-24 BC to
  5874897-12-31); `date - date` raises `CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE`
  "integer out of range" when the day count does not fit Int32.
- `core:to_timestamp` raises `CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE` "date out of range for
  timestamp" for a Date from 294277-01-01, past PostgreSQL's timestamp range,
  and `CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED` for a Date from 294247-01-11 to
  294276-12-31, which PostgreSQL converts but a signed 64-bit microsecond
  count from 1970 does not hold. A Date literal after 294247-01-10 is
  refused at planning (`LimitExceeded`).
- `timestamp - timestamp` is exact across units and raises
  `CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE` "interval out of range" when the microsecond
  difference does not fit 64 bits, as PostgreSQL does; `date_trunc` raises
  "timestamp out of range" for a truncated value outside PostgreSQL's
  timestamp range, and `CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED` for one past
  294247-01-10 04:00:54.775807 inside it (a millisecond input).
- These calls raise per row, so an AND / OR right operand, a qual-list
  conjunct or a searched CASE arm holding one is evaluated only over the
  rows that reach it, as for exact arithmetic (guarded AND / OR and CASE in
  the exact numeric section): `d < DATE '9999-01-01' AND d + 1 > x` and
  `CASE WHEN d < DATE '200000-01-01' THEN d > ts END` raise nothing on the
  rows their guard excludes.
- `timestamp - timestamp` converts both operands to microseconds; the
  result is an exact microsecond Duration.

### Parquet timestamps
- A Parquet TIMESTAMP that is not UTC-adjusted reads as a Timestamp at
  MILLIS or MICROS. A TIMESTAMP(NANOS) column (every Parquet NANOS value,
  1677-09-21 to 2262-04-11, is in range) reads as a microsecond Timestamp:
  each value is rounded to the nearest microsecond, ties to even, as
  PostgreSQL rounds a fractional-second input to microseconds. Filters,
  keys, grouping and output all see the rounded value.
- A UTC-adjusted TIMESTAMP of any unit stays opaque: a query that never
  references it runs, and a query that references it is refused by name.
- An INT96 timestamp stays opaque the same way, with its own source type
  (`CUGEO_GEOMETRY_CUDF_SOURCE_INT96`). Writers disagree on whether INT96 holds a UTC
  instant or a local time, and libcudf decodes it to nanoseconds, which
  wraps silently outside 1677 to 2262; reading it as `timestamp` would
  guess both.

### Output
- `cugeo-geometry-query` / `write_tsv` print a Date as PostgreSQL's ISO text
  (`2024-01-02`, with a ` BC` suffix before year 1) and a Timestamp as
  `YYYY-MM-DD HH:MM:SS[.ffffff]` with trailing fraction zeros dropped, as
  PostgreSQL's DateStyle ISO does.
- An interval prints as its signed microsecond count. PostgreSQL's interval
  text depends on how the value splits into days and time (`'1 day'` and
  `'24:00:00'` compare equal but print differently); a Duration count does
  not carry that split.

### Deliberate differences from PostgreSQL
- PostgreSQL compares a Date beyond the timestamp range with a Timestamp
  without error (it orders such a date after every timestamp). cuGeo
  converts the Date to a Timestamp first, so the comparison raises as
  `core:to_timestamp` does instead of returning a row: from 294277-01-01 it
  reports `CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE`, the status of the cast, although
  PostgreSQL answers the comparison.
- PostgreSQL's timestamp range counts from 2000 and ends at 294276-12-31;
  the 64-bit microsecond count from 1970 ends at 294247-01-10. A TIMESTAMP
  literal between the two is refused at planning (`LimitExceeded`): the
  frontend folds and renders every timestamp literal as microseconds. A
  millisecond column value between the two reads, compares, keys, groups,
  sorts and prints exactly, and `timestamp - timestamp` subtracts it
  exactly; EXTRACT, date_part and a `date_trunc` result between the two
  raise `CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED`.
