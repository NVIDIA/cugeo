<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Geometry input planning

[Stage contract index](README.md). Paths in code references are relative to
`cugeo-geometry/`; unprefixed `src/` and `tests/` paths are relative to
`backends/cudf/`.

## Native typed geometry inputs

Geometry source declarations carry canonical planar properties, nonempty
allowed family and axes sets, and absent CRS (SRID 0), a uniform
normalized SRID in 1..999999, or canonical `Unknown` CRS. `Unknown` supplies
no uniform-label guarantee: present rows, EMPTY included, may carry distinct
normalized labels in 0..999999. A positive label is `Crs::Opaque` with producer
`postgis:srid`
and a canonical decimal identity. It labels coordinates without transforming
them or supplying a CRS definition.

VALUE_INPUT/OUTPUT records carry family, axes, emptiness and SRID facts.
Native validation reconstructs their exact canonical type digest; binding
checks both source and remapped Read types against independently inspected
SDK geometry evidence, including SRID, provider, identity and row domain
(`src/geometry_literal_contract.hpp`, `src/read_binding_validation.cpp`,
`src/cugeo_geometry_cuda_table_adapter.cpp`, `src/execution_binding.cpp`). A Geometry
source binds the geometry its decode produced when the observed families
and axes are subsets of the declaration, with SRID, CRS state, emptiness and
nullability unchanged. The sidecar still must be an independently inspected,
supported XY geometry. Declaring XYZ capability permits such a source without
claiming that its rows were observed XY or enabling XYZ execution. A demanded
unsupported dimension retains its operation's classified refusal. The axes
mask occupies bits 2..5 of the semantic geometry flags, after may-be-empty
and unknown-CRS bits.
Input types remain possibly empty. An all-zero fact tuple supplies no input proof.
A registered WKB geometry column whose CRS is unknown is an unconstrained
source, canonical `Unknown`, only when its rows carry their own labels: it
is declared EWKB (`spatial-cudf.geometry-encoding=ewkb`, a Result's EWKB
column), or registration observes a present record whose EWKB header
carries an SRID other than 0 (`cugeo_geometry_cudf_parquet_column_info.geometry_record_labels`,
from the EWKB SRID scan in `src/arrow_table_import.cpp`). Otherwise, and for
every file source, its SQL geometry has SRID 0 (`Absent`); its unknown
declaration still reaches eager facts and exported metadata.
An unconstrained WKB source retains observed per-value labels in SDK-owned
storage. The adapter binds its canonical `Unknown` type to the label mode it
observed, per-value or uniform; an absent or uniform declaration still
requires matching uniform SDK evidence. Malformed labels and declared-column
contradictions fail at decode. Evaluated incompatible operands raise the
existing mixed-SRID status; source admission never substitutes a
whole-column mixed-operand error.

A Read of a typed `Unknown` Geometry source keeps the bound geometry, its
observed label mode and any prepared geometry. Uniform evidence labels only
the rows of that geometry, not the column
(`GeometryColumn::unconstrained_labels` in
`src/stage_plan/stage_values.hpp`). Streamed chunks of such a column may
carry different uniform labels. A CASE or COALESCE selection or a breaker
merge that combines these rows, or the rows of a row-preserving function,
overlay or selection of them, with rows of another label holds every label
per value (`gathered_identity` in
`src/stage_plan/stage_carried_geometry.hpp`). Without such rows, a
selection, merge or streamed Read that combines different labels from
Binary decodes, literals or absent and uniform declarations stays
`CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`.

Read remaps, gathers, spills and row-preserving derivations retain labels.
Joins use their existing generic CUDA pair owner when observed labels cannot
establish an accelerator's assumptions. Uniform inputs, including uniform
evidence of an `Unknown` source, retain those paths. Export metadata keeps its
separate program-field contract.

## Geometry decode families, streaming and partitioning (planner)

The Rust planner chooses each input's decode and whether it streams or may
be partitioned (`InputRequirement`, `StagePlan::input` and
`StagePlan::partitionable` in
`crates/execution/src/planning/physical/select/`). The native side
already binds and checks each geometry column by ordinal, so these are
planner rules, not ABI records.

- **Families are per column.** Every decoded geometry column has its own
  family requirement: `point` (a per-row Point operand, `CUGEO_GEOMETRY_CUDA_POINT`),
  `region` (a region side or a per-row region operand, `CUGEO_GEOMETRY_CUDA_REGION`) or `any` (the
  family-discovering `CUGEO_GEOMETRY_CUDA_ANY`, resident). A column is `any` when only
  constants read it (a SCALARIZE input or the zero-or-one side of a
  CONSTANT_JOIN derives from its value, or from a filter, join condition,
  grouping or sort key over it) and is then no per-row operand. Normalize
  has already dropped every subquery or CTE output nothing reads (as
  PostgreSQL removes unused subquery outputs and never runs an unread
  scalar subquery), so an unread output, such as an `ST_Y` over polygons, is
  never evaluated and is evidence for nothing. This holds for a CTE
  referenced more than once too, which deliberately differs from
  PostgreSQL: PostgreSQL materializes such a CTE (or one written
  `MATERIALIZED`) with every output and raises an error an unread output
  raises, while cuGeo returns the rows. A column a constant reads that
  row-side work also takes as an operand (e.g. a CTE's Points a spatial
  join reads and a scalar subquery filters, or a spatial-join CTE also
  counted under a scalar `COUNT(*)`) is decoded once, with the family the
  row side decides (`any` when it stays undecided), and the constant reads
  that decode. Expressions only constants evaluate are no per-row operand
  and no family evidence; one that decode cannot execute (`ST_X`/`ST_Y`
  over a region side) is refused at planning, while `ST_Distance` and
  `ST_DWithin` run over either decode. A scalar subquery's geometry value is a constant
  operand whichever column it reads; a zero-or-one side of a non-constant
  join stays a per-row side. Another
  column of the same Read that only row-side consumers read keeps its own
  family (a Point CTE joined to zones and also aggregated into a scalar
  subquery on its fare keeps its Point column), while a column of such a
  Read that no call takes as an operand (decoded by a shared PROJECT, then
  unused or only published) stays `any`. It is also `any` when it
  is the operand of a region self-join and not
  declared region-only (query-shape evidence never makes a column that a
  topology predicate joins with itself a Point, so undecided it holds
  Points and regions alike; a declaration or statistics may, and the join
  then indexes one side's Points), when it is declared by GeoParquet
  `geometry_types` or shown by statistics to hold Points beside other
  families, when it is undecided on an operand Read of a join
  whose sides the stage observes, or when it is undecided and only
  intersected with a constant on a join operand's Read (a possible region
  prefilter), or when it is an undecided operand of an `ST_DWithin` join
  conjunct that runs as an EQUI_JOIN residual. Point×Point `ST_DWithin`
  is a per-pair predicate (a FILTER, a residual, or one row's two columns);
  two decodes of one source column in an `ST_DWithin` share one family, and
  a pair of decided Points stays Point×Point. An `ST_DWithin` join with no
  equality key whose operands are two Points (or two decodes of one source
  column) is a SPATIAL_JOIN whose sides the stage observes (undecided
  operands decode `any` and neither side streams; two decided Point
  operands decode `point`, and one side may stream, see Streaming);
  natively, two Point operands run the [Point x Point join](carried-geometry.md) and other
  families pair through the region-pair cursor. A topology join of two
  decided Point columns is a SPATIAL_JOIN too (`point` decodes): the
  region-pair cursor indexes one side's Points as one-vertex rows and probes
  them with the other side's, which may stream; neither side is partitioned.
  One decided operand of a symmetric join predicate decides nothing about
  the other until declared and observed families are applied, since every
  pair of families executes; after that it makes the other the opposite
  family, as query-shape evidence a refused decode refutes (the adapter then
  plans again with the column observed). One table may hold Point and region
  columns, for example a ride's two Point columns feeding a point-pair metric
  and its Polygon the region side of a SPATIAL_JOIN. Columns are told apart
  by field, so names differing only in case are different columns. A column
  with no evidence of its own takes the family its Read's other decoded
  columns agree on, except such a prefilter column and, on the retry where
  only declared families decide join sides, a join operand; a column still
  undecided is `point`. The Reads of one input load one projection, whose
  family per column merges its Reads' (`any` when they differ); a source
  column that one Read decodes as a Point and another as a region is
  refused at planning, naming the column.
- **Binding per Read.** Each Read of an input binds each of its WKB columns
  in the form that Read uses: decoded (it reads the column only through
  exact `geom_from_wkb` decodes, or only tests it for NULL while another
  Read of the input decodes it: the strict decode is NULL exactly where the
  WKB is), raw (it reads the Binary value: the RESULT publishes it or a
  MIN/MAX takes it) or unread (nothing reads it; Read narrowing drops it
  from a Read that does not read it even when another Read of the input
  does, and a PROJECT item that only forwards a field nobody reads does not
  read it). A Read whose every `geom_from_wkb` of a column is
  consumed only as the operand of `spatial:is_empty` (each decode occurrence
  counted over call arguments, conditions, PROJECT items and Aggregate keys,
  Sort/TopK keys and aggregate arguments: `StagePlan::read_field_emptiness`)
  is emptiness-only: it binds the WKB when the input carries it and the
  decoded geometry otherwise (which then fulfils those decodes), and it may
  also publish the raw WKB, which serves both. Rust selection makes the same
  decision per Read (`InputRequirement::emptiness_only`; the tier-0 oracle
  checks the two agree) and loads such a column undecoded from a source
  that keeps WKB (Parquet); Shapefile, FlatGeobuf, GeoJSON and CSV decode
  it as before. A Read never vetoes another Read's decode. A geometry
  column used where it is unavailable fails NOT_EXECUTABLE. When one Read
  publishes the raw WKB of a column another Read decodes, the loaded input
  carries both the Binary column and the geometry decoded from it, under one
  field id. One Read that both reads a column raw (publishes it or takes its
  MIN/MAX) and uses a decode beyond emptiness checks binds Binary. It evaluates
  the decode on demanded frame rows. Distinct unary and explicit requested-SRID policies on one source
  field also use this generic CUDA path. Each result is positional carried
  geometry, retaining frame order, duplicates, NULLs and EMPTYs. A homogeneous
  decode retains adapter predecode; emptiness-only delivery retains its shortcut.
  Explicit zero overrides encoded SRIDs and is never treated as unary.
  If an undeclared uniform decode cannot retain an EWKB or EWKT row's encoded
  SRID, or a per-value decode a label outside 0..999999 (PostgreSQL reads a
  negative one as 0 and folds one past 999999 into 999000..999998), its final
  typed row report selects `encoded_srid_decode` in the status-class table:
  `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`/MissingCapability (0A000)
  (`encoded_label_gap` in `src/spatial_status.hpp`).
  An encoded label contradicting a positive declaration remains
  `CUGEO_GEOMETRY_CUDF_SRID_MISMATCH` (22023); an evaluated operation on incompatible
  labels remains `CUGEO_GEOMETRY_CUDF_MIXED_SRID` (XX000). Native GeoArrow and normalized
  imports carry declarations rather than encoded row SRIDs and do not select
  the encoded-row context.
- **Source declarations.** Provider spatial-table import accepts typed WKB
  declarations for ordinary Binary fields independently of result geometry
  types. An absent declaration is unrestricted. Nonzero known family masks
  describe source integrity, not the SDK's observed family or SQL narrowing.
  Discovery, registered-source selection, projected reimport and partition
  restoration preserve them. Generic decode inspects only demanded rows and
  reports malformed SDK input before axes/M refusals. A source-family integrity
  violation takes precedence over a consumer-family refusal. Integrity errors
  carry a dataset row when the decode report identifies one. Homogeneous adapter
  predecode keeps its loaded-row validation domain.
- **Rejected records.** A Binary geometry column every read of which in
  the query is `ST_GeomFromWKB` (`GroupedInputProjection::admits_malformed_rows`)
  decodes with `CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED`, under a LIMIT or not: a record
  the decoder rejects as malformed decodes as a NULL row, marked in the
  geometry sidecar's `rejected` mask ([LIMIT](limit.md#semantics),
  "Decode", names each source's decode). A Parquet or registered WKB
  column's mark is the record's row status: a record PostGIS's WKB parser
  rejects too (byte order, truncation, a count, offsets outside the
  payload, a member's family or dimension, too few points, an unclosed
  ring), or one PostGIS decodes that the decoder does not (bytes after the
  record, a non-finite ordinate). A load meeting a record the decoder does
  not support (a curve or surface family, a family outside the decode's
  kind, an EWKB dimension encoding or SRID) fails with
  that record's class and dataset row, and so does a load decoding a
  malformed record of a Binary column the query also reads otherwise
  (a NULL test, COUNT, a result column), whose
  `CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH` the Rust driver reports as a missing capability,
  `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE` (`GroupedInputProjection::refuses_malformed_rows`,
  `crates/execution/src/grouped_request.rs`). A Read binding such
  a geometry keeps the marked rows, NULL, with their errors
  (`GeometryColumn::rejected`, `rejected_rows` in
  `src/stage_plan/stage_row_errors.hpp`), and `geom_from_wkb` over the field
  raises on a marked row it is evaluated on (`consume_rejected_rows`), with
  `CUGEO_GEOMETRY_CUDF_REASON_INPUT_ROW_REJECTED`: a WKB row status as its record's error
  (`src/wkb_record_errors.hpp`), `CUGEO_GEOMETRY_CUDF_INVALID_WKB` (SQLSTATE XX000) for a
  record PostGIS rejects too and `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE` for one PostGIS
  decodes, each naming the record's fault, a record PostGIS rejects
  deciding over one it decodes; another source's mark as its decode's
  status and message. Typed Geometry sources use admission for recoverable
  row corruption too. A non-nullable declaration stays non-nullable: its
  malformed placeholder always retains its rejection, while a genuine NULL
  violating that declaration remains a typed source validation failure.
  `ST_IsEmpty` over a raw WKB field raises the lowest
  malformed record it evaluates as that record's error. Either is then a
  call that can raise ([Expression demand](expressions.md)). Consumers
  apply [result-dependent row errors](limit.md#semantics) to admitted
  rejection sidecars. A rejected row required by the result raises its
  recorded status and reason; it cannot become a successful NULL. Source,
  capability and resource failures still raise at their owning layer.
  `cugeo_geometry_cudf_decode_rejections.encoding` and the provider sidecar's
  `rejection_encoding` identify uniform Boolean masks, WKB record marks
  or native status bytes. Import, copy and partition restoration preserve
  that tag. Native status bytes admit only `CUGEO_GEOMETRY_CUDF_IO_ERROR` and
  `CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH`; unknown encodings or marks fail with
  `CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT`. Mixed statuses use source context rather than a
  diagnostic borrowed from a different row's fault.

  `WKB_RECORDS` accepts 0, 1–3 and failure marks 10–26. Zero is unrejected;
  1–3 use the supplied status/message. Binary failure marks keep their
  per-record classification; typed Geometry keeps its format status.
  Undefined marks 4–9 and marks above 26 fail at the binding Read with
  `CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT`, outside row-error absorption. Validation adds no
  read of an unbound field. SDK WKB decode outputs contain only 0 or failure
  marks 10–26.

  | Source | Recoverable demanded geometry error |
  | --- | --- |
  | Parquet WKB and registered Arrow/GeoArrow WKB | Binary WKB retains `CUGEO_GEOMETRY_CUDF_INVALID_WKB` for faults PostGIS rejects; typed WKB retains `CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH` |
  | CSV WKT, hex WKB and ordinates | `CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH` |
  | Shapefile and FlatGeobuf | `CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH` |
  | GeoJSON | `CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH` |
  | FileGDB | `CUGEO_GEOMETRY_CUDF_IO_ERROR` |
  | KML | `CUGEO_GEOMETRY_CUDF_IO_ERROR` during WKB assembly; `CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH` during SDK WKB decode |
  | OSM-PBF | `CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH` for retained short-ring rows |
  | GeoPackage | `CUGEO_GEOMETRY_CUDF_IO_ERROR` for isolated BLOB/header/WKB/EMPTY-consistency faults |

  These are row-local geometry failures. Unsupported meaning and
  unrecoverable framing, schema, CRS, source mutation or allocation failure
  remain at the owning source's boundary. Admission preserves attributes,
  row identity and valid geometry; it creates no recoverable row where the
  format's omission rules produce none. The source contracts define each
  boundary. Shared demand adds no result order, global first-error choice,
  preserved-side LIMIT prefix or per-query attribution guarantee.
- **Streaming.** An emptiness-only column loaded undecoded does not count
  as a decoded column below: it streams like any value. A Read that decodes
  no geometry but has an emptiness-only column of Point family is the Point
  side it would be decoded, but only when no Read of the plan is a row side
  by its decoded columns (below): then such Reads stand in for them in
  the rule below, so loading a column undecoded never costs a plan its
  stream nor takes it from a decoded side. Select marks at most one Read
  of a plan to stream; the runtime then reads that Read's chunks. A Read is
  eligible when it decodes geometry,
  every geometry column it decodes is a per-row Point operand or a region
  column (none is read by a constant or family-discovering), no join holds
  its regions whole (it is no Point×region join's region side and no
  operand of a join whose sides the stage observes with no family decided
  for both), the result keeps none of its region columns as is with every
  row of the Read (it keeps a column when a result geometry field carries
  it, directly or as a geometry CASE arm; it keeps every row unless each
  path from the Read meets a filter, a LIMIT, an aggregate, a SCALARIZE or
  a SEMI or ANTI join, past only projections, before the result and before
  a step that holds rows: a sort, a window, or a join that emits pairs,
  which may also repeat a row. A result that holds every decoded row gains
  no lower peak from a stream, whose pages it would also concatenate; a
  reduced one keeps only each chunk's survivors. A holding step keeps every
  row it receives before a later step can drop one, and a join that emits
  pairs may keep a row once per partner, so a stream below either lowers no
  peak: `ORDER BY ... LIMIT` sorts every row before the LIMIT drops any. A
  computed geometry such
  as an overlay or a buffer is a new value), its
  rows reach no constant (a delivery fact of the Read: such a Read is
  resident even when no column the constant reads is geometry), it is no
  KNN target, some executed stage reads it (not only behind a `LIMIT 0`),
  it lies under no region input of a Point×region topology join that has
  an expression operand (that input stays resident), it has no effective
  pushed scan filter, every consumer takes its rows as a stream, and the
  other Reads of its input allow it (below). A filter
  the source's reader cannot push is not effective: the plan's Filter
  evaluates it and the Read stays eligible. A Read of a source that decodes
  geometry from its own encoding (Shapefile, FlatGeobuf, GeoJSON, CSV) is
  eligible only when the geometry columns it loads share one Point or
  Region family. The grid side of a keyless Point×Point join of two decided
  Point columns (gridded under `ST_DWithin`, indexed under a topology
  predicate) is resident, as a region side is, also when either table
  decodes per-row region columns beside its Points. Of two such sides that
  are both eligible, the right one is the grid and the left one stays eligible,
  whatever their sizes, as the stage grids the right side when neither
  streams; when one is not eligible, it is the grid and the other stays
  eligible. A Read whose region columns are per-row operands (a measure, a
  constructor, a predicate or distance against a constant, an overlay,
  or the probe side of an `ST_Intersects` join of two decided region
  columns) is eligible by the same rules; such a join leaves the same choice
  as a Point×Point one: the other side is the resident, indexed one (the
  right one of two that are both eligible; otherwise the one that is not). A
  table that is the Point side of one join and the region side of another
  does not stream; it stays resident and does not stop another table's
  Point side from streaming. Among the eligible Reads of the whole plan,
  the one whose input has the largest known physical row count streams,
  counted before scan filters. A known count,
  zero included, ranks above an unknown one, and ties go to the first Read
  in canonical plan order. Every other Read stays resident or, where
  Partitioning admits it, partitioned: a resident row side, a KNN target or
  a pushed-filter region probe does not stop an eligible Read from
  streaming. A plan whose only Read decodes no geometry
  streams that Read, unless it is a constant side, is read by no executed
  stage (only behind a `LIMIT 0`), has an effective pushed scan filter or
  has a consumer that cannot take a stream.
  A Read of an input read more than once is eligible beside the input's
  other Read only when the input has exactly one other Read, whether that
  Read is read or not, and the scan narrows it:
  by an effective pushed scan filter, or by a bbox prune that the source's
  reader applies, which it does where the source reports row-group bounds
  for the pruned column. A prune on any other column reads every row group
  and narrows nothing. A Read that streams there loads a table of its own,
  and the narrowed Read stays resident in a table that carries its filter or
  prune. A Read beside a Read the scan does not narrow, or beside two or
  more other Reads (a table that several Reads share carries no prune, and a
  scan filter only when every one of them pushes an equal one), is not
  eligible. When no Read of the plan streams, a Read that would be eligible
  were the input's one other Read narrowed, and that Read is its pair-join
  partner (the two lie under opposite inputs of a join that emits pairs,
  not SEMI or ANTI, whose condition includes a spatial predicate, an
  equality key allowed), is the fallback stream, chosen among such Reads as
  the streamed Read is. An execution loads the shared table first; when
  that runs out of device memory and neither a reclaim nor smaller
  partitions relieve it, the execution runs once more with the fallback
  Read streamed in a table of its own, beside its partner's resident
  table, when it needs more than one chunk. A table the failed execution
  loaded complete stays loaded for a resident table of the retry with the
  same input, row domain, fields and geometry decodes, whose Reads it
  holds, when neither carries a scan filter or prune; it then binds that
  table's Reads alone. The shared table thus serves as the partner's table
  when both Reads project the same columns. Every other loaded table is
  released before the retry loads, so the retry holds no column its own
  tables would not. A plan with such a fallback loads its
  shared table as the retry loads its resident tables: the WKB bytes of a
  decoded column are released after decode unless a Read reads the column
  raw.
  Whether the shared table fits depends on the join's working memory,
  which no input size or device property predicts, so the shared attempt's
  outcome decides. When none of an input's Reads streams, they
  share one loaded table, each binding it as its own execution input; the
  table carries a scan filter when every one of them pushes an equal filter
  (same field and literal), and otherwise each Read's Filter evaluates its
  condition. Partitioning says when that table arrives in partitions.
  When the streamed Read fits in one chunk, the runtime loads that
  shared table instead; it carries neither filter nor prune, so the plan's
  Filter evaluates the condition, and the input is read once. The stream's
  rows flow through FILTER, PROJECT and joins and stop at a breaker; a
  consumer cannot take them when they reach a SCALARIZE or a KNN target, or when a join meets
  them on one input and reads the same Read on the other (a CTE joined to
  itself, or to a breaker over it): the native stream contract needs that
  other input resident and complete throughout the stream. Nor may that other
  input be the PAIRS of another join (a stream joined to a join's output
  without a breaker between, also through a constant join): those pages drive
  the join, whose other side must then be resident. Consumers that meet only
  behind breakers (two aggregates of one Read joined together) take the
  stream.
- **Partitioning.** An input may be partitioned only when every Read of it
  decodes geometry and every column they decode is a resident region side,
  so no Point column of the input is consumed anywhere, and the stages its
  rows reach accept row-range partitions; or when its Reads decode only
  region columns and their rows reach, through FILTER, PROJECT and
  CONSTANT_JOIN stages, only the region side of one INNER Point×region
  SPATIAL_JOIN whose Point side (streamed, resident or another join's
  pairs) does not derive from them, or of one LEFT Point×region SPATIAL_JOIN
  that preserves it, whose Point side (streamed or resident) does not derive
  from them; or when every Read of it is the
  grid side of one keyless Point×Point `ST_DWithin` join of two decided
  Point columns (not a LEFT join's preserved side) and its rows reach,
  through FILTER, PROJECT and CONSTANT_JOIN stages, only that join, whose
  other side does not derive from them; or when its Reads decode geometry
  and their rows reach, through the same stages, only the target side of one
  KNN_JOIN, whose query side neither derives from
  them nor is another join's pairs
  ([target partitions](knn-join.md#execution-and-resources)). Grid
  sides of two joins over one input (an outer join and a joined subquery's
  join) keep the input resident, as native admission requires. When no Read
  of it streams, one input on both sides (`t a JOIN t b`) loads one table
  that each of its two Reads binds as its own execution input; that table
  stays resident. Two relations mapped to the same files are two inputs, so
  one side streams and the other may be partitioned.
