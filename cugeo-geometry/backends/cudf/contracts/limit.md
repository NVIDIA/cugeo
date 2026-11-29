<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Row limits

[Stage contract index](README.md). Paths in code references are relative to
`cugeo-geometry/`; unprefixed `src/` and `tests/` paths are relative to
`backends/cudf/`.

## LIMIT (`CUGEO_GEOMETRY_CUDF_IMPL_LIMIT`)

### Admission
- The operation forwards its input fields one for one, in order, as its
  outputs (`program_validation_records.cpp`, `validate_records.rs`). A LIMIT
  that keeps no field is admitted: `SELECT COUNT(*) FROM (SELECT 1 FROM t
  LIMIT n) s` leaves nothing to forward, and the relation still has its rows.
- The count is any non-negative bigint. A count of 2^63 or more is not a SQL
  value and is refused at stage-plan build.

### Semantics
- The relation is the first `min(count, rows)` rows of its input in the
  input's order; the order is defined only where the input's is
  (`defined_input_order`). Without ORDER BY, the reference's selected rows
  do not prescribe cuGeo's delivery order. Each result must still contain
  complete rows from a valid delivery of the input, with its multiplicity.
- `LIMIT 0` pulls no input: no stage below it evaluates an expression, so an
  expression that would raise on a dropped row does not raise. No input that
  only stages below a `LIMIT 0` read is decoded either: Select marks a Read
  unread when every chain of consumers from it passes a `LIMIT 0`
  (`Analysis::unread`, `crates/execution/src/planning/physical/select/demand.rs`),
  and an input whose every Read is unread loads as zero rows of its row
  domain where the runtime loads its source so: a Parquet file reads an
  empty row range, and a registered table (`table_from_arrow`, or a
  registered Result) imports none of its rows
  (`crates/execution/src/file_query/plan.rs` and `attempt.rs`, and
  `crates/execution/src/native_grouped_request/projected_load.rs`),
  resident, never streamed or partitioned. Invalid WKB in it raises
  nothing, as in PostgreSQL.
- The decision is per input, not per column: when another Read of the same
  input is pulled, the input loads whole and decodes every geometry column
  any of its Reads decodes, including a column that only the Reads under
  `LIMIT 0` decode. That column decodes then with its malformed rows set
  aside (the decode rule below), so they raise only through a Read that
  reads the column.
  A CSV, Shapefile or FlatGeobuf source reads no row ranges, so an unread
  input of one loads and decodes whole (a FlatGeobuf read under its bbox
  prune's R-tree selection), the malformed rows of a Binary geometry
  column the query reads only through ST_GeomFromWKB set aside the same
  way.
  Geometry-typed source columns use the same admission: GeoJSON, CSV
  declared with a nonzero SRID, registered GeoArrow, FileGDB, KML, OSM-PBF
  and GeoPackage carry malformed-row
  rejections separately from genuine NULL values. A scalar-only read does
  not decode geometry, and `LIMIT 0` evaluates none of its rows.
- **Row-level errors.** LIMIT suppresses errors belonging solely to
  discarded output values. Computed values carry their errors with their
  rows; selecting a row does not replace it with a different successful row.
  A filter's unresolved membership also occupies its input position. If it
  reaches the kept prefix, the query raises. A definite later rejection can
  discard an unresolved row before a LIMIT.
  `src/stage_plan/stage_row_errors.hpp` owns capture and consumption.
  - An output-only expression below Sort or TopK raises only when its value
    is consumed on a retained row, regardless of expression cost. Whole and
    chunked delivery use the same rule.
  - Required ordering keys, predicates and aggregate inputs still raise.
    LIMIT does not permit removing an erroring input to obtain a different
    successful result. A key needed to compare candidate rows is demanded
    before selecting the winners.
  - An unordered LEFT join has no preserved-side prefix guarantee. A
    strategy may evaluate candidate pairs before emitting known unmatched
    rows. If a required pair predicate raises before LIMIT has selected
    its rows, the query raises. A strategy that independently delivers a
    known NULL-extended row first can finish without evaluating a later
    pair. Neither strategy may skip or postpone a pair because it errors
    to select a different successful prefix. Reference divergences record
    the complete reference rows and precise alternatives derived from the
    inputs, including the SQLSTATE of each permitted error.
  - Row errors have the `row_error` status class in
    `contracts/status-classes.toml`; an admitted malformed-record sidecar
    also identifies its row rejection. Source, capability and resource
    failures are not arbitrary row errors and raise at their owning layer.
  - CASE evaluates only its selected arm. AND FALSE and OR TRUE absorb
    either operand's error. Filtering NULL can reject an AND condition;
    Boolean-value NULL preserves three-valued logic. See
    [expressions](expressions.md).
  - Decode: every input, under a LIMIT or not, decodes with
    `CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED` (`include/cugeo/geometry/cudf/api.h`) each Binary
    geometry column every read of which in the query, over every Read of
    its input, is ST_GeomFromWKB
    (`crates/execution/src/planning/physical/select/wkb_reads.rs`;
    `GroupedInputProjection::admits_malformed_rows`,
    `crates/execution/src/grouped_request.rs`, decides it for every
    decode): a Parquet or registered input's Binary WKB columns
    (`cugeo_geometry_cudf_context_decode_wkb_device`), a CSV source's WKT, hex-WKB or
    longitude/latitude column declared with SRID 0
    (`cugeo_geometry_cudf_csv_source_decode_geometry`), a Shapefile's records
    (`cugeo_geometry_cudf_shapefile_source_decode_geometry`) and a FlatGeobuf's features
    (`cugeo_geometry_cudf_flatgeobuf_source_read`). Typed Geometry columns use the same
    option: GeoJSON (`cugeo_geometry_cudf_geojson_source_decode_geometry`), CSV declared
    with a nonzero SRID, and registered GeoArrow, including `geoarrow.wkb`
    with a fixed SRID. FileGDB, KML, OSM-PBF and GeoPackage source reads use
    the same option and retain their format-specific row error codes;
    [Geometry inputs](geometry-inputs.md) lists the taxonomy and source
    boundaries. A Binary column the query also reads otherwise
    (`IS NULL`, `IS NOT NULL`, a result column, another expression or key)
    decodes without admission and reports a malformed row as missing
    capability, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE
    (`GroupedInputProjection::refuses_malformed_rows`). A malformed
    record decodes as NULL, counts toward no family in the column's facts,
    and is reported in a byte-per-row mask, a WKB decode's mark the record's
    row status, with the first one's status and message ([Rejected
    records](geometry-inputs.md)). The table's geometry sidecar carries them
    (`rejected`, `rejection_status`, `rejection_encoding`, `rejection_message`) through import
    and the partition cache. Binding accepts typed Geometry and decoded Binary
    rejection sidecars; Geography rejects them with CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH.
    A Read keeps the rejected rows, in a scope or not, as NULL rows that carry
    their error (`GeometryColumn::rejected`, `src/stage_plan/stage_values.hpp`).
    The row raises where an expression evaluates the typed Geometry field or
    ST_GeomFromWKB
    (`consume_rejected_rows`, `src/stage_plan/stage_row_errors.hpp`). Over a
    relation holding such rows a typed Geometry field or ST_GeomFromWKB can raise
    (`RowErrors::kRejectedOperand`), so a Filter or Project evaluates it as
    any expression that can raise ([expressions](expressions.md)):
    only where the result requires its value, and a required row rejection
    raises with its recorded code. Equi and spatial pair joins retain
    unresolved pair membership until another condition rejects the pair or
    a consumer requires it. A LEFT join also retains the possible
    NULL-extended row while absence of a match is unresolved. A known match
    settles SEMI and ANTI membership despite errors on other pairs.
    A constant join that broadcasts such a row carries its error to
    each row it broadcasts it to, aligned through that row's ids like any
    rejected row (`constant_rejections`): each of those rows raises it where
    an expression evaluates the constant, and a row that does not evaluate
    it, a NULL-extended row of a LEFT join to it among them, raises nothing.
    A breaker keeps a rejection's ids only for the rows it keeps
    (`compact_rejections`), so a constant broadcast to every streamed row
    holds the ids of the rows a TOP_K keeps, not of every row it read.
    A typed Geometry Project item published by the RESULT consumes its
    rejection through the field evaluator. An intermediate forwarding item
    carries the rejection to its consumer, so an unselected CASE arm can
    still avoid it. Binary forwarding items also carry their rejections. A result
    column that still carries a rejected row raises its error
    (`raise_rejected_rows`). Raised by the
    LIMIT, the Read or the result, the failure carries
    `CUGEO_GEOMETRY_CUDF_REASON_INPUT_ROW_REJECTED`, and the Rust runtime reports it at
    stage `InputLoad`, where the decode without the option fails, as the
    `input decode`'s failure whichever execution call raised it
    (`FileQueryRuntime::raises_input_rejection`,
    `crates/execution/src/file_query.rs`). A record the decoder
    does not support (a curve or surface, a family outside the requested
    kind, an unsupported dimension, a member with its own SRID) and a
    differing SRID still fail the decode.
  - Spatial calls in expressions: in a scope, a Filter conjunct's or
    Project item's `CUGEO_GEOMETRY_CUDF_MIXED_SRID` (differing operand SRIDs) of
    ST_Distance, ST_DWithin, ST_Intersects, ST_Contains, ST_Within,
    ST_Covers, ST_CoveredBy, ST_Touches, ST_MakeLine and the overlays
    (ST_Intersection, ST_Difference, ST_Union, ST_SymDifference), and
    ST_DWithin's `CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS`, are row errors. Such
    an error holds for the whole call, as a geometry carries one SRID for
    all its rows and the radius is a literal, so it marks each row whose
    operands are present (`spatial_value_errors`,
    `src/stage_plan/stage_values_internal.hpp`): non-NULL, and nonempty
    under ST_Covers, which PostGIS answers FALSE for an EMPTY operand
    before its SRID check; every other call raises on an EMPTY operand.
    The join predicate shares the rule (`value_error_skips_empty`). A call
    with no row present raises nothing, in a scope or not. ST_Distance's and
    ST_DWithin's `CUGEO_GEOMETRY_CUDF_DISTANCE_EVALUATION_FAILED` (a ring whose closure
    compares unequal, as a NaN ordinate makes it) holds for its row alone:
    the SDK marks each pair it raises on (`raised`,
    `src/stage_plan/stage_distance_pairs.cpp`), which reads NULL. Those
    marks join the sink on the device (`add_row_marks`), with no host read
    of their own. ST_IsEmpty over an
    emptiness-only ST_GeomFromWKB field
    ([expressions](expressions.md)) reads the record headers with
    `CUGEO_GEOMETRY_CUDA_WKB_ADMIT_REJECTED`: a malformed record reads as NULL and is
    marked, with the error the scan without the option raises
    (`src/stage_plan/stage_wkb_emptiness.cpp`). That error carries no
    input-rejection reason: the Rust runtime reports it at stage
    `Execution`, as it does without a LIMIT. A record the scan does not
    admit (an unsupported dimension, a nonzero SRID) still fails. Both
    are classified as calls that can raise (`RowErrors`,
    `src/stage_plan/stage_call_contracts.hpp`): ST_MakeLine always,
    ST_IsEmpty over an ST_GeomFromWKB operand, so an operand that determines rejection can absorb their row error. ST_Buffer's
    invalid-style and non-finite-distance body errors use the same shared
    value-demand handling, as do ST_MakeValid parameter errors.
    For an admitted ST_Transform call, LIMIT suppresses row errors on rows it
    drops and raises row errors on rows it keeps. The backend checks Transform
    [availability](expressions.md#coordinate-transformation-st_transform)
    before evaluating any rows.
- A frame keeps its row count in its row ids and lineage, apart from its value
  columns (`stage_values.hpp`), so a LIMIT without fields counts the kept rows
  exactly, resident or streamed. A gather or filter of a frame with rows but
  no row-aligned column fails with `CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE` instead of
  reporting zero rows.

Checked by `tests/stage_program_builder_test.cpp` (admission of a LIMIT over no
fields, resident and streamed), the `limit-zero-output` fixture of
`crates/execution/tests/live/limit_zero_output_live.rs` (GPU output from the
pinned PostGIS over a scan, a filter, an inner sort, nested LIMITs, region,
equality, ST_DWithin and kNN pairs, with NULL and EMPTY geometries, and a
`LIMIT 0` over a WKB-decoding WHERE or join of invalid WKB, with the same
table also read whole without its geometry, and a LIMIT above 0 over that
WHERE with enough rows, with too few and under ORDER BY (outside a scope),
a WHERE keeping NULL geometries with too few, and a select-list decode no
sort key reads under ORDER BY … LIMIT, kept or not by the LIMIT, also through
an inner ORDER BY … LIMIT, over an equality join, descending and inside an
ST_Distance, beside the
same decode as a sort key (the `damaged-sorted-*` cases), an ON conjunct
that divides by zero on the malformed row's pairs before a LEFT or INNER
join's predicate decodes it (the `damaged-*join-residual-raises-*` cases),
each also over a
registered table and over a CSV, a Shapefile and a FlatGeobuf source holding
a malformed record,
resident, in scan chunks and in partitions), the selection tests of
`crates/cases/tests/stage_select/stage_select_limit_zero_outputs.rs` and the
unread-input loads of
`crates/execution/tests/file_query_adapter/loading_and_release.rs`.
Row-level errors under a LIMIT above 0 are checked by
`tests/live_stage_limit_row_errors_test.cpp` (each covered error in a Filter
conjunct and a Project item under enough and too few rows, resident and in
1-row chunks; the streamed skip; a Filter read by a second consumer; a value
past the tier; a Filter on the partitioned side of a Point×Point ST_DWithin
join; under ORDER BY … LIMIT, as a TopK and as a LIMIT over a Sort, each
covered error in an item no sort key reads, over rows and over an
Aggregate's groups, and as the sort key, in a Filter below the sort and a
join below it; the `re_*` cases of
`tests/fixtures/stage_oracle/oracle_limit_row_error_cases.py`, from the pinned
PostgreSQL; in its `spatial_calls` section the `re_sc_*` cases, each spatial
call above over a NULL, an EMPTY and a present operand row of two SRIDs,
ST_DWithin's negative radius in a Filter and the ST_MakeLine qual order; and
in its `emptiness_decode` section a truncated WKB record under ST_IsEmpty,
resident and in 1-row chunks), the emptiness scan's admitted rows by
`backends/cuda/tests/io/wkb_states.cu` (`--admit`, with memcheck and
initcheck), the `damaged-isempty-*` cases of the `limit-zero-output`
fixture (its error case failing at stage `Execution`), the joins' errors by
the `limit_value_errors`, `limit_value_errors_grids` and
`limit_value_errors_partitioned` sections of
`tests/live_stage_join_test.cpp` (the
`pp_limit_*` cases of `tests/fixtures/stage_oracle/oracle_pair_cases.py`:
the SRID and radius
errors of `ST_Intersects` and `ST_DWithin` over Point × Polygon and
Point × Point, combined with another conjunct, and a residual's division
by zero, for INNER, LEFT, SEMI and ANTI joins, resident, with each side
streamed, at one pair per page and with the Point × Point grid side
partitioned), its `limit_knn_errors` section (the `pp_limit_knn_*` cases: a
KNN_JOIN's SRID error, ranked and filtered, resident, with the query side
streamed, at one pair per page and with the target partitioned), the
`limit` section of `tests/live_stage_pair_metric_areas_test.cpp` (the
`pp_limit_region_pair_residual_*` cases, at one pair per page) and the
`limit_residual_errors` section of
`tests/live_stage_equi_join_test.cpp` (the `re_ej_*` cases), FILTER ->
PROJECT -> TOP_K with and without the ST_DWithin distance handover in
`tests/live_stage_fused_differential_test.cpp` (the `metric_raise_*` and
`metric_postponed_*` cases, resident and streamed), the scopes, deferred
items and the Reads that keep rejected rows for them
(`decoded_read_row_error_winners`) of `tests/stage_program_builder_test.cpp` and
`tests/stage_program_builder_join_test.cpp`, and those Select's plans get,
with the Reads it marks limited, in
`crates/cases/tests/stage_select/stage_select_limit_row_errors.rs`.
The decode rule is checked by the SDK's admitted decodes: WKB and WKT
against the decode with the rejected rows' validity cleared
(`backends/cuda/tests/io/wkb_decode.cu`, `wkt_decode.cu`), and a
Shapefile's and a FlatGeobuf's against the decode of the same file with the
malformed records written as Null records or without a geometry
(`shapefile_decode.cu`, `flatgeobuf_decode.cu`, `--admit`), each with
memcheck and initcheck; by the bridges' option and record refusals and
admitted decodes in `tests/native_table_materialization_test.cpp`,
`tests/live_csv_source_test.cpp`, `tests/live_shapefile_source_test.cpp`
and `tests/live_flatgeobuf_source_test.cpp`, with the import of a rejection
mask; by the sidecar's rejection fields against the Rust validator in
`crates/cases/tests/cases/table_preflight_parity.rs`; and by the
`damaged-*`, `csv-damaged-*`, `shp-damaged-*` and `fgb-damaged-*` cases
above, each error case failing at stage `InputLoad`, among them the
`damaged-*-skipped` and `damaged-join-empty` cases, which evaluate
ST_GeomFromWKB on no malformed row (a CASE arm, a conjunct made unnecessary
by another, `damaged-decoded-skipped`'s with the decode alone under IS NOT
NULL, a Project above a Filter, a join with an empty other input),
the `damaged-constant*` cases, the malformed row cross joined to `points`
as a constant, which raise where a row evaluates ST_GeomFromWKB on it (a
select-list item under ORDER BY … LIMIT among them,
`damaged-constant-deferred*`) and answer where none does (a WHERE that
keeps no row, an OR whose other arm is TRUE for the rows LIMIT keeps, a CASE arm
only the rows past the LIMIT select, the NULL-extended rows of a LEFT join
to it that a sort keeps) or where the constant is a good row of the
decode that rejected the malformed one (`damaged-constant-good*`), the
`damaged-*-enough` cases, LEFT, SEMI and KNN joins
whose LIMIT keeps its count of rows without one, and the `damaged-*-few`
cases, which fall short of it, each also in 1-row scan chunks; by
`tests/live_stage_rejected_constant_test.cpp`, for such a constant's
rejection over one-row slices, a result column, an aggregate that folds
its input in halves and a TOP_K's merges, which keep only the winners'
ids. A typed Geometry column's rejection following result demand under a
LIMIT is checked by
`csv_declared_srid_rejections_follow_geometry_demand`
(`crates/execution/tests/live/csv_query_live.rs`) and
`RegisteredSources.test_geoarrow_wkb_rejections_follow_geometry_demand`
(`tests/test_cugeo.py`). The reason is checked by
`tests/spatial_status_test.cpp` (through the API boundary), the native
error's reading of it in
`crates/execution/src/native_grouped_request/tests/decode_diagnostics.rs`,
and the stage, resident, streamed and partitioned, in
`crates/execution/tests/file_query_adapter/streaming_and_partitions.rs`.
