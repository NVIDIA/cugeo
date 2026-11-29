<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Window functions

[Stage contract index](README.md). Paths in code references are relative to
`cugeo-geometry/`; unprefixed `src/` and `tests/` paths are relative to
`backends/cudf/`.

## WINDOW (`CUGEO_GEOMETRY_CUDF_IMPL_WINDOW`)

Region: exactly one WINDOW operation (`CUGEO_GEOMETRY_CUDF_OP_WINDOW`) over a row input.
Its references are the partition keys, the ordering keys (direction and NULL
placement in `auxiliary`), then one `CUGEO_GEOMETRY_CUDF_REF_WINDOW` per function, each
with a function record (kind, frame unit and bounds, the RANGE offset type
and NUMERIC offset text, LAG/LEAD offset). The
output is the input's fields, then one field per function, in function
order. Output kind: `ROWS`. Row identity is preserved; the output order is
unspecified (a SORT above it orders the result). WINDOW is a breaker: a
streamed input is accumulated, then computed resident. Code:
`src/stage_plan/stage_plan_windows.cpp` (parsing, admission, reads),
`src/stage_plan/stage_window.{hpp,cpp}` (sorting, partitions, ranking,
offsets), `src/stage_plan/stage_window_aggregates.cpp` (frame aggregates),
`src/stage_plan/stage_window_exact.cpp` (NUMERIC and wide Decimal frame
aggregates), `src/stage_plan/stage_window_kernels.{hpp,cu}` (device kernels),
`src/stage_plan/stage_window_range.{hpp,cu}` (RANGE offset bounds),
`src/stage_plan/stage_window_blocks.{hpp,cu}` (bounded-frame MIN/MAX and
Float64 SUM). The Rust
contract is `WindowFunctionContract`
(`crates/execution/src/planning/physical/capability/window.rs`); the
native table in `stage_plan_windows.cpp` (`executable`) admits exactly the
same functions and types.

### Admission

- Partition and ordering keys are any sort-orderable expression, as for SORT
  (NUMERIC keys group equal values at any display scale together); an
  ordering key may also be a GEOMETRY, as for SORT (a partition key may
  not). An ordering key may appear once. Otherwise 25 "window key type" / "window
  ordering key".
- Functions and types (anything else is 25 "window function argument/result
  types have no stage implementation", a missing capability):
  - ROW_NUMBER, RANK, DENSE_RANK (`bigint`), PERCENT_RANK, CUME_DIST
    (`float8`), NTILE(`integer`) (`integer`, nullable).
  - LAG/LEAD(value [, offset folded into the record] [, default]) and
    FIRST_VALUE/LAST_VALUE(value) over Boolean, Int32, Int64, Float64,
    Decimal, NUMERIC, Text, Date, Timestamp and Duration. The default has the
    value's type (the SQL frontend resolves the value and the default to
    their common type, as PostgreSQL's `anycompatible` lag/lead do).
  - COUNT(*) and COUNT(value) (`bigint`); SUM over Int32 (`bigint`), Int64
    (`numeric(38,0)`), Decimal up to 18 digits (`numeric(38,s)`), Decimal
    wider than 18 digits and NUMERIC (NUMERIC) and Float64; AVG over Int32,
    Int64, Decimal and NUMERIC (NUMERIC) and Float64; MIN/MAX over Boolean,
    Int32, Int64, Float64, Decimal, NUMERIC, Text, Date, Timestamp and
    Duration.
- Frames: ROWS and GROUPS (`CUGEO_GEOMETRY_CUDF_FRAME_ROWS`, `CUGEO_GEOMETRY_CUDF_FRAME_GROUPS`) with
  UNBOUNDED PRECEDING, `n` PRECEDING, CURRENT ROW, `n` FOLLOWING, UNBOUNDED
  FOLLOWING, `n` any nonnegative bigint; RANGE with UNBOUNDED, CURRENT ROW
  and offset bounds. GROUPS needs at least one ordering key, otherwise 25. A
  frame must not start after it ends by bound kind (PostgreSQL's own frame
  errors). EXCLUDE is refused by the SQL frontend.
- RANGE offsets (`args[1]` bits 32..63, `CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_*`, set exactly
  when a RANGE bound has an offset) need exactly one ordering key whose type
  takes the offset type, as PostgreSQL's `in_range` support functions do:
  INTEGER (an int64 word) over Int32 and Int64; NUMERIC (text
  `[-]<coefficient>e<exponent>`, 1 to 38 digits, in `text0`/`text1`) over
  Decimal; FLOAT64 (the float8's bits) over Float64; INTERVAL (a
  PostgreSQL interval: its int64 microseconds in the argument word and
  `<months> <days>`, two canonical decimal int32s, in `text0`/`text1`) over
  Date, Timestamp and Duration.
  Otherwise 25 "window RANGE offset: the ordering key type has no stage
  implementation for it"; NUMERIC (unconstrained) ordering keys are refused
  the same way by the Rust contract and native admission (a missing
  capability). The SQL frontend coerces the offset as PostgreSQL's
  `transformFrameOffset` does (an untyped literal takes the key's offset
  type; int4 keys also take int8 offsets) and raises PostgreSQL's errors for
  several keys, unsupported key types, key/offset type pairs and variables
  in the offset. Interval offsets read PostgreSQL's postgres-style input
  into its three fields (months, years and longer included; a fraction
  PostgreSQL would round, such as `'1.01 years'`, is refused). NaN or
  infinite numeric offsets and numeric offsets of more than 38 significant
  digits are frontend gaps.
- ROWS and GROUPS offsets: the frontend reads a constant offset as
  PostgreSQL coerces it to bigint: an integer literal, a numeric literal or
  `::numeric` cast rounded half away from zero, text through `int8in`
  (blanks, a sign, `0x`/`0o`/`0b`, underscores between digits) and
  `::int4`/`::int8` casts. Offsets that do not coerce (text or a cast out
  of range or not an integer: PostgreSQL's 22003 and 22P02) are invalid in
  any window definition, used or not; a NULL or negative offset (22004,
  22013) is invalid only in a window that is used. The messages are
  PostgreSQL's.

### Semantics (PostgreSQL 18.6)

- **Sort.** Rows are sorted by the partition keys, the ordering keys, then
  row identity (row id, then lineage). NULL partition keys form one
  partition; NULL, NaN, infinite and signed-zero ordering keys order and
  group as in SORT (`-0` and `0` are peers; NaN is above +Infinity).
- **Partitions and peers.** Partition and peer-group offsets come from
  `cudf::groupby(..., sorted::YES).get_groups()`. Without ORDER BY every row
  of a partition is a peer of every other, so the default frame is the whole
  partition.
- **Frames.** ROWS offsets count rows and are clamped to the partition.
  GROUPS offsets count peer groups: `n` PRECEDING starts at the first row of
  the peer group `n` groups before the row's (the partition's first row when
  that leaves the partition), `n` FOLLOWING ends at the last row of the group
  `n` groups after it (clamped to the partition's last row), and CURRENT ROW
  is the row's peer group, as in RANGE. Bounds are computed on the device
  from the global peer-group labels and peer-group start offsets
  (`stage_window_kernels.cu`, `Bounds`), with offsets up to 2^63 - 1 and no
  overflow. A frame that falls outside the partition (for example
  `2 FOLLOWING AND 1 FOLLOWING`) is empty.
- **RANGE offsets** (`stage_window_range.cu`) follow nodeWindowAgg and
  `in_range`: the frame starts at the first row of the partition's non-NULL
  key run whose key is in range of the row's (`key >= k - offset` for
  PRECEDING ascending; DESC flips the direction) and ends before the first
  row past it, each row binary-searching its run with
  `thrust::partition_point`. A NULL-keyed row's offset bounds are its NULL
  peer group. Integer, Decimal and interval keys compare exactly in 128-bit
  arithmetic (an interval offset by its span, a month being 30 days and a
  day 24 hours, as `interval_cmp_value`), so a bound past the key type's
  range includes every row in that direction, as `in_range`'s overflow
  handling does. Date and timestamp keys follow `in_range_timestamp_interval`
  (`in_range_date_interval` through midnight): the bound is PostgreSQL's
  `timestamp +/- interval` (`src/timestamp_interval.hpp`): the months first,
  in the proleptic Gregorian calendar, keeping the time of day and clamping
  the day of month to the target month's last day, then the days, then the
  microseconds. Each frame start and end is then the running maximum of the
  rows' own bounds over the partition (CUB `InclusiveScanByKey`), because
  nodeWindowAgg resumes each row's head and tail scan where the previous
  row's stopped: a calendar-month bound is not monotone in the key at month
  ends (`2023-03-30 23:00` and `2023-03-31 01:00` both go back to
  `2023-02-28`, at 23:00 and 01:00), and PostgreSQL's frame for the later
  row keeps the earlier row's head. For every other offset the own bounds
  are already monotone and the maximum changes nothing. Float64 keys follow `in_range_float8_float8`: NaN is above
  every number (a NaN row's offset bounds are its NaN peers, and no
  number's frame reaches a NaN), an infinite offset from an infinite key includes every row
  in that direction, otherwise the rounded IEEE sum decides. A Decimal
  offset is scaled to the key's units, saturating; one between two units
  compares as PostgreSQL's exact `numeric` sum does: a key difference `d`
  (whole units) satisfies `d <= offset` and `d >= -offset` exactly when it
  does for the offset rounded down, and `d >= offset` and `d <= -offset`
  (a FOLLOWING start or a PRECEDING end ascending, a PRECEDING start or a
  FOLLOWING end descending) when it does for the offset rounded up.
- **RANGE offset errors.** A negative (or NaN) offset is
  `CUGEO_GEOMETRY_CUDF_INVALID_PRECEDING_OR_FOLLOWING_SIZE` (22013, "invalid preceding or
  following size in window function") when some ordering key in the input is not NULL;
  PostgreSQL raises it when `in_range` first compares two rows, so an input
  without a non-NULL key raises nothing. Native computes RANGE bounds only
  for the aggregates and FIRST_VALUE/LAST_VALUE, so a negative offset on a
  window that only ranking, NTILE or LAG/LEAD functions use raises nothing
  (see Differences). A date key from 294277-01-01 is
  `CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE` ("date out of range for timestamp"). A date or timestamp row whose key plus or
  minus the offset leaves the timestamp range (4714-11-24 BC to
  294276-12-31) after any of the three steps raises "timestamp out of range".
  Subtracting an offset with a field at its minimum raises "interval out of
  range" because that field cannot be negated. Both errors are
  `CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE`, SQLSTATE `22008`, as PostgreSQL
  raises them. They arise when PostgreSQL evaluates that bound:
  when the previous row's (resumed) bound, or the partition's first row,
  lies before the end of the non-NULL run.
- **Ranking.** RANK and DENSE_RANK count peer groups; PERCENT_RANK is
  `(rank - 1) / (rows - 1)` (0 for one row); CUME_DIST is
  `peer_end / rows`. NTILE takes its bucket count at the partition's first
  row (PostgreSQL evaluates it once per partition): NULL gives NULL for the
  partition, and a count below 1 is `CUGEO_GEOMETRY_CUDF_INVALID_NTILE_ARGUMENT` (22014,
  "argument of ntile must be greater than zero").
- **LAG/LEAD** read the row `offset` rows away inside the partition, or the
  default (NULL without one); offset 0 is the row itself.
  **FIRST_VALUE/LAST_VALUE** read the frame's first/last row, NULL when the
  frame is empty.
- **COUNT and exact SUM/AVG** (Int32, Int64, Decimal up to 18 digits) are
  differences of global inclusive prefix sums (INT64 counts, DECIMAL128 sums),
  exact for any frame. AVG divides exactly to PostgreSQL's NUMERIC display
  scale (the AGGREGATE stage's `exact_averages`). A frame without a non-NULL
  value gives NULL (COUNT gives 0).
- **NUMERIC and wide Decimal SUM/AVG** are exact and reuse the AGGREGATE
  stage's machinery (`stage_exact_sums.hpp`). A Decimal wider than 18 digits
  is split into two parts below 10^19 (`split_coefficients`); the frame
  differences of each part's exact prefix sums are combined by `wide_sums`
  or divided by `exact_averages`. NUMERIC values become the AGGREGATE side
  rows (`numeric_sum_rows`: a display-scale bin and two parts per 38-digit
  plane); per bin, the frame differences of the parts' and the entries'
  prefix sums give one side row per frame that holds an entry of the bin,
  and `numeric_side_sums` finishes each frame as the AGGREGATE stage
  finishes a group. A frame's SUM therefore has the largest display scale of
  its values and AVG PostgreSQL's `numeric_div` scale, whichever rows left
  the frame.
- **NUMERIC MIN/MAX** rank each row by value (`numeric_order_keys`, ties by
  row: ascending for MAX, descending for MIN) and take the frame's extreme
  rank, so among equal values at different display scales (`2.50`,
  `2.5000`) the frame's last row wins, as `numeric_smaller` and
  `numeric_larger` keep the later of equal values.
- **Float64 SUM/AVG and MIN/MAX.** A frame that starts at its partition's
  first row reads a libcudf grouped inclusive scan at its last row; RANGE
  CURRENT ROW .. CURRENT ROW scans per peer group; a frame that ends at the
  partition's last row reads a scan over the reversed rows at its first row.
  A ROWS frame bounded on both sides by offsets or CURRENT ROW and at most
  1024 rows wide uses the variable `cudf::rolling_window` with per-row
  preceding/following columns that hold exactly the frame's rows
  (`rolling_extents`; an empty frame reads no row). Every other frame (wider
  ROWS frames, bounded GROUPS and RANGE frames) reads a tree of aligned
  power-of-two blocks over the sorted rows (`stage_window_blocks.cu`): at
  most two blocks per level, O(log frame) per row. MIN/MAX blocks keep the
  row of their extreme key (the value for integer, Decimal up to 18 digits,
  Date, Timestamp and Duration; the SORT key for Float64; the dense rank for
  Text and wide Decimal), the later row among equal keys, and the frame's
  row is gathered. SUM blocks hold pairwise sums, and a frame adds its
  blocks to +0. MIN/MAX over Float64 use the SORT total order (NaN is the
  maximum); a zero extreme takes the sign of the frame's last zero, as
  float8 MIN/MAX keep the later of equal values. Boolean MIN/MAX are computed
  over INT8.
- **Float64 SUM overflow.** A frame whose sum is infinite or NaN while it
  holds a value and no infinite or NaN input is `CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE`
  (22003, "value out of range: overflow"), as float8pl raises (two blocks
  that overflow with opposite signs add to NaN). An infinite or NaN input
  gives an infinite or NaN sum without an error.
- **ROWS offsets near 2^63.** A ROWS bound is clamped to the partition, so
  `n FOLLOWING` with `n` near 2^63 - 1 returns the frame's rows, as
  PostgreSQL 18.6 does. (PostgreSQL 17 added the offset without an overflow
  check and could wrap; this was listed as a deliberate difference while
  PostgreSQL 17 was the reference.)

### Ordinal ranks (`ORDINAL_RANKS`)

Native admission's rule table (`src/stage_plan/stage_strategy.cpp`) runs a
WINDOW whose functions are all ROW_NUMBER, without PARTITION BY, as ordinal
ranks: each rank is 1 + the row's position in the output order, which is the
order the generic sort above gives, so the ranks are the generic ones.
Without ORDER BY an input whose row ids are dense and carry no PAIRS lineage
is already in that order (row identity) and is not sorted; with ORDER BY, or
any other input, the rows are sorted and gathered as above. No partition,
peer or ranking pass runs. A rank column is written (`cudf::sequence`) only
when an expression some stage evaluates reads it (`StagePlan::field_live`);
otherwise the field is an absent placeholder.

Two strategies of other operators read such ranks, and their condition or
keys are then not evaluated:

- EQUI_JOIN `POSITIONAL_RANK_JOIN` pairs ranks by position
  ([equi-join](equi-join.md#positional-rank-join-positional_rank_join)).
- SORT `PRESORTED`: a SORT whose first key is an ascending ordinal rank its
  input is in order of (reached through forwarding PROJECT items, FILTERs
  and positional rank joins, each relation with one consumer and not
  materialized) returns its input as it is: ranks are unique, so later keys
  decide nothing. It demands its rows' membership as the sort does.

`CUGEO_GEOMETRY_CUDF_STRATEGIES=default` runs every stage's DEFAULT instead
([stage_strategy.hpp](../src/stage_plan/stage_strategy.hpp)); `tests/live_stage_window_test.cpp` (`positional_rank_join`) runs the
eager positional Intersects program both ways, resident and streamed, and
checks that the strategies sort nothing, write no rank column and build no
hash table.

### Execution and resources

- The breaker keeps every input chunk; the sort, the gather and each
  function's columns are resident. Peak device memory is a small multiple of
  the input frame plus one column per function.
- COUNT, exact sums, ranking, NTILE, LAG/LEAD and the scans cost O(n log n)
  for the sort and O(n) after it. RANGE offset bounds cost O(n log
  partition) (one binary search per row and bound). Float64 SUM/AVG and
  MIN/MAX over a frame bounded on both sides cost O(n · frame) for ROWS
  frames of at most 1024 rows (`rolling_window`) and O(n log frame) through
  the block tree otherwise, with about 2n tree entries (8 bytes each for
  SUM; 4 bytes plus an 8-byte key per row for MIN/MAX). NUMERIC SUM/AVG cost one prefix pass per distinct display
  scale (bin) plus the AGGREGATE stage's side-row finish; NUMERIC MIN/MAX add
  one sort of the values.
- Tests: `tests/live_stage_window_test.cpp` (PostgreSQL-oracle cases from
  `tests/fixtures/stage_oracle/oracle_window_cases.py`, GROUPS frames
  included, resident and streamed); the SQL-level oracle cases of
  `crates/execution/tests/live/window_functions_live.rs` (GROUPS, bigint
  offsets, named windows, LAG/LEAD NULL offsets, NUMERIC and wide Decimal
  frames, `SUM(AVG(x)) OVER`, an empty input, whole and 7-row chunks; the
  `window-ranges` fixture covers RANGE offsets over every admitted key
  type, interval offsets with calendar months over month ends, leap days
  and BC years, edges of the timestamp range and PostgreSQL's RANGE
  errors); `tests/timestamp_interval_test.cpp` (PostgreSQL's timestamp
  +/- interval over 870 timestamp and interval pairs, from the
  PostgreSQL answers stored in `tests/fixtures/timestamp_interval_oracle`);
  descriptor admission in `src/program_validation_window.cpp` and
  `tests/program_validation_test.cpp`; the Rust mirror in
  `crates/execution/src/data/c_abi/validate_window.rs`.

### Deliberate differences from PostgreSQL

- **Peer order.** PostgreSQL leaves the order of ORDER BY peers unspecified;
  native orders them by row identity. ROW_NUMBER, NTILE, LAG/LEAD,
  FIRST_VALUE/LAST_VALUE and ROWS frames over tied rows therefore match some,
  not every, PostgreSQL plan. The oracle cases break ties explicitly.
- **Float64 SUM/AVG association.** Sums are associated as libcudf's scans
  and rolling windows add them, or pairwise through the block tree, not left
  to right; results may differ in the last bits (the oracle compares at
  1e-12, relative above 1). A block-tree frame sum adds at most about
  2 log2(frame rows) block sums, each a pairwise sum, so its rounding error
  is O(log(frame) · eps · sum of the frame's absolute values), against
  O(frame · eps · ...) for a left-to-right sum; no prefix-sum differences
  are used, so values outside the frame never enter its error. For the same reason,
  an intermediate overflow that PostgreSQL's left-to-right sum raises is not
  raised when the frame's sum in native association is finite, and an
  overflow of a native partial sum (a block or scan prefix beyond
  float8's range) raises even when the left-to-right sum stays finite (for
  example `-1e308, 1e308, 1e308` whose first row starts an odd block). Both
  need partial sums beyond 1.7e308.
- **Float64 AVG overflow.** PostgreSQL's float8 AVG also accumulates the sum
  of squares and raises when only that overflows; native accumulates only
  the sum and count, so it raises only when the sum overflows.
- **RANGE date keys.** The date out-of-range check covers every non-NULL
  date key in the input, not only the keys PostgreSQL converts.
- **RANGE interval keys.** PostgreSQL adds an interval offset to an
  interval key field by field and raises when a field overflows; native
  compares spans exactly and raises nothing (an interval key here is a
  Duration, microseconds only).
- **RANGE offsets of frame-insensitive functions.** PostgreSQL 18.6 keeps a
  RANGE frame's head and tail current for every function of the window, so
  a negative offset raises 22013 for LAG/LEAD too; only a window whose
  functions are all ranking functions or NTILE (whose frame the planner
  drops) raises nothing. Native raises it only where it computes RANGE
  bounds: for the aggregates and FIRST_VALUE/LAST_VALUE.
- **NULL and negative frame offsets** are PostgreSQL runtime errors, raised
  when the WindowAgg first runs (also over no rows): a window under
  `LIMIT 0`, or in a subquery that an outer constant-false qual removes,
  raises nothing there. The SQL frontend raises them for every window a
  query uses.

### Nonclaims (WINDOW)

- EXCLUDE, frame offsets that are not constants (PostgreSQL also takes
  constant expressions such as `1 + 1`), `float8` ROWS/GROUPS offsets,
  offset casts with a type modifier (`2.45::numeric(40,1)`, whose rounding
  the frontend does not apply), interval offsets PostgreSQL would round or
  spell in ISO 8601 or SQL-standard form, NaN or
  infinite numeric RANGE offsets and DISTINCT/FILTER/ORDER BY inside a
  window call are refused by the SQL frontend; RANGE offsets over a NUMERIC
  ordering key and SUM/AVG over Duration are refused as missing
  capabilities. The time and timestamptz `in_range` support has no key type
  here (there are no such column types).
- There is no streaming or partitioned WINDOW; one input must fit on the
  device.
- No fused WINDOW + FILTER (top-N per group) stage; the FILTER above it is the
  generic one.
- SF100 and larger scales are not measured here.
