<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Point metric filter

The point metric cursor is a query-independent composition primitive for a
decoded Point column and one materialized Point row. It scans the bounded
source window `[first_row, first_row + row_count)` and emits
`(original_source_row, binary64_distance)` for rows satisfying
`distance <= radius`. It neither accepts nor records query identity and never
performs host geometry evaluation or refinement.

Matched output slots are claimed by a device-side atomic counter (warp-
aggregated for throughput), so **row order within an emitted page is
unspecified**: it varies with grid/warp scheduling and is not stable across
runs, even for identical input. `source_rows[k]` always identifies the
original input row for output slot `k`, and every source row that matched
appears exactly once; only the position is unordered. This matches
`cugeo/geometry/cuda/api.h`'s `cugeo_geometry_cuda_point_metric_cursor_info` documentation ("Pair
order within a page is unspecified; source row IDs retain identity"). Any
consumer requiring a specific row order (for example
`point_region_nearest`'s `validate_selection`, which rejects a non-strictly-
increasing `query_rows` sequence) must sort this cursor's output explicitly
before using it as another primitive's input; today no in-repo consumer
chains filter output directly into that primitive's query rows.

## Admitted semantic profile

The radius must be exact binary64 in `0 <= radius < FLT_MAX`; negative zero is
valid. This deliberately narrower profile lets selection share the established
DWithin point evaluator while preserving its unchanged `FLT_MAX` distance
sentinel: sentinel rows are not selected and have no published distance. A
negative radius, including negative infinity, reports
`CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS`. NaN, positive infinity, and finite values at or above
`FLT_MAX` report `CUGEO_GEOMETRY_CUDA_UNSUPPORTED`.

Strict SQL NULL has guard precedence. If the declared window has no present
pair, radius and CRS errors are suppressed and the cursor is immediately done.
Otherwise the order is negative radius, admitted-radius profile, CRS, typed
empty, and exact metric evaluation. NULL and empty rows are not emitted. The
metric is the Point/Point accumulator of `distance-pairs.md`: for finite
Points the explicitly rounded subtraction, multiplication, addition and
square-root sequence, taken on the differences scaled by `2^600` and scaled
back where the sum is below `DBL_MIN`, and `+0` for IEEE-equal Points; a
nonfinite coordinate leaves the `FLT_MAX` sentinel. The returned distance is the value
tested against the radius.

## Cursor and ownership contract

`cugeo_geometry_cuda_point_metric_cursor_create` retains the context and both geometry
handles. A successful `next(capacity)` scans no more than `capacity` source
rows, so output can never exceed the admitted capacity. An ACTIVE page may be
empty; only the cursor state denotes end of input. Allocation failure before a
scan is retryable at the same continuation. Failure or accepted cancellation
after submission makes the cursor terminal and publishes no partial page.

Pages are immutable `CUGEO_GEOMETRY_CUDA_RESULT_POINT_METRICS` results. Host export writes
parallel original-row-ID and distance arrays. The typed CUDA lease exposes the
same two device arrays with ordinary consumer-stream ordering. Results and
leases retain their storage and may outlive the cursor, input geometry handles,
and the caller's context handle.

Cursor telemetry contains only bounded execution facts: source window, page
capacities, row-state/evaluation/sentinel/match counts, and provider kernel
launches. It contains no SQL or query identity.

## Native composition seam

`cugeo-geometry-cudf` can pass decoded Point geometry handles directly, materialize a
one-row Point handle for the scalar, and drain pages into dataframe columns.
It should use the typed device lease for zero-copy composition, preserve row IDs
through its bounded TopK, retry only pre-scan `CUGEO_GEOMETRY_CUDA_CAPACITY`, and continue
until the cursor reports DONE even when an ACTIVE page has length zero.

After TopK, `cugeo_geometry_cuda_gather_point_coordinates_device` accepts the chosen original
row IDs as an immutable device span plus explicit producer stream. The blocking
call validates context/device ownership, mapped nonmanaged storage, exact byte
extent and alignment, then validates every row ID on the GPU before publishing
a result. Selection order and duplicate occurrences are preserved. Nonempty
Points copy exact X/Y bits; source NULL and typed-empty rows produce a null
coordinate pair with deterministic zero payload. Invalid IDs fail the whole
call, never publishing partial coordinates.

The `CUGEO_GEOMETRY_CUDA_RESULT_POINT_COORDINATES` host export and typed device lease expose
parallel X, Y, and byte-validity arrays. Gather results own their copied storage
and retain the context, so their leases may outlive the selected-row allocation,
geometry handle, and caller's context handle. This keeps coordinate materialization
proportional to final TopK cardinality rather than metric-match cardinality.

For WKB Point inputs, creation reads immutable source row states for the
complete NULL/radius/CRS preflight without normalizing coordinates. `next`
normalizes source windows of at most `point_tile` rows through the shared
operand owner, filling the requested page across windows. Only the current
normalized window is retained. Its coordinates and workspace depend on the
window size; original input storage and immutable output pages are charged
separately. Source IDs and the creation-time error precedence remain unchanged.
Metric totals accumulate on the device across normalization windows. Each
nonempty page reads its metric control packet once, after all its windows;
normalization retains its own evidence reads.
