<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Keyless Point x Point DWithin join

`cugeo_geometry_cuda_point_grid_*` and `cugeo_geometry_cuda_point_dwithin_join_cursor_*` in
`include/cugeo/geometry/cuda/api.h` implement a reusable grid and bounded join cursor.
The implementation is unqualified. `tests/sdk/point_dwithin_join.cpp`
(`sdk_point_dwithin_join`) checks the public interface.

## Semantics

The join of a grid window G = `[first_row, first_row+row_count)` of one Point
geometry and a probe window P of any Point geometry of the same context
publishes every (SQL-left, SQL-right) pair of original row IDs whose
`ST_DWithin(left, right, radius)` is TRUE exactly once, and no other pair.
Pair order, within and across pages, is unspecified. A self join passes one
geometry for both windows.

Each pair is decided exactly as `cugeo_geometry_cuda_evaluate_dwithin_pairs` decides it
(`contracts/proximity-semantics.md`), over the Cartesian product of G and P:

- A NULL Point, or a NULL radius, makes the pair NULL: no row, no error.
- When at least one pair has two non-NULL Points (typed EMPTY included) and
  the radius is not NULL, cursor creation fails: a radius below zero
  (negative zero is not) with `CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS` and message
  `Tolerance cannot be less than zero\n`; otherwise differing SRIDs with
  `CUGEO_GEOMETRY_CUDA_CRS_MISMATCH`, message
  `LWGEOM_dwithin: Operation on mixed SRID geometries (Point, L) != (Point, R)`
  in SQL operand order. Both checks precede typed-empty handling and NaN.
- An EMPTY Point matches nothing.
- Otherwise the pair matches when `radius >= best`, `best` being the
  Point/Point accumulator of `distance-pairs.md`: for finite Points the
  binary64 `sqrt(dx*dx + dy*dy)` with each operation separately rounded,
  taken on the differences scaled by `2^600` and scaled back where the sum is
  below `DBL_MIN`, and `+0` for equal Points, replacing the initial `FLT_MAX`
  sentinel only when strictly below it; a nonfinite coordinate leaves the
  sentinel. The boundary is inclusive. A NaN radius matches nothing; a radius
  at or above `FLT_MAX` (+infinity included) matches every pair of nonempty
  Points, including pairs whose distance overflows. Below `FLT_MAX`, a Point
  with a nonfinite coordinate never matches (Point uploads and decodes admit
  one, as the reference does; the grid excludes it), as in
  `cugeo_geometry_cuda_evaluate_dwithin_pairs`.
- Against PostGIS 3.6.4 the answers are equal except for distinct Points
  whose squared distance underflows (closer than about `1.5e-162`): PostGIS
  matches them at any radius, and this join only at a radius at or above
  their distance.

## Grid

`cugeo_geometry_cuda_point_grid_prepare` scans the window (largest finite |x|,|y|, non-NULL
and candidate counts), chooses a mode, and keeps only candidate Points:

- mode 0 (none): NULL, NaN or negative radius, or no candidate Point. The
  grid still records the non-NULL count and SRID for the cursor's guards.
- mode 1 (cells): radius in `[0, FLT_MAX)`. Cell size
  `c = max(radius * (1 + 2^-10), span * 2^-30, 2^-499)`, so grid cell
  coordinates `floor(v / c)` stay within `2^30` of the origin.
  Keys pack the two offset 32-bit cell coordinates (x high); one CUB radix
  sort orders (key, row), and the grid retains sorted keys, rows and X/Y
  (32 bytes per candidate Point).
- mode 2 (all): radius at or above `FLT_MAX`; every nonempty Point is a
  candidate and every candidate pair matches.

Completeness: a match has exact coordinate differences of at most
`sqrt(radius^2 + 2^-1072) * (1 + 2^-50)`, below `c * (1 - 2^-11)` (a squared
distance below `DBL_MIN` is measured on scaled differences, so the measure
stays within rounding of the gap; the `2^-499` floor keeps a subnormal radius,
whose `1 + 2^-10` margin rounds away, below `c`); the rounding of
`v / c` for |v / c| near `2^30` is below `2^-22` cells, so the two Points'
cell coordinates differ by at most one on each axis. A probe Point beyond the
grid's span clamps monotonically to a border cell (no grid Point lies within
one cell of it). Each probe therefore reads three key runs (the 3x3 cell
neighbourhood, one run per cell column) and evaluates the exact predicate on
every candidate in them.

## Cursor and paging

`cugeo_geometry_cuda_point_dwithin_join_cursor_create` applies the guards (one scan of the
probe window, only when the grid has a non-NULL Point and the radius is not
NULL), then sizes a probe tile (up to 2^20 probes, also capped at `point_tile`
for WKB probes, halved while its scratch does not fit the device budget).
`next(capacity)`:

1. counts each tile probe's exact matches (the first from its saved candidate
   position), scans the counts (CUB exclusive sum, in place) and finds the
   longest probe prefix whose pairs fit the room left in the page;
2. emits that prefix (each probe writes its matches at its scanned offset);
3. when a probe's matches exceed the room, one block emits its next matches
   in candidate order until the page is full and saves the candidate position
   after the last one written, so a probe with any number of matches spans
   pages with linear total work;
4. adapts the next tile to about twice the probes that fit, so the counting
   work a page discards stays bounded by the page.

Memory: the grid is 32 bytes per candidate Point; a cursor holds 8 bytes per
tile probe plus CUB scan scratch and its current normalized WKB window;
a page holds 16 bytes per pair. Cursor workspace depends on the tile size,
and page storage on the page capacity, rather than the full probe interval
or total pair count.

For WKB probes, creation reads immutable source row states for the complete
NULL/radius/CRS preflight without normalizing coordinates. `next` normalizes
at most `point_tile` probe rows per step through the shared operand owner.
Only the current normalized window is retained until all its probes finish,
including when a page ends partway through one probe. Replacing the window
retires its work and preserves original probe IDs and the saved candidate position.
Each normalization window completes its metadata read and stream retirement,
so a page spanning windows has several such completion points. Original
input storage, the grid and immutable output pages are charged separately.

Lifecycle follows `cugeo_geometry_cuda_point_metric_cursor`: serialized `next`, an ACTIVE
page may be short or empty, DONE returns an empty result, cancellation is
checked between passes and prevents publication, a failure after work starts
is terminal. A CAPACITY failure allocating the page or loading its first
window before join work starts leaves the cursor active at the same logical
position for retry. Pages, grids and cursors may outlive each other and the context
handle. `candidate_pairs` counts exact evaluations, including re-evaluation
of a tile's probes on a later page.

## Limits

No performance qualification is claimed. Skewed data whose Points crowd cells
much smaller than `span * 2^-30` (a radius far below the coordinate
resolution of the window) degrades to many candidates per probe; results stay
exact. Per-pair radii are unsupported.
