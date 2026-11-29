<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Prepared Point-to-Region classification

`cugeo_geometry_cuda_classify_prepared_point_regions_device` is a standalone cugeo-geometry-cuda
composition primitive. For every Point of a declared SQL-left interval it
publishes the exact number of prepared Region rows whose topology predicate is
TRUE and every such Region row. It does not materialize pair pages, interpret
keys, or name any query; a consumer composes per-row relational logic (for
example key-inequality pair counts over two classifications of the same rows)
from the device result.

## Domain

`cugeo_geometry_cuda_cuda_point_region_classification_desc` embeds the ordinary
`cugeo_geometry_cuda_prepared_request` in `CUGEO_GEOMETRY_CUDA_POINT_REGION` orientation with
`CUGEO_GEOMETRY_CUDA_COUNT_ROWS` metadata and an inactive radius. Topology operations
Intersects through CoveredBy are admitted; DWithin is `CUGEO_GEOMETRY_CUDA_UNSUPPORTED`.
The Point interval may be empty or sliced; the Region domain is the complete
prepared index. The outer request binds the exact immutable Point identity and
the embedded request binds the prepared Region identity and key version. The
existing prepared semantic preflight (CRS, NULL, empty and operation ordering)
runs before evaluation. Region domains above `UINT32_MAX` rows are
`CUGEO_GEOMETRY_CUDA_CAPACITY` (per-Point counts are 32-bit and bounded by the domain).

Semantics are the prepared traversal's: `point_region_traversal_step` with the
fixed edge ranges or optional part Y directory, and `geometry::point_region_step`
as the only exact ring/part transition. NULL/EMPTY Points and NULL/EMPTY Regions
never match. Every physical prepared Region row is a distinct occurrence:
duplicate geometry, overlapping or nested Regions, and equal or NULL keys never
collapse matches.

## Result

`CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_CLASSIFICATIONS` is read through
`cugeo_geometry_cuda_result_borrow_point_region_classifications_device`:

- `match_counts[i]`, `first_regions[i]` for Point `first_point + i`. The first
  region is the source Region row (selected-index lineage applied) of one TRUE
  Region, `UINT64_MAX` when the count is zero, and the only match when the count
  is one.
- `multi_points` lists, in ascending order, every Point offset whose count
  exceeds one; its Region rows are
  `multi_regions[multi_offsets[j], multi_offsets[j + 1])`, unordered. Every
  multi-match Point is listed exactly once and each list has exactly
  `match_counts` entries.

## Execution

Pass one runs persistent warps sized by the kernel's resident occupancy (the
configured tile is the floor and the capacity fallback). A warp claims a group
of at most 32 Points with one relaxed `fetch_add` below the group count. A lane
owns one Point of the group from claim to completion, so per-Point words are
written without atomics. Launches use the dense reducer's work quantum and
adaptive host progress reads. Collectives run only at warp-uniform publication
points over the full 32-lane tile; divergent traversal uses per-thread atomics
only.

A CUB reduction then proves the published match total and sizes the expansion.
CUB `DeviceSelect::If` compacts multi-match Points and CUB `DeviceScan` sizes
their slots. A slot range takes the Point's first region and its further
matches, which pass one appended as (Point, Region) extras; a CUB radix sort by
Point brings each Point's extras together, so the expansion does not traverse
again. The extras hold one per Point at first, raised to the largest ratio an
earlier classification against the same index needed. When pass one appends
more, it is rerun once with the exact capacity; when that does not fit, the
multi-match Points are re-traversed in pages whose extras fit, and each page is
assembled from its own extras. A device check requires every slot range to be
filled exactly; count saturation, slot overflow or incomplete passes are
`CUGEO_GEOMETRY_CUDA_DEVICE_ERROR`, and a telemetry wrap is `CUGEO_GEOMETRY_CUDA_CAPACITY`.

Telemetry reuses `cugeo_geometry_cuda_point_region_reduction_telemetry`: `accumulator_count`
is zero, `point_tiles` counts passes, `admitted_point_tile_rows` is the lane
count, and candidate, refinement and `exact_match_pairs` totals (and the
matching `cugeo_geometry_cuda_stats` pair fields) are pass one's distinct pairs. Edge
visits/skips and `aggregate_updates` are pass one's too (of its rerun, when it
reran).

WKB Points are decoded, ordered and walked one window at a time, as the
[reduction](prepared-point-region-reduction.md#bounded-execution-cancellation-and-ownership)
sizes its windows; a domain whose window holds it is one pass.

Warps walk Point groups in a spatial (Morton) order. In the whole-domain
order, NULL and EMPTY Points sort after every present Point, and the first of
them begins a group. The order records the number of present Points on the
device, and a warp tests a lane's presence by its position rather than by
reading the Point's state. The row-page orders and the unordered pass read
each Point's state.

While a warp walks a group, and while at least as many groups remain unclaimed
as there are warps in the pass (the warps claiming groups), it claims the next
group. It loads that group's
span, order entries (and, without the present count, Point states) and
coordinates, one dependent load per traversal step. The work quantum can park
a warp holding a group and a claimed next group; the warp resumes both in the
next launch. A pass completes when no warp holds either.

When the device budget cannot hold the whole domain's sort storage, the domain is ordered in row pages
whose sort storage fits and only the final layout (8 bytes per Point) is kept;
`point_order_pages` reports the page count. When that paged order does not fit
(the final layout, or a page beside it), the extras are freed and pass one
walks the domain page by page. Each page is ordered alone in the largest page
sort storage that fits, from half the domain down to 32,768 rows (or half the
domain, when smaller), and is walked by a pass of its own (`point_tiles` counts
them) over the whole domain. The completed Points, the totals and the extras
carry on the device from page to page, so the further matches of every page
are kept in one list, sized to the room the page leaves. When that list
overflows, the page passes are not rerun: the multi-match Points are
re-traversed in pages. When not even a floor-size page fits, the pass runs
unordered and `point_order_declines` is one. Results are identical in every
case; only the traversal cost differs.

Launches per progress read double from one up to 64, once across all of the
page passes. A page's first read comes after no more launches than its rows
take when every warp completes a full group per launch (rows over lanes,
rounded up). A page can complete before that batch ends, leaving its last
launches empty, and on a page whose groups take longer the cap brings the
first read earlier than the doubling would; later reads follow the doubling.
Each page ends in a completion read before the next
page is sorted into the same storage, so the page passes read progress at most
once per page, once per 64 launches and six more times while the launches per
read double. The pages of the paged multi-match reassembly share one such
ramp, capped alike.
`continuation_launches` counts step launches across all passes, and
`maximum_continuation_rounds` is the most progress reads any one pass took.

Both prepared traversal branches (fixed edge ranges and the part Y directory)
are exercised by `sdk_point_region_classification`.

Nonclaims: no job/submit variant, no host copy export, no DWithin, no
qualification evidence beyond the focused SDK and cugeo-geometry-cudf tests.
