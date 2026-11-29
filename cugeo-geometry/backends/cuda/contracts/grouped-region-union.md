<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Grouped region union

`cugeo_geometry_cuda_geometry_union_groups_device` answers PostGIS 3.6.4's
`ST_Union(geometry)` aggregate with GEOS 3.14.1 for each group of XY
Polygon/MultiPolygon members. The public header states the descriptor,
stream, ownership and refusal rules; this page states the results and the
passes that produce them.

## Results

Members arrive ordered by group. Device uint64 offsets have `groups + 1`
entries, start at zero, end at the member count and never decrease; a
repeated offset is a group with no member. Output row `g` is group `g`:

| Group's members | Output row |
| --- | --- |
| None, or all NULL | NULL |
| All EMPTY | EMPTY of the highest family among them: MultiPolygon over Polygon |
| One nonempty polygon: a Polygon, or the one nonempty part of a MultiPolygon, beside EMPTY or NULL members | That polygon as a Polygon, rings and vertices bit for bit, unchecked |
| Two or more nonempty polygons | Their union: a Polygon or MultiPolygon, clockwise shells, counterclockwise holes |

The lone-polygon row matches GEOS's cascaded union, which clones a lone
polygon and drops empty envelopes, so PostGIS returns it unchanged, an
invalid polygon included. A union row matches GEOS's as a region
([region-union.md](region-union.md#aggregate-union-regions)): parts and holes
may come in another order, and a ring may start elsewhere and add or drop
vertices collinear with GEOS's boundary. A
member whose rings overlap each other contributes the region of positive
winding depth, which PostGIS may answer otherwise or refuse.

A member that is not NULL and not an XY Polygon or MultiPolygon is
`CUGEO_GEOMETRY_CUDA_UNSUPPORTED` naming the lowest such row: points, lines and mixed
collections need a union engine for other families. Offsets outside their
domain are `CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR` naming the lowest position.

## Passes

1. `grouped_region_union::check` finds the lowest bad offset position and the
   lowest non-polygonal member row.
2. `lone_parts` counts each group's nonempty parts with one segmented reduce
   and marks the groups with exactly one.
3. `run` gives the engine every ring of a group's nonempty members except
   those of a lone group. Shell/hole role and stored orientation determine
   signed winding weights; the engine uses depths `[1, INT32_MAX]` without a
   binary operand depth mask. Under `Options::renode` every group is first
   united in binary64 (floating noder) with failing groups dropped; a group
   any of whose runs fails is then united again from its members alone, in
   the same levels, with every run of it snap-rounded on one grid: the unit
   of the largest |ordinate| of the group's nonempty members, the members
   its union reads (region-union.md, "Snap-rounding noder";
   `Options::snap_unit`), computed once for the group and given to each of
   its chunks. A NULL or EMPTY member's stored vertices do not change it; a
   NaN or infinite ordinate gives no grid, and the group fails as the
   floating noder fails it (`kNumericRange`). Every run of such a group rounds an input vertex to
   the same pixel centre, so an edge two chunks share stays shared at the
   next level and no sliver opens between them; snap rounding's guarantees
   hold for the whole group: each output vertex is a pixel centre of its
   grid (pixels 2^-46 to 2^-45 of the group's largest |ordinate|),
   features thinner than about a pixel collapse, and each run moves the
   boundary by at most about a pixel, so the answer lies within a pixel per
   run (at most 9) of the exact union. A group whose runs all node in
   binary64 keeps the floating answer. `Result.renoded` counts the groups
   united again; their failures, statuses and stop are those of the second
   union, under the caller's `on_failure`. Under `renode`, the sink's
   `row_areas` is not read.
   When every group has at most `kFanIn` (16) members, one engine run unites
   every group. One run holding all of a larger group's members would hold
   every crossing among them, up to the square of the member count. Instead
   one device pass sizes the groups over `kFanIn` members, and one host read
   returns their count, members and the rows every merge width leaves them.
   Only those groups' members are put in STR order of their box-centre sums
   (`segments::str_order`, the order of "Scalar cascades" below). Each level unites runs of at most the merge width of
   consecutive members, or results of the level below, of every such group
   in one engine run, until each has at most that many rows. The last run
   unites those rows with the other groups' members, which reach it
   unchanged, and writes the output. A run holds the crossings within its
   chunks of spatially near members, so device memory grows with the member
   count. The merge width starts at `kFanIn`; a run refused for device
   capacity (`CUGEO_GEOMETRY_CUDA_CAPACITY`) halves it, down to 2, and runs again once
   the workspace has freed the refused run's memory (`Workspace::drain`), and
   a refusal at width 2 fails the call. The result is the same region;
   vertices a level computes are noded again by the levels above it, as the
   reference's cascaded merges node them, and stay within the overlay
   tolerance. Every run reads a group's tolerance and decimal scale for each
   of its chunks. A failing chunk fails its group: the group's status is
   the least of its chunks' failures, and the runs after it see the group's
   rows as NULL. Under `kDropRows` the group's row is NULL and the other
   groups complete; under `kStop` the call stops before the last run, with
   the statuses of the checks up to the one it stopped at. The result names
   the least (stage, group, reason), and a resource limit names the chunk's
   group.
4. When a group is lone, `size_lone` and `place_lone` write the final column:
   each lone group's part copied from the members, every other row copied
   from the engine's output.
5. `type_empty` types each all-EMPTY group and reduces the family mask.

Output, ordering, numerics, row failures, ranges and configured noding/retry
follow [region-union.md](region-union.md). Scratch uses the caller's
Workspace and is released on return or exception. Stream-ordered release and
synchronous downloads follow `segments::Workspace`.

## Scalar cascades

`grouped_region_union::run_cascade` takes the same inputs and unions each
group as the reference's scalar unary union (GEOS 3.14.1) does, so its answers and errors follow the
reference's intermediate merges rather than one weighted dissolve.

- **Leaves.** A group's leaves are the nonempty polygons (parts whose shell
  holds a point) of its nonempty members, in member order and then part
  order.
- **Order.** Leaves are put in STR order with node capacity 10
  (`segments::str_order`). A leaf's keys are its shell box's `minX + maxX`
  and `minY + maxY` in binary64. Keys order by value: -0 equals +0, -Inf
  is least and +Inf greatest of the numbers, and every NaN key (from
  nonfinite coordinates), whatever its sign and payload, equals every other
  NaN key and sorts above +Inf. A group's `n` leaves are ordered by X; each
  consecutive run of `ceil(n / ceil(sqrt(ceil(n / 10))))` of them in that
  order is a slice, and the leaves are then ordered by slice, Y, X. Equal
  keys keep their leaf order, so the order depends only on the keys. Where
  keys differ, and in a sort of at most 16 leaves, this is the reference's
  order; a sort of more than 16 leaves with equal keys may order them
  otherwise ([region-union.md](region-union.md#weighted-mode-fidelity),
  STR ties).
- **Merges.** Leaves `[s, e)` of the order union as `[s, m)` and `[m, e)`
  with `m = floor((s + e) / 2)`; one leaf is its own result. Each merge is a
  paired union ([operand-side union](region-union.md#operand-side-union))
  with operand A the left half's result and operand B the right half's, so
  a merge's original frame and retries are those of its two operands, not
  of the group. An EMPTY result merges like any other.
- **Output.** Row `g` is NULL when the group has no present member, Polygon
  EMPTY when it has no leaf, its leaf bit for bit (a Polygon, collapsed or
  not) when it has one, and its root merge's result otherwise. The root
  merge's family counts its collapse lines as the reference's does, so a
  root with one part and a collapse line is a one-member MultiPolygon and a
  root of two or more lines alone is MultiPolygon EMPTY. The families of
  the merges below the root are not observable.
- **Failures.** A failed merge fails its group with that merge's RowStatus,
  written to the sink's statuses; the merges above it do not run.
  `OnFailure::kStop` publishes nothing once a level has a failed merge and
  names the least (stage, group, reason) of that level. `kDropRows`
  writes a failed group as NULL, completes the others and names the least
  (stage, group, reason) of all failures. Which failure a group reports
  among several follows from the execution order, which is not a contract.
- **Options.** Options apply to every merge except `on_failure`, which
  applies to groups as above, and `tolerance`, `decimal_scale` and
  `paired_precision`, which are not read. `exceeds_points` names a group
  with a merge over `max_points`; the call then publishes nothing. The
  cascade writes the output column and never reads `row_areas`.
- **Execution.** Ordering and the tree are planned on the device. Each
  level of every group's tree is one engine run; a level reads the results
  of the two levels below it, which are released once no later level reads
  them. A level's finished roots are copied into a column of their own,
  and the output is assembled from those columns and the leaves once, in
  group order. Besides the engine's own reads, the host reads one block of
  counts, totals and failure words per level, never geometry. The order is
  two stable device-wide radix sorts over every group at once. Beside the live results, the finished
  roots and the engine's own scratch, the plan holds a few words per leaf,
  per part and per group.

The cascade covers XY areal groups. Provider routing of the scalar unary
union (NULL and typed EMPTY rows, single-component copies, dimensions,
coordinate reference systems and nonfinite coordinates) belongs to the
caller.
