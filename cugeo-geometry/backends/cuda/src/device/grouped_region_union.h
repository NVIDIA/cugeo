// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "region_union.h"
#include "../geometry/geometry_column.h"

namespace cugeo_geometry_cuda::grouped_region_union {

// Unions validated XY Polygon/MultiPolygon members in contiguous group order.
// Device offsets[0..groups] cover all member rows, with repeats for empty
// groups. Inputs are ready on workspace.stream and live throughout the call.
// Output row g is group g: no present member gives NULL; if present members
// collectively have no area it gives Polygon EMPTY, otherwise their union.
// Ordering, numerics, statuses and options follow region_union::run; scratch
// is released through the workspace on every exit, output belongs to sink.
// With `lone` (lone_parts()), a group that has a lone part gets no curves:
// its row is EMPTY until place_lone() writes the part.
// A group of at most kFanIn members is united in one engine run with the
// others. The members of each group over kFanIn are put in STR order of
// their box centres and united in levels, kFanIn consecutive members or
// results at a time, until it has at most kFanIn rows; the last run unites
// those rows with the other groups' members. Device memory grows with the
// members rather than with the crossings of all of a group's members at
// once; the output is the same region, its computed vertices noded level by
// level. kFanIn is the merge width a run starts with: a run refused for
// device capacity (workspace.exhausted()) halves it, down to 2, and runs
// again once workspace.drain() has freed the refused run's memory; the call
// fails when a width of 2 is refused. Per-group options (tolerance,
// decimal_scale, snap_unit) apply to each of the group's chunks. Under
// options.renode the groups are united in binary64 dropping failing groups,
// then each failing group alone again with every run snap-rounded on the
// grid of its nonempty members' largest |ordinate| (snap_unit); renoded counts those
// groups and the sink's row_areas is not read. A failing
// chunk fails its group, whose RowStatus is the least of its chunks'
// failures: under kDropRows its row is NULL and the others complete; under
// kStop the call stops before the last run. Result names the least (stage,
// group, reason); exceeds_points names the chunk's group. Host reads: one
// before the levels, one after them when a level failed, a drain per retry,
// and those of each engine run.
constexpr uint64_t kFanIn = 16;
region_union::Result run(const geometry::GeometryColumn& members,
                         const uint64_t* offsets, uint64_t groups,
                         region_union::Workspace& workspace, region_union::OutputSink& sink,
                         const region_union::Options& options = {},
                         const uint64_t* lone = nullptr);

// The membership checks of a caller whose input is not validated, queued on
// workspace.stream before run(): control[0] receives the lowest position p
// in [0, groups] whose offset leaves the domain (offsets[0] != 0,
// offsets[p] < offsets[p - 1] or offsets[groups] != members.rows), control[1]
// the lowest member row that is neither NULL nor an XY Polygon or
// MultiPolygon; UINT64_MAX when there is none. control is two device words.
int check(const geometry::GeometryColumn& members, const uint64_t* offsets, uint64_t groups,
          uint64_t* control, region_union::Workspace& workspace);

// All-EMPTY groups take the highest present family (MultiPolygon over
// Polygon). Every output row's CUGEO_GEOMETRY_CUDA_FAMILY_* bit is ORed into *family_mask,
// and that of every row whose output state is not NULL into *present_mask;
// the caller clears both before the atomic OR updates. Device spans remain
// live until workspace.stream completes.
int type_empty(const geometry::GeometryColumn& members, const uint64_t* offsets,
               uint64_t groups, const uint8_t* states, uint8_t* families,
               uint32_t* family_mask, uint32_t* present_mask,
               region_union::Workspace& workspace);

// ST_Union returns a lone nonempty Polygon verbatim. lone[g] is its part
// index, or UINT64_MAX; the caller clears *count before submission.
int lone_parts(const geometry::GeometryColumn& members, const uint64_t* offsets,
               uint64_t groups, uint64_t* lone, uint64_t* count,
               region_union::Workspace& workspace);

// The column of run()'s output `united` with each lone group's row replaced
// by its part: bases holds 3 * (groups + 1) words, each group's first part,
// ring and vertex in it (the last of each, the totals). Queued on
// workspace.stream.
int size_lone(const geometry::GeometryColumn& members, const geometry::GeometryColumn& united,
              const uint64_t* lone, uint64_t groups, uint64_t* bases,
              region_union::Workspace& workspace);

// Writes that column into out, sized by size_lone()'s totals: a lone group
// as a nonempty XY Polygon of its part's rings and vertices bit for bit,
// every other row as united holds it. Queued on workspace.stream.
int place_lone(const geometry::GeometryColumn& members, const geometry::GeometryColumn& united,
               const uint64_t* lone, uint64_t groups, const uint64_t* bases,
               const region_union::Totals& totals, const region_union::Output& out,
               region_union::Workspace& workspace);

// Unions each group's polygons as a binary cascade of paired merges
// (contracts/grouped-region-union.md, scalar cascades): the nonempty polygons
// of its nonempty members, in member and part order, are put in STR order of
// their shell boxes' centre sums (segments/str_order.cuh), and each merge
// unions the outputs of its two halves through the paired engine. Output row g
// is group g: NULL without a present member, Polygon EMPTY without a nonempty
// polygon, the polygon itself (bit for bit, a Polygon) for one, else the
// cascade's root, whose family counts the root union's collapse lines
// (contracts/region-union.md, operand-side union). Options apply to every
// merge except on_failure, which applies to groups: a failed merge fails its
// group with the merge's RowStatus, written to the sink's statuses (kStop: no
// output, Result names the least (stage, group, reason) found; kDropRows: the
// group is NULL). tolerance, decimal_scale and paired_precision are not read.
// exceeds_points names the group whose merge exceeds max_points; the call then
// has no output. The sink's row_areas is not read. Inputs are ready on
// workspace.stream and live throughout the call; scratch is released through
// the workspace on every exit.
region_union::Result run_cascade(const geometry::GeometryColumn& members,
                                 const uint64_t* offsets, uint64_t groups,
                                 region_union::Workspace& workspace,
                                 region_union::OutputSink& sink,
                                 const region_union::Options& options = {});

}  // namespace cugeo_geometry_cuda::grouped_region_union
