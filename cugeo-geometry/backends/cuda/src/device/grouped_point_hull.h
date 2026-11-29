// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "../runtime/runtime.h"


#include <stdint.h>

struct cugeo_geometry_cuda_grouped_point_hull_control {
    uint64_t invalid_offset_position;
    uint64_t invalid_row_position;
    /* The first membership position of a NONEMPTY Point with NaN or infinite
     * X or Y; UINT64_MAX when none or when an offset or row is invalid. */
    uint64_t nonfinite_position;
    /* Distinct rows the vertex selection marked. */
    uint64_t selected_count;
    /* The most members of a group whose offsets are valid. */
    uint64_t longest_group;
    /* PER_VALUE input with valid offsets and rows: nonzero when a group's
     * present members carry two labels, then that group's least and greatest
     * label. */
    uint32_t mixed_srid, reserved;
    int32_t left_srid, right_srid;
};

/* Launch accounting for one stage.  kernel_launches counts direct custom
 * launches; primitive_calls counts CUB calls, whose own internal launches are
 * not counted, matching the cugeo_geometry_cuda_stats contract. */
struct cugeo_geometry_cuda_grouped_point_hull_telemetry {
    uint64_t kernel_launches;
    uint64_t primitive_calls;
    uint64_t primitive_scratch_bytes;
};

/* Workspace slices.  sorted_rows/alternate_rows are the row-ID ping-pong for
 * the segmented sort; keys is the 2*member_count key ping-pong.  The key span
 * is dead once sorting completes: the generic path's per-group chains
 * (hull_rows, 2 per member) alias it, hull_rows_offset equals keys_offset.
 * With chunk nonzero the parallel path (segments/convex_hulls.h) writes the
 * candidates' X and Y there instead, runs its scratch in the sort scratch
 * span, then the hulls' points (one per ring slot), and extends the
 * workspace with the ring (member_count + group_count slots), the per-group
 * hull counts, candidate ends and first present members; longest bounds a
 * group's members.  The sort scratch span is sized
 * to the larger of the two requirements.  generic() is the layout without
 * the parallel path. */
struct cugeo_geometry_cuda_grouped_point_hull_workspace_layout {
    uint64_t sorted_rows_offset;
    uint64_t alternate_rows_offset;
    uint64_t keys_offset;
    uint64_t hull_rows_offset;
    uint64_t sort_scratch_offset;
    uint64_t sort_scratch_bytes;
    uint64_t chunk;
    uint64_t longest;
    uint64_t hull_scratch_bytes;
    uint64_t ring_offset;
    uint64_t hulls_offset;
    uint64_t candidate_ends_offset;
    uint64_t first_present_offset;
    uint64_t generic_bytes;
    uint64_t generic_scratch_bytes;
    uint64_t bytes;

    cugeo_geometry_cuda_grouped_point_hull_workspace_layout generic() const {
        auto result = *this;
        result.chunk = 0;
        result.bytes = generic_bytes;
        result.sort_scratch_bytes = generic_scratch_bytes;
        return result;
    }
};

extern "C" int cugeo_geometry_cuda_cpp_grouped_point_hull_ready();
extern "C" int cugeo_geometry_cuda_cpp_grouped_point_hull_preflight(
    const cugeo_geometry_cuda_rt_points* points, const uint64_t* point_rows,
    uint64_t member_count, const uint64_t* group_offsets,
    uint64_t group_count, cugeo_geometry_cuda_grouped_point_hull_control* control,
    cugeo_geometry_cuda_grouped_point_hull_telemetry* telemetry, void* stream);
/* Returned by cugeo_geometry_cuda_cpp_grouped_point_hull_workspace_layout when a count or
 * byte total exceeds what the layout can address; never a cudaError_t. */
#define CUGEO_GEOMETRY_CUDA_CPP_HULL_LAYOUT_OVERFLOW (-1)
/* Workspace layout of a nonempty grouped input whose largest group has
 * `longest` members: the parallel path with chunks of `chunk` members
 * (segments::hull_chunk) when a group spans more than one chunk and the
 * layout can address it, else (or with chunk zero) the generic one. Returns 0, the
 * overflow status above, cudaErrorInvalidValue for a null argument, or the
 * cudaError_t of a scratch size or device query.  For uint64_t offsets
 * cub::DeviceSegmentedSort sizes each segment as an int64_t offset
 * difference; only its sub-warp path, which takes segments of at most one
 * small tile, uses a 32-bit size.  Member and group counts are bounded only
 * by INT64_MAX and the workspace byte arithmetic. */
extern "C" int cugeo_geometry_cuda_cpp_grouped_point_hull_workspace_layout(
    uint64_t member_count, uint64_t group_count,
    const uint64_t* group_offsets, uint64_t longest, uint64_t chunk,
    cugeo_geometry_cuda_grouped_point_hull_workspace_layout* layout);
extern "C" int cugeo_geometry_cuda_cpp_grouped_point_hull_execute(
    const cugeo_geometry_cuda_rt_points* points, const uint64_t* point_rows,
    uint64_t member_count, const uint64_t* group_offsets,
    uint64_t group_count, double* areas, uint8_t* validity,
    void* workspace, uint64_t workspace_bytes,
    const cugeo_geometry_cuda_grouped_point_hull_workspace_layout* layout,
    cugeo_geometry_cuda_grouped_point_hull_control* control,
    cugeo_geometry_cuda_grouped_point_hull_telemetry* telemetry, void* stream);
/* Marks selected[row] = 1 for every Point row the grouped hull area depends
 * on (the vertex selection; cuda_interop.h) and counts the distinct marked
 * rows in control->selected_count. selected spans the physical operand rows. */
extern "C" int cugeo_geometry_cuda_cpp_grouped_point_hull_select_execute(
    const cugeo_geometry_cuda_rt_points* points, const uint64_t* point_rows,
    uint64_t member_count, const uint64_t* group_offsets,
    uint64_t group_count, uint32_t* selected, void* workspace,
    uint64_t workspace_bytes,
    const cugeo_geometry_cuda_grouped_point_hull_workspace_layout* layout,
    cugeo_geometry_cuda_grouped_point_hull_control* control,
    cugeo_geometry_cuda_grouped_point_hull_telemetry* telemetry, void* stream);
/* Projects marked physical rows through optional sorted source keys, writing
 * original IDs in ascending order to output and their count to
 * output_count (device).  A null scratch only sizes *scratch_bytes. */
extern "C" int cugeo_geometry_cuda_cpp_grouped_point_hull_select_compact(
    const uint32_t* selected, uint64_t rows, const uint64_t* keys, uint64_t* output,
    uint64_t* output_count, void* scratch, size_t* scratch_bytes,
    void* stream);
