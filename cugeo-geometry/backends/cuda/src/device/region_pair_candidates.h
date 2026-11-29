// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "region_pair_cursor.h"

#include "../index/candidate_index.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

// The present boxes of a right index: how many reach the binary32 clamp,
// which bound nothing under ST_DWithin (geometry/box_gap.cuh), their largest
// coordinate magnitude, their largest side (width or height, rounded up), and
// the bounds of their min corners as order-preserving keys, the two least
// complemented (corner_bounds decodes them).
struct cugeo_geometry_cuda_region_pair_candidate_extent {
    uint64_t clamped;
    double magnitude;
    double side;
    uint64_t corners[4];
};

// The bounds of the present boxes' min corners; meaningless without a
// present box.
inline cugeo_geometry_cuda::index::CandidateBox corner_bounds(const cugeo_geometry_cuda_region_pair_candidate_extent& extent) {
    double out[4];
    for (int i = 0; i < 4; ++i) {
        const uint64_t key = i < 2 ? ~extent.corners[i] : extent.corners[i];
        const uint64_t bits = key >> 63 ? key & ~(uint64_t{1} << 63) : ~key;
        std::memcpy(out + i, &bits, sizeof(bits));
    }
    return {out[0], out[1], out[2], out[3]};
}

// The right index as candidate build boxes: each present row box widened to
// binary64, every other row the canonical empty box; non-null `states` takes
// CUGEO_GEOMETRY_CUDA_NONEMPTY for a present row and CUGEO_GEOMETRY_CUDA_EMPTY for every other. *extent
// (device) receives the present boxes' extent.
extern "C" int cugeo_geometry_cuda_cpp_region_pair_candidate_bounds(const cugeo_geometry_cuda_prepared_view* right,
                                                      cugeo_geometry_cuda::index::CandidateBox* boxes,
                                                      uint8_t* states,
                                                      cugeo_geometry_cuda_region_pair_candidate_extent* extent,
                                                      void* stream);
// One finite query box per left row [first, first + count): it meets the box
// of every right row the row's box reaches (region_pair_reach.cuh) and,
// for a row no pass pairs (cugeo_geometry_cuda_region_pair_control::skipped_left_rows), no
// box. Its min sides then extend by `widen`, so that it holds the min corner
// of every right box of side at most `widen` it meets. Under ST_DWithin the
// right index must hold no clamped box and no coordinate beyond
// `right_magnitude` in magnitude. Zeroes offsets[0..count].
extern "C" int cugeo_geometry_cuda_cpp_region_pair_candidate_queries(
    const cugeo_geometry_cuda_prepared_view* left, uint64_t first, uint64_t count, uint32_t key_relation,
    cugeo_geometry_cuda_region_pair_predicate predicate, double right_magnitude, double widen,
    cugeo_geometry_cuda::index::CandidateBox* boxes, uint64_t* offsets, void* stream);
// Screens one page of `count` overlay candidates, (queries[i], rows[i]) pairing
// left row first + base + queries[i] with right row rows[i], by the reach and
// candidate tests the BVH traversal applies at its leaves. Non-null `counts`
// takes one increment per admitted pair at counts[queries[i]]; non-null
// `flags` one flag per pair, and control the batch telemetry, with the
// inactive left rows of domain rows [skip_begin, skip_end).
extern "C" int cugeo_geometry_cuda_cpp_region_pair_candidate_screen(
    const cugeo_geometry_cuda_prepared_view* left, const cugeo_geometry_cuda_region_pair_topology* left_topology,
    const cugeo_geometry_cuda_prepared_view* right, const cugeo_geometry_cuda_region_pair_topology* right_topology,
    uint64_t first, uint64_t base, uint32_t key_relation, cugeo_geometry_cuda_region_pair_predicate predicate,
    const uint64_t* queries, const uint64_t* rows, uint64_t count, uint64_t skip_begin,
    uint64_t skip_end, uint64_t* counts, uint8_t* flags, cugeo_geometry_cuda_region_pair_control* control,
    void* stream);
// Appends the flagged pairs of a screened page, in page order and as
// index-local rows, to the `planned` candidates of the batch at
// control->batch_written[from], and writes the advanced offset to
// control->batch_written[from ^ 1]. Successive nonempty pages of a batch
// alternate `from`, starting at 0. A null scratch queries its size for
// `count` pairs. Placing a pair past `planned` records
// CUGEO_GEOMETRY_CUDA_REGION_PAIR_CANDIDATE_MISMATCH and writes nothing.
extern "C" int cugeo_geometry_cuda_cpp_region_pair_candidate_select(const uint64_t* queries, const uint64_t* rows,
                                                      const uint8_t* flags, uint64_t count,
                                                      uint64_t left_base,
                                                      cugeo_geometry_cuda_region_pair_candidate* candidates,
                                                      uint64_t planned, unsigned from,
                                                      cugeo_geometry_cuda_region_pair_control* control,
                                                      void* scratch, size_t* scratch_bytes,
                                                      void* stream);
// Ends a batch fill whose offset is in control->batch_written[last]: records
// CUGEO_GEOMETRY_CUDA_REGION_PAIR_CANDIDATE_MISMATCH unless it placed exactly `planned`
// pairs, and resets control->batch_written[0].
extern "C" int cugeo_geometry_cuda_cpp_region_pair_candidate_filled(cugeo_geometry_cuda_region_pair_control* control,
                                                      uint64_t planned, unsigned last,
                                                      void* stream);
