// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the device passes of cugeo_geometry_cuda_evaluate_region_pairs_device around the
// region-pair refinement: each pair's NULL, EMPTY and SRID classification,
// the per-tile count and compaction of the pairs to refine and the scatter
// of their answers.
// Does not own: the refinement or its topology (region_pair_cursor.h) or
// the call's validation and sequencing (providers/region_pairs.cpp).

#include "region_pair_cursor.h"

#include <cstddef>
#include <cstdint>

// Device control block of one call.
struct cugeo_geometry_cuda_region_pairs_control {
    // The earliest evaluated pair with unequal labels; all ones when none.
    unsigned long long first_mixed;
    // The count of the last compaction, which its tile count already holds.
    uint64_t selected;
};

// The pairs of a call: pair i reads row left_rows[i] of `left` and row
// right_rows[i] of `right` (views of indexes over every row of their
// geometries, so a source row is a view row; each entry is in range or
// UINT64_MAX).
struct cugeo_geometry_cuda_region_pairs_maps {
    const uint8_t* left_states;
    const uint8_t* right_states;
    const uint64_t* left_rows;
    const uint64_t* right_rows;
    const int32_t* left_srid;
    const int32_t* right_srid;
    int32_t left_uniform, right_uniform;
    uint32_t operation;
};

extern "C" int cugeo_geometry_cuda_cpp_region_pairs_ready();
// Classifies all `count` pairs: writes values[i] = 0 and validity[i], 0
// when an entry is UINT64_MAX or a row is NULL; sets control->first_mixed
// to the earliest evaluated pair with unequal labels; writes to tile_counts[t] the
// number of pairs of [t * tile, min((t + 1) * tile, count)) whose rows are
// both NONEMPTY. `work` counts each launch the runtime accepted and each CUB
// call that succeeded. A null scratch queries its size in *scratch_bytes and
// runs and counts nothing.
extern "C" int cugeo_geometry_cuda_cpp_region_pairs_classify(cugeo_geometry_cuda_region_pairs_maps maps, uint64_t count,
                                               uint64_t tile, uint8_t* values, uint8_t* validity,
                                               uint64_t* tile_counts,
                                               cugeo_geometry_cuda_region_pairs_control* control, void* scratch,
                                               size_t* scratch_bytes, cugeo_geometry_cuda_region_pair_work* work,
                                               void* stream);
// Writes the pair numbers of [first, first + count) whose rows are both
// NONEMPTY, ascending, to positions and their count to control->selected.
// `work` counts the selection when it succeeded. A null scratch queries its
// size in *scratch_bytes and runs and counts nothing; control may then be
// null.
extern "C" int cugeo_geometry_cuda_cpp_region_pairs_select(cugeo_geometry_cuda_region_pairs_maps maps, uint64_t first,
                                             uint64_t count, uint64_t* positions,
                                             cugeo_geometry_cuda_region_pairs_control* control, void* scratch,
                                             size_t* scratch_bytes, cugeo_geometry_cuda_region_pair_work* work,
                                             void* stream);
// The refinement candidate {left_rows[p], right_rows[p]} of each of `count`
// pair numbers p in positions; `work` counts its launch once accepted.
extern "C" int cugeo_geometry_cuda_cpp_region_pairs_candidates(cugeo_geometry_cuda_region_pairs_maps maps,
                                                 const uint64_t* positions, uint64_t count,
                                                 cugeo_geometry_cuda_region_pair_candidate* candidates,
                                                 cugeo_geometry_cuda_region_pair_work* work, void* stream);
// values[positions[i]] = flags[i] for each of `count` refined pairs; `work`
// counts its launch once accepted.
extern "C" int cugeo_geometry_cuda_cpp_region_pairs_scatter(const uint64_t* positions, const uint8_t* flags,
                                              uint64_t count, uint8_t* values,
                                              cugeo_geometry_cuda_region_pair_work* work, void* stream);
