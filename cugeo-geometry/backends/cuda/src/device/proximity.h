// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "../runtime/runtime.h"
#include "../fragments/pair_domain.h"
#include <stdint.h>

// Private device-only threshold view. Mode0 is scalar, mode1 is per-pair.
// Arrays and index maps address this tile (slot i); output/error row is base+i.
// Geometry/output allocations, pointer extents, stream binding and lifetime are
// admitted by the provider. Invalid threshold payload bytes are never read.
// Source geometry has validated monotone row/part/ring offsets, finite XY and
// closed rings of at least four coordinates. Empty components are allowed;
// empty rings are malformed, and the stepper checks their extent before reads.
struct cugeo_geometry_cuda_proximity_threshold {
    const double* values;
    const uint8_t* validity;
    double scalar;
    uint32_t mode;
    uint8_t scalar_valid;
    uint8_t reserved[3];
};
struct cugeo_geometry_cuda_proximity_control {
    uint64_t bad_input_row,radius_error_row,crs_error_row;
    // Candidates passed pair guards with two nonempty operands; matches are
    // completed TRUE pairs. Pending is set while any admitted pair owes work.
    uint64_t candidates,matches;
    int32_t pending,reserved;
};

// Point/Point needs no resumable scratch: the caller bounds its row tile.
// Point/Region scratch is n*state_bytes, with at most work transitions per lane
// per step call. Control counters are bounded by n; caller combines tile totals.
// Each launch runs at most grid_blocks blocks of 128 lanes, in
// [1, cugeo_geometry_cuda_proximity_grid_blocks], and its lanes stride over the tile; the
// provider passes cugeo_geometry_cuda_proximity_grid_blocks. Another grid_blocks returns
// cudaErrorInvalidValue before any work.
constexpr uint32_t cugeo_geometry_cuda_proximity_grid_blocks=65535;
extern "C" uint64_t cugeo_geometry_cuda_cpp_proximity_state_bytes();
extern "C" int cugeo_geometry_cuda_cpp_proximity_ready();
extern "C" int cugeo_geometry_cuda_cpp_proximity_points(const cugeo_geometry_cuda_rt_points*,const cugeo_geometry_cuda_rt_points*,const cugeo_geometry_cuda_pair_domain*,
    const cugeo_geometry_cuda_proximity_threshold*,uint64_t base,uint64_t n,uint8_t*,uint8_t*,cugeo_geometry_cuda_proximity_control*,uint32_t grid_blocks,void* stream);
extern "C" int cugeo_geometry_cuda_cpp_proximity_regions_start(const cugeo_geometry_cuda_rt_points*,const cugeo_geometry_cuda_rt_zones*,const cugeo_geometry_cuda_pair_domain*,
    const cugeo_geometry_cuda_proximity_threshold*,uint64_t base,uint64_t n,void* states,uint8_t*,uint8_t*,cugeo_geometry_cuda_proximity_control*,uint32_t grid_blocks,void* stream);
extern "C" int cugeo_geometry_cuda_cpp_proximity_regions_step(const cugeo_geometry_cuda_rt_points*,const cugeo_geometry_cuda_rt_zones*,uint64_t base,uint64_t n,
    uint64_t work,void* states,uint8_t*,cugeo_geometry_cuda_proximity_control*,uint32_t grid_blocks,void* stream);
