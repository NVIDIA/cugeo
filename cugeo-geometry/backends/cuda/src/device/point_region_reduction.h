// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "../runtime/runtime.h"

#include "../fragments/point_region_group.h"
#include "../fragments/query.h"
#include "../fragments/prepared_view.h"
#include "cugeo/geometry/cuda/cuda_interop.h"

#include <cstdint>

struct cugeo_geometry_cuda_point_region_accumulator_device {
    uint32_t kind;
    uint32_t validity_encoding;
    const int64_t* values;
    const uint8_t* validity;
    uint64_t validity_bit_offset;
};

struct cugeo_geometry_cuda_point_region_sum_bound {
    uint64_t positive;
    uint64_t negative_magnitude;
    uint64_t overflow;
};

struct cugeo_geometry_cuda_point_region_reduction_control {
    cugeo_geometry_cuda_query_control traversal;  // output_count counts completed Points
    uint64_t aggregate_updates;
    uint64_t next;  // persistent-lane claim counter over the Point domain
    int32_t fault;  // a lane stalled although the sink never defers
    int32_t reserved;
};

extern "C" int cugeo_geometry_cuda_cpp_point_region_reduction_ready();
extern "C" int cugeo_geometry_cuda_cpp_point_region_sum_bound_scratch(
    uint64_t count, void* stream, uint64_t* scratch_bytes);
extern "C" int cugeo_geometry_cuda_cpp_point_region_sum_bound_reduce(
    const int64_t* values, const uint8_t* validity,
    uint32_t validity_encoding, uint64_t validity_bit_offset,
    uint64_t first, uint64_t count, cugeo_geometry_cuda_point_region_sum_bound* output,
    void* scratch, uint64_t scratch_bytes, void* stream);
extern "C" int cugeo_geometry_cuda_cpp_point_region_reduction_initialize(
    const cugeo_geometry_cuda_prepared_view*, const cugeo_geometry_cuda_point_region_accumulator_device*,
    uint64_t accumulator_count, uint64_t region_count,
    uint64_t* region_rows, int64_t* values, uint64_t* valid_counts,
    uint8_t* validity, cugeo_geometry_cuda_point_region_reduction_control*, void* stream);
// Persistent reduction over the whole prepared Point domain: the resident
// lane capacity of the step kernels for `operation`, lane parking, and one
// bounded step. DWithin with `proximity_groups` (requires proximity flags)
// and the topology predicates run warp-cooperative Point groups laid out by
// `groups` (null: 32 consecutive entries in identity order); DWithin without
// it runs one lane per Point. Park and step take the same `proximity_groups`.
extern "C" int cugeo_geometry_cuda_cpp_point_region_reduction_resident_lanes(
    uint32_t operation, uint64_t* lanes);
// One wave (SMs x resident blocks x block size) of the step kernel step()
// launches for `operation` and `proximity_groups`, the residency variant on
// the current device included. Zero, or the CUDA error of its query.
extern "C" int cugeo_geometry_cuda_cpp_point_region_reduction_wave(uint32_t operation,
                                                     bool proximity_groups,
                                                     uint64_t* lanes);
// For tests of resident_lanes: the step kernels it sizes from, as host handles
// for the CUDA occupancy API at `threads` per block. `proximity_groups` is the
// residency variant step() launches on the current device. Zero, or the CUDA
// error of that variant's choice.
struct cugeo_geometry_cuda_point_region_reduction_step_kernels {
    const void* proximity_groups;
    const void* proximity_lanes;
    const void* groups;
    unsigned threads;
};
extern "C" int cugeo_geometry_cuda_cpp_point_region_reduction_step_kernels(
    cugeo_geometry_cuda_point_region_reduction_step_kernels* out);
extern "C" int cugeo_geometry_cuda_cpp_point_region_reduction_park(uint32_t operation,
                                                     bool proximity_groups,
                                                     void* states,
                                                     uint64_t lanes,
                                                     void* stream);
extern "C" int cugeo_geometry_cuda_cpp_point_region_reduction_step(
    const cugeo_geometry_cuda_rt_points*, const cugeo_geometry_cuda_prepared_view*, const cugeo_geometry_cuda_query_domain*,
    uint32_t operation, bool proximity_groups, double radius,
    const uint8_t* proximity_flags,
    const cugeo_geometry_cuda_point_region_accumulator_device*, uint64_t accumulator_count,
    uint64_t lanes, uint64_t work, void* states,
    const cugeo_geometry_cuda::fragments::PointRegionGroups* groups, int64_t* values,
    uint64_t* valid_counts,
    cugeo_geometry_cuda_point_region_reduction_control*, void* stream);
// Continuation bytes for `lanes` lanes of `operation`'s step kernels; for
// DWithin, enough for either traversal.
extern "C" uint64_t cugeo_geometry_cuda_cpp_point_region_reduction_state_bytes(
    uint32_t operation, uint64_t lanes);
extern "C" int cugeo_geometry_cuda_cpp_point_region_reduction_finalize(
    const cugeo_geometry_cuda_point_region_accumulator_device*, uint64_t accumulator_count,
    uint64_t region_count, int64_t* values, const uint64_t* valid_counts,
    uint8_t* validity, void* stream);
