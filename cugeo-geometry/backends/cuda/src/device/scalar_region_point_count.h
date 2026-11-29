// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "../runtime/runtime.h"

#include "../geometry/zones_view.h"

#include <cstdint>

// Device control block for one fused scalar-region Point count. Every field is
// written by device code; the provider reads it only after stream completion.
struct cugeo_geometry_cuda_scalar_region_point_count_control {
    // Exact TRUE predicate results over the requested Point range.
    unsigned long long matches;
    // Points whose strict/CRS/typed-empty guard admitted exact evaluation.
    unsigned long long evaluated;
    // Evaluated points that also passed the operation-specific coarse box.
    unsigned long long refinements;
    // Smallest original Point row whose guard reported a CRS mismatch, or
    // UINT64_MAX when no present pair crosses SRIDs.
    unsigned long long crs_error_row;
    // Selected region row vertex count (exact-path selection telemetry).
    unsigned long long region_vertices;
    // 1 when the warp-cooperative edge loop evaluated candidates.
    uint32_t warp_cooperative;
    // DWithin: 1 when a present Point/region pair met a negative radius.
    uint32_t negative_radius;
    // Topology: 1 when the orientation filter left some Point of the current
    // window undecided; that window's resolve launch then decides it.
    uint32_t undecided;
    // DWithin: smallest original Point row whose traversal met a malformed
    // ring extent, or UINT64_MAX.
    unsigned long long malformed_row;
};

// Internal device primitive. Evaluates one Point/Region topology predicate, or
// DWithin (operation CUGEO_GEOMETRY_CUDA_DWITHIN with `radius`; `radius_valid` 0 is a SQL
// NULL radius), for every Point row in [first_point, first_point+point_count)
// against the single region row `region_row`, then reduces TRUE results to
// one global count. DWithin follows the pairs classifier (proximity profile);
// operand_order does not change its value. max_blocks caps the Point grid
// (0 = the production cap); tests use it to run fewer lanes than Points.
//
// scratch must hold cugeo_geometry_cuda_cpp_scalar_region_point_count_scratch_bytes(operation,
// n) bytes of device memory, n at least point_count. values/validity (both or
// neither) receive one byte per Point offset: validity 0 for strict NULL, else
// the predicate value. The initialize resets the control on the first window;
// later windows accumulate into it. The launch is asynchronous on `stream`;
// the caller reads control only after stream completion.
// Readiness of the kernels `operation` launches (bounds + its evaluator):
// 0, or a CUDA error / cudaErrorInvalidConfiguration if one uses local memory.
extern "C" int cugeo_geometry_cuda_cpp_scalar_region_point_count_ready(uint32_t operation);
extern "C" uint64_t cugeo_geometry_cuda_cpp_scalar_region_point_count_scratch_bytes(uint32_t operation,
                                                                       uint64_t point_count);
extern "C" int cugeo_geometry_cuda_cpp_scalar_region_point_count_launch(
    const cugeo_geometry_cuda_rt_points* points,
    const cugeo_geometry_cuda::geometry::ZonesView* regions,
    uint64_t region_row,
    uint64_t first_point,
    uint64_t point_count,
    uint32_t operation,
    uint32_t operand_order,
    double radius,
    uint32_t radius_valid,
    uint32_t max_blocks,
    uint32_t initialize,
    void* scratch,
    cugeo_geometry_cuda_scalar_region_point_count_control* control,
    uint8_t* values,
    uint8_t* validity,
    void* stream);
// Kernel launches issued by one launch call (telemetry).
extern "C" uint64_t cugeo_geometry_cuda_cpp_scalar_region_point_count_launches(uint32_t operation,
                                                                  uint64_t point_count);
