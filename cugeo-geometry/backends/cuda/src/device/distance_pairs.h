// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "../runtime/runtime.h"
#include "../io/wkb_states.h"



#include <stdint.h>

// One operand as the pass reads it: encoded WKB, packed zones, or packed Points.
// `rows` is null when every pair reads `row`.
struct cugeo_geometry_cuda_cpp_distance_operand {
    cugeo_geometry_cuda_rt_points points;
    cugeo_geometry_cuda_rt_zones zones;
    cugeo_geometry_cuda_cpp_wkb_view encoded;
    uint32_t region;
    uint32_t reserved;
    uint64_t extent;  // rows of the geometry
    const uint64_t* rows;
    uint64_t row;
};

// Written by the pass, read back once; every field is a minimum, all ones for
// none. bad_key is the minimum pair_rows::bad_key (device/pair_rows.cuh) over
// the pairs; first_mixed is the earliest present pair (two non-NULL
// operands and a non-NULL radius) without a negative planar radius whose SRID
// labels differ, or any such pair under presence_only; first_negative the earliest present pair
// whose planar DWithin radius is negative; first_evaluation_failure is the earliest
// demanded ring-membership evaluation whose endpoints fail IEEE XY closure,
// left unset when the pass marks each failing pair in `raised` instead;
// first_unsupported is the earliest demanded nonfinite or unnormalized
// geography Point pair; first_refinement retains the earliest unresolved
// mathematical geography threshold comparison for stronger evaluation;
// first_bad_mode is the earliest pair whose per-pair mode byte is not 0, 1 or
// 2. valid_pairs is not a minimum: it counts the pairs written valid and
// starts at 0.
struct cugeo_geometry_cuda_cpp_distance_control {
    unsigned long long bad_key;
    unsigned long long first_negative;
    unsigned long long first_mixed;
    unsigned long long first_evaluation_failure;
    unsigned long long first_unsupported;
    unsigned long long first_refinement;
    unsigned long long first_antipodal;
    unsigned long long first_bad_mode;
    unsigned long long valid_pairs;
};

// The DWithin radius of every pair: `radii[i]` when set, else `value`; a pair
// whose `valid[i]` is 0 has a NULL radius.
struct cugeo_geometry_cuda_cpp_distance_radius {
    double value;
    const double* radii;
    const uint8_t* valid;
};

enum {
    CUGEO_GEOMETRY_CUDA_CPP_DISTANCE_MEASURE = 1,  // values: double distances
    CUGEO_GEOMETRY_CUDA_CPP_DISTANCE_DWITHIN = 2   // values: uint8 Booleans
};

extern "C" int cugeo_geometry_cuda_cpp_distance_pairs_ready();
extern "C" int cugeo_geometry_cuda_cpp_distance_control_init(cugeo_geometry_cuda_cpp_distance_control*, void* stream);
// presence_only: an error (differing SRIDs) is pending for any present pair;
// the pass validates the maps, records present pairs and writes every pair NULL
// without evaluating it. A pair with a negative radius is likewise recorded
// and left NULL.
// `raised`, when set, receives one byte per pair: 1 where its evaluation
// failed (the pair is NULL), else 0.
// `modes`, when set (distance_mode CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_PER_PAIR), holds each
// pair's WGS84 mode; a 0 byte makes the pair absent, like a NULL operand.
extern "C" int cugeo_geometry_cuda_cpp_distance_pairs(cugeo_geometry_cuda_cpp_distance_operand left,
                                        cugeo_geometry_cuda_cpp_distance_operand right, uint64_t count,
                                        uint32_t mode, uint32_t distance_mode, const uint8_t* modes,
                                        bool presence_only, bool geography_shapes,
                                        cugeo_geometry_cuda_cpp_distance_radius radius, void* values,
                                        uint8_t* valid, uint8_t* raised,
                                        cugeo_geometry_cuda_cpp_distance_control* control, void* stream);
