// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdint.h>

struct cugeo_geometry_cuda_region_selection_control {
    uint64_t invalid_selection_position;
};

/* Stream-ordered: clears the extent-row mask to 0 and its validity to 1,
 * resets control, then sets mask[rows[i]] = 1 for every in-range i and records
 * the smallest out-of-range selection position in control (UINT64_MAX when
 * every row is in range). Returns a cudaError_t value. */
extern "C" int cugeo_geometry_cuda_cpp_region_selection(
    const uint64_t* rows, uint64_t count, uint64_t extent, uint8_t* mask,
    uint8_t* validity, cugeo_geometry_cuda_region_selection_control* control, void* stream);
