// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the range pass over device pair row maps, run before a tiled
// evaluation reads them, so a map entry outside its geometry fails the call
// before any evaluation error.
// Does not own: the range rule (device/pair_rows.cuh) or the error
// (providers/pair_rows.hpp).

#include <stdint.h>

// One side of the pairs: `rows` holds a row of a geometry of `extent` rows
// per pair.
struct cugeo_geometry_cuda_cpp_pair_rows {
    const uint64_t* rows;
    uint64_t extent;
};

extern "C" int cugeo_geometry_cuda_cpp_pair_rows_ready();
// Writes to *key the minimum pair_rows::bad_key over the `count` pairs (all
// ones when every entry is in range), ordered on `stream`.
extern "C" int cugeo_geometry_cuda_cpp_pair_rows_check(cugeo_geometry_cuda_cpp_pair_rows left, cugeo_geometry_cuda_cpp_pair_rows right,
                                         uint64_t count, unsigned long long* key, void* stream);
