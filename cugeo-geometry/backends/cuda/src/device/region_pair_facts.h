// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "region_pair_cursor.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

// The box facts of region-pair rows: over the counted rows, the bounds of
// their prepared boxes (+inf, +inf, -inf, -inf with none), how many there
// are, and how many of their boxes reach the binary32 clamp
// (geometry/box_gap.cuh). Index preparation reduces them; candidate selection
// reads them.
struct cugeo_geometry_cuda_region_pair_box_facts {
    double xmin, ymin, xmax, ymax;
    uint64_t rows;
    uint64_t clamped;
};

// One reduction over rows [first, first + count) of `view` into *facts
// (device), counting each NONEMPTY row with a present box. Each field is a
// minimum, a maximum or a count, so equal rows reduce to facts of equal value
// whatever the reduction's order (a zero bound may come out as either zero). A null scratch queries its size for `count` rows; a
// smaller count may need more. Returns CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR for an invalid
// argument, else the CUDA status as an int.
extern "C" int cugeo_geometry_cuda_cpp_region_pair_box_facts(const cugeo_geometry_cuda_prepared_view* view, uint64_t first,
                                               uint64_t count, cugeo_geometry_cuda_region_pair_box_facts* facts,
                                               void* scratch, size_t* scratch_bytes, void* stream);

namespace cugeo_geometry_cuda::region_pair {
// The same reduction for arguments that pass the entry's checks; returns
// the CUDA status alone.
cudaError_t box_facts(const cugeo_geometry_cuda_prepared_view& view, uint64_t first, uint64_t count,
                      cugeo_geometry_cuda_region_pair_box_facts* facts, void* scratch, size_t& scratch_bytes,
                      cudaStream_t stream);
}  // namespace cugeo_geometry_cuda::region_pair
