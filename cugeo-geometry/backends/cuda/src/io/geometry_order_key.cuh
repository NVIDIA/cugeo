// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "../geometry/hilbert_code.h"
#include "../geometry/serialized_box.cuh"
#include "geometry_export.h"
#include "cugeo/geometry/cuda/api.h"

#include <cfloat>
#include <cstdint>

namespace cugeo_geometry_cuda_order_key {

// [class][hash][Z/M] before the body.
constexpr uint64_t kPrefixBytes = 10;

__device__ __forceinline__ unsigned ordinates(unsigned dimension) {
    return dimension == CUGEO_GEOMETRY_CUDA_XY ? 2u : dimension == CUGEO_GEOMETRY_CUDA_XYZM ? 4u : 3u;
}

// Body bytes of one present row, or 0 after recording a failure.
__device__ __forceinline__ uint64_t body_size(const cugeo_geometry_cuda_cpp_export_geometry& g, uint64_t row,
                                              uint64_t* failure) {
    const unsigned dimension = g.dimensions[row];
    const uint64_t cb = 8ull * ordinates(dimension);
    const bool empty = g.states[row] == CUGEO_GEOMETRY_CUDA_EMPTY;
    if (g.kind == CUGEO_GEOMETRY_CUDA_POINT) return 8 + (empty ? 0 : cb);
    const uint64_t p0 = g.row_parts[row], p1 = g.row_parts[row + 1];
    const uint64_t r0 = g.part_rings[p0], r1 = g.part_rings[p1];
    const uint64_t nv = g.ring_coordinates[r1] - g.ring_coordinates[r0];
    const uint64_t np = p1 - p0, nr = r1 - r0;
    constexpr uint64_t kU32 = 0xffffffffull;
    if (np > kU32 || nr > kU32 || nv > kU32) {
        // Counts are u32; the total vertices bound every ring's count.
        atomicMax(reinterpret_cast<unsigned long long*>(failure),
                  static_cast<unsigned long long>(~((row << 8) | CUGEO_GEOMETRY_CUDA_CPP_EXPORT_WKB_COUNT)));
        return 0;
    }
    switch (g.families[row]) {
    case 1: return 8 + (r0 == r1 ? 0 : cb);
    case 2: return 8 + nv * cb;
    case 3: return 8 + 4 * nr + (nr % 2 ? 4 : 0) + nv * cb;
    case 4:
    case 5: return 8 + 8 * np + nv * cb;
    case 6: {
        uint64_t bytes = 8 + nv * cb;
        for (uint64_t p = p0; p < p1; ++p) {
            const uint64_t rings = g.part_rings[p + 1] - g.part_rings[p];
            bytes += 8 + 4 * rings + (rings % 2 ? 4 : 0);
        }
        return bytes;
    }
    default:
        atomicMax(reinterpret_cast<unsigned long long*>(failure),
                  static_cast<unsigned long long>(~((row << 8) | CUGEO_GEOMETRY_CUDA_CPP_EXPORT_FAMILY)));
        return 0;
    }
}

// Separate binary64 rounding before binary32 conversion preserves SQL
// geometry-comparison hashes and ties; contraction changes the key.
__device__ __forceinline__ uint64_t sortable_hash(double xmin, double ymin, double xmax, double ymax,
                                                  int32_t srid) {
    const double x0 = cugeo_geometry_cuda::geometry::float_down(xmin), x1 = cugeo_geometry_cuda::geometry::float_up(xmax);
    const double y0 = cugeo_geometry_cuda::geometry::float_down(ymin), y1 = cugeo_geometry_cuda::geometry::float_up(ymax);
    float x = __double2float_rn(__ddiv_rn(__dadd_rn(x1, x0), 2.0));
    float y = __double2float_rn(__ddiv_rn(__dadd_rn(y1, y0), 2.0));
    if (srid == 3857 || srid == 3395) {
        x = __double2float_rn(__dadd_rn(1.5, __ddiv_rn(double(x), 67108864.0)));
        y = __double2float_rn(__dadd_rn(1.5, __ddiv_rn(double(y), 67108864.0)));
    } else if (srid == 4326) {
        x = __double2float_rn(__dadd_rn(1.5, __ddiv_rn(double(x), 512.0)));
        y = __double2float_rn(__dadd_rn(1.5, __ddiv_rn(double(y), 256.0)));
    }
    return cugeo_geometry_cuda::geometry::hilbert_code::encode(__float_as_uint(y), __float_as_uint(x), 32);
}

}  // namespace cugeo_geometry_cuda_order_key
