// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the route pass and the leaf view of unary_union_routes.h.
// Does not own: what the routes feed (the cascade and the gather).

#include "unary_union_routes.h"

#include "cugeo/geometry/cuda/api.h"

#include <cub/device/device_for.cuh>
#include <cuda/atomic>

namespace cugeo_geometry_cuda::unary_union {
namespace {

__device__ void lower(uint64_t* word, uint64_t row) {
    cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(*word).fetch_min(
        row, cuda::std::memory_order_relaxed);
}

// Part p is a leaf: its shell ring has a vertex (the cascade's IsLeaf, on a
// NONEMPTY row).
__device__ bool leaf(const Rows& in, uint64_t p) {
    const uint64_t shell = in.part_rings[p];
    return in.part_rings[p + 1] != shell &&
           in.ring_coordinates[shell + 1] != in.ring_coordinates[shell];
}

struct Route {
    Rows in;
    Routes out;
    Control* control;
    __device__ void operator()(uint64_t row) const {
        out.gather_rows[row] = kNullRow;
        out.gather_sources[row] = kInput;
        if (in.selected && !in.selected[row]) return;
        const uint64_t slot = in.map.slot(row);
        const uint8_t state = in.states[slot];
        if (state == CUGEO_GEOMETRY_CUDA_NULL) return;
        const bool areal = in.families && (in.families[slot] == 3 || in.families[slot] == 6);
        if (!areal || in.dimensions[slot] != CUGEO_GEOMETRY_CUDA_XY) {
            lower(&control->unsupported, row);
            return;
        }
        out.gather_rows[row] = slot;
        if (state != CUGEO_GEOMETRY_CUDA_NONEMPTY) return;
        uint64_t only = kNullRow, leaves = 0;
        for (uint64_t p = in.row_parts[slot]; p < in.row_parts[slot + 1] && leaves < 2; ++p)
            if (leaf(in, p)) only = p, ++leaves;
        if (leaves == 1) {
            out.gather_rows[row] = only;
            out.gather_sources[row] = kLeaf;
            lower(&control->leaf, row);
            return;
        }
        out.gather_sources[row] = kUnion;
        out.members[slot] = CUGEO_GEOMETRY_CUDA_NONEMPTY;
        lower(&control->unioned, row);
    }
};

struct Identity {
    uint64_t* offsets;
    __device__ void operator()(uint64_t i) const { offsets[i] = i; }
};

struct LeafRows {
    uint64_t parts;
    uint64_t* row_parts;
    uint8_t *states, *families, *dimensions;
    __device__ void operator()(uint64_t p) const {
        row_parts[p] = p;
        if (p == parts) return;
        states[p] = CUGEO_GEOMETRY_CUDA_NONEMPTY;
        families[p] = 3;
        dimensions[p] = CUGEO_GEOMETRY_CUDA_XY;
    }
};

}  // namespace

int route(const Rows& rows, const Routes& routes, Control* control, cudaStream_t stream,
          uint64_t* launches) {
    if (auto s = cudaMemsetAsync(control, 0xff, sizeof(Control), stream)) return int(s);
    if (auto s = cudaMemsetAsync(routes.members, CUGEO_GEOMETRY_CUDA_NULL, rows.storage_rows, stream))
        return int(s);
    ++*launches;
    if (auto s = cub::DeviceFor::Bulk(int64_t(rows.storage_rows + 1), Identity{routes.offsets},
                                      stream))
        return int(s);
    if (!rows.rows) return int(cudaSuccess);
    ++*launches;
    return int(cub::DeviceFor::Bulk(int64_t(rows.rows), Route{rows, routes, control}, stream));
}

int leaf_view(uint64_t parts, uint64_t* row_parts, uint8_t* states, uint8_t* families,
              uint8_t* dimensions, cudaStream_t stream, uint64_t* launches) {
    ++*launches;
    return int(cub::DeviceFor::Bulk(int64_t(parts + 1),
                                    LeafRows{parts, row_parts, states, families, dimensions},
                                    stream));
}

}  // namespace cugeo_geometry_cuda::unary_union
