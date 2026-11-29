// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#include "geometry_order_key.cuh"

#include <cuda_runtime.h>

namespace {
using Geometry = cugeo_geometry_cuda_cpp_export_geometry;
using namespace cugeo_geometry_cuda_order_key;
constexpr unsigned kBlock = 256;

inline unsigned blocks(uint64_t n) {
    return static_cast<unsigned>((n + kBlock - 1) / kBlock > 65535 ? 65535 : (n + kBlock - 1) / kBlock);
}
__device__ __forceinline__ void put_u32(uint8_t* out, uint64_t& pos, uint32_t value) {
    memcpy(out + pos, &value, 4); pos += 4;
}
__device__ __forceinline__ void put_f64(uint8_t* out, uint64_t& pos, double value) {
    memcpy(out + pos, &value, 8); pos += 8;
}
// Output ordinate k of a vertex (x, y, then z and/or m) in the four-slot layout.
__device__ __forceinline__ unsigned slot_of(unsigned dimension, unsigned k) {
    return dimension == CUGEO_GEOMETRY_CUDA_XYM && k == 2 ? 3u : k;
}

struct Box {
    double xmin, ymin, xmax, ymax;
};

// To preserve signed-zero hashes, ties take the later vertex within a part
// but the earlier part across parts. fmin/fmax would change those zero signs.
__device__ Box region_box(const Geometry& g, uint64_t row) {
    Box box{};
    bool first = true;
    const uint64_t p0 = g.row_parts[row], p1 = g.row_parts[row + 1];
    const unsigned family = g.families[row];
    const bool shells = family == 3 || family == 6;
    for (uint64_t p = p0; p < p1; ++p) {
        const uint64_t r0 = g.part_rings[p], r1 = shells && g.part_rings[p + 1] > r0 ? r0 + 1
                                                                                      : g.part_rings[p + 1];
        const uint64_t v0 = g.ring_coordinates[r0], v1 = g.ring_coordinates[r1];
        if (v0 == v1) continue;  // a ringless part has no box
        const double* c = g.coordinates + 4 * v0;
        Box part{c[0], c[1], c[0], c[1]};
        for (uint64_t v = v0 + 1; v < v1; ++v) {
            c = g.coordinates + 4 * v;
            part.xmin = part.xmin < c[0] ? part.xmin : c[0];
            part.xmax = part.xmax > c[0] ? part.xmax : c[0];
            part.ymin = part.ymin < c[1] ? part.ymin : c[1];
            part.ymax = part.ymax > c[1] ? part.ymax : c[1];
        }
        if (first) {
            box = part;
            first = false;
            continue;
        }
        if (part.xmin < box.xmin) box.xmin = part.xmin;
        if (part.ymin < box.ymin) box.ymin = part.ymin;
        if (part.xmax > box.xmax) box.xmax = part.xmax;
        if (part.ymax > box.ymax) box.ymax = part.ymax;
    }
    return box;
}

// Each row: its offset, then (non-NULL) the key prefix and body headers;
// region vertices are left to the vertex pass through ring_bytes.
__global__ void order_key_rows_kernel(const Geometry g, uint64_t first, uint64_t count, int32_t srid,
                                      uint32_t offset_width, const cugeo_geometry_cuda_cpp_export_plan* plan,
                                      const uint64_t* sizes, void* offsets, uint8_t* out, uint64_t* ring_bytes) {
    const uint64_t rings_begin = plan->rings_begin;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(blockDim.x) * gridDim.x) {
        const uint64_t row = first + i;
        uint64_t pos = sizes[i];
        if (offset_width == 8) static_cast<int64_t*>(offsets)[i] = int64_t(pos);
        else static_cast<int32_t*>(offsets)[i] = int32_t(pos);
        const unsigned state = g.states[row];
        if (state == CUGEO_GEOMETRY_CUDA_NULL) continue;
        if (g.row_srid) srid=g.row_srid[row];
        const bool nonempty = state == CUGEO_GEOMETRY_CUDA_NONEMPTY;
        const unsigned dimension = g.dimensions[row], nd = ordinates(dimension);
        const uint64_t cb = 8ull * nd, tag = dimension;
        uint64_t hash = 0;
        if (nonempty) {
            if (g.kind == CUGEO_GEOMETRY_CUDA_POINT) {
                const double* c = g.coordinates + 4 * row;
                hash = sortable_hash(c[0], c[1], c[0], c[1], srid);
            } else {
                const auto box = region_box(g, row);
                hash = sortable_hash(box.xmin, box.ymin, box.xmax, box.ymax, srid);
            }
        }
        out[pos++] = nonempty ? 1 : 0;
        for (int shift = 56; shift >= 0; shift -= 8) out[pos++] = uint8_t(hash >> shift);
        const bool z = dimension == CUGEO_GEOMETRY_CUDA_XYZ || dimension == CUGEO_GEOMETRY_CUDA_XYZM;
        const bool m = dimension == CUGEO_GEOMETRY_CUDA_XYM || dimension == CUGEO_GEOMETRY_CUDA_XYZM;
        out[pos++] = uint8_t((z ? 2 : 0) | (m ? 1 : 0));
        if (g.kind == CUGEO_GEOMETRY_CUDA_POINT) {
            put_u32(out, pos, 1);
            put_u32(out, pos, nonempty ? 1 : 0);
            if (nonempty) {
                const double* c = g.coordinates + 4 * row;
                for (unsigned k = 0; k < nd; ++k) put_f64(out, pos, c[slot_of(dimension, k)]);
            }
            continue;
        }
        const uint64_t p0 = g.row_parts[row], p1 = g.row_parts[row + 1];
        const uint64_t r0 = g.part_rings[p0], r1 = g.part_rings[p1];
        const unsigned family = g.families[row];
        // A Polygon's ring counts (padded to 8 bytes), then each ring's
        // vertices.
        auto polygon = [&](uint64_t first_ring, uint64_t end_ring) {
            put_u32(out, pos, 3);
            put_u32(out, pos, uint32_t(end_ring - first_ring));
            for (uint64_t r = first_ring; r < end_ring; ++r)
                put_u32(out, pos, uint32_t(g.ring_coordinates[r + 1] - g.ring_coordinates[r]));
            if ((end_ring - first_ring) % 2) put_u32(out, pos, 0);
            for (uint64_t r = first_ring; r < end_ring; ++r) {
                ring_bytes[r - rings_begin] = (pos << 2) | tag;
                pos += (g.ring_coordinates[r + 1] - g.ring_coordinates[r]) * cb;
            }
        };
        switch (family) {
        case 1:
            put_u32(out, pos, 1);
            put_u32(out, pos, r0 == r1 ? 0 : 1);
            if (r0 != r1) ring_bytes[r0 - rings_begin] = (pos << 2) | tag;
            break;
        case 2:
            put_u32(out, pos, 2);
            put_u32(out, pos, uint32_t(g.ring_coordinates[r1] - g.ring_coordinates[r0]));
            if (r0 != r1) ring_bytes[r0 - rings_begin] = (pos << 2) | tag;
            break;
        case 3:
            polygon(r0, r1);
            break;
        case 4:
        case 5:
            // A ringless part is an EMPTY member: a Point or LineString of
            // count 0, as PostGIS's serialized form stores it.
            put_u32(out, pos, family);
            put_u32(out, pos, uint32_t(p1 - p0));
            for (uint64_t p = p0; p < p1; ++p) {
                const uint64_t r = g.part_rings[p];
                const uint64_t n = r == g.part_rings[p + 1] ? 0 : g.ring_coordinates[r + 1] - g.ring_coordinates[r];
                put_u32(out, pos, family - 3);
                put_u32(out, pos, uint32_t(family == 4 ? (n ? 1 : 0) : n));
                if (n) ring_bytes[r - rings_begin] = (pos << 2) | tag;
                pos += n * cb;
            }
            break;
        case 6:
            put_u32(out, pos, 6);
            put_u32(out, pos, uint32_t(p1 - p0));
            for (uint64_t p = p0; p < p1; ++p) polygon(g.part_rings[p], g.part_rings[p + 1]);
            break;
        default: break;  // rejected by the plan
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        if (offset_width == 8) static_cast<int64_t*>(offsets)[count] = int64_t(sizes[count]);
        else static_cast<int32_t*>(offsets)[count] = int32_t(sizes[count]);
    }
}

}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_export_order_key_write(const cugeo_geometry_cuda_cpp_export_geometry* geometry, uint64_t first,
                                                uint64_t count, int32_t srid, uint32_t offset_width,
                                                const cugeo_geometry_cuda_cpp_export_plan* plan, uint64_t vertex_bound,
                                                const uint64_t* sizes,
                                                void* offsets, uint8_t* payload, uint64_t* ring_bytes,
                                                void* stream, uint64_t* launches) {
    if (!geometry || !plan || (offset_width != 4 && offset_width != 8)) return cudaErrorInvalidValue;
    order_key_rows_kernel<<<count ? blocks(count) : 1, kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        *geometry, first, count, srid, offset_width, plan, sizes, offsets, payload, ring_bytes);
    if (launches) ++*launches;
    if (const auto launch = cudaGetLastError()) return launch;
    return cugeo_geometry_cuda_cpp_export_ring_vertices(geometry, plan, vertex_bound, ring_bytes, payload, nullptr, 0, stream,
                                          launches);
}
