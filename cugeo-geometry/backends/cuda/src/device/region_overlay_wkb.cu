// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the region overlay's WKB output (region_overlay.h wkb_sizes and
// wkb_write): each row's ISO WKB from the assembled region column and its
// lower parts, a warp per row. A row's bytes are its root header (with a
// member count for a container), its region parts, then its lower parts;
// every offset comes from the row's part, ring and vertex offsets, so the
// lanes write independently. A present Point leaf of NaN X and Y is claimed
// in nan_points.
// Does not own: the assembled column (region_overlay_assemble.cu), the lower
// parts (region_overlay_lower.cu) or allocation and validation
// (providers/geometry_overlay.cpp).
#include "region_overlay.h"

#include "segments/primitives.cuh"
#include "cugeo/geometry/cuda/api.h"

namespace cugeo_geometry_cuda::overlay {
namespace {

using segments::grid;
using segments::kThreads;
using segments::last_at_most;
using segments::thread_count;
using segments::thread_index;

// Little-endian ISO WKB, byte-packed (the device is little-endian).
__device__ void put_u32(uint8_t* out, uint64_t& pos, uint32_t value) {
    memcpy(out + pos, &value, 4);
    pos += 4;
}
__device__ void put_f64(uint8_t* out, uint64_t& pos, double value) {
    memcpy(out + pos, &value, 8);
    pos += 8;
}
__device__ void put_header(uint8_t* out, uint64_t& pos, unsigned family, unsigned dimension) {
    out[pos++] = 1;
    const bool z = dimension == CUGEO_GEOMETRY_CUDA_XYZ || dimension == CUGEO_GEOMETRY_CUDA_XYZM;
    const bool m = dimension == CUGEO_GEOMETRY_CUDA_XYM || dimension == CUGEO_GEOMETRY_CUDA_XYZM;
    put_u32(out, pos, family + (z ? 1000u : 0u) + (m ? 2000u : 0u));
}

struct Shape {
    uint64_t p0, p1, r0, r1, v0, v1;  // region parts, rings, vertices
    uint64_t j0, j1;                  // lower parts
    unsigned family, leaf, dimension, cb;
    bool container;
};

__device__ Shape shape_of(const GeometryColumn& g, const LowerColumn& lower, uint64_t row) {
    Shape s;
    s.p0 = g.row_parts[row];
    s.p1 = g.row_parts[row + 1];
    s.r0 = g.part_rings[s.p0];
    s.r1 = g.part_rings[s.p1];
    s.v0 = g.ring_coordinates[s.r0];
    s.v1 = g.ring_coordinates[s.r1];
    s.j0 = lower.count ? lower.row_parts[row] : 0;
    s.j1 = lower.count ? lower.row_parts[row + 1] : 0;
    const unsigned family = g.families[row];
    s.leaf = family == 1 || family == 4 ? 1u : family == 2 || family == 5 ? 2u : 3u;
    if (s.j1 == s.j0) {
        s.family = family;
        s.dimension = g.dimensions[row];
        s.container = family >= 4;
    } else {
        // GeometryFactory::buildGeometry of the polygons, lines and points.
        const uint64_t members = (s.p1 - s.p0) + (s.j1 - s.j0);
        const bool lines = lower.parts[s.j1 - 1].kind == kLine;
        const bool points = lower.parts[s.j0].kind == kPoint;
        s.dimension = CUGEO_GEOMETRY_CUDA_XY;
        s.container = members > 1;
        if (members == 1) s.family = lines ? 2u : 1u;
        else if (s.p1 == s.p0 && lines) s.family = 5;
        else if (s.p1 == s.p0 && points) s.family = 4;
        else s.family = 7;
    }
    s.cb = s.dimension == CUGEO_GEOMETRY_CUDA_XY ? 16u : s.dimension == CUGEO_GEOMETRY_CUDA_XYZM ? 32u : 24u;
    return s;
}

__device__ uint64_t region_bytes(const Shape& s) {
    const uint64_t np = s.p1 - s.p0, nr = s.r1 - s.r0, nv = s.v1 - s.v0;
    if (s.leaf == 1) return (5 + s.cb) * np;
    if (s.leaf == 2) return 9 * np + s.cb * nv;
    return 9 * np + 4 * nr + s.cb * nv;
}

__device__ uint64_t lead_bytes(const Shape& s) { return s.container ? 9 : 0; }

__device__ bool memberless(const Shape& s) {
    return !s.container && s.p1 == s.p0 && s.j1 == s.j0;
}

__global__ void part_sizes_kernel(LowerColumn lower, uint64_t* part_offsets) {
    for (uint64_t i = thread_index(); i <= lower.count; i += thread_count()) {
        const LowerPart* p = i < lower.count ? lower.parts + i : nullptr;
        part_offsets[i] = !p ? 0 : p->kind == kLine ? 9 + 16ull * p->points : 21;
    }
}

// Whether region part p is a Point holding its vertex with NaN X and Y,
// which WKB alone would read as EMPTY.
__device__ bool nan_point(const GeometryColumn& g, uint64_t p) {
    const uint64_t r = g.part_rings[p];
    if (g.part_rings[p + 1] == r || g.ring_coordinates[r + 1] == g.ring_coordinates[r])
        return false;
    const double* c = g.coordinates + 4 * g.ring_coordinates[r];
    return isnan(c[0]) && isnan(c[1]);
}

__global__ void sizes_kernel(GeometryColumn g, LowerColumn lower, const uint64_t* part_offsets,
                             uint64_t* offsets, uint64_t* claims) {
    for (uint64_t i = thread_index(); i <= g.rows; i += thread_count()) {
        if (i == g.rows || g.states[i] == CUGEO_GEOMETRY_CUDA_NULL) {
            offsets[i] = 0;
            claims[i] = 0;
            continue;
        }
        const Shape s = shape_of(g, lower, i);
        uint64_t claimed = 0;
        if (s.leaf == 1)
            for (uint64_t p = s.p0; p < s.p1; ++p) claimed += nan_point(g, p);
        claims[i] = claimed;
        offsets[i] = memberless(s) ? (s.leaf == 1 ? 5 + s.cb : 9)
                                   : lead_bytes(s) + region_bytes(s) +
                                         (lower.count ? part_offsets[s.j1] - part_offsets[s.j0]
                                                      : 0);
    }
}

__device__ void put_point(uint8_t* out, uint64_t pos, const double* c, unsigned dimension,
                          unsigned cb) {
    for (unsigned k = 0; k < cb / 8; ++k) {
        const unsigned slot = dimension == CUGEO_GEOMETRY_CUDA_XYM && k == 2 ? 3u : k;
        put_f64(out, pos, c ? c[slot] : __longlong_as_double(0x7ff8000000000000ll));
    }
}

__global__ void write_kernel(GeometryColumn g, LowerColumn lower, const uint64_t* offsets,
                             const uint64_t* claims, const uint64_t* part_offsets,
                             uint8_t* payload, uint8_t* states, uint8_t* families,
                             uint8_t* dimensions, uint64_t* nan_points) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = thread_count() >> 5;
    for (uint64_t row = thread_index() >> 5; row < g.rows; row += warps) {
        if (g.states[row] == CUGEO_GEOMETRY_CUDA_NULL) {
            if (lane == 0) {
                states[row] = CUGEO_GEOMETRY_CUDA_NULL;
                families[row] = 0;
                dimensions[row] = CUGEO_GEOMETRY_CUDA_XY;
            }
            continue;
        }
        const Shape s = shape_of(g, lower, row);
        const uint64_t at = offsets[row], body = at + lead_bytes(s);
        const unsigned dim = s.dimension, cb = s.cb;
        if (lane == 0) {
            states[row] = s.j1 > s.j0 ? uint8_t(CUGEO_GEOMETRY_CUDA_NONEMPTY) : g.states[row];
            families[row] = uint8_t(s.family);
            dimensions[row] = uint8_t(dim);
            uint64_t pos = at;
            if (s.container) {
                put_header(payload, pos, s.family, dim);
                put_u32(payload, pos, uint32_t((s.p1 - s.p0) + (s.j1 - s.j0)));
            } else if (memberless(s)) {
                put_header(payload, pos, s.family, dim);
                if (s.leaf == 1) put_point(payload, pos, nullptr, dim, cb);
                else put_u32(payload, pos, 0);
            }
        }
        // Region parts: a part's bytes before it are 9 per part (a Point
        // leaf's 5 + cb), 4 per Polygon ring and cb per vertex.
        // Warp-uniform passes over the parts, so a ballot ranks the claims
        // in part order.
        uint64_t claim = claims[row];
        for (uint64_t base = s.p0; base < s.p1; base += 32) {
            const uint64_t p = base + lane;
            const bool claimed = s.leaf == 1 && p < s.p1 && nan_point(g, p);
            const unsigned ballot = __ballot_sync(0xffffffffu, claimed);
            if (claimed)
                nan_points[claim + __popc(ballot & ((1u << lane) - 1u))] =
                    body + (5 + cb) * (p - s.p0);
            claim += __popc(ballot);
            if (p >= s.p1) continue;
            const uint64_t r = g.part_rings[p], v = g.ring_coordinates[r];
            uint64_t pos = s.leaf == 1 ? body + (5 + cb) * (p - s.p0)
                                       : body + 9 * (p - s.p0) +
                                             (s.leaf == 3 ? 4 * (r - s.r0) : 0) +
                                             cb * (v - s.v0);
            put_header(payload, pos, s.leaf, dim);
            if (s.leaf == 1)
                put_point(payload, pos,
                          g.part_rings[p + 1] > r && g.ring_coordinates[r + 1] > v
                              ? g.coordinates + 4 * v
                              : nullptr,
                          dim, cb);
            else if (s.leaf == 2)
                put_u32(payload, pos, uint32_t(g.ring_coordinates[g.part_rings[p + 1]] - v));
            else
                put_u32(payload, pos, uint32_t(g.part_rings[p + 1] - r));
        }
        if (s.leaf == 3) {
            for (uint64_t r = s.r0 + lane; r < s.r1; r += 32) {
                const uint64_t p = s.p0 + last_at_most(g.part_rings + s.p0, s.p1 - s.p0, r);
                uint64_t pos = body + 9 * (p - s.p0 + 1) + 4 * (r - s.r0) +
                               cb * (g.ring_coordinates[r] - s.v0);
                put_u32(payload, pos, uint32_t(g.ring_coordinates[r + 1] - g.ring_coordinates[r]));
            }
        }
        if (s.leaf != 1) {
            for (uint64_t v = s.v0 + lane; v < s.v1; v += 32) {
                const uint64_t r = s.r0 + last_at_most(g.ring_coordinates + s.r0, s.r1 - s.r0, v);
                const uint64_t p = s.p0 + last_at_most(g.part_rings + s.p0, s.p1 - s.p0, r);
                const uint64_t pos = body + 9 * (p - s.p0 + 1) +
                                     (s.leaf == 3 ? 4 * (r - s.r0 + 1) : 0) + cb * (v - s.v0);
                put_point(payload, pos, g.coordinates + 4 * v, dim, cb);
            }
        }
        // Lower parts, after the region parts.
        const uint64_t lower_at = body + region_bytes(s);
        for (uint64_t j = s.j0; j < s.j1; ++j) {
            const LowerPart part = lower.parts[j];
            const uint64_t start = lower_at + part_offsets[j] - part_offsets[s.j0];
            if (lane == 0) {
                uint64_t pos = start;
                put_header(payload, pos, part.kind == kLine ? 2u : 1u, CUGEO_GEOMETRY_CUDA_XY);
                if (part.kind == kLine) put_u32(payload, pos, part.points);
            }
            const uint64_t first = start + (part.kind == kLine ? 9 : 5);
            for (uint64_t i = lane; i < part.points; i += 32) {
                uint64_t pos = first + 16 * i;
                put_f64(payload, pos, lower.xy[2 * (part.first + i)]);
                put_f64(payload, pos, lower.xy[2 * (part.first + i) + 1]);
            }
        }
    }
}

}  // namespace

int wkb_offsets(const GeometryColumn& column, const LowerColumn& lower, uint64_t* offsets,
                uint64_t* claims, uint64_t* part_offsets, region_union::Workspace& workspace) {
    const auto stream = workspace.stream;
    part_sizes_kernel<<<grid(lower.count + 1), kThreads, 0, stream>>>(lower, part_offsets);
    ++workspace.launches;
    if (int s = int(cudaGetLastError())) return s;
    if (int s = segments::exclusive_sum(part_offsets, lower.count + 1, workspace)) return s;
    sizes_kernel<<<grid(column.rows + 1), kThreads, 0, stream>>>(column, lower, part_offsets,
                                                                 offsets, claims);
    ++workspace.launches;
    if (int s = int(cudaGetLastError())) return s;
    if (int s = segments::exclusive_sum(offsets, column.rows + 1, workspace)) return s;
    if (int s = segments::exclusive_sum(claims, column.rows + 1, workspace)) return s;
    return int(cudaMemcpyAsync(offsets + column.rows + 1, claims + column.rows, 8,
                               cudaMemcpyDeviceToDevice, stream));
}

int wkb_write(const GeometryColumn& column, const LowerColumn& lower, const uint64_t* offsets,
              const uint64_t* claims, const uint64_t* part_offsets, uint8_t* payload,
              uint8_t* states, uint8_t* families, uint8_t* dimensions, uint64_t* nan_points,
              cudaStream_t stream, uint64_t* launches) {
    if (!column.rows) return 0;
    write_kernel<<<grid(column.rows, kThreads / 32), kThreads, 0, stream>>>(
        column, lower, offsets, claims, part_offsets, payload, states, families, dimensions,
        nan_points);
    ++*launches;
    return int(cudaGetLastError());
}

}  // namespace cugeo_geometry_cuda::overlay
