// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "geometry_export.h"
#include "wkb_states.h"
#include "../geometry/region_layout.h"
#include "cugeo/geometry/cuda/api.h"
#include <cuda_runtime.h>

namespace cugeo_geometry_cuda_export_wkb {
using Geometry = cugeo_geometry_cuda_cpp_export_geometry;
constexpr uint64_t kU32 = 0xffffffffull;

__device__ __forceinline__ void row_failure(uint64_t* slot, uint64_t row, unsigned code) {
    atomicMax(reinterpret_cast<unsigned long long*>(slot),
              static_cast<unsigned long long>(~((row << 8) | code)));
}
__host__ __device__ __forceinline__ unsigned ordinates_of(unsigned dimension) {
    return dimension == CUGEO_GEOMETRY_CUDA_XY ? 2u : dimension == CUGEO_GEOMETRY_CUDA_XYZM ? 4u : 3u;
}
// Normalized slot of output ordinate k: x, y, then z and/or m.
__device__ __forceinline__ unsigned slot_of(unsigned dimension, unsigned k) {
    return dimension == CUGEO_GEOMETRY_CUDA_XYM && k == 2 ? 3u : k;
}
__device__ __forceinline__ double quiet_nan() { return __longlong_as_double(0x7ff8000000000000ll); }

// Ordinate k of a certified WKB Point record, as little-endian bits.
__device__ __forceinline__ uint64_t record_ordinate(const uint8_t* record, unsigned k) {
    const bool little = record[0] == 1;
    const bool srid = (little ? record[4] : record[1]) & 0x20u;
    const uint8_t* p = record + 5 + (srid ? 4 : 0) + 8 * k;
    uint64_t bits = 0;
    for (unsigned j = 0; j < 8; ++j) bits |= uint64_t(p[little ? j : 7 - j]) << (8 * j);
    return bits;
}

struct Extent { uint64_t p0, p1, r0, r1, v0, v1; };
__device__ __forceinline__ Extent extent(const Geometry& g, uint64_t row) {
    Extent e;
    e.p0 = g.row_parts[row]; e.p1 = g.row_parts[row + 1];
    e.r0 = g.part_rings[e.p0]; e.r1 = g.part_rings[e.p1];
    e.v0 = g.ring_coordinates[e.r0]; e.v1 = g.ring_coordinates[e.r1];
    return e;
}


template <bool Ringless>
__device__ __forceinline__ bool memberless(unsigned family, unsigned state, const cugeo_geometry_cuda_cpp_export_wkb& wkb) {
    return Ringless && family >= 4 && family <= 6 && state == CUGEO_GEOMETRY_CUDA_EMPTY && !wkb.ewkb;
}

// WKB size of one present row, or failure. With Ringless, a ringless part
// is a Point of NaN ordinates (5 + cb bytes), a LineString of count 0 or a
// Polygon of 0 rings (9 bytes), which the per-part terms already count.
template <bool Ringless>
__device__ uint64_t wkb_size(const Geometry& g, uint64_t row, unsigned state, const cugeo_geometry_cuda_cpp_export_wkb& wkb,
                             uint64_t* failure) {
    const unsigned dimension = g.dimensions[row];
    const uint64_t cb = 8ull * ordinates_of(dimension), h = header_bytes(wkb, true);
    if (g.kind == CUGEO_GEOMETRY_CUDA_POINT) return h + cb;
    const auto e = extent(g, row);
    const uint64_t np = e.p1 - e.p0, nr = e.r1 - e.r0, nv = e.v1 - e.v0;
    const unsigned family = g.families[row];
    if (np > kU32 || nr > kU32) { row_failure(failure, row, CUGEO_GEOMETRY_CUDA_CPP_EXPORT_WKB_COUNT); return 0; }
    if (nv > kU32) {
        for (uint64_t r = e.r0; r < e.r1; ++r)
            if (g.ring_coordinates[r + 1] - g.ring_coordinates[r] > kU32) {
                row_failure(failure, row, CUGEO_GEOMETRY_CUDA_CPP_EXPORT_WKB_COUNT); return 0;
            }
    }
    if (memberless<Ringless>(family, state, wkb)) return h + 4;
    switch (family) {
    case 1: return h + cb;
    case 2: return h + 4 + nv * cb;
    case 3: return h + 4 + 4 * nr + nv * cb;
    case 4: return h + 4 + np * (5 + cb);
    case 5: return h + 4 + 9 * np + nv * cb;
    case 6: return h + 4 + 9 * np + 4 * nr + nv * cb;
    default: row_failure(failure, row, CUGEO_GEOMETRY_CUDA_CPP_EXPORT_FAMILY); return 0;
    }
}


// Inventory of the lossless EWKB encoding, including ringless EMPTY members.
__device__ inline cugeo_geometry_cuda_cpp_wkb_summary lossless_summary(const Geometry& g,uint64_t row) {
    cugeo_geometry_cuda_cpp_wkb_summary s{};
    if (g.states[row]==CUGEO_GEOMETRY_CUDA_NULL) {s.axes_mask=CUGEO_GEOMETRY_CUDA_AXES_MASK_XY;return s;}
    const auto family=g.kind==CUGEO_GEOMETRY_CUDA_POINT ? 1u : g.families[row];
    s.root_facts=1u<<(family-1);s.axes_mask=s.present_axes=1u<<g.dimensions[row];
    if (family==1) {
        s.parts=1;s.empty_parts=g.states[row]==CUGEO_GEOMETRY_CUDA_EMPTY;s.vertices=!s.empty_parts;s.fields=2;
    } else {
        const auto e=extent(g,row);
        const auto np=e.p1-e.p0,nr=e.r1-e.r0,nv=e.v1-e.v0;
        s.parts=family<=3 ? 1 : np;s.vertices=nv;
        s.rings=family==3 || family==6 ? nr : 0;
        if (family==2) {s.empty_parts=nv==0;s.fields=2+(nv!=0);}
        else if (family==3) {s.empty_parts=nr==0;s.fields=2+2*nr;}
        else {
            if (g.empty_parts) for (uint64_t part=e.p0;part<e.p1;++part)
                s.empty_parts+=cugeo_geometry_cuda::geometry::ringless_part(g.part_rings,part);
            s.fields=family==4 ? 2+2*np : family==5 ? 2+3*np-s.empty_parts : 2+2*np+2*nr;
        }
    }
    s.max_fields=s.fields;return s;
}

// Writes a row's headers and counts, and records each ring's destination for
// the parallel vertex pass. ring_bytes is indexed relative to rings_begin.
template <bool Ringless>
__device__ void write_row(const Geometry& g, uint64_t row, unsigned state,
                          cugeo_geometry_cuda_cpp_export_wkb wkb, uint64_t pos, uint8_t* out,
                          uint64_t* ring_bytes, uint64_t rings_begin) {
    const unsigned dimension = g.dimensions[row], nd = ordinates_of(dimension);
    const uint64_t cb = 8ull * nd;
    const uint64_t tag = dimension;
    if (g.kind == CUGEO_GEOMETRY_CUDA_POINT) {
        put_header(out, pos, 1, dimension, wkb, true);
        if (g.wkb.offsets) {
            for (unsigned k = 0; k < nd; ++k) {
                const uint64_t bits = record_ordinate(g.wkb.payload + g.wkb.offsets[row], k);
                put_f64(out, pos, __longlong_as_double(static_cast<long long>(bits)), wkb.big_endian);
            }
            return;
        }
        const double* c = g.coordinates + 4 * row;
        for (unsigned k = 0; k < nd; ++k)
            put_f64(out, pos, state == CUGEO_GEOMETRY_CUDA_EMPTY ? quiet_nan() : c[slot_of(dimension, k)], wkb.big_endian);
        return;
    }
    const auto e = extent(g, row);
    const unsigned family = g.families[row];
    const uint64_t parts_end = memberless<Ringless>(family, state, wkb) ? e.p0 : e.p1;
    put_header(out, pos, family, dimension, wkb, true);
    switch (family) {
    case 1:
        if (e.r0 == e.r1) for (unsigned k = 0; k < nd; ++k) put_f64(out, pos, quiet_nan(), wkb.big_endian);
        else ring_bytes[e.r0 - rings_begin] = (pos << 2) | tag;
        break;
    case 2:
        put_u32(out, pos, uint32_t(e.v1 - e.v0), wkb.big_endian);
        if (e.r0 != e.r1) ring_bytes[e.r0 - rings_begin] = (pos << 2) | tag;
        break;
    case 3:
        put_u32(out, pos, uint32_t(e.r1 - e.r0), wkb.big_endian);
        for (uint64_t r = e.r0; r < e.r1; ++r) {
            const uint64_t n = g.ring_coordinates[r + 1] - g.ring_coordinates[r];
            put_u32(out, pos, uint32_t(n), wkb.big_endian);
            ring_bytes[r - rings_begin] = (pos << 2) | tag; pos += n * cb;
        }
        break;
    case 4:
        put_u32(out, pos, uint32_t(parts_end - e.p0), wkb.big_endian);
        for (uint64_t p = e.p0; p < parts_end; ++p) {
            put_header(out, pos, 1, dimension, wkb, false);
            if (Ringless && cugeo_geometry_cuda::geometry::ringless_part(g.part_rings, p))
                for (unsigned k = 0; k < nd; ++k) put_f64(out, pos, quiet_nan(), wkb.big_endian);
            else { ring_bytes[g.part_rings[p] - rings_begin] = (pos << 2) | tag; pos += cb; }
        }
        break;
    case 5:
        put_u32(out, pos, uint32_t(parts_end - e.p0), wkb.big_endian);
        for (uint64_t p = e.p0; p < parts_end; ++p) {
            const uint64_t r = g.part_rings[p];
            const bool ringless = Ringless && cugeo_geometry_cuda::geometry::ringless_part(g.part_rings, p);
            const uint64_t n = ringless ? 0 : g.ring_coordinates[r + 1] - g.ring_coordinates[r];
            put_header(out, pos, 2, dimension, wkb, false);
            put_u32(out, pos, uint32_t(n), wkb.big_endian);
            if (!ringless) { ring_bytes[r - rings_begin] = (pos << 2) | tag; pos += n * cb; }
        }
        break;
    case 6:
        put_u32(out, pos, uint32_t(parts_end - e.p0), wkb.big_endian);
        for (uint64_t p = e.p0; p < parts_end; ++p) {
            const uint64_t r0 = g.part_rings[p], r1 = g.part_rings[p + 1];
            put_header(out, pos, 3, dimension, wkb, false);
            put_u32(out, pos, uint32_t(r1 - r0), wkb.big_endian);
            for (uint64_t r = r0; r < r1; ++r) {
                const uint64_t n = g.ring_coordinates[r + 1] - g.ring_coordinates[r];
                put_u32(out, pos, uint32_t(n), wkb.big_endian);
                ring_bytes[r - rings_begin] = (pos << 2) | tag; pos += n * cb;
            }
        }
        break;
    default: break; // rejected by the plan
    }
}
// ring_bytes is the destination slice for [rings_begin, rings_end), whose
// normalized rings each contain at least one vertex.
__device__ __forceinline__ void write_vertex(const Geometry& g, uint64_t rings_begin,
                                            uint64_t rings_end, uint64_t vertex,
                                            const uint64_t* ring_bytes, uint8_t* out, bool big_endian) {
    uint64_t lo = rings_begin, hi = rings_end;
    while (hi - lo > 1) {
        const uint64_t mid = lo + (hi - lo) / 2;
        if (g.ring_coordinates[mid] <= vertex) lo = mid; else hi = mid;
    }
    const uint64_t meta = ring_bytes[lo - rings_begin];
    const unsigned dimension = unsigned(meta & 3), nd = ordinates_of(dimension);
    uint64_t pos = (meta >> 2) + (vertex - g.ring_coordinates[lo]) * 8ull * nd;
    const double* c = g.coordinates + 4 * vertex;
    for (unsigned k = 0; k < nd; ++k) put_f64(out, pos, c[slot_of(dimension, k)], big_endian);
}
}  // namespace cugeo_geometry_cuda_export_wkb
