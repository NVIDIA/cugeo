// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "geometry_export.h"
#include "cugeo/geometry/cuda/api.h"

#include <stdint.h>

namespace cugeo_geometry_cuda_export_wkt {

// An output position. out == nullptr counts bytes without writing them.
// last is the previous byte, which decides whether EMPTY needs a space.
struct Text {
    uint8_t* out;
    uint64_t pos;
    char last;
    __device__ __forceinline__ void put(char c) {
        if (out) out[pos] = uint8_t(c);
        ++pos;
        last = c;
    }
    __device__ __forceinline__ void put(const char* s) {
        while (*s) put(*s++);
    }
    // Bytes another pass writes; they never end in a space, comma or '('.
    __device__ __forceinline__ void skip(uint64_t bytes) {
        pos += bytes;
        last = ')';
    }
};

__device__ __forceinline__ unsigned decimal_length(uint64_t v) {
    unsigned n = 1;
    while (v >= 10) { v /= 10; ++n; }
    return n;
}
__device__ __forceinline__ uint64_t power10(unsigned k) {
    uint64_t p = 1;
    while (k--) p *= 10;
    return p;
}
// The n decimal digits of v, leading zeros included.
__device__ __forceinline__ void digits(Text& t, uint64_t v, unsigned n) {
    if (t.out)
        for (unsigned i = n; i-- > 0;) { t.out[t.pos + i] = uint8_t('0' + v % 10); v /= 10; }
    t.pos += n;
    t.last = '0';
}

__device__ __forceinline__ void empty(Text& t) {
    if (t.last != ' ' && t.last != ',' && t.last != '(') t.put(' ');
    t.put("EMPTY");
}

// The SRID prefix of extended WKT, the family name and the dimension
// qualifier: ISO writes " Z ", " M " or " ZM " after the name of a row with
// more than two ordinates; extended WKT writes "M" after the name of an XYM
// row and nothing for Z.
__device__ inline void head(Text& t, unsigned family, unsigned dimension, const cugeo_geometry_cuda_cpp_export_wkt& wkt, bool root = true) {
    if (root && wkt.extended && wkt.srid != 0) {
        t.put("SRID=");
        if (wkt.srid < 0) t.put('-');
        const uint32_t srid = wkt.srid < 0 ? 0u - uint32_t(wkt.srid) : uint32_t(wkt.srid);
        digits(t, srid, decimal_length(srid));
        t.put(';');
    }
    const char* const names[8] = {"", "POINT", "LINESTRING", "POLYGON", "MULTIPOINT", "MULTILINESTRING",
                                  "MULTIPOLYGON", "GEOMETRYCOLLECTION"};
    t.put(names[family]);
    const bool z = dimension == CUGEO_GEOMETRY_CUDA_XYZ || dimension == CUGEO_GEOMETRY_CUDA_XYZM;
    const bool m = dimension == CUGEO_GEOMETRY_CUDA_XYM || dimension == CUGEO_GEOMETRY_CUDA_XYZM;
    if (wkt.extended) {
        if (m && !z) t.put('M');
    } else if (z || m) {
        t.put(' ');
        if (z) t.put('Z');
        if (m) t.put('M');
        t.put(' ');
    }
}

template <class Span>
__device__ void sequence(Text& t, bool present, bool parentheses, Span span) {
    if (!present) { empty(t); return; }
    if (parentheses) t.put('(');
    span(t);
    if (parentheses) t.put(')');
}

// The text of one present row of a region layout. ring(t, r) writes, or
// skips, sequence r's vertex text (its coordinates and the commas between
// them); this function writes everything else. A row or member with no
// sequence is EMPTY; an EMPTY Multi row writes its EMPTY members.
template <class Ring>
__device__ void region_row(Text& t, const cugeo_geometry_cuda_cpp_export_geometry& g, uint64_t row,
                           const cugeo_geometry_cuda_cpp_export_wkt& wkt, Ring ring) {
    const unsigned family = g.families[row], dimension = g.dimensions[row];
    if (family < 1 || family > 6) return;  // the plan rejects the row
    head(t, family, dimension, wkt);
    const uint64_t p0 = g.row_parts[row], p1 = g.row_parts[row + 1];
    const uint64_t r0 = g.part_rings[p0], r1 = g.part_rings[p1];
    auto rings = [&](uint64_t a, uint64_t b) {
        t.put('(');
        for (uint64_t r = a; r < b; ++r) {
            if (r > a) t.put(',');
            sequence(t, true, true, [&](Text& text) { ring(text, r); });
        }
        t.put(')');
    };
    if (family <= 3) {
        if (family == 3 && r0 != r1) { rings(r0, r1); return; }
        sequence(t, r0 != r1, true, [&](Text& text) { ring(text, r0); });
        return;
    }
    if (p0 == p1) { empty(t); return; }
    t.put('(');
    for (uint64_t p = p0; p < p1; ++p) {
        if (p > p0) t.put(',');
        const uint64_t a = g.part_rings[p], b = g.part_rings[p + 1];
        if (a == b) empty(t);
        else if (family == 6) rings(a, b);
        else sequence(t, true, !(family == 4 && wkt.extended), [&](Text& text) { ring(text, a); });
    }
    t.put(')');
}

// The text of one present row of a Point layout; vertex(t) writes, or
// skips, the row's coordinate.
template <class Vertex>
__device__ void point_row(Text& t, const cugeo_geometry_cuda_cpp_export_geometry& g, uint64_t row, unsigned state,
                          const cugeo_geometry_cuda_cpp_export_wkt& wkt, Vertex vertex) {
    head(t, 1, g.dimensions[row], wkt);
    sequence(t, state != CUGEO_GEOMETRY_CUDA_EMPTY, true, vertex);
}

} // namespace cugeo_geometry_cuda_export_wkt
