// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "geometry_column.h"
#include "cugeo/geometry/cuda/api.h"

#include <cmath>
#include <stdint.h>

namespace cugeo_geometry_cuda::geometry {

#ifdef __CUDACC__
#define CUGEO_GEOMETRY_CUDA_REGION_LAYOUT_HD __host__ __device__
#else
#define CUGEO_GEOMETRY_CUDA_REGION_LAYOUT_HD
#endif

// Whether part `part` holds no sequence (part_rings[part] ==
// part_rings[part + 1]): an EMPTY member of a Multi row.
CUGEO_GEOMETRY_CUDA_REGION_LAYOUT_HD inline bool ringless_part(const uint64_t* part_rings, uint64_t part) {
    return part_rings[part] == part_rings[part + 1];
}

// The ringless parts p in [first, last). part_rings is readable through
// index last.
CUGEO_GEOMETRY_CUDA_REGION_LAYOUT_HD inline uint64_t ringless_parts(const uint64_t* part_rings, uint64_t first,
                                                      uint64_t last) {
    uint64_t count = 0;
    for (uint64_t part = first; part < last; ++part) count += ringless_part(part_rings, part);
    return count;
}

// The state of a row that is not NULL and holds `vertices` vertices: NONEMPTY
// exactly when it holds one, whatever ringless parts it holds.
CUGEO_GEOMETRY_CUDA_REGION_LAYOUT_HD inline uint8_t occupancy_state(uint64_t vertices) {
    return vertices ? CUGEO_GEOMETRY_CUDA_NONEMPTY : CUGEO_GEOMETRY_CUDA_EMPTY;
}

// Whether parts [first, last) hold at least two parts with a ring. It stops
// at the second, so a row with no ringless part costs two parts' offsets.
CUGEO_GEOMETRY_CUDA_REGION_LAYOUT_HD inline bool two_ringed_parts(const uint64_t* part_rings, uint64_t first,
                                                    uint64_t last) {
    bool one = false;
    for (uint64_t part = first; part < last; ++part) {
        if (ringless_part(part_rings, part)) continue;
        if (one) return true;
        one = true;
    }
    return false;
}

// Whether some part of [first, last) holds two or more rings. It stops at
// the first such part.
CUGEO_GEOMETRY_CUDA_REGION_LAYOUT_HD inline bool holed_part(const uint64_t* part_rings, uint64_t first,
                                              uint64_t last) {
    for (uint64_t part = first; part < last; ++part)
        if (part_rings[part + 1] - part_rings[part] > 1) return true;
    return false;
}

// True when row `row`, of a state in [CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_NONEMPTY] and a
// family in [1, 6], has the structure cugeo_geometry_cuda_geometry_desc states: a NULL row,
// and an EMPTY Point, LineString or Polygon row, holds no part; a Point,
// LineString or Polygon row holds at most one part, each with at least one
// sequence; a Point or LineString part, and a MultiPoint or MultiLineString
// part that is not ringless, holds exactly one sequence; a Point or MultiPoint
// sequence holds one vertex, a LineString or MultiLineString sequence at least
// two (one with singleton_lines) and a polygonal ring at least four. The row
// is NONEMPTY exactly when it holds a vertex. Offsets are monotone and in range.
CUGEO_GEOMETRY_CUDA_REGION_LAYOUT_HD inline bool row_layout(uint8_t state, uint8_t family,
                                              const uint64_t* row_parts,
                                              const uint64_t* part_rings,
                                              const uint64_t* ring_coordinates, uint64_t row,
                                              bool singleton_lines = false) {
    const auto first = row_parts[row], last = row_parts[row + 1];
    const bool multi = family >= 4;
    if (first != last && (state == CUGEO_GEOMETRY_CUDA_NULL || (state == CUGEO_GEOMETRY_CUDA_EMPTY && !multi))) return false;
    if (!multi && last - first > 1) return false;
    const bool point = family == 1 || family == 4, line = family == 2 || family == 5;
    for (uint64_t part = first; part < last; ++part) {
        const auto sequences = part_rings[part + 1] - part_rings[part];
        // A ringless part of a Point, LineString or Polygon row needs no test
        // here: its row holds no vertex yet holds a part, which the state
        // checks around this loop refuse.
        if ((point || line) && sequences > 1) return false;
        for (uint64_t ring = part_rings[part]; ring < part_rings[part + 1]; ++ring) {
            const auto vertices = ring_coordinates[ring + 1] - ring_coordinates[ring];
            if (point ? vertices != 1 : vertices < (line ? (singleton_lines ? 1u : 2u) : 4u)) return false;
        }
    }
    // Every sequence holds a vertex, so a row holds one exactly when it holds
    // a sequence.
    return (part_rings[last] != part_rings[first]) == (state == CUGEO_GEOMETRY_CUDA_NONEMPTY);
}

constexpr uint32_t upload_families = CUGEO_GEOMETRY_CUDA_FAMILY_POINT | CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING |
                                     CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON;
constexpr uint32_t fill_families =
    upload_families | CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT | CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING;

// The family a decoder writes into a NULL row of a region-layout column: the
// lowest family (1..6) of family_mask, the families of the column's present
// rows or its declared families, else default_family, the family the decoder
// publishes for a column with neither. Every NULL row then lies within the
// family_mask the geometry publishes, which a fill of its storage view
// checks (cugeo_geometry_cuda_geometry_fill_device).
CUGEO_GEOMETRY_CUDA_REGION_LAYOUT_HD inline uint8_t null_family(uint32_t family_mask, uint8_t default_family) {
    for (uint8_t family = 1; family <= 6; ++family)
        if (family_mask >> (family - 1) & 1u) return family;
    return default_family;
}

CUGEO_GEOMETRY_CUDA_REGION_LAYOUT_HD inline GeometryColumn column_of(const cugeo_geometry_cuda_geometry_desc& d) {
    return {d.coordinates, d.row_parts, d.part_rings, d.ring_coordinates, d.states,
            d.families,    d.dimensions, d.rows,      d.parts,      d.rings, d.vertices, {}, nullptr, d.row_srid};
}

// Whether entry i, in [0, count], of offsets[count + 1] fits a nondecreasing
// sequence from 0 to limit.
CUGEO_GEOMETRY_CUDA_REGION_LAYOUT_HD inline bool offset(const uint64_t* offsets, uint64_t count, uint64_t limit,
                                          uint64_t i) {
    return offsets[i] <= limit && (i || !offsets[i]) &&
           (i == count ? offsets[i] == limit : offsets[i] <= offsets[i + 1]);
}

// Whether entry i of each of g's row_parts, part_rings and ring_coordinates
// fits (offset); an array with no entry i passes. All of g's offsets hold
// when this holds for every i in [0, max(rows, parts, rings)].
CUGEO_GEOMETRY_CUDA_REGION_LAYOUT_HD inline bool region_offsets(const GeometryColumn& g, uint64_t i) {
    return (i > g.rows || offset(g.row_parts, g.rows, g.parts, i)) &&
           (i > g.parts || offset(g.part_rings, g.parts, g.rings, i)) &&
           (i > g.rings || offset(g.ring_coordinates, g.rings, g.vertices, i));
}

// Whether vertex `vertex` of coordinates of `stride` slots per vertex (4 in a
// descriptor) has finite X and Y.
CUGEO_GEOMETRY_CUDA_REGION_LAYOUT_HD inline bool finite_xy(const double* coordinates, uint64_t stride,
                                             uint64_t vertex) {
    return std::isfinite(coordinates[stride * vertex]) &&
           std::isfinite(coordinates[stride * vertex + 1]);
}

// Whether Point-layout row `row` has a state and dimension in range. Any XY
// is valid, NaN and infinities included, as in the reference.
CUGEO_GEOMETRY_CUDA_REGION_LAYOUT_HD inline bool point_row(const uint8_t* states, const uint8_t* dimensions,
                                             uint64_t row) {
    return states[row] <= CUGEO_GEOMETRY_CUDA_NONEMPTY && dimensions[row] <= CUGEO_GEOMETRY_CUDA_XYZM;
}

// Whether two ordinates close a ring: equal, or both NaN.
CUGEO_GEOMETRY_CUDA_REGION_LAYOUT_HD inline bool closing_ordinates(double a, double b) {
    return a == b || (a != a && b != b);
}

// Whether region row `row` of g, whose offsets hold (region_offsets) and
// whose coordinates hold `stride` slots per vertex, has a state and dimension
// in range, a family in `families` (cugeo_geometry_cuda_family_mask), the structure
// row_layout states and, when Polygon or MultiPolygon, rings whose first and
// last vertices have equal XY, where two NaN ordinates are equal. Finite XY is
// finite_xy's, per vertex, so a ring closed at a NaN vertex is well formed and
// non-finite.
CUGEO_GEOMETRY_CUDA_REGION_LAYOUT_HD inline bool region_row(const GeometryColumn& g, uint64_t stride,
                                              uint64_t row, uint32_t families,
                                              bool singleton_lines = false) {
    const auto state = g.states[row], family = g.families[row];
    if (state > CUGEO_GEOMETRY_CUDA_NONEMPTY || g.dimensions[row] > CUGEO_GEOMETRY_CUDA_XYZM || family < 1 || family > 6 ||
        !(families >> (family - 1) & 1u) ||
        !row_layout(state, family, g.row_parts, g.part_rings, g.ring_coordinates, row, singleton_lines))
        return false;
    if (family != 3 && family != 6) return true;
    const auto* c = g.coordinates;
    for (uint64_t ring = g.part_rings[g.row_parts[row]]; ring < g.part_rings[g.row_parts[row + 1]];
         ++ring) {
        const auto a = g.ring_coordinates[ring], b = g.ring_coordinates[ring + 1] - 1;
        if (!closing_ordinates(c[stride * a], c[stride * b]) ||
            !closing_ordinates(c[stride * a + 1], c[stride * b + 1]))
            return false;
    }
    return true;
}

}  // namespace cugeo_geometry_cuda::geometry
