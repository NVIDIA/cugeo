// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// FlatGeobuf geometry decode kernels (see flatgeobuf_decode.h).
//   * Every FlatBuffer access is bounds-checked against its feature, since
//     nothing in a file is trusted.
//   * MultiPolygon parts keep their own rings: part/ring offsets come from
//     each part's ends[]; assuming one ring per part misdecodes every
//     MultiPolygon with a hole.
//   * Z and M are retained and the output is the normalized 64-bit layout.
// One structural walker serves the count, row-emit and Point passes, so the
// passes cannot disagree on what a feature contains.
#include "flatgeobuf_decode.h"
#include "../geometry/region_layout.h"
#include "cugeo/geometry/cuda/api.h"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>
#include <climits>

namespace {
using Column = cugeo_geometry_cuda_cpp_fgb_column;
using Counts = cugeo_geometry_cuda_cpp_fgb_counts;
using Source = cugeo_geometry_cuda_cpp_fgb_source;
constexpr uint64_t kAbsent = ~uint64_t(0);

// Complemented packed failure with atomicMax: see flatgeobuf_decode.h.
__device__ __forceinline__ void fail(cugeo_geometry_cuda_cpp_fgb_evidence* evidence, uint64_t row, unsigned code) {
    atomicMax(reinterpret_cast<unsigned long long*>(&evidence->error),
              static_cast<unsigned long long>(~((row << 8) | code)));
}

// Unaligned-safe little-endian loads (features start at arbitrary offsets).
__device__ __forceinline__ uint32_t ld16(const uint8_t* p) { return uint32_t(p[0]) | uint32_t(p[1]) << 8; }
__device__ __forceinline__ uint32_t ld32(const uint8_t* p) {
    if (!(reinterpret_cast<uintptr_t>(p) & 3)) return *reinterpret_cast<const uint32_t*>(p);
    return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}
__device__ __forceinline__ double ldf64(const uint8_t* p) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    if (!(address & 7)) return *reinterpret_cast<const double*>(p);
    uint64_t bits = 0;
    if (!(address & 3)) {
        bits = uint64_t(*reinterpret_cast<const uint32_t*>(p)) | uint64_t(*reinterpret_cast<const uint32_t*>(p + 4)) << 32;
    } else {
        for (int i = 7; i >= 0; --i) bits = bits << 8 | p[i];
    }
    return __longlong_as_double(static_cast<long long>(bits));
}

// One Feature FlatBuffer: its bytes are p[0, len), at absolute offset abs of
// the features buffer. Offsets below are relative to p.
struct Fb {
    const uint8_t* p;
    uint64_t len, abs;
};
struct Table {
    uint64_t pos, vt;
    uint32_t vsize, tsize;
};

// A table at pos: its soffset, vtable and inline object must lie in the
// buffer, and the vtable must be at least the 4-byte header and even-sized.
__device__ bool table(const Fb& b, uint64_t pos, Table& t) {
    if (pos > b.len || b.len - pos < 4) return false;
    const int64_t vt = int64_t(pos) - int64_t(int32_t(ld32(b.p + pos)));
    if (vt < 0 || uint64_t(vt) > b.len || b.len - uint64_t(vt) < 4) return false;
    t.pos = pos; t.vt = uint64_t(vt);
    t.vsize = ld16(b.p + t.vt); t.tsize = ld16(b.p + t.vt + 2);
    return t.vsize >= 4 && !(t.vsize & 1) && b.len - t.vt >= t.vsize && t.tsize >= 4 && b.len - pos >= t.tsize;
}
// Field index of width bytes: 1 present (its position in at), 0 absent,
// -1 when the field would leave the table's inline object.
__device__ int field(const Fb& b, const Table& t, unsigned index, unsigned width, uint64_t& at) {
    const uint32_t slot = 4 + 2 * index;
    if (slot + 2 > t.vsize) return 0;
    const uint32_t offset = ld16(b.p + t.vt + slot);
    if (!offset) return 0;
    if (offset + width > t.tsize) return -1;
    at = t.pos + offset;
    return 1;
}
// The table referenced by the uoffset at `at` (a 4-byte field in bounds).
__device__ bool subtable(const Fb& b, uint64_t at, Table& t) { return table(b, at + ld32(b.p + at), t); }
// Optional vector field of elem-byte elements: 1 present, 0 absent, -1
// invalid (length prefix or elements outside the buffer).
__device__ int vector_field(const Fb& b, const Table& t, unsigned index, unsigned elem, uint64_t& data,
                            uint32_t& count) {
    count = 0;
    uint64_t at = 0;
    const int present = field(b, t, index, 4, at);
    if (present <= 0) return present;
    const uint64_t target = at + ld32(b.p + at);
    if (target > b.len || b.len - target < 4) return -1;
    count = ld32(b.p + target);
    data = target + 4;
    return uint64_t(count) * elem <= b.len - data ? 1 : -1;
}
__device__ uint32_t ubyte_field(const Fb& b, const Table& t, unsigned index, bool& ok) {
    uint64_t at = 0;
    const int present = field(b, t, index, 1, at);
    if (present < 0) ok = false;
    return present > 0 ? b.p[at] : 0u;
}

// One Geometry table's coordinate arrays (relative offsets; kAbsent when a
// z/m array is not retained) and its ends[].
struct Seq {
    uint64_t xy = 0, z = kAbsent, m = kAbsent, ends = 0;
    uint32_t n = 0, nends = 0;
};

__device__ unsigned sequence(const Column& c, const Fb& b, const Table& g, Seq& s) {
    uint64_t data = 0;
    uint32_t count = 0;
    int present = vector_field(b, g, 1, 8, data, count);
    if (present < 0) return CUGEO_GEOMETRY_CUDA_FGB_ROW_FLATBUFFER;
    if (count & 1) return CUGEO_GEOMETRY_CUDA_FGB_ROW_ORDINATES;
    s.n = count / 2; s.xy = data;
    for (unsigned axis = 0; axis < 2; ++axis) {
        present = vector_field(b, g, 2 + axis, 8, data, count);
        if (present < 0) return CUGEO_GEOMETRY_CUDA_FGB_ROW_FLATBUFFER;
        const bool wanted = (c.dimension >> axis) & 1u; // CUGEO_GEOMETRY_CUDA_XYZ=1, CUGEO_GEOMETRY_CUDA_XYM=2
        if (wanted ? count != s.n : count != 0) return CUGEO_GEOMETRY_CUDA_FGB_ROW_ORDINATES;
        if (wanted && s.n) (axis ? s.m : s.z) = data;
    }
    for (unsigned index = 4; index < 6; ++index) {
        present = vector_field(b, g, index, 8, data, count);
        if (present < 0) return CUGEO_GEOMETRY_CUDA_FGB_ROW_FLATBUFFER;
        if (count) return CUGEO_GEOMETRY_CUDA_FGB_ROW_UNSUPPORTED_ORDINATE;
    }
    present = vector_field(b, g, 0, 4, data, count);
    if (present < 0) return CUGEO_GEOMETRY_CUDA_FGB_ROW_FLATBUFFER;
    s.ends = data; s.nends = count;
    return 0;
}

__device__ __forceinline__ double x_at(const Fb& b, const Seq& s, uint64_t k) { return ldf64(b.p + s.xy + 16 * k); }
__device__ __forceinline__ double y_at(const Fb& b, const Seq& s, uint64_t k) { return ldf64(b.p + s.xy + 16 * k + 8); }
__device__ __forceinline__ uint32_t end_at(const Fb& b, const Seq& s, uint32_t i) { return ld32(b.p + s.ends + 4 * uint64_t(i)); }

template <class V>
__device__ void emit_ring(const Fb& b, const Seq& s, uint64_t first, uint64_t count, V& v) {
    v.ring(b.abs + s.xy + 16 * first, s.z == kAbsent ? kAbsent : b.abs + s.z + 8 * first,
           s.m == kAbsent ? kAbsent : b.abs + s.m + 8 * first, count);
}

// Polygon rings (a Polygon, or one MultiPolygon part): ends[] delimits rings;
// absent or empty ends means one ring. A polygon without coordinates adds
// nothing (an empty Polygon or an omitted MultiPolygon part).
template <class V>
__device__ unsigned polygon(const Fb& b, const Seq& s, V& v) {
    if (!s.n) return s.nends ? CUGEO_GEOMETRY_CUDA_FGB_ROW_ENDS : 0u;
    const uint32_t rings = s.nends ? s.nends : 1u;
    // ends are structural: validate all of them before any ring.
    uint32_t previous = 0;
    for (uint32_t i = 0; i < s.nends; ++i) {
        const uint32_t end = end_at(b, s, i);
        if (end <= previous || end > s.n) return CUGEO_GEOMETRY_CUDA_FGB_ROW_ENDS;
        previous = end;
    }
    if (s.nends && previous != s.n) return CUGEO_GEOMETRY_CUDA_FGB_ROW_ENDS;
    v.part();
    previous = 0;
    for (uint32_t i = 0; i < rings; ++i) {
        const uint32_t end = s.nends ? end_at(b, s, i) : s.n;
        if (end - previous < 4) return CUGEO_GEOMETRY_CUDA_FGB_ROW_TOO_FEW_POINTS;
        if (x_at(b, s, previous) != x_at(b, s, end - 1) || y_at(b, s, previous) != y_at(b, s, end - 1))
            return CUGEO_GEOMETRY_CUDA_FGB_ROW_RING_NOT_CLOSED;
        emit_ring(b, s, previous, end - previous, v);
        previous = end;
    }
    return 0u;
}

// Walks row's feature: validates its FlatBuffer and geometry and reports its
// parts and rings to v (Point rows through v.point). Returns
// CUGEO_GEOMETRY_CUDA_FGB_ROW_NULL, CUGEO_GEOMETRY_CUDA_FGB_ROW_DECODED or the first failure; family
// receives the row's family code when known.
template <class V>
__device__ unsigned walk(const Column& c, uint64_t row, V& v, unsigned& family) {
    family = 0;
    if (c.null_rows && c.null_rows[row]) return CUGEO_GEOMETRY_CUDA_FGB_ROW_NULL;
    const uint64_t offset = c.offsets[row];
    if (offset > c.bytes || c.bytes - offset < 4) return CUGEO_GEOMETRY_CUDA_FGB_ROW_FEATURE_BOUNDS;
    const uint32_t size = ld32(c.data + offset);
    if (size > c.bytes - offset - 4) return CUGEO_GEOMETRY_CUDA_FGB_ROW_FEATURE_BOUNDS;
    const Fb b{c.data + offset + 4, size, offset + 4};
    if (size < 4) return CUGEO_GEOMETRY_CUDA_FGB_ROW_FLATBUFFER;
    Table feature{}, geometry{};
    if (!table(b, ld32(b.p), feature)) return CUGEO_GEOMETRY_CUDA_FGB_ROW_FLATBUFFER;
    uint64_t at = 0;
    const int present = field(b, feature, 0, 4, at);
    if (present < 0) return CUGEO_GEOMETRY_CUDA_FGB_ROW_FLATBUFFER;
    if (!present) return CUGEO_GEOMETRY_CUDA_FGB_ROW_NULL;
    if (!subtable(b, at, geometry)) return CUGEO_GEOMETRY_CUDA_FGB_ROW_FLATBUFFER;
    bool ok = true;
    const uint32_t type = ubyte_field(b, geometry, 6, ok);
    if (!ok) return CUGEO_GEOMETRY_CUDA_FGB_ROW_FLATBUFFER;
    if (c.geometry_type && type && type != c.geometry_type) return CUGEO_GEOMETRY_CUDA_FGB_ROW_GEOMETRY_TYPE;
    const uint32_t kind = c.geometry_type ? c.geometry_type : type;
    if (!kind) return CUGEO_GEOMETRY_CUDA_FGB_ROW_GEOMETRY_TYPE;
    if (kind > 6) return CUGEO_GEOMETRY_CUDA_FGB_ROW_UNSUPPORTED_TYPE;
    family = kind;
    Seq s;
    if (const unsigned code = sequence(c, b, geometry, s)) return code;
    uint64_t parts_data = 0;
    uint32_t part_count = 0;
    if (vector_field(b, geometry, 7, 4, parts_data, part_count) < 0) return CUGEO_GEOMETRY_CUDA_FGB_ROW_FLATBUFFER;
    if (kind != 6 && part_count) return CUGEO_GEOMETRY_CUDA_FGB_ROW_PARTS;
    unsigned code = 0;
    switch (kind) {
    case 1: // Point
        if (s.nends) return CUGEO_GEOMETRY_CUDA_FGB_ROW_ENDS;
        if (s.n > 1) return CUGEO_GEOMETRY_CUDA_FGB_ROW_ORDINATES;
        if (s.n) {
            const double x = x_at(b, s, 0), y = y_at(b, s, 0);
            const double z = s.z == kAbsent ? 0.0 : ldf64(b.p + s.z), m = s.m == kAbsent ? 0.0 : ldf64(b.p + s.m);
            if (isnan(x) && isnan(y)) {
                // All-NaN ordinates spell an empty Point (as in GeoArrow).
                if ((s.z != kAbsent && !isnan(z)) || (s.m != kAbsent && !isnan(m))) return CUGEO_GEOMETRY_CUDA_FGB_ROW_NONFINITE;
            } else {
                // The Point layout reads v.point, any other XY included; the
                // region layout (a CUGEO_GEOMETRY_CUDA_ANY column mixing Points with
                // regions) one part of one single-vertex sequence, as the WKB
                // decoder lays it out, whose vertex pass requires finite XY.
                v.point(x, y, z, m);
                v.part();
                emit_ring(b, s, 0, 1, v);
            }
        }
        break;
    case 2: // LineString
        if (s.nends > 1 || (s.nends == 1 && end_at(b, s, 0) != s.n)) return CUGEO_GEOMETRY_CUDA_FGB_ROW_ENDS;
        if (s.n == 1) return CUGEO_GEOMETRY_CUDA_FGB_ROW_TOO_FEW_POINTS;
        if (s.n) { v.part(); emit_ring(b, s, 0, s.n, v); }
        break;
    case 3: // Polygon
        code = polygon(b, s, v);
        break;
    case 4: // MultiPoint
        if (s.nends) return CUGEO_GEOMETRY_CUDA_FGB_ROW_ENDS;
        for (uint32_t k = 0; k < s.n; ++k) { v.part(); emit_ring(b, s, k, 1, v); }
        break;
    case 5: { // MultiLineString: zero-length members are omitted
        const uint32_t lines = s.nends ? s.nends : 1u;
        uint32_t previous = 0;
        for (uint32_t i = 0; i < s.nends; ++i) {
            const uint32_t end = end_at(b, s, i);
            if (end < previous || end > s.n) return CUGEO_GEOMETRY_CUDA_FGB_ROW_ENDS;
            previous = end;
        }
        if (s.nends && previous != s.n) return CUGEO_GEOMETRY_CUDA_FGB_ROW_ENDS;
        previous = 0;
        for (uint32_t i = 0; i < lines; ++i) {
            const uint32_t end = s.nends ? end_at(b, s, i) : s.n;
            if (end - previous == 1) return CUGEO_GEOMETRY_CUDA_FGB_ROW_TOO_FEW_POINTS;
            if (end != previous) { v.part(); emit_ring(b, s, previous, end - previous, v); }
            previous = end;
        }
        break;
    }
    default: { // MultiPolygon: coordinates live only in parts[]
        if (s.n || s.nends) return CUGEO_GEOMETRY_CUDA_FGB_ROW_PARTS;
        // Slots of parts[] may share a Polygon table, and tables their
        // vectors, so per-reference bounds bound neither the ends walk nor the
        // output. Each occurrence is charged the bytes its parts[] slot and
        // vectors would occupy if stored apart, before its ends are walked;
        // disjoint storage never exceeds the feature's size.
        const uint64_t vertex_bytes = 16 + 8 * uint64_t(__popc(c.dimension));
        uint64_t charged = 0;
        for (uint32_t j = 0; j < part_count; ++j) {
            Table part{};
            if (!subtable(b, parts_data + 4 * uint64_t(j), part)) return CUGEO_GEOMETRY_CUDA_FGB_ROW_FLATBUFFER;
            const uint32_t part_type = ubyte_field(b, part, 6, ok);
            if (!ok) return CUGEO_GEOMETRY_CUDA_FGB_ROW_FLATBUFFER;
            if (part_type != 0 && part_type != 3) return CUGEO_GEOMETRY_CUDA_FGB_ROW_PARTS;
            uint64_t nested_data = 0;
            uint32_t nested = 0;
            if (vector_field(b, part, 7, 4, nested_data, nested) < 0) return CUGEO_GEOMETRY_CUDA_FGB_ROW_FLATBUFFER;
            if (nested) return CUGEO_GEOMETRY_CUDA_FGB_ROW_PARTS;
            Seq p;
            if (const unsigned part_code = sequence(c, b, part, p)) return part_code;
            charged += 4 + 4 * uint64_t(p.nends) + vertex_bytes * p.n;
            if (charged > b.len) return CUGEO_GEOMETRY_CUDA_FGB_ROW_CAPACITY;
            if (const unsigned part_code = polygon(b, p, v)) return part_code;
        }
        break;
    }
    }
    return code ? code : unsigned(CUGEO_GEOMETRY_CUDA_FGB_ROW_DECODED);
}

__device__ __forceinline__ bool admitted(uint32_t kind, unsigned family) {
    return kind == CUGEO_GEOMETRY_CUDA_ANY || (kind == CUGEO_GEOMETRY_CUDA_POINT) == (family == 1);
}

struct CountVisitor {
    Counts value{0, 0, 0};
    __device__ void part() { ++value.parts; }
    __device__ void ring(uint64_t, uint64_t, uint64_t, uint64_t n) { ++value.rings; value.vertices += n; }
    __device__ void point(double, double, double, double) {}
};

struct PointVisitor {
    double v[4] = {0.0, 0.0, 0.0, 0.0};
    bool nonempty = false;
    __device__ void part() {}
    __device__ void ring(uint64_t, uint64_t, uint64_t, uint64_t) {}
    __device__ void point(double x, double y, double z, double m) { v[0] = x; v[1] = y; v[2] = z; v[3] = m; nonempty = true; }
};

struct EmitVisitor {
    uint64_t part_index, ring_index, vertex, row;
    uint64_t* part_rings;
    uint64_t* ring_coordinates;
    Source* sources;
    __device__ void part() { part_rings[part_index++] = ring_index; }
    __device__ void ring(uint64_t xy, uint64_t z, uint64_t m, uint64_t n) {
        ring_coordinates[ring_index] = vertex;
        sources[ring_index++] = Source{xy, z, m, row};
        vertex += n;
    }
    __device__ void point(double, double, double, double) {}
};

__device__ __forceinline__ void store(double* coordinates, uint64_t vertex, double x, double y, double z, double m) {
    auto* out = reinterpret_cast<double2*>(coordinates + 4 * vertex);
    out[0] = make_double2(x, y);
    out[1] = make_double2(z, m);
}

__global__ void scan_kernel(const Column c, Counts* counts, uint32_t* status, cugeo_geometry_cuda_cpp_fgb_evidence* evidence) {
    __shared__ unsigned block_mask, block_axes;
    if (threadIdx.x == 0) { block_mask = 0; block_axes = 0; }
    __syncthreads();
    unsigned mask = 0, axes = 0;
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < c.rows;
         row += uint64_t(blockDim.x) * gridDim.x) {
        CountVisitor v;
        unsigned family = 0;
        unsigned code = walk(c, row, v, family);
        if (code == CUGEO_GEOMETRY_CUDA_FGB_ROW_DECODED && !admitted(c.kind, family)) code = CUGEO_GEOMETRY_CUDA_FGB_ROW_FAMILY_NOT_REQUESTED;
        const bool decoded = code == CUGEO_GEOMETRY_CUDA_FGB_ROW_DECODED;
        if (code >= CUGEO_GEOMETRY_CUDA_FGB_ROW_FIRST_FAILURE) fail(evidence, row, code);
        if (decoded) mask |= 1u << (family - 1);
        // As for WKB: a decoded row has the header dimension, a NULL row XY.
        if (decoded) axes |= 1u << c.dimension;
        else if (code == CUGEO_GEOMETRY_CUDA_FGB_ROW_NULL) axes |= CUGEO_GEOMETRY_CUDA_AXES_MASK_XY;
        counts[row] = decoded ? v.value : Counts{0, 0, 0};
        status[row] = code;
    }
    if (mask) atomicOr(&block_mask, mask);
    if (axes) atomicOr(&block_axes, axes);
    __syncthreads();
    if (threadIdx.x == 0) {
        if (block_mask) atomicOr(&evidence->family_mask, block_mask);
        if (block_axes) atomicOr(&evidence->axes_mask, block_axes);
        if (blockIdx.x == 0) counts[c.rows] = Counts{0, 0, 0};
    }
}

__global__ void points_kernel(const Column c, double* coordinates, uint8_t* states, uint8_t* dimensions) {
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < c.rows;
         row += uint64_t(blockDim.x) * gridDim.x) {
        PointVisitor v;
        unsigned family = 0;
        const unsigned code = walk(c, row, v, family);
        store(coordinates, row, v.v[0], v.v[1], v.v[2], v.v[3]);
        states[row] = code == CUGEO_GEOMETRY_CUDA_FGB_ROW_NULL ? CUGEO_GEOMETRY_CUDA_NULL : v.nonempty ? CUGEO_GEOMETRY_CUDA_NONEMPTY : CUGEO_GEOMETRY_CUDA_EMPTY;
        // NULL rows are XY, as WKB, WKT and Shapefile lay them out.
        dimensions[row] = uint8_t(code == CUGEO_GEOMETRY_CUDA_FGB_ROW_NULL ? unsigned(CUGEO_GEOMETRY_CUDA_XY) : c.dimension);
    }
}

// Row pass: per-row metadata, part/ring offsets and one source per ring.
// Cost is proportional to rings, not vertices.
__global__ void emit_kernel(const Column c, const Counts* counts, uint8_t* states, uint8_t* dimensions,
                            uint8_t* families, uint64_t* row_parts, uint64_t* part_rings, uint64_t parts,
                            uint64_t* ring_coordinates, uint64_t rings, uint64_t vertices, Source* sources,
                            uint8_t null_family) {
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < c.rows;
         row += uint64_t(blockDim.x) * gridDim.x) {
        const Counts base = counts[row], next = counts[row + 1];
        EmitVisitor v{base.parts, base.rings, base.vertices, row, part_rings, ring_coordinates, sources};
        unsigned family = 0;
        const unsigned code = walk(c, row, v, family);
        row_parts[row] = base.parts;
        const bool decoded = code == CUGEO_GEOMETRY_CUDA_FGB_ROW_DECODED;
        dimensions[row] = uint8_t(decoded ? c.dimension : unsigned(CUGEO_GEOMETRY_CUDA_XY));
        families[row] = decoded ? uint8_t(family) : null_family;
        states[row] = decoded ? cugeo_geometry_cuda::geometry::occupancy_state(next.vertices - base.vertices) : uint8_t(CUGEO_GEOMETRY_CUDA_NULL);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        row_parts[c.rows] = parts; part_rings[parts] = rings; ring_coordinates[rings] = vertices;
    }
}

// Vertex pass: each vertex finds its ring (ring_coordinates is strictly
// increasing, every ring holding at least one vertex) and gathers from the
// ring's source.
__global__ void gather_kernel(const Column c, const uint64_t* ring_coordinates, uint64_t rings,
                              const Source* sources, uint64_t vertices, double* coordinates, uint32_t* status,
                              cugeo_geometry_cuda_cpp_fgb_evidence* evidence) {
    for (uint64_t vertex = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; vertex < vertices;
         vertex += uint64_t(blockDim.x) * gridDim.x) {
        uint64_t lo = 0, hi = rings;
        while (hi - lo > 1) {
            const uint64_t mid = lo + (hi - lo) / 2;
            if (ring_coordinates[mid] <= vertex) lo = mid; else hi = mid;
        }
        const Source s = sources[lo];
        const uint64_t k = vertex - ring_coordinates[lo];
        const double x = ldf64(c.data + s.xy + 16 * k), y = ldf64(c.data + s.xy + 16 * k + 8);
        const double z = s.z == kAbsent ? 0.0 : ldf64(c.data + s.z + 8 * k);
        const double m = s.m == kAbsent ? 0.0 : ldf64(c.data + s.m + 8 * k);
        if (!isfinite(x) || !isfinite(y)) {
            atomicMax(status + s.row, unsigned(CUGEO_GEOMETRY_CUDA_FGB_ROW_NONFINITE));
            fail(evidence, s.row, CUGEO_GEOMETRY_CUDA_FGB_ROW_NONFINITE);
        }
        store(coordinates, vertex, x, y, z, m);
    }
}

__device__ __forceinline__ bool malformed(uint32_t code) {
    return code >= CUGEO_GEOMETRY_CUDA_FGB_ROW_FIRST_FAILURE && code != CUGEO_GEOMETRY_CUDA_FGB_ROW_UNSUPPORTED_TYPE &&
           code != CUGEO_GEOMETRY_CUDA_FGB_ROW_UNSUPPORTED_ORDINATE && code != CUGEO_GEOMETRY_CUDA_FGB_ROW_FAMILY_NOT_REQUESTED &&
           code != CUGEO_GEOMETRY_CUDA_FGB_ROW_CAPACITY;
}
__global__ void malformed_rows_kernel(const uint32_t* status, uint64_t rows, uint8_t* null_rows) {
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < rows;
         row += uint64_t(blockDim.x) * gridDim.x)
        if (malformed(status[row])) null_rows[row] = 1;
}

__global__ void export_status_kernel(const uint32_t* status, uint64_t rows, const uint8_t* skip, uint8_t* out) {
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < rows;
         row += uint64_t(blockDim.x) * gridDim.x)
        if (!skip || !skip[row]) out[row] = uint8_t(status[row]);
}

struct CountsSum {
    __host__ __device__ Counts operator()(const Counts& a, const Counts& b) const {
        return {a.parts + b.parts, a.rings + b.rings, a.vertices + b.vertices};
    }
};
inline unsigned blocks(uint64_t n) {
    return static_cast<unsigned>((n + 255) / 256 > 65535 ? 65535 : (n + 255) / 256);
}
static_assert(CUGEO_GEOMETRY_CUDA_CPP_FGB_SCAN_COUNT_LIMIT == uint64_t{INT_MAX} * 32, "struct-scan tile floor");
} // namespace

extern "C" int cugeo_geometry_cuda_cpp_fgb_scan_rows(const cugeo_geometry_cuda_cpp_fgb_column* column, cugeo_geometry_cuda_cpp_fgb_counts* counts,
                                       uint32_t* status, cugeo_geometry_cuda_cpp_fgb_evidence* evidence, void* stream,
                                       uint64_t* launches) {
    if (!column || !counts || column->geometry_type > 6 || column->dimension > 3) return cudaErrorInvalidValue;
    // Always launched (a grid of one for no rows): it writes the endpoint.
    scan_kernel<<<column->rows ? blocks(column->rows) : 1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        *column, counts, status, evidence);
    if (launches) ++*launches;
    return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_fgb_scan_scratch(uint64_t count, uint64_t* bytes, void* stream) {
    if (!bytes || count > CUGEO_GEOMETRY_CUDA_CPP_FGB_SCAN_COUNT_LIMIT) return cudaErrorInvalidValue;
    size_t value = 0;
    // int64_t(count) fixes CUB's offset type; the real scan uses the same cast.
    const auto status = cub::DeviceScan::ExclusiveScan(
        nullptr, value, static_cast<Counts*>(nullptr), static_cast<Counts*>(nullptr), CountsSum{},
        Counts{0, 0, 0}, int64_t(count), static_cast<cudaStream_t>(stream));
    *bytes = value;
    return status;
}
extern "C" int cugeo_geometry_cuda_cpp_fgb_exclusive_scan(cugeo_geometry_cuda_cpp_fgb_counts* values, uint64_t count, void* scratch,
                                            uint64_t scratch_bytes, void* stream, uint64_t* primitive_calls) {
    if (count > CUGEO_GEOMETRY_CUDA_CPP_FGB_SCAN_COUNT_LIMIT) return cudaErrorInvalidValue;
    size_t bytes = scratch_bytes;
    const auto status = cub::DeviceScan::ExclusiveScan(scratch, bytes, values, values, CountsSum{},
                                                       Counts{0, 0, 0}, int64_t(count),
                                                       static_cast<cudaStream_t>(stream));
    if (status == cudaSuccess && primitive_calls) ++*primitive_calls;
    return status;
}
extern "C" int cugeo_geometry_cuda_cpp_fgb_emit_points(const cugeo_geometry_cuda_cpp_fgb_column* column, double* coordinates,
                                         uint8_t* states, uint8_t* dimensions, void* stream,
                                         uint64_t* launches) {
    if (!column) return cudaErrorInvalidValue;
    if (!column->rows) return cudaSuccess;
    points_kernel<<<blocks(column->rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        *column, coordinates, states, dimensions);
    if (launches) ++*launches;
    return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_fgb_emit_regions(
    const cugeo_geometry_cuda_cpp_fgb_column* column, const cugeo_geometry_cuda_cpp_fgb_counts* counts, double* coordinates,
    uint8_t* states, uint8_t* dimensions, uint8_t* families, uint64_t* row_parts, uint64_t* part_rings,
    uint64_t parts, uint64_t* ring_coordinates, uint64_t rings, uint64_t vertices,
    cugeo_geometry_cuda_cpp_fgb_source* sources, uint32_t* status, cugeo_geometry_cuda_cpp_fgb_evidence* evidence, uint8_t null_family,
    void* stream, uint64_t* launches) {
    if (!column) return cudaErrorInvalidValue;
    const auto s = static_cast<cudaStream_t>(stream);
    emit_kernel<<<column->rows ? blocks(column->rows) : 1, 256, 0, s>>>(
        *column, counts, states, dimensions, families, row_parts, part_rings, parts, ring_coordinates, rings,
        vertices, sources, null_family);
    if (launches) ++*launches;
    if (const auto launch = cudaGetLastError()) return launch;
    if (vertices) {
        gather_kernel<<<blocks(vertices), 256, 0, s>>>(*column, ring_coordinates, rings, sources, vertices,
                                                        coordinates, status, evidence);
        if (launches) ++*launches;
    }
    return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_fgb_malformed_rows(const uint32_t* status, uint64_t rows, uint8_t* null_rows, void* stream,
                                            uint64_t* launches) {
    if (!rows) return cudaSuccess;
    malformed_rows_kernel<<<blocks(rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(status, rows, null_rows);
    if (launches) ++*launches;
    return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_fgb_export_status(const uint32_t* status, uint64_t rows, const uint8_t* skip, uint8_t* out,
                                           void* stream, uint64_t* launches) {
    if (!rows) return cudaSuccess;
    export_status_kernel<<<blocks(rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(status, rows, skip, out);
    if (launches) ++*launches;
    return cudaGetLastError();
}
