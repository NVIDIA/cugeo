// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "make_valid_internal.cuh"

#include "cugeo/geometry/cuda/api.h"

namespace cugeo_geometry_cuda::make_valid::detail {
namespace {

using segments::thread_count;
using segments::thread_index;

constexpr uint64_t kHeader = 9;  // byte order, type, count
constexpr uint64_t kPoint = 21;
enum Family : uint8_t {
    kPointFamily = 1,
    kLineFamily = 2,
    kPolygonFamily = 3,
    kMultiPointFamily = 4,
    kMultiLineFamily = 5,
    kMultiPolygonFamily = 6,
    kCollectionFamily = 7,
};

// A repaired row's members.
struct Repair {
    uint64_t parts_begin, parts_end;  // area parts (region union output)
    uint64_t lines_begin, lines_end;  // in line_edges
    uint64_t points_begin, points_end;
    bool cut_point;
    Point first;
    uint8_t input_family;
};

__device__ Repair repair_of(const WkbSources& s, uint64_t r, uint8_t family) {
    Repair out{};
    out.parts_begin = s.area.row_parts[r];
    out.parts_end = s.area.row_parts[r + 1];
    out.lines_begin = s.line_rows[r];
    out.lines_end = s.line_rows[r + 1];
    out.points_begin = s.point_rows[r];
    out.points_end = s.point_rows[r + 1];
    const uint64_t j = s.repaired_subject[r];
    out.cut_point = s.cut_point[j] != 0;
    out.first = s.first[j];
    out.input_family = family;
    return out;
}

__device__ uint64_t line_points(const WkbSources& s, uint64_t k) {
    const uint64_t e = s.line_edges[k];
    return s.edges.line_points[e + 1] - s.edges.line_points[e];
}

__device__ uint64_t area_polygon_bytes(const region_union::Output& a, uint64_t part) {
    uint64_t bytes = kHeader;
    for (uint64_t k = a.part_rings[part]; k < a.part_rings[part + 1]; ++k)
        bytes += 4 + 16 * (a.ring_coordinates[k + 1] - a.ring_coordinates[k]);
    return bytes;
}

__device__ uint64_t column_polygon_bytes(const geometry::GeometryColumn& z, uint64_t part) {
    uint64_t bytes = kHeader;
    for (uint64_t k = z.part_rings[part]; k < z.part_rings[part + 1]; ++k)
        bytes += 4 + 16 * (z.ring_coordinates[k + 1] - z.ring_coordinates[k]);
    return bytes;
}

// The repaired row's root family and its members' counts.
struct Shape {
    uint64_t areas, lines, points;
    bool cut_point;
    uint8_t area_family, cut_family, point_family;
    uint32_t members;
    uint8_t root;
    bool wrapped;
};

__device__ Shape shape_of(const Repair& r) {
    Shape s{};
    s.areas = r.parts_end - r.parts_begin;
    s.lines = r.lines_end - r.lines_begin;
    s.points = r.points_end - r.points_begin;
    s.cut_point = r.cut_point;
    const uint64_t cut = s.lines + (s.cut_point ? 1 : 0);
    s.area_family = s.areas == 1 ? kPolygonFamily : kMultiPolygonFamily;
    s.cut_family = cut == 1 ? (s.lines ? kLineFamily : kPointFamily)
                            : (s.cut_point ? kCollectionFamily : kMultiLineFamily);
    s.point_family = s.points == 1 ? kPointFamily : kMultiPointFamily;
    s.members = (s.areas ? 1 : 0) + (cut ? 1 : 0) + (s.points ? 1 : 0);
    if (s.members > 1) s.root = kCollectionFamily;
    else if (s.areas) s.root = s.area_family;
    else if (cut) s.root = s.cut_family;
    else s.root = s.point_family;
    s.wrapped = r.input_family == kMultiPolygonFamily &&
                (s.root == kPointFamily || s.root == kLineFamily || s.root == kPolygonFamily);
    return s;
}

__device__ uint8_t multi_of(uint8_t family) { return family + 3; }

__device__ uint64_t repair_bytes(const WkbSources& s, const Repair& r, const Shape& shape) {
    uint64_t area = 0, cut = 0, points = 0;
    if (shape.areas) {
        for (uint64_t p = r.parts_begin; p < r.parts_end; ++p)
            area += area_polygon_bytes(s.area, p);
        if (shape.areas > 1) area += kHeader;
    }
    for (uint64_t k = r.lines_begin; k < r.lines_end; ++k) cut += kHeader + 16 * line_points(s, k);
    if (shape.cut_point) cut += kPoint;
    if (shape.lines + (shape.cut_point ? 1 : 0) > 1) cut += kHeader;
    if (shape.points) points = kPoint * shape.points + (shape.points > 1 ? kHeader : 0);
    uint64_t bytes = area + cut + points;
    if (shape.members > 1 || shape.wrapped) bytes += kHeader;
    return bytes;
}

__device__ uint64_t row_bytes(const WkbSources& s, uint64_t i, uint8_t& state, uint8_t& family) {
    const RowPlan& plan = s.plans[i];
    state = CUGEO_GEOMETRY_CUDA_NULL;
    family = 0;
    if (plan.kind == kNullRow) return 0;
    if (plan.kind == kEmptyRow) {
        state = CUGEO_GEOMETRY_CUDA_EMPTY;
        family = plan.family;
        return kHeader;
    }
    const uint64_t j = plan.subject;
    const geometry::GeometryColumn& z = s.column;
    if (!s.invalid[j]) {
        state = CUGEO_GEOMETRY_CUDA_NONEMPTY;
        family = plan.family;
        const uint64_t first = z.row_parts[z.operand_rows.offset(plan.source, false)];
        const uint64_t last = z.row_parts[z.operand_rows.offset(plan.source, true)];
        uint64_t bytes = plan.family == kMultiPolygonFamily ? kHeader : 0;
        for (uint64_t p = first; p < last; ++p) bytes += column_polygon_bytes(z, p);
        return bytes;
    }
    const uint64_t r = s.repair_of[j];
    if (s.null_repair[r]) return 0;
    const Repair repair = repair_of(s, r, plan.family);
    const Shape shape = shape_of(repair);
    state = CUGEO_GEOMETRY_CUDA_NONEMPTY;
    family = shape.wrapped ? multi_of(shape.root) : shape.root;
    return repair_bytes(s, repair, shape);
}

__global__ void sizes_kernel(WkbSources s, uint64_t* sizes, uint32_t* family_mask) {
    uint32_t mask = 0;
    for (uint64_t i = thread_index(); i <= s.count; i += thread_count()) {
        if (i == s.count) {
            sizes[i] = 0;
            continue;
        }
        uint8_t state = 0, family = 0;
        sizes[i] = row_bytes(s, i, state, family);
        if (family) mask |= 1u << (family - 1);
    }
    if (mask) atomicOr(family_mask, mask);
}

// The warp's writer: lane 0 writes headers and counts, all lanes copy
// coordinates; `at` advances alike in every lane.
struct Writer {
    uint8_t* out;
    uint64_t at;
    unsigned lane;
    __device__ void bytes(const void* value, unsigned n) {
        if (lane == 0) {
            const auto* b = static_cast<const uint8_t*>(value);
            for (unsigned k = 0; k < n; ++k) out[at + k] = b[k];
        }
        at += n;
    }
    __device__ void u32(uint32_t v) { bytes(&v, 4); }
    __device__ void header(uint8_t family, uint64_t count) {
        const uint8_t order = 1;
        bytes(&order, 1);
        u32(family);
        u32(uint32_t(count));
    }
    __device__ void point(Point p) {
        const uint8_t order = 1;
        bytes(&order, 1);
        u32(kPointFamily);
        bytes(&p.x, 8);
        bytes(&p.y, 8);
    }
    // n points; point(k) gives point k.
    template <class At>
    __device__ void coordinates(uint64_t n, At point_at) {
        for (uint64_t k = lane; k < n; k += 32) {
            const Point p = point_at(k);
            uint8_t* o = out + at + 16 * k;
            const auto* x = reinterpret_cast<const uint8_t*>(&p.x);
            const auto* y = reinterpret_cast<const uint8_t*>(&p.y);
            for (unsigned b = 0; b < 8; ++b) {
                o[b] = x[b];
                o[8 + b] = y[b];
            }
        }
        at += 16 * n;
    }
};

__device__ void write_column_polygon(Writer& w, const geometry::GeometryColumn& z, uint64_t part) {
    w.header(kPolygonFamily, z.part_rings[part + 1] - z.part_rings[part]);
    for (uint64_t k = z.part_rings[part]; k < z.part_rings[part + 1]; ++k) {
        const uint64_t begin = z.ring_coordinates[k];
        const uint64_t n = z.ring_coordinates[k + 1] - begin;
        w.u32(uint32_t(n));
        w.coordinates(n, [&](uint64_t i) {
            return Point{z.coordinates[4 * (begin + i)], z.coordinates[4 * (begin + i) + 1]};
        });
    }
}

__device__ void write_area_polygon(Writer& w, const region_union::Output& a, uint64_t part) {
    w.header(kPolygonFamily, a.part_rings[part + 1] - a.part_rings[part]);
    for (uint64_t k = a.part_rings[part]; k < a.part_rings[part + 1]; ++k) {
        const uint64_t begin = a.ring_coordinates[k];
        const uint64_t n = a.ring_coordinates[k + 1] - begin;
        w.u32(uint32_t(n));
        w.coordinates(n, [&](uint64_t i) {
            return Point{a.coordinates[4 * (begin + i)], a.coordinates[4 * (begin + i) + 1]};
        });
    }
}

__device__ void write_repair(Writer& w, const WkbSources& s, const Repair& r, const Shape& shape) {
    if (shape.wrapped) w.header(multi_of(shape.root), 1);
    else if (shape.members > 1) w.header(kCollectionFamily, shape.members);
    if (shape.areas) {
        if (shape.areas > 1) w.header(kMultiPolygonFamily, shape.areas);
        for (uint64_t p = r.parts_begin; p < r.parts_end; ++p) write_area_polygon(w, s.area, p);
    }
    const uint64_t cut = shape.lines + (shape.cut_point ? 1 : 0);
    if (cut > 1) w.header(shape.cut_family, cut);
    for (uint64_t k = r.lines_begin; k < r.lines_end; ++k) {
        const uint64_t e = s.line_edges[k];
        const uint64_t begin = s.edges.line_points[e];
        const uint64_t n = s.edges.line_points[e + 1] - begin;
        w.header(kLineFamily, n);
        w.coordinates(n, [&](uint64_t i) { return s.edges.xy[begin + i]; });
    }
    if (shape.cut_point) w.point(r.first);
    if (shape.points > 1) w.header(kMultiPointFamily, shape.points);
    for (uint64_t k = r.points_begin; k < r.points_end; ++k) w.point(s.points[k]);
}

__global__ void write_kernel(WkbSources s, const uint64_t* offsets, WkbOutput out) {
    const unsigned lane = threadIdx.x & 31;
    for (uint64_t i = thread_index() >> 5; i < s.count; i += thread_count() >> 5) {
        uint8_t state = 0, family = 0;
        row_bytes(s, i, state, family);
        if (lane == 0) {
            out.states[i] = state;
            out.families[i] = family;
            out.dimensions[i] = CUGEO_GEOMETRY_CUDA_XY;
            out.offsets[i] = int64_t(offsets[i]);
            if (i + 1 == s.count) out.offsets[i + 1] = int64_t(offsets[i + 1]);
        }
        if (state == CUGEO_GEOMETRY_CUDA_NULL) continue;
        Writer w{out.payload, offsets[i], lane};
        const RowPlan& plan = s.plans[i];
        if (plan.kind == kEmptyRow) {
            w.header(plan.family, 0);
            continue;
        }
        const uint64_t j = plan.subject;
        const geometry::GeometryColumn& z = s.column;
        if (!s.invalid[j]) {
            const uint64_t first = z.row_parts[z.operand_rows.offset(plan.source, false)];
            const uint64_t last = z.row_parts[z.operand_rows.offset(plan.source, true)];
            if (plan.family == kMultiPolygonFamily) w.header(kMultiPolygonFamily, last - first);
            for (uint64_t p = first; p < last; ++p) write_column_polygon(w, z, p);
            continue;
        }
        const Repair repair = repair_of(s, s.repair_of[j], plan.family);
        write_repair(w, s, repair, shape_of(repair));
    }
}

}  // namespace

int wkb_sizes(const WkbSources& sources, uint64_t* sizes, uint32_t* family_mask,
              cudaStream_t stream, uint64_t* launches) {
    sizes_kernel<<<grid(sources.count + 1), kThreads, 0, stream>>>(sources, sizes, family_mask);
    ++*launches;
    return int(cudaGetLastError());
}

int wkb_write(const WkbSources& sources, const uint64_t* offsets, const WkbOutput& out,
              cudaStream_t stream, uint64_t* launches) {
    if (!sources.count) {
        auto status = cudaMemsetAsync(out.offsets, 0, sizeof(int64_t), stream);
        return int(status);
    }
    write_kernel<<<grid(sources.count, kThreads / 32), kThreads, 0, stream>>>(sources, offsets,
                                                                              out);
    ++*launches;
    return int(cudaGetLastError());
}

}  // namespace cugeo_geometry_cuda::make_valid::detail
