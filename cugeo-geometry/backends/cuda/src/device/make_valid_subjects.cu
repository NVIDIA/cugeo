// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "make_valid_internal.cuh"

#include "cugeo/geometry/cuda/api.h"

namespace cugeo_geometry_cuda::make_valid::detail {
namespace {

namespace planar = cugeo_geometry_cuda::geometry::planar;
using segments::last_at_most;
using segments::thread_count;
using segments::thread_index;

__device__ Point vertex(const geometry::GeometryColumn& z, uint64_t v) {
    return {z.coordinates[4 * v], z.coordinates[4 * v + 1]};
}

// The column's parts [first, last) of a column row.
__device__ void parts_of(const geometry::GeometryColumn& z, uint64_t source, uint64_t& first,
                         uint64_t& last) {
    first = z.row_parts[z.operand_rows.offset(source, false)];
    last = z.row_parts[z.operand_rows.offset(source, true)];
}

__global__ void admit_kernel(Request r, Facts input, uint64_t* refusal) {
    for (uint64_t i = thread_index(); i < r.count; i += thread_count()) {
        const uint64_t source = r.rows ? r.rows[i] : i;
        if (source == kNullRowId) continue;
        if (source >= input.rows) {
            refuse(refusal, i, kRowRange);
            continue;
        }
        if ((r.selected && !r.selected[i]) || input.states[source] == CUGEO_GEOMETRY_CUDA_NULL) continue;
        const uint8_t family = input.families ? input.families[source] : 1;
        if (family != 3 && family != 6) refuse(refusal, i, kFamily);
        else if (input.dimensions[source] != CUGEO_GEOMETRY_CUDA_XY) refuse(refusal, i, kDimension);
    }
}

// Every row id is inside the column and every demanded non-NULL row an XY
// Polygon or MultiPolygon (admit_kernel).
__global__ void plan_kernel(Request r, RowPlan* plans, uint64_t* ring_counts) {
    const auto& z = r.column;
    for (uint64_t i = thread_index(); i <= r.count; i += thread_count()) {
        if (i == r.count) {
            ring_counts[i] = 0;
            continue;
        }
        RowPlan p{};
        p.kind = kNullRow;
        p.subject = kNone64;
        uint64_t rings = 0;
        const uint64_t source = r.rows ? r.rows[i] : i;
        if ((!r.selected || r.selected[i]) && source != kNullRowId) {
            const uint64_t slot = z.operand_rows.slot(source);
            const uint8_t state = z.states[slot];
            if (state != CUGEO_GEOMETRY_CUDA_NULL) {
                p.source = source;
                p.slot = slot;
                p.family = z.families[slot];
                p.dimension = z.dimensions[slot];
                uint64_t first = 0, last = 0;
                parts_of(z, source, first, last);
                rings = state == CUGEO_GEOMETRY_CUDA_NONEMPTY ? z.part_rings[last] - z.part_rings[first] : 0;
                p.kind = rings ? kSubjectRow : kEmptyRow;
            }
        }
        plans[i] = p;
        ring_counts[i] = rings;
    }
}

struct IsSubject {
    const RowPlan* plans;
    __device__ bool operator()(uint64_t i) const { return plans[i].kind == kSubjectRow; }
};

__global__ void number_kernel(RowPlan* plans, const uint64_t* ring_offsets, uint64_t rows,
                              uint64_t count, const uint64_t* subject_row,
                              uint64_t* subject_rings) {
    for (uint64_t j = thread_index(); j <= count; j += thread_count()) {
        if (j == count) {
            subject_rings[j] = ring_offsets[rows];
            continue;
        }
        const uint64_t row = subject_row[j];
        plans[row].subject = j;
        subject_rings[j] = ring_offsets[row];
    }
}

__global__ void polygons_kernel(geometry::GeometryColumn z, const RowPlan* plans,
                                Subjects subjects, uint64_t* counts) {
    for (uint64_t j = thread_index(); j <= subjects.count; j += thread_count()) {
        if (j == subjects.count) {
            counts[j] = 0;
            continue;
        }
        uint64_t first = 0, last = 0;
        parts_of(z, plans[subjects.row[j]].source, first, last);
        counts[j] = last - first;
    }
}

__global__ void rings_kernel(geometry::GeometryColumn z, const RowPlan* plans, Subjects subjects,
                             SubjectRings rings, uint64_t* refusal) {
    for (uint64_t g = thread_index(); g <= rings.count; g += thread_count()) {
        if (g == rings.count) {
            rings.points[g] = 0;
            continue;
        }
        const uint64_t j = last_at_most(subjects.rings, subjects.count, g);
        const uint64_t row = subjects.row[j];
        uint64_t first_part = 0, last_part = 0;
        parts_of(z, plans[row].source, first_part, last_part);
        const uint64_t ring = z.part_rings[first_part] + (g - subjects.rings[j]);
        const uint64_t part =
            first_part + last_at_most(z.part_rings + first_part, last_part - first_part, ring);
        rings.subject[g] = j;
        rings.column_ring[g] = ring;
        rings.polygon[g] = subjects.polygon_base[j] + (part - first_part);
        rings.shell[g] = ring == z.part_rings[part];
        const uint64_t begin = z.ring_coordinates[ring], end = z.ring_coordinates[ring + 1];
        uint64_t distinct = 0;
        bool finite = true;
        for (uint64_t v = begin; v < end; ++v) {
            const Point p = vertex(z, v);
            finite &= isfinite(p.x) && isfinite(p.y);
            distinct += v == begin || !planar::same(p, vertex(z, v - 1));
        }
        rings.points[g] = distinct;
        if (end == begin || !planar::same(vertex(z, begin), vertex(z, end - 1)))
            refuse(refusal, row, kRing);
        else if (!finite)
            refuse(refusal, row, kCoordinate);
        if (distinct < 4) atomicOr(subjects.invalid + j, uint32_t(kTooFewPoints));
        if (g == subjects.rings[j]) {
            subjects.first[j] = end > begin ? vertex(z, begin) : Point{0.0, 0.0};
            subjects.first_collapsed[j] = distinct == 1;
        }
    }
}

__global__ void curve_flags_kernel(SubjectRings rings, uint64_t* is_curve) {
    for (uint64_t g = thread_index(); g <= rings.count; g += thread_count())
        is_curve[g] = g < rings.count && rings.points[g] >= 2;
}

__global__ void curve_sizes_kernel(SubjectRings rings, const uint64_t* curve_offsets,
                                   uint64_t curves, uint64_t* curve_ring, uint64_t* sizes) {
    for (uint64_t g = thread_index(); g <= rings.count; g += thread_count()) {
        if (g == rings.count) {
            sizes[curves] = 0;
            continue;
        }
        const bool curve = rings.points[g] >= 2;
        rings.curve_of[g] = curve ? curve_offsets[g] : kNone64;
        if (!curve) continue;
        curve_ring[curve_offsets[g]] = g;
        sizes[curve_offsets[g]] = rings.points[g];
    }
}

__global__ void curve_rows_kernel(Subjects subjects, const uint64_t* curve_offsets,
                                  uint64_t ring_count, uint64_t* row_lines) {
    for (uint64_t j = thread_index(); j <= subjects.count; j += thread_count())
        row_lines[j] = curve_offsets[j < subjects.count ? subjects.rings[j] : ring_count];
}

__global__ void curve_points_kernel(geometry::GeometryColumn z, SubjectRings rings, Lines curves,
                                    Point* xy, uint64_t* line_of) {
    for (uint64_t g = thread_index(); g < rings.count; g += thread_count()) {
        const uint64_t c = rings.curve_of[g];
        if (c == kNone64) continue;
        const uint64_t ring = rings.column_ring[g];
        const uint64_t begin = z.ring_coordinates[ring], end = z.ring_coordinates[ring + 1];
        uint64_t at = curves.line_points[c];
        for (uint64_t v = begin; v < end; ++v) {
            const Point p = vertex(z, v);
            if (v != begin && planar::same(p, vertex(z, v - 1))) continue;
            line_of[at] = c;
            xy[at++] = p;
        }
    }
}

struct CurvePoints {
    const Point* p;
    __device__ Point operator[](uint64_t i) const { return p[i]; }
};

__global__ void ccw_kernel(SubjectRings rings, Lines curves) {
    for (uint64_t g = thread_index(); g < rings.count; g += thread_count()) {
        const uint64_t c = rings.curve_of[g];
        const uint64_t n = rings.points[g];
        rings.ccw[g] = c != kNone64 && n >= 4 &&
                       planar::counterclockwise(CurvePoints{curves.xy + curves.line_points[c]}, n);
    }
}

}  // namespace

int admit_rows(const Request& request, const Facts& input, uint64_t* refusal,
               cudaStream_t stream, uint64_t* launches) {
    if (!request.count) return 0;
    admit_kernel<<<grid(request.count), kThreads, 0, stream>>>(request, input, refusal);
    ++*launches;
    return int(cudaGetLastError());
}

int plan_rows(const Request& request, RowPlan* plans, uint64_t* ring_counts,
              cudaStream_t stream, uint64_t* launches) {
    plan_kernel<<<grid(request.count + 1), kThreads, 0, stream>>>(request, plans, ring_counts);
    ++*launches;
    return int(cudaGetLastError());
}

int number_subjects(RowPlan* plans, const uint64_t* ring_offsets, uint64_t rows, uint64_t count,
                    const uint64_t* subject_row, uint64_t* subject_rings, cudaStream_t stream,
                    uint64_t* launches) {
    number_kernel<<<grid(count + 1), kThreads, 0, stream>>>(plans, ring_offsets, rows, count,
                                                            subject_row, subject_rings);
    ++*launches;
    return int(cudaGetLastError());
}

int count_polygons(const Request& request, const RowPlan* plans, const Subjects& subjects,
                   uint64_t* polygon_counts, cudaStream_t stream, uint64_t* launches) {
    polygons_kernel<<<grid(subjects.count + 1), kThreads, 0, stream>>>(request.column, plans,
                                                                       subjects, polygon_counts);
    ++*launches;
    return int(cudaGetLastError());
}

int describe_rings(const Request& request, const RowPlan* plans, const Subjects& subjects,
                   const SubjectRings& rings, uint64_t* refusal, cudaStream_t stream,
                   uint64_t* launches) {
    rings_kernel<<<grid(rings.count + 1), kThreads, 0, stream>>>(request.column, plans, subjects,
                                                                 rings, refusal);
    ++*launches;
    return int(cudaGetLastError());
}

int write_curves(const Request& request, const SubjectRings& rings, const Subjects& subjects,
                 Scope& keep, Lines& curves, uint64_t*& curve_ring, Workspace& ws) {
    const auto stream = ws.stream;
    auto* curve_offsets = keep.get<uint64_t>(rings.count + 1);
    curve_flags_kernel<<<grid(rings.count + 1), kThreads, 0, stream>>>(rings, curve_offsets);
    ++ws.launches;
    uint64_t count = 0;
    if (int s = exclusive_sum(curve_offsets, rings.count + 1, ws, count)) return s;
    curve_ring = keep.get<uint64_t>(count);
    auto* line_points = keep.get<uint64_t>(count + 1);
    curve_sizes_kernel<<<grid(rings.count + 1), kThreads, 0, stream>>>(rings, curve_offsets, count,
                                                                       curve_ring, line_points);
    ++ws.launches;
    uint64_t points = 0;
    if (int s = exclusive_sum(line_points, count + 1, ws, points)) return s;
    auto* row_lines = keep.get<uint64_t>(subjects.count + 1);
    curve_rows_kernel<<<grid(subjects.count + 1), kThreads, 0, stream>>>(subjects, curve_offsets,
                                                                         rings.count, row_lines);
    ++ws.launches;
    auto* xy = keep.get<Point>(points);
    auto* line_of = keep.get<uint64_t>(points);
    curves = {xy, line_points, row_lines, line_of, subjects.count, count, points};
    if (rings.count) {
        curve_points_kernel<<<grid(rings.count), kThreads, 0, stream>>>(request.column, rings,
                                                                         curves, xy, line_of);
        ccw_kernel<<<grid(rings.count), kThreads, 0, stream>>>(rings, curves);
        ws.launches += 2;
    }
    return int(cudaGetLastError());
}

int plan_subjects(const RowPlan* plans, uint64_t count, uint64_t* subject_row,
                  uint64_t& subjects, Workspace& ws) {
    Scope scope(ws);
    auto* selected = scope.get<uint64_t>(1);
    return segments::select_indices(count, IsSubject{plans}, subject_row, selected, ws, subjects);
}

}  // namespace cugeo_geometry_cuda::make_valid::detail
