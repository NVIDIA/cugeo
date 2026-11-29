// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "make_valid_internal.cuh"

#include <cub/device/device_merge_sort.cuh>

namespace cugeo_geometry_cuda::make_valid::detail {
namespace {

using segments::thread_count;
using segments::thread_index;

struct Removed {
    const uint32_t* removed;
    const uint64_t* repair_of;
    Lines lines;
    __device__ bool operator()(uint64_t e) const {
        return removed[e] != 0 && repair_of[lines.row_of(e)] != kNone64;
    }
};

struct Remaining {
    const uint32_t* removed;
    const uint64_t* repair_of;
    Lines lines;
    __device__ bool operator()(uint64_t e) const {
        return removed[e] == 0 && repair_of[lines.row_of(e)] != kNone64;
    }
};

// out[r] = the first k with list[k] >= the first edge of repair r's subject
// (repairs + 1 entries).
__global__ void repair_offsets_kernel(const uint64_t* list, uint64_t n, Repairs repairs,
                                      Lines lines, uint64_t* out) {
    for (uint64_t r = thread_index(); r <= repairs.count; r += thread_count()) {
        if (r == repairs.count) {
            out[r] = n;
            continue;
        }
        out[r] = segments::first_at_least(0, n, lines.row_lines[repairs.subject[r]],
                                          [&](uint64_t i) { return list[i]; });
    }
}

__global__ void curve_sizes_kernel(const uint64_t* list, uint64_t n, Lines lines,
                                   uint64_t* sizes) {
    for (uint64_t k = thread_index(); k <= n; k += thread_count())
        sizes[k] = k < n ? lines.line_points[list[k] + 1] - lines.line_points[list[k]] : 0;
}

__global__ void curve_points_kernel(const uint64_t* list, uint64_t n, Lines lines,
                                    const uint64_t* offsets, double* xy) {
    for (uint64_t k = thread_index(); k < n; k += thread_count()) {
        const uint64_t begin = lines.line_points[list[k]];
        const uint64_t count = lines.line_points[list[k] + 1] - begin;
        for (uint64_t i = 0; i < count; ++i) {
            xy[2 * (offsets[k] + i)] = lines.xy[begin + i].x;
            xy[2 * (offsets[k] + i) + 1] = lines.xy[begin + i].y;
        }
    }
}

__global__ void repair_states_kernel(Repairs repairs, uint8_t* states) {
    for (uint64_t r = thread_index(); r < repairs.count; r += thread_count())
        states[r] = repairs.null[r] ? 0 : 2;
}

// A point of a repair's subject: a candidate (a ring of one point) or an
// exclusion (an edge vertex, the first coordinate as a cut edge point),
// which sorts first among equal points.
struct PointKey {
    uint64_t subject;
    double x, y;
    uint32_t candidate, reserved;
};

struct PointKeyLess {
    __device__ bool operator()(const PointKey& a, const PointKey& b) const {
        if (a.subject != b.subject) return a.subject < b.subject;
        if (a.x != b.x) return a.x < b.x;
        if (a.y != b.y) return a.y < b.y;
        return a.candidate < b.candidate;
    }
};

__device__ Point column_point(const geometry::GeometryColumn& z, uint64_t v) {
    return {z.coordinates[4 * v], z.coordinates[4 * v + 1]};
}

__global__ void collapsed_count_kernel(SubjectRings rings, const uint64_t* repair_of,
                                       uint64_t* candidates) {
    for (uint64_t g = thread_index(); g < rings.count; g += thread_count()) {
        const uint64_t j = rings.subject[g];
        if (rings.points[g] == 1 && repair_of[j] != kNone64)
            atomicAdd(reinterpret_cast<unsigned long long*>(candidates + j), 1ull);
    }
}

// Per subject: its keys (candidates, then, when it has any, every edge
// vertex and its cut edge point).
__global__ void key_counts_kernel(Subjects subjects, Lines lines, const uint64_t* candidates,
                                  uint64_t* counts) {
    for (uint64_t j = thread_index(); j <= subjects.count; j += thread_count()) {
        if (j == subjects.count) {
            counts[j] = 0;
            continue;
        }
        const uint64_t c = candidates[j];
        counts[j] = c ? c + lines.line_points[lines.row_lines[j + 1]] -
                            lines.line_points[lines.row_lines[j]] + subjects.cut_point[j]
                      : 0;
    }
}

__global__ void candidate_keys_kernel(geometry::GeometryColumn z, SubjectRings rings,
                                      const uint64_t* repair_of, const uint64_t* key_offsets,
                                      uint64_t* fill, PointKey* keys) {
    for (uint64_t g = thread_index(); g < rings.count; g += thread_count()) {
        const uint64_t j = rings.subject[g];
        if (rings.points[g] != 1 || repair_of[j] == kNone64) continue;
        const uint64_t at = key_offsets[j] +
                            atomicAdd(reinterpret_cast<unsigned long long*>(fill + j), 1ull);
        const Point p = column_point(z, z.ring_coordinates[rings.column_ring[g]]);
        keys[at] = {j, p.x, p.y, 1u, 0u};
    }
}

__global__ void exclusion_keys_kernel(Subjects subjects, Lines lines, const uint64_t* candidates,
                                      const uint64_t* key_offsets, PointKey* keys) {
    for (uint64_t v = thread_index(); v < lines.points; v += thread_count()) {
        const uint64_t j = lines.row_of(lines.line_of[v]);
        if (!candidates[j]) continue;
        const uint64_t at = key_offsets[j] + candidates[j] + (v - lines.row_point_begin(j));
        keys[at] = {j, lines.xy[v].x, lines.xy[v].y, 0u, 0u};
    }
    for (uint64_t j = thread_index(); j < subjects.count; j += thread_count()) {
        if (!candidates[j] || !subjects.cut_point[j]) continue;
        const uint64_t at = key_offsets[j + 1] - 1;
        keys[at] = {j, subjects.first[j].x, subjects.first[j].y, 0u, 0u};
    }
}

struct KeptPoint {
    const PointKey* keys;
    __device__ bool operator()(uint64_t k) const {
        const PointKey& a = keys[k];
        if (!a.candidate) return false;
        if (k == 0) return true;
        const PointKey& b = keys[k - 1];
        return b.subject != a.subject || b.x != a.x || b.y != a.y;
    }
};

__global__ void kept_points_kernel(const PointKey* keys, const uint64_t* kept, uint64_t n,
                                   Point* points, uint64_t* subject_of) {
    for (uint64_t k = thread_index(); k < n; k += thread_count()) {
        const PointKey& key = keys[kept[k]];
        points[k] = {key.x, key.y};
        subject_of[k] = key.subject;
    }
}

__global__ void point_rows_kernel(const uint64_t* subject_of, uint64_t n, Repairs repairs,
                                  uint64_t* out) {
    for (uint64_t r = thread_index(); r <= repairs.count; r += thread_count()) {
        if (r == repairs.count) {
            out[r] = n;
            continue;
        }
        out[r] = segments::first_at_least(0, n, repairs.subject[r],
                                          [&](uint64_t i) { return subject_of[i]; });
    }
}

}  // namespace

int area_curves(const Edges& edges, const uint32_t* removed, const Repairs& repairs, Scope& keep,
                region_union::Curves& out, Workspace& ws) {
    const auto stream = ws.stream;
    auto* list = keep.get<uint64_t>(edges.count);
    uint64_t n = 0;
    {
        Scope scope(ws);
        auto* selected = scope.get<uint64_t>(1);
        if (int s = segments::select_indices(edges.count,
                                             Removed{removed, repairs.repair_of, edges.lines},
                                             list, selected, ws, n))
            return s;
    }
    auto* curve_points = keep.get<uint64_t>(n + 1);
    auto* row_curves = keep.get<uint64_t>(repairs.count + 1);
    auto* states = keep.get<uint8_t>(repairs.count);
    curve_sizes_kernel<<<grid(n + 1), kThreads, 0, stream>>>(list, n, edges.lines, curve_points);
    repair_offsets_kernel<<<grid(repairs.count + 1), kThreads, 0, stream>>>(
        list, n, repairs, edges.lines, row_curves);
    ws.launches += 2;
    if (repairs.count) {
        repair_states_kernel<<<grid(repairs.count), kThreads, 0, stream>>>(repairs, states);
        ++ws.launches;
    }
    uint64_t points = 0;
    if (int s = exclusive_sum(curve_points, n + 1, ws, points)) return s;
    auto* xy = keep.get<double>(2 * points);
    if (n) {
        curve_points_kernel<<<grid(n), kThreads, 0, stream>>>(list, n, edges.lines, curve_points,
                                                              xy);
        ++ws.launches;
    }
    out = {xy, curve_points, row_curves, nullptr, states, repairs.count, n, points};
    return int(cudaGetLastError());
}

int remaining_lines(const Edges& edges, const uint32_t* removed, const Repairs& repairs,
                    Scope& keep, uint64_t*& line_edges, uint64_t*& line_rows, Workspace& ws) {
    line_edges = keep.get<uint64_t>(edges.count);
    line_rows = keep.get<uint64_t>(repairs.count + 1);
    uint64_t n = 0;
    {
        Scope scope(ws);
        auto* selected = scope.get<uint64_t>(1);
        if (int s = segments::select_indices(edges.count,
                                             Remaining{removed, repairs.repair_of, edges.lines},
                                             line_edges, selected, ws, n))
            return s;
    }
    repair_offsets_kernel<<<grid(repairs.count + 1), kThreads, 0, ws.stream>>>(
        line_edges, n, repairs, edges.lines, line_rows);
    ++ws.launches;
    return int(cudaGetLastError());
}

int collapse_points(const Request& request, const SubjectRings& rings, const Subjects& subjects,
                    const Edges& edges, const Repairs& repairs, Scope& keep, Point*& points,
                    uint64_t*& point_rows, Workspace& ws) {
    const auto stream = ws.stream;
    point_rows = keep.get<uint64_t>(repairs.count + 1);
    points = nullptr;
    Scope scope(ws);
    auto* candidates = scope.get<uint64_t>(subjects.count);
    auto* key_offsets = scope.get<uint64_t>(subjects.count + 1);
    if (int s = int(cudaMemsetAsync(candidates, 0, subjects.count * sizeof(uint64_t), stream)))
        return s;
    if (rings.count) {
        collapsed_count_kernel<<<grid(rings.count), kThreads, 0, stream>>>(
            rings, repairs.repair_of, candidates);
        ++ws.launches;
    }
    key_counts_kernel<<<grid(subjects.count + 1), kThreads, 0, stream>>>(subjects, edges.lines,
                                                                         candidates, key_offsets);
    ++ws.launches;
    uint64_t count = 0;
    if (int s = exclusive_sum(key_offsets, subjects.count + 1, ws, count)) return s;
    uint64_t kept_count = 0;
    uint64_t* kept = nullptr;
    PointKey* keys = nullptr;
    if (count) {
        keys = scope.get<PointKey>(count);
        auto* fill = scope.get<uint64_t>(subjects.count);
        if (int s = int(cudaMemsetAsync(fill, 0, subjects.count * sizeof(uint64_t), stream)))
            return s;
        candidate_keys_kernel<<<grid(rings.count), kThreads, 0, stream>>>(
            request.column, rings, repairs.repair_of, key_offsets, fill, keys);
        exclusion_keys_kernel<<<grid(edges.lines.points > subjects.count ? edges.lines.points
                                                                         : subjects.count),
                                kThreads, 0, stream>>>(subjects, edges.lines, candidates,
                                                       key_offsets, keys);
        ws.launches += 2;
        if (int s = segments::cub_call(ws, [&](void* temp, size_t& bytes) {
                return cub::DeviceMergeSort::SortKeys(temp, bytes, keys, int64_t(count),
                                                      PointKeyLess{}, stream);
            }))
            return s;
        kept = scope.get<uint64_t>(count);
        auto* selected = scope.get<uint64_t>(1);
        if (int s = segments::select_indices(count, KeptPoint{keys}, kept, selected, ws,
                                             kept_count))
            return s;
    }
    points = keep.get<Point>(kept_count);
    auto* subject_of = scope.get<uint64_t>(kept_count);
    if (kept_count) {
        kept_points_kernel<<<grid(kept_count), kThreads, 0, stream>>>(keys, kept, kept_count,
                                                                      points, subject_of);
        ++ws.launches;
    }
    point_rows_kernel<<<grid(repairs.count + 1), kThreads, 0, stream>>>(subject_of, kept_count,
                                                                        repairs, point_rows);
    ++ws.launches;
    return int(cudaGetLastError());
}

}  // namespace cugeo_geometry_cuda::make_valid::detail
