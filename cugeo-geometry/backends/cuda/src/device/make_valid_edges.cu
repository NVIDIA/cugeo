// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Certified edges touch only at shared endpoints and stay within the exact
// predicates' range. Coincident copies retain the first edge's direction.
#include "make_valid_internal.cuh"

#include <cub/device/device_merge_sort.cuh>

namespace cugeo_geometry_cuda::make_valid::detail {
namespace {

namespace planar = cugeo_geometry_cuda::geometry::planar;
using region_union::detail::SegmentIndex;
using segments::thread_count;
using segments::thread_index;

// A run's end at a node and the run point next to it.
struct EndKey {
    uint64_t row;
    double x, y, dx, dy;
    uint64_t run;
    uint32_t reversed, reserved;
};

struct EndKeyLess {
    __device__ bool operator()(const EndKey& a, const EndKey& b) const {
        if (a.row != b.row) return a.row < b.row;
        if (a.x != b.x) return a.x < b.x;
        if (a.y != b.y) return a.y < b.y;
        if (a.dx != b.dx) return a.dx < b.dx;
        if (a.dy != b.dy) return a.dy < b.dy;
        if (a.run != b.run) return a.run < b.run;
        return a.reversed < b.reversed;
    }
};

__device__ bool same_end(const EndKey& a, const EndKey& b) {
    return a.row == b.row && a.x == b.x && a.y == b.y && a.dx == b.dx && a.dy == b.dy;
}

__device__ uint64_t run_size(const Lines& runs, uint64_t k) {
    return runs.line_points[k + 1] - runs.line_points[k];
}

__global__ void end_keys_kernel(Lines runs, const uint64_t* run_curve, EndKey* keys) {
    for (uint64_t k = thread_index(); k < runs.lines; k += thread_count()) {
        const uint64_t begin = runs.line_points[k], n = run_size(runs, k);
        if (run_curve[k] == kNone64 || n < 2) {
            keys[2 * k] = keys[2 * k + 1] = {UINT64_MAX, 0.0, 0.0, 0.0, 0.0, k, 0u, 0u};
            keys[2 * k + 1].reversed = 1;
            continue;
        }
        const uint64_t row = runs.row_of(k);
        const Point a = runs.xy[begin], b = runs.xy[begin + 1];
        const Point z = runs.xy[begin + n - 1], y = runs.xy[begin + n - 2];
        keys[2 * k] = {row, a.x, a.y, b.x, b.y, k, 0u, 0u};
        keys[2 * k + 1] = {row, z.x, z.y, y.x, y.y, k, 1u, 0u};
    }
}

// The group leader writes its group's least run to every member's end.
__global__ void groups_kernel(const EndKey* keys, uint64_t count, uint64_t* rep_end) {
    for (uint64_t i = thread_index(); i < count; i += thread_count()) {
        if (keys[i].row == UINT64_MAX) {
            rep_end[2 * keys[i].run + keys[i].reversed] = kNone64;
            continue;
        }
        if (i > 0 && same_end(keys[i - 1], keys[i])) continue;
        uint64_t last = i + 1, least = keys[i].run;
        while (last < count && same_end(keys[i], keys[last])) least = min(least, keys[last++].run);
        for (uint64_t m = i; m < last; ++m) rep_end[2 * keys[m].run + keys[m].reversed] = least;
    }
}

__device__ bool same_points(const Lines& runs, uint64_t a, uint64_t b) {
    const uint64_t n = run_size(runs, a);
    if (run_size(runs, b) != n) return false;
    const Point* p = runs.xy + runs.line_points[a];
    const Point* q = runs.xy + runs.line_points[b];
    bool forward = true, backward = true;
    for (uint64_t i = 0; i < n && (forward || backward); ++i) {
        forward &= planar::same(p[i], q[i]);
        backward &= planar::same(p[i], q[n - 1 - i]);
    }
    return forward || backward;
}

__global__ void copies_kernel(Lines runs, const uint64_t* rep_end, Subjects subjects,
                              uint64_t* copy_of, uint64_t* refusal) {
    for (uint64_t k = thread_index(); k < runs.lines; k += thread_count()) {
        const uint64_t a = rep_end[2 * k], b = rep_end[2 * k + 1];
        if (a == kNone64) {
            copy_of[k] = kNone64;
            continue;
        }
        const uint64_t least = min(a, b);
        copy_of[k] = least;
        const uint64_t j = runs.row_of(k);
        if (a != b || (least != k && !same_points(runs, k, least)))
            refuse(refusal, subjects.row[j], kNoding);
        if (least != k) atomicOr(subjects.invalid + j, uint32_t(kCopies));
    }
}

struct OwnCopy {
    const uint64_t* copy_of;
    __device__ bool operator()(uint64_t k) const { return copy_of[k] == k; }
};

// The first edge of each subject: the least e with edge_run[e] >= the
// subject's first run (S + 1 entries).
__global__ void edge_rows_kernel(Lines runs, const uint64_t* edge_run, uint64_t edges,
                                 uint64_t* row_edges) {
    for (uint64_t j = thread_index(); j <= runs.rows; j += thread_count()) {
        row_edges[j] = segments::first_at_least(0, edges, runs.row_lines[j],
                                                [&](uint64_t e) { return edge_run[e]; });
    }
}

__global__ void edge_sizes_kernel(Lines runs, const uint64_t* run_curve, const uint64_t* edge_run,
                                  uint64_t edges, uint64_t* sizes, uint64_t* edge_curve) {
    for (uint64_t e = thread_index(); e <= edges; e += thread_count()) {
        if (e == edges) {
            sizes[e] = 0;
            continue;
        }
        sizes[e] = run_size(runs, edge_run[e]);
        edge_curve[e] = run_curve[edge_run[e]];
    }
}

__global__ void edge_points_kernel(Lines runs, const uint64_t* edge_run, Edges out, Point* xy,
                                   uint64_t* line_of, uint64_t* directed_points,
                                   Point* directed_xy, uint64_t* directed_of) {
    const uint64_t edges = out.count;
    for (uint64_t e = thread_index(); e <= edges; e += thread_count()) {
        const uint64_t begin = out.lines.line_points[e];
        if (e == edges) {
            directed_points[2 * e] = 2 * begin;
            continue;
        }
        const uint64_t n = out.lines.line_points[e + 1] - begin;
        const Point* in = runs.xy + runs.line_points[edge_run[e]];
        directed_points[2 * e] = 2 * begin;
        directed_points[2 * e + 1] = 2 * begin + n;
        for (uint64_t i = 0; i < n; ++i) {
            xy[begin + i] = in[i];
            line_of[begin + i] = e;
            directed_xy[2 * begin + i] = in[i];
            directed_of[2 * begin + i] = 2 * e;
            directed_xy[2 * begin + n + i] = in[n - 1 - i];
            directed_of[2 * begin + n + i] = 2 * e + 1;
        }
    }
}

__global__ void double_rows_kernel(const uint64_t* row_edges, uint64_t rows,
                                   uint64_t* directed_rows) {
    for (uint64_t j = thread_index(); j <= rows; j += thread_count())
        directed_rows[j] = 2 * row_edges[j];
}

__global__ void band_refusals_kernel(const uint8_t* row_ok, Subjects subjects,
                                     uint64_t* refusal) {
    for (uint64_t j = thread_index(); j < subjects.count; j += thread_count())
        if (!row_ok[j]) refuse(refusal, subjects.row[j], kCoordinate);
}

__global__ void bad_refusals_kernel(Lines lines, const uint8_t* bad, Subjects subjects,
                                    uint64_t* refusal) {
    for (uint64_t e = thread_index(); e < lines.lines; e += thread_count())
        if (bad[e]) refuse(refusal, subjects.row[lines.row_of(e)], kNoding);
}

// A warp per subject whose first ring collapsed: is its first coordinate
// on a segment (or a point) of one of its edges?
__global__ void cut_points_kernel(Lines lines, Subjects subjects) {
    const unsigned lane = threadIdx.x & 31;
    for (uint64_t j = thread_index() >> 5; j < subjects.count; j += thread_count() >> 5) {
        if (!subjects.first_collapsed[j]) {
            if (lane == 0) subjects.cut_point[j] = 0;
            continue;
        }
        const Point p = subjects.first[j];
        const uint64_t begin = lines.line_points[lines.row_lines[j]];
        const uint64_t end = lines.line_points[lines.row_lines[j + 1]];
        bool on = false;
        for (uint64_t v = begin + lane; v < end; v += 32) {
            if (planar::same(lines.xy[v], p)) on = true;
            if (!lines.segment(v)) continue;
            const Point a = lines.xy[v], b = lines.xy[v + 1];
            if (planar::in_box(a, b, p) && planar::orientation_index(a, b, p) == 0) on = true;
        }
        on = __any_sync(0xffffffffu, on);
        if (lane == 0) subjects.cut_point[j] = !on;
    }
}

}  // namespace

int find_copies(const Lines& runs, const uint64_t* run_curve, const Subjects& subjects,
                uint64_t* copy_of, uint64_t* refusal, Workspace& ws) {
    if (!runs.lines) return 0;
    Scope scope(ws);
    const uint64_t count = 2 * runs.lines;
    auto* keys = scope.get<EndKey>(count);
    auto* rep_end = scope.get<uint64_t>(count);
    end_keys_kernel<<<grid(runs.lines), kThreads, 0, ws.stream>>>(runs, run_curve, keys);
    ++ws.launches;
    if (int s = segments::cub_call(ws, [&](void* temp, size_t& bytes) {
            return cub::DeviceMergeSort::SortKeys(temp, bytes, keys, int64_t(count), EndKeyLess{},
                                                  ws.stream);
        }))
        return s;
    groups_kernel<<<grid(count), kThreads, 0, ws.stream>>>(keys, count, rep_end);
    copies_kernel<<<grid(runs.lines), kThreads, 0, ws.stream>>>(runs, rep_end, subjects, copy_of,
                                                                refusal);
    ws.launches += 2;
    return int(cudaGetLastError());
}

int build_edges(const Lines& runs, const uint64_t* run_curve, const uint64_t* copy_of,
                uint64_t subjects, Scope& keep, Edges& out, Workspace& ws) {
    const auto stream = ws.stream;
    out.edge_run = keep.get<uint64_t>(runs.lines);
    {
        Scope count_scope(ws);
        auto* selected = count_scope.get<uint64_t>(1);
        if (int s = segments::select_indices(runs.lines, OwnCopy{copy_of}, out.edge_run, selected,
                                             ws, out.count))
            return s;
    }
    const uint64_t edges = out.count;
    out.edge_curve = keep.get<uint64_t>(edges);
    auto* line_points = keep.get<uint64_t>(edges + 1);
    auto* row_edges = keep.get<uint64_t>(subjects + 1);
    edge_sizes_kernel<<<grid(edges + 1), kThreads, 0, stream>>>(runs, run_curve, out.edge_run,
                                                                edges, line_points, out.edge_curve);
    edge_rows_kernel<<<grid(subjects + 1), kThreads, 0, stream>>>(runs, out.edge_run, edges,
                                                                  row_edges);
    ws.launches += 2;
    uint64_t points = 0;
    if (int s = exclusive_sum(line_points, edges + 1, ws, points)) return s;
    auto* xy = keep.get<Point>(points);
    auto* line_of = keep.get<uint64_t>(points);
    auto* directed_points = keep.get<uint64_t>(2 * edges + 1);
    auto* directed_rows = keep.get<uint64_t>(subjects + 1);
    auto* directed_xy = keep.get<Point>(2 * points);
    auto* directed_of = keep.get<uint64_t>(2 * points);
    out.lines = {xy, line_points, row_edges, line_of, subjects, edges, points};
    out.directed = {directed_xy, directed_points, directed_rows, directed_of,
                    subjects,    2 * edges,       2 * points};
    edge_points_kernel<<<grid(edges + 1), kThreads, 0, stream>>>(
        runs, out.edge_run, out, xy, line_of, directed_points, directed_xy, directed_of);
    double_rows_kernel<<<grid(subjects + 1), kThreads, 0, stream>>>(row_edges, subjects,
                                                                    directed_rows);
    ws.launches += 2;
    return int(cudaGetLastError());
}

int certify_edges(const Lines& curves, const Edges& edges, const Subjects& subjects,
                  uint64_t chunk_pairs, uint64_t* refusal, Workspace& ws) {
    if (!subjects.count) return 0;
    Scope scope(ws);
    auto* row_ok = scope.get<uint8_t>(subjects.count);
    if (int s = region_union::detail::guard_rows(curves, edges.lines, row_ok, ws.stream,
                                                 &ws.launches))
        return s;
    band_refusals_kernel<<<grid(subjects.count), kThreads, 0, ws.stream>>>(row_ok, subjects,
                                                                           refusal);
    ++ws.launches;
    if (!edges.count) return int(cudaGetLastError());
    SegmentIndex index;
    if (int s = region_union::detail::build_segment_index(edges.lines, scope, index)) return s;
    if (!index.usable) return int(cudaErrorInvalidValue);
    auto* bad = scope.get<uint8_t>(edges.count);
    if (int s = region_union::detail::certify_runs(edges.lines, index, row_ok, chunk_pairs, bad,
                                                   ws))
        return s;
    bad_refusals_kernel<<<grid(edges.count), kThreads, 0, ws.stream>>>(edges.lines, bad,
                                                                       subjects, refusal);
    ++ws.launches;
    return int(cudaGetLastError());
}

int find_cut_points(const Edges& edges, const Subjects& subjects, cudaStream_t stream,
                    uint64_t* launches) {
    if (!subjects.count) return 0;
    cut_points_kernel<<<grid(subjects.count, kThreads / 32), kThreads, 0, stream>>>(edges.lines,
                                                                                    subjects);
    ++*launches;
    return int(cudaGetLastError());
}

}  // namespace cugeo_geometry_cuda::make_valid::detail
