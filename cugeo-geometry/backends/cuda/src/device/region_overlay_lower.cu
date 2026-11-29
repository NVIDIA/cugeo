// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Left weight 1 and right weight 4 encode each operand's location as its
// own depth bit on either side of an edge.
#include "region_overlay.h"

#include "../geometry/grid_predicates.cuh"
#include "segments/primitives.cuh"

#include <cub/device/device_merge_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda/iterator>

namespace cugeo_geometry_cuda::overlay {
namespace {

using region_union::ProbedEdges;
using segments::first_at_least;
using segments::grid;
using segments::kThreads;
using segments::last_at_most;
using segments::thread_count;
using segments::thread_index;

// An operand's dimension on a merged edge.
enum Dim : int { kNotPart = 0, kCollapse = 1, kBoundary = 2 };
// What a merged edge is (LowerParts::probed's flags).
constexpr uint8_t kResultLine = 1, kInArea = 2;
// What a row's latest observation keeps (LowerParts' marks): a part, or
// only lines a result polygon of the row drops.
constexpr uint32_t kMarkPart = 1, kMarkInArea = 2;
// What an edge is at its ends, for the result points.
constexpr uint32_t kBoundsLeft = 1, kBoundsRight = 2, kInResult = 4;
constexpr uint64_t kNoRow = UINT64_MAX;

struct NodeEnd {
    uint64_t row;  // the observation's row, kNoRow for no merged edge
    double x, y;
    uint32_t flags, reserved;
};

struct NodeOrder {
    __device__ bool operator()(const NodeEnd& a, const NodeEnd& b) const {
        if (a.row != b.row) return a.row < b.row;
        if (a.x != b.x) return a.x < b.x;
        return a.y < b.y;
    }
};

// Whether the operation's result holds a location, from the operands' locations (1 interior).
__device__ bool result_of(uint32_t operation, int a, int b) {
    switch (operation) {
        case kIntersection: return a && b;
        case kUnion: return a || b;
        case kDifference: return a && !b;
        default: return a != b;
    }
}

__device__ uint64_t column_row(const ProbedEdges& e, uint64_t r) {
    return e.first_row + (e.row_ids ? e.row_ids[r] : r);
}

__device__ double2 point_of(const ProbedEdges& e, uint64_t r, uint64_t i) {
    double2 p{e.xy[2 * i], e.xy[2 * i + 1]};
    if (e.unit && e.unit[r] != geometry::grid::kNoFrame)
        p = {ldexp(p.x, e.unit[r]), ldexp(p.y, e.unit[r])};
    return p;
}

__global__ void owner_kernel(ProbedEdges e, uint32_t batch, uint32_t* owner, uint32_t* marks) {
    for (uint64_t r = thread_index(); r < e.rows; r += thread_count()) {
        const uint64_t row = column_row(e, r);
        owner[row] = batch;
        if (marks) marks[row] = 0;
    }
}

// copies[m] gains bit 1 (left) or 2 (right) for each copy of merged edge m.
__global__ void copies_kernel(ProbedEdges e, uint32_t* copies) {
    for (uint64_t k = thread_index(); k < e.edges; k += thread_count()) {
        if (e.edge_points[k + 1] - e.edge_points[k] < 2) continue;
        const int weight = e.weights ? e.weights[e.run_curve[k]] : 1;
        atomicOr(copies + e.representative[k],
                 weight == kRightWeight || weight == -kRightWeight ? 2u : 1u);
    }
}

// The label of merged edge k from its operands' copies and its depths, and
// whether the reference keeps it as a result line (kResultLine, with kInArea
// where a result polygon of the row would drop it), counted into
// line_points or marked on its row; its ends' flags.
__global__ void classify_kernel(ProbedEdges e, uint32_t operation, const uint32_t* copies,
                                uint8_t* flags, NodeEnd* ends,
                                unsigned long long* line_points, uint32_t* marks) {
    for (uint64_t k = thread_index(); k < e.edges; k += thread_count()) {
        const uint64_t begin = e.edge_points[k], end = e.edge_points[k + 1];
        if (end - begin < 2 || e.representative[k] != k) {
            flags[k] = 0;
            if (ends) ends[2 * k] = ends[2 * k + 1] = {kNoRow, 0.0, 0.0, 0u, 0u};
            continue;
        }
        const int left = e.depths[2 * k], right = e.depths[2 * k + 1];
        const int a_left = left & kLeftWeight ? 1 : 0, a_right = right & kLeftWeight ? 1 : 0;
        const int b_left = left & kRightWeight ? 1 : 0, b_right = right & kRightWeight ? 1 : 0;
        const auto dim = [](bool part, int l, int r) {
            return !part ? kNotPart : (l != r ? kBoundary : kCollapse);
        };
        const int a = dim(copies[k] & 1u, a_left, a_right);
        const int b = dim(copies[k] & 2u, b_left, b_right);
        // A collapse or a part not of the operand lies on one side of it.
        const bool area_edge =
            result_of(operation, a_left, b_left) != result_of(operation, a_right, b_right);
        uint8_t flag = 0;
        if (!area_edge && !(a == kBoundary && b == kNotPart) &&
            !(b == kBoundary && a == kNotPart) && !(a == kCollapse && a_left) &&
            !(b == kCollapse && b_left)) {
            bool keep;
            bool in_area = false;
            if (operation != kIntersection &&
                ((a == kCollapse && b == kNotPart && b_left) ||
                 (b == kCollapse && a == kNotPart && a_left))) {
                keep = false;
            } else if (operation == kIntersection && a == kBoundary && b == kBoundary &&
                       a_right != b_right) {
                keep = true;
            } else {
                in_area = operation != kIntersection &&
                          (a == kBoundary || (a == kNotPart && a_left));
                keep = result_of(operation, a != kNotPart ? 1 : a_left,
                                 b != kNotPart ? 1 : b_left);
            }
            if (keep) flag = kResultLine | (in_area ? kInArea : 0);
        }
        flags[k] = flag;
        if (flag && line_points) atomicAdd(line_points, (unsigned long long)(end - begin));
        if (!ends && !(flag && marks)) continue;
        const uint64_t row = last_at_most(e.row_edges, e.rows, k);
        if (flag && marks)
            atomicOr(marks + column_row(e, row), flag & kInArea ? kMarkInArea : kMarkPart);
        if (!ends) continue;
        const uint32_t end_flags = (a == kBoundary ? kBoundsLeft : 0u) |
                                   (b == kBoundary ? kBoundsRight : 0u) |
                                   (area_edge || flag ? kInResult : 0u);
        ends[2 * k] = {row, e.xy[2 * begin], e.xy[2 * begin + 1], end_flags, 0};
        ends[2 * k + 1] = {row, e.xy[2 * end - 2], e.xy[2 * end - 1], end_flags, 0};
    }
}

// points[i] = 1 at the first end of each node that is a result point,
// which marks its row.
__global__ void nodes_kernel(ProbedEdges edges, const NodeEnd* ends, uint64_t count,
                             uint8_t* points, uint32_t* marks) {
    for (uint64_t i = thread_index(); i < count; i += thread_count()) {
        const NodeEnd e = ends[i];
        bool first = e.row != kNoRow;
        if (first && i > 0) {
            const NodeEnd p = ends[i - 1];
            first = !(p.row == e.row && p.x == e.x && p.y == e.y);
        }
        uint32_t flags = 0;
        for (uint64_t j = i; first && j < count; ++j) {
            const NodeEnd f = ends[j];
            if (f.row != e.row || f.x != e.x || f.y != e.y) break;
            flags |= f.flags;
        }
        const bool point = first &&
                           (flags & (kBoundsLeft | kBoundsRight)) == (kBoundsLeft | kBoundsRight) &&
                           !(flags & kInResult);
        points[i] = point;
        if (point && marks) atomicOr(marks + column_row(edges, e.row), kMarkPart);
    }
}

struct Flagged {
    const uint8_t* flags;
    __device__ bool operator()(uint64_t k) const { return flags[k] != 0; }
};

struct LinePoints {
    const ProbedEdges e;
    const uint64_t* lines;
    __device__ uint64_t operator()(uint64_t i) const {
        return e.edge_points[lines[i] + 1] - e.edge_points[lines[i]];
    }
};

// A warp per line: its part and its points.
__global__ void lines_kernel(ProbedEdges e, const uint64_t* lines, uint64_t count,
                             const uint64_t* firsts, const uint8_t* flags, uint32_t batch,
                             uint64_t base, LowerPart* parts, double* xy) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = thread_count() >> 5;
    for (uint64_t i = thread_index() >> 5; i < count; i += warps) {
        const uint64_t k = lines[i];
        const uint64_t row = last_at_most(e.row_edges, e.rows, k);
        const uint64_t begin = e.edge_points[k], n = e.edge_points[k + 1] - begin;
        const uint64_t first = firsts[i];
        if (lane == 0)
            parts[i] = {column_row(e, row), base + first, uint32_t(n), batch, kLine,
                        uint8_t((flags[k] & kInArea) != 0), {}};
        for (uint64_t j = lane; j < n; j += 32) {
            const double2 p = point_of(e, row, begin + j);
            xy[2 * (first + j)] = p.x;
            xy[2 * (first + j) + 1] = p.y;
        }
    }
}

__global__ void points_kernel(ProbedEdges e, const NodeEnd* nodes, uint64_t count,
                              uint64_t lines, uint64_t line_points, uint32_t batch,
                              uint64_t base, LowerPart* parts, double* xy) {
    for (uint64_t i = thread_index(); i < count; i += thread_count()) {
        const NodeEnd n = nodes[i];
        const uint64_t at = line_points + i;
        parts[lines + i] = {column_row(e, n.row), base + at, 1u, batch, kPoint, 0, {}};
        double2 p{n.x, n.y};
        if (e.unit && e.unit[n.row] != geometry::grid::kNoFrame)
            p = {ldexp(p.x, e.unit[n.row]), ldexp(p.y, e.unit[n.row])};
        xy[2 * at] = p.x;
        xy[2 * at + 1] = p.y;
    }
}

// A part of its row's latest observation that the reference keeps.
struct Kept {
    const uint32_t* owner;
    const uint64_t* row_polygons;
    __device__ bool operator()(const LowerPart& p) const {
        return owner[p.row] == p.batch &&
               !(p.in_area && row_polygons[p.row + 1] > row_polygons[p.row]);
    }
};

struct RowKind {
    __device__ bool operator()(const LowerPart& a, const LowerPart& b) const {
        return a.row != b.row ? a.row < b.row : a.kind < b.kind;
    }
};

__global__ void row_parts_kernel(const LowerPart* parts, uint64_t count, uint64_t rows,
                                 uint64_t* row_parts) {
    for (uint64_t r = thread_index(); r <= rows; r += thread_count())
        row_parts[r] =
            first_at_least(0, count, r, [&](uint64_t i) { return parts[i].row; });
}

__global__ void contacts_kernel(const uint32_t* marks, const uint64_t* row_polygons,
                                uint64_t rows, uint8_t* contacts) {
    for (uint64_t r = thread_index(); r < rows; r += thread_count()) {
        const uint32_t m = marks[r];
        contacts[r] = (m & kMarkPart) ||
                      ((m & kMarkInArea) && row_polygons[r + 1] == row_polygons[r]);
    }
}

}  // namespace

LowerParts::LowerParts(uint32_t operation, uint64_t rows, region_union::Workspace& workspace,
                       uint32_t* marks)
    : operation_(operation), rows_(rows), workspace_(workspace), marks_(marks) {}

int LowerParts::probed(const ProbedEdges& e, uint64_t* counts, region_union::Workspace& ws) {
    const auto stream = ws.stream;
    auto* launches = &ws.launches;
    const auto batch = uint32_t(batches_.size());
    if (!owner_) {
        owner_ = static_cast<uint32_t*>(workspace_.allocate(rows_ ? rows_ * 4 : 1));
        if (int s = int(cudaMemsetAsync(owner_, 0xff, rows_ * 4, stream))) return s;
        if (marks_)
            if (int s = int(cudaMemsetAsync(marks_, 0, rows_ * 4, stream))) return s;
    }
    if (e.rows) {
        owner_kernel<<<grid(e.rows), kThreads, 0, stream>>>(e, batch, owner_, marks_);
        ++*launches;
        if (int s = int(cudaGetLastError())) return s;
    }
    batches_.push_back({nullptr, nullptr, 0, 0});
    if (!e.edges) return 0;
    const bool points = operation_ == kIntersection;
    const uint64_t ends_count = points ? 2 * e.edges : 0;
    auto* copies = static_cast<uint32_t*>(ws.allocate(e.edges * 4));
    auto* flags = static_cast<uint8_t*>(ws.allocate(e.edges));
    auto* ends = points ? static_cast<NodeEnd*>(ws.allocate(ends_count * sizeof(NodeEnd)))
                        : nullptr;
    auto* point_flags = points ? static_cast<uint8_t*>(ws.allocate(ends_count)) : nullptr;
    uint64_t* lines = nullptr;
    NodeEnd* nodes = nullptr;
    const auto release = [&](void* p) {
        if (p) ws.release(p);
    };
    int s = int(cudaMemsetAsync(copies, 0, e.edges * 4, stream));
    if (s == 0) {
        copies_kernel<<<grid(e.edges), kThreads, 0, stream>>>(e, copies);
        ++*launches;
        s = int(cudaGetLastError());
    }
    if (s == 0) {
        classify_kernel<<<grid(e.edges), kThreads, 0, stream>>>(
            e, operation_, copies, flags, ends,
            marks_ ? nullptr : reinterpret_cast<unsigned long long*>(counts + 2), marks_);
        ++*launches;
        s = int(cudaGetLastError());
    }
    if (s == 0 && points) {
        // The sort's scratch is kept until the sort is done reading it: the
        // workspace defers reuse to its next synchronizing download.
        s = segments::cub_call(ws, [&](void* temp, size_t& bytes) {
            return cub::DeviceMergeSort::SortKeys(temp, bytes, ends, int64_t(ends_count),
                                                  NodeOrder{}, stream);
        });
        if (s == 0) {
            nodes_kernel<<<grid(ends_count), kThreads, 0, stream>>>(e, ends, ends_count,
                                                                    point_flags, marks_);
            ++*launches;
            s = int(cudaGetLastError());
        }
    }
    if (s == 0 && !marks_) {
        lines = static_cast<uint64_t*>(ws.allocate(e.edges * 8));
        s = segments::select_indices(e.edges, Flagged{flags}, lines, counts, ws);
        if (s == 0 && points) {
            nodes = static_cast<NodeEnd*>(ws.allocate(ends_count * sizeof(NodeEnd)));
            s = segments::select_flagged(ends, point_flags, ends_count, nodes, counts + 1, ws);
        }
    }
    release(copies);
    release(ends);
    release(point_flags);
    if (s == 0 && !marks_) {
        pending_ = Pending{e, flags, lines, nodes, batch};
        return 0;
    }
    release(flags);
    release(lines);
    release(nodes);
    return s;
}

int LowerParts::counted(const uint64_t* counts, region_union::Workspace& ws) {
    if (!pending_) return 0;
    const Pending p = *pending_;
    pending_.reset();
    const ProbedEdges& e = p.edges;
    const auto stream = ws.stream;
    auto* launches = &ws.launches;
    auto* nodes = static_cast<const NodeEnd*>(p.nodes);
    const uint64_t line_count = counts[0], point_count = counts[1], line_points = counts[2];
    const uint64_t count = line_count + point_count;
    int s = 0;
    if (count) {
        Batch& out = batches_[p.batch];
        out.count = count;
        out.points = line_points + point_count;
        out.parts = static_cast<LowerPart*>(workspace_.allocate(count * sizeof(LowerPart)));
        out.xy = static_cast<double*>(workspace_.allocate(out.points * 16));
        auto* firsts = static_cast<uint64_t*>(ws.allocate((line_count + 1) * 8));
        const auto sizes = cuda::make_transform_iterator(cuda::counting_iterator<uint64_t>{0},
                                                         LinePoints{e, p.lines});
        s = line_count ? segments::cub_call(ws, [&](void* temp, size_t& bytes) {
            return cub::DeviceScan::ExclusiveSum(temp, bytes, sizes, firsts,
                                                 int64_t(line_count), stream);
        }) : 0;
        if (s == 0 && line_count) {
            lines_kernel<<<grid(line_count, kThreads / 32), kThreads, 0, stream>>>(
                e, p.lines, line_count, firsts, p.flags, p.batch, points_, out.parts, out.xy);
            ++*launches;
            s = int(cudaGetLastError());
        }
        if (s == 0 && point_count) {
            points_kernel<<<grid(point_count), kThreads, 0, stream>>>(
                e, nodes, point_count, line_count, line_points, p.batch, points_, out.parts,
                out.xy);
            ++*launches;
            s = int(cudaGetLastError());
        }
        ws.release(firsts);
        parts_ += count;
        points_ += out.points;
    }
    for (void* q : {static_cast<void*>(p.flags), static_cast<void*>(p.lines), p.nodes})
        if (q) ws.release(q);
    return s;
}

int LowerParts::collect(const uint64_t* row_polygons, LowerColumn& out) {
    out = {};
    if (!parts_) return 0;
    auto& ws = workspace_;
    const auto stream = ws.stream;
    auto* all = static_cast<LowerPart*>(ws.allocate(parts_ * sizeof(LowerPart)));
    auto* xy = static_cast<double*>(ws.allocate(points_ * 16));
    uint64_t at = 0, xy_at = 0;
    for (const Batch& b : batches_) {
        if (!b.count) continue;
        if (int s = int(cudaMemcpyAsync(all + at, b.parts, b.count * sizeof(LowerPart),
                                        cudaMemcpyDeviceToDevice, stream)))
            return s;
        if (int s = int(cudaMemcpyAsync(xy + 2 * xy_at, b.xy, b.points * 16,
                                        cudaMemcpyDeviceToDevice, stream)))
            return s;
        ws.release(b.parts);
        ws.release(b.xy);
        at += b.count;
        xy_at += b.points;
    }
    batches_.clear();
    auto* kept = static_cast<LowerPart*>(ws.allocate(parts_ * sizeof(LowerPart)));
    auto* selected = static_cast<uint64_t*>(ws.allocate(8));
    uint64_t count = 0;
    int s = segments::select_if(all, parts_, Kept{owner_, row_polygons}, kept, selected, ws,
                                count);
    ws.release(selected);
    ws.release(all);
    if (s != 0 || !count) return s;
    s = segments::cub_call(ws, [&](void* temp, size_t& bytes) {
        return cub::DeviceMergeSort::StableSortKeys(temp, bytes, kept, int64_t(count),
                                                    RowKind{}, stream);
    });
    if (s != 0) return s;
    auto* row_parts = static_cast<uint64_t*>(ws.allocate((rows_ + 1) * 8));
    row_parts_kernel<<<grid(rows_ + 1), kThreads, 0, stream>>>(kept, count, rows_, row_parts);
    ++ws.launches;
    if ((s = int(cudaGetLastError()))) return s;
    out = {kept, row_parts, xy, count};
    return 0;
}

int LowerParts::contacts(const uint64_t* row_polygons, uint8_t* contacts) {
    const auto stream = workspace_.stream;
    if (!rows_) return 0;
    if (!owner_) return int(cudaMemsetAsync(contacts, 0, rows_, stream));
    contacts_kernel<<<grid(rows_), kThreads, 0, stream>>>(marks_, row_polygons, rows_, contacts);
    ++workspace_.launches;
    return int(cudaGetLastError());
}

}  // namespace cugeo_geometry_cuda::overlay
