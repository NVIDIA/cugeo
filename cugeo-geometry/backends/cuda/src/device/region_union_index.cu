// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: building the per-row segment trees declared in
// region_union_index.cuh: the segments of a polyline set (or those a caller
// lists, which spares the selection's host read), each row's origin, the
// segments' single-precision boxes relative to it rounded outward, each
// row's box, Morton keys under the row in the high bits, one radix sort, the
// Karras (2012) radix tree over the sorted keys (equal keys split by
// position), each row's root (the node whose range is exactly the row's
// segments, or the row's only leaf) and the node boxes, bottom up.
// Does not own: the traversals (region_union_index.cuh) or the exact tests
// a pass applies to the candidates.
#include "region_union_index.cuh"

#include <optional>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_segmented_reduce.cuh>
#include <cuda/atomic>
#include <cuda/iterator>

namespace cugeo_geometry_cuda::region_union::detail {
namespace {

// fmin and fmax skip a NaN ordinate unless both are NaN.
__device__ Box segment_box(const Lines& lines, uint64_t v, Point origin) {
    const Point p = lines.xy[v], q = lines.xy[v + 1];
    return relative_box(origin, fmin(p.x, q.x), fmin(p.y, q.y), fmax(p.x, q.x), fmax(p.y, q.y));
}

struct IsSegment {
    Lines lines;
    __device__ bool operator()(uint64_t v) const { return lines.segment(v); }
};

struct BoxUnion {
    __device__ Box operator()(const Box& a, const Box& b) const {
        return {fminf(a.min_x, b.min_x), fminf(a.min_y, b.min_y), fmaxf(a.max_x, b.max_x),
                fmaxf(a.max_y, b.max_y)};
    }
};

// A node's box from its children's: a bound that is NaN in either child is
// widened to the infinity that meets every query box, as box_meets treats the
// NaN, and still passes a containment test, which a NaN would fail.
struct NodeUnion {
    __device__ static float low(float a, float b) {
        return isnan(a) || isnan(b) ? -INFINITY : fminf(a, b);
    }
    __device__ static float high(float a, float b) {
        return isnan(a) || isnan(b) ? INFINITY : fmaxf(a, b);
    }
    __device__ Box operator()(const Box& a, const Box& b) const {
        return {low(a.min_x, b.min_x), low(a.min_y, b.min_y), high(a.max_x, b.max_x),
                high(a.max_y, b.max_y)};
    }
};

struct SelectedBox {
    Lines lines;
    const uint32_t* vertices;
    const Point* origin;
    __device__ Box operator()(uint64_t i) const {
        const uint64_t v = vertices[i];
        return segment_box(lines, v, origin[lines.row_of(lines.line_of[v])]);
    }
};

// The origin (SegmentIndex::row_origin) of each row with a selected segment.
__global__ void origins_kernel(Lines lines, const uint32_t* vertices, const uint32_t* offsets,
                               Point* origin) {
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < lines.rows;
         row += uint64_t(gridDim.x) * blockDim.x) {
        if (offsets[row] == offsets[row + 1]) continue;
        const Point p = lines.xy[vertices[offsets[row]]];
        origin[row] = {isfinite(p.x) ? p.x : 0.0, isfinite(p.y) ? p.y : 0.0};
    }
}

// offsets[row] = the row's first selected segment (rows + 1 entries).
__global__ void row_offsets_kernel(Lines lines, const uint32_t* vertices, uint32_t count,
                                   uint32_t* offsets) {
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row <= lines.rows;
         row += uint64_t(gridDim.x) * blockDim.x) {
        offsets[row] = uint32_t(segments::first_at_least(
            0, count, lines.row_point_begin(row), [&](uint64_t i) { return vertices[i]; }));
    }
}

__device__ uint32_t spread(uint32_t v) {
    v &= 0xffffu;
    v = (v | (v << 8)) & 0x00ff00ffu;
    v = (v | (v << 4)) & 0x0f0f0f0fu;
    v = (v | (v << 2)) & 0x33333333u;
    v = (v | (v << 1)) & 0x55555555u;
    return v;
}

__device__ uint32_t cell(float value, float low, float high) {
    if (!(high > low) || !(value > low)) return 0;
    if (!(value < high)) return 0xffffu;
    const float t = (value - low) / (high - low);
    return uint32_t(fminf(fmaxf(t, 0.0f), 1.0f) * 65535.0f);
}

__global__ void keys_kernel(Lines lines, const uint32_t* vertices, uint32_t count,
                            const Point* origin, const Box* row_boxes, uint64_t* keys) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t row = lines.row_of(lines.line_of[vertices[i]]);
        const Box b = segment_box(lines, vertices[i], origin[row]), r = row_boxes[row];
        const float cx = 0.5f * b.min_x + 0.5f * b.max_x, cy = 0.5f * b.min_y + 0.5f * b.max_y;
        const uint32_t code = spread(cell(cx, r.min_x, r.max_x)) |
                              (spread(cell(cy, r.min_y, r.max_y)) << 1);
        keys[i] = (row << 32) | code;
    }
}

__device__ __forceinline__ int prefix(const uint64_t* keys, uint32_t n, int64_t i, int64_t j) {
    if (j < 0 || j >= int64_t(n)) return -1;
    const uint64_t a = keys[i], b = keys[j];
    if (a != b) return __clzll(static_cast<long long>(a ^ b));
    return 64 + __clz(static_cast<int>(uint32_t(i) ^ uint32_t(j)));
}

// Karras's construction of internal node i; also records the row root.
__global__ void internal_kernel(const uint64_t* keys, uint32_t n, uint2* child, uint32_t* last,
                                uint32_t* leaf_parent, uint32_t* node_parent,
                                uint32_t* row_root) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i + 1 < int64_t(n);
         i += int64_t(gridDim.x) * blockDim.x) {
        const int d = prefix(keys, n, i, i + 1) - prefix(keys, n, i, i - 1) > 0 ? 1 : -1;
        const int minimum = prefix(keys, n, i, i - d);
        int64_t span = 2;
        while (prefix(keys, n, i, i + span * d) > minimum) span *= 2;
        int64_t length = 0;
        for (int64_t t = span / 2; t >= 1; t /= 2)
            if (prefix(keys, n, i, i + (length + t) * d) > minimum) length += t;
        const int64_t j = i + length * d;
        const int node_prefix = prefix(keys, n, i, j);
        int64_t split = 0;
        for (int64_t divisor = 2;; divisor *= 2) {
            const int64_t t = (length + divisor - 1) / divisor;
            if (prefix(keys, n, i, i + (split + t) * d) > node_prefix) split += t;
            if (t <= 1) break;
        }
        const int64_t gamma = i + split * d + (d < 0 ? -1 : 0);
        const int64_t first = i < j ? i : j, end = i < j ? j : i;
        const uint32_t left = first == gamma ? uint32_t(gamma) | kLeaf : uint32_t(gamma);
        const uint32_t right = end == gamma + 1 ? uint32_t(gamma + 1) | kLeaf : uint32_t(gamma + 1);
        child[i] = {left, right};
        last[i] = uint32_t(end);
        if (left & kLeaf) leaf_parent[left & ~kLeaf] = uint32_t(i);
        else node_parent[left] = uint32_t(i);
        if (right & kLeaf) leaf_parent[right & ~kLeaf] = uint32_t(i);
        else node_parent[right] = uint32_t(i);
        const uint64_t row = keys[first] >> 32;
        if ((keys[end] >> 32) == row && (first == 0 || (keys[first - 1] >> 32) != row) &&
            (end + 1 == int64_t(n) || (keys[end + 1] >> 32) != row))
            row_root[row] = uint32_t(i);
    }
}

__global__ void single_roots_kernel(const uint32_t* offsets, uint64_t rows, uint32_t* row_root) {
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < rows;
         row += uint64_t(gridDim.x) * blockDim.x)
        if (offsets[row + 1] - offsets[row] == 1) row_root[row] = offsets[row] | kLeaf;
}

// The row of sorted position i is in its key's high bits.
__global__ void leaf_boxes_kernel(Lines lines, const uint32_t* leaf_vertex,
                                  const uint64_t* sorted_keys, uint32_t n, const Point* origin,
                                  Box* leaf_box) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += uint64_t(gridDim.x) * blockDim.x)
        leaf_box[i] = segment_box(lines, leaf_vertex[i], origin[sorted_keys[i] >> 32]);
}

// Node boxes bottom up: the second child to arrive at a node computes it.
// The arrival is acquire-release, so the second arrival sees the box the
// first wrote before it arrived (a relaxed count with a fence only before it
// lets the reader take a stale cached box).
__global__ void node_boxes_kernel(const Box* leaf_box, uint32_t n, const uint2* child,
                                  const uint32_t* leaf_parent, const uint32_t* node_parent,
                                  unsigned* arrivals, Box* node_box) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += uint64_t(gridDim.x) * blockDim.x) {
        uint32_t node = leaf_parent[i];
        while (node != kNoNode) {
            cuda::atomic_ref<unsigned, cuda::thread_scope_device> arrival(arrivals[node]);
            if (arrival.fetch_add(1u, cuda::memory_order_acq_rel) == 0) break;
            const uint2 c = child[node];
            const Box a = (c.x & kLeaf) ? leaf_box[c.x & ~kLeaf] : node_box[c.x];
            const Box b = (c.y & kLeaf) ? leaf_box[c.y & ~kLeaf] : node_box[c.y];
            node_box[node] = NodeUnion{}(a, b);
            node = node_parent[node];
        }
    }
}

// The trees over the segments starting at `selected` (n of them, ascending),
// read until the trees are built; `sorting` holds what only the sort reads
// and is released before the trees' arrays are allocated.
int build_over(const Lines& lines, const uint32_t* selected, uint32_t n, uint32_t* row_root,
               Point* origin, Scope& scope, Scope& build, std::optional<Scope>& sorting,
               SegmentIndex& index) {
    Workspace& ws = scope.workspace();
    const auto stream = ws.stream;
    index.segments = n;
    if (!n) {
        index.usable = true;
        return 0;
    }
    auto* offsets = build.get<uint32_t>(lines.rows + 1);
    auto* row_boxes = sorting->get<Box>(lines.rows);
    row_offsets_kernel<<<grid(lines.rows + 1, kThreads), kThreads, 0, stream>>>(lines, selected,
                                                                                n, offsets);
    origins_kernel<<<grid(lines.rows, kThreads), kThreads, 0, stream>>>(lines, selected, offsets,
                                                                        origin);
    ws.launches += 2;
    const auto boxes = cuda::make_transform_iterator(cuda::counting_iterator<uint64_t>{0},
                                                     SelectedBox{lines, selected, origin});
    const Box empty{INFINITY, INFINITY, -INFINITY, -INFINITY};
    if (int s = segments::cub_call(ws, [&](void* temp, size_t& bytes) {
            return cub::DeviceSegmentedReduce::Reduce(temp, bytes, boxes, row_boxes,
                                                      int64_t(lines.rows), offsets, offsets + 1,
                                                      BoxUnion{}, empty, stream);
        }))
        return s;
    auto* keys = sorting->get<uint64_t>(n);
    auto* sorted_keys = build.get<uint64_t>(n);
    auto* leaf_vertex = scope.get<uint32_t>(n);
    keys_kernel<<<grid(n, kThreads), kThreads, 0, stream>>>(lines, selected, n, origin,
                                                            row_boxes, keys);
    ++ws.launches;
    if (int s = segments::cub_call(ws, [&](void* temp, size_t& bytes) {
            return cub::DeviceRadixSort::SortPairs(temp, bytes, keys, sorted_keys, selected,
                                                   leaf_vertex, int64_t(n), 0, 64, stream);
        }))
        return s;
    sorting.reset();
    auto* leaf_box = scope.get<Box>(n);
    auto* child = scope.get<uint2>(n);
    auto* last = scope.get<uint32_t>(n);
    auto* node_box = scope.get<Box>(n);
    auto* leaf_parent = build.get<uint32_t>(n);
    auto* node_parent = build.get<uint32_t>(n);
    auto* arrivals = build.get<unsigned>(n);
    auto status = cudaMemsetAsync(leaf_parent, 0xff, n * sizeof(uint32_t), stream);
    if (status == cudaSuccess)
        status = cudaMemsetAsync(node_parent, 0xff, n * sizeof(uint32_t), stream);
    if (status == cudaSuccess) status = cudaMemsetAsync(arrivals, 0, n * sizeof(unsigned), stream);
    if (status != cudaSuccess) return int(status);
    leaf_boxes_kernel<<<grid(n, kThreads), kThreads, 0, stream>>>(lines, leaf_vertex,
                                                                 sorted_keys, n, origin, leaf_box);
    if (n > 1)
        internal_kernel<<<grid(n - 1, kThreads), kThreads, 0, stream>>>(
            sorted_keys, n, child, last, leaf_parent, node_parent, row_root);
    single_roots_kernel<<<grid(lines.rows, kThreads), kThreads, 0, stream>>>(
        offsets, lines.rows, row_root);
    node_boxes_kernel<<<grid(n, kThreads), kThreads, 0, stream>>>(
        leaf_box, n, child, leaf_parent, node_parent, arrivals, node_box);
    ws.launches += 4;
    status = cudaGetLastError();
    if (status != cudaSuccess) return int(status);
    index.leaf_box = leaf_box;
    index.leaf_vertex = leaf_vertex;
    index.node_box = node_box;
    index.node_child = child;
    index.node_last = last;
    index.usable = true;
    return 0;
}

// The index with every row's root unset and its origin (0, 0); false when
// `lines` is too large to index (positions carry a leaf bit and vertices
// are 32-bit).
bool start_index(const Lines& lines, Scope& scope, SegmentIndex& index, uint32_t*& row_root,
                 Point*& origin, int& status) {
    index = SegmentIndex{};
    index.rows = lines.rows;
    status = 0;
    if (lines.points >= (uint64_t(1) << 32) || lines.rows >= (uint64_t(1) << 32)) return false;
    row_root = scope.get<uint32_t>(lines.rows);
    origin = scope.get<Point>(lines.rows);
    const auto stream = scope.workspace().stream;
    if (lines.rows) {
        status = int(cudaMemsetAsync(row_root, 0xff, lines.rows * sizeof(uint32_t), stream));
        if (status == 0)
            status = int(cudaMemsetAsync(origin, 0, lines.rows * sizeof(Point), stream));
    }
    index.row_root = row_root;
    index.row_origin = origin;
    return status == 0;
}

}  // namespace

int build_segment_index(const Lines& lines, Scope& scope, SegmentIndex& index) {
    int status = 0;
    uint32_t* row_root = nullptr;
    Point* origin = nullptr;
    if (!start_index(lines, scope, index, row_root, origin, status)) return status;
    if (!lines.points) {
        index.usable = true;
        return 0;
    }
    Workspace& ws = scope.workspace();
    Scope build(ws);
    std::optional<Scope> sorting(std::in_place, ws);
    auto* selected = sorting->get<uint32_t>(lines.points);
    auto* selected_count = sorting->get<uint64_t>(1);
    uint64_t count = 0;
    if (int s = segments::select_indices(lines.points, IsSegment{lines}, selected, selected_count,
                                         ws, count))
        return s;
    if (count >= (uint64_t(1) << 31)) return 0;
    return build_over(lines, selected, uint32_t(count), row_root, origin, scope, build, sorting,
                      index);
}

int build_segment_index(const Lines& lines, const uint32_t* segments, uint32_t count,
                        Scope& scope, SegmentIndex& index) {
    int status = 0;
    uint32_t* row_root = nullptr;
    Point* origin = nullptr;
    if (!start_index(lines, scope, index, row_root, origin, status)) return status;
    if (count >= (uint32_t(1) << 31)) return 0;
    Workspace& ws = scope.workspace();
    Scope build(ws);
    std::optional<Scope> sorting(std::in_place, ws);
    return build_over(lines, segments, count, row_root, origin, scope, build, sorting, index);
}

}  // namespace cugeo_geometry_cuda::region_union::detail
