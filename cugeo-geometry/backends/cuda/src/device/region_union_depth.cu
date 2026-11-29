// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the depth probe of a noded edge of the region union, a +x ray from
// the midpoint m of the edge's first segment, moved infinitesimally off the
// edge to the side whose normal points up (left when the edge runs in +x,
// else right), over the segments of its row: every segment crossing the
// ray adds its curve's weight when it runs down and subtracts it when it
// runs up (curves keep their interior on the right, so the sum is the
// depth: the number of interiors covering the point, weighted). Segments
// equal to that first segment either way are the edge's coincident copies:
// they give the depth step across the edge and the copy that reports it
// (the lowest edge index: the reference keeps the first of equal edges).
// Any other segment through m is a noding failure. The edge is settled
// from the depths either side of it (region_union_internal.cuh: its
// direction under the rule's depth interval, its depths and reporting copy
// for an edge observer, an operand depth the rule rules out).
// Two drivers share that per-segment logic: a warp per edge over the
// row's 32-segment blocks (every edge of a row whose depths cannot
// propagate, region_union_certify.cu, or of a row small enough that its
// rays cost less than propagating, ray_rows), and one to kThreads / 32
// warps per edge over the row's segment tree, their lanes splitting the
// tree (the edges whose depths seed or cannot follow propagation,
// region_union_propagate.cu; fewer edges get more warps, cast_runs).
// Does not own: noding (region_union_noding.cu), linking
// (region_union_rings.cu) or the exact midpoint predicates
// (geometry/midpoint_predicates.cuh).
#include "region_union_index.cuh"

#include "region_union_ray_bounds.cuh"

namespace cugeo_geometry_cuda::region_union::detail {
namespace {

namespace planar = cugeo_geometry_cuda::geometry::planar;
namespace mid = cugeo_geometry_cuda::geometry::midpoint;
constexpr unsigned kFull = 0xffffffffu;

__device__ int weight_of(const int8_t* weights, uint64_t curve) {
    return weights == nullptr ? 1 : int(weights[curve]);
}

// The ray of edge k and what the segments it meets add up to.
struct Probe {
    Point a, b;
    bool left_probe, rising, crosses_copies;
    RayBounds bounds;
    long long depth = 0, step = 0;
    uint64_t representative;
    uint32_t error = kNone;

    __device__ Probe(Point first, Point second, uint64_t k, bool certified = false)
        : a(first), b(second) {
        left_probe = b.x > a.x;
        rising = b.y > a.y;
        crosses_copies = a.y != b.y && left_probe == rising;
        bounds = certified ? ray_bounds(a.x, a.y, b.x, b.y)
                           : RayBounds{fmin(a.x, b.x), fmin(a.y, b.y), fmax(a.y, b.y)};
        representative = k;
    }

    // Whether a box can hold a segment that matters to the ray.
    __device__ bool reaches(double min_y, double max_x, double max_y) const {
        return bounds.reaches(min_y, max_x, max_y);
    }

    __device__ void add(const Lines& runs, uint64_t v, const uint64_t* run_curve,
                        const int8_t* weights) {
        const Point p = runs.xy[v], q = runs.xy[v + 1];
        const uint64_t g = runs.line_of[v];
        const int w = weight_of(weights, run_curve[g]);
        const bool same = planar::same(p, a) && planar::same(q, b);
        if (same || (planar::same(p, b) && planar::same(q, a))) {
            step += same ? w : -w;
            if (g < representative) representative = g;
            // A copy runs down when it runs against a rising edge.
            if (crosses_copies) depth += (same != rising) ? w : -w;
            return;
        }
        const bool p_above = mid::compare_y(p.y, a.y, b.y) > 0;
        const bool q_above = mid::compare_y(q.y, a.y, b.y) > 0;
        if (p_above == q_above) return;
        bool supported = true;
        const int side = mid::orient(p.x, p.y, q.x, q.y, a.x, a.y, b.x, b.y, supported);
        if (!supported) error = kNumericRange;
        else if (side == 0) error = kNodingMismatch;
        else if (q_above && side > 0) depth -= w;   // runs up, crosses right of m
        else if (p_above && side < 0) depth += w;   // runs down, crosses right of m
    }

    // Every lane of the warp the sum of its lanes' parts of one ray (each
    // met other segments): depths and steps add up, the reporting copy is
    // the lowest and the error the highest, in any order.
    __device__ void add_lanes() {
        for (unsigned offset = 16; offset; offset >>= 1) {
            depth += __shfl_xor_sync(kFull, depth, offset);
            step += __shfl_xor_sync(kFull, step, offset);
            const uint64_t other =
                __shfl_xor_sync(kFull, static_cast<unsigned long long>(representative), offset);
            if (other < representative) representative = other;
            const uint32_t other_error = __shfl_xor_sync(kFull, error, offset);
            if (other_error > error) error = other_error;
        }
    }

    __device__ long long right() const { return left_probe ? depth + step : depth; }
};

__global__ void probe_kernel(Lines runs, const Block* blocks, const uint64_t* row_blocks,
                             const uint64_t* run_curve, const int8_t* weights, Rule rule,
                             const uint8_t* row_ok, int8_t* direction, Observed observed,
                             Failures failure) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = (uint64_t(gridDim.x) * blockDim.x) >> 5;
    for (uint64_t k = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5; k < runs.lines;
         k += warps) {
        const uint64_t o = runs.line_points[k];
        if (runs.line_points[k + 1] - o < 2) {
            if (lane == 0) {
                direction[k] = 0;
                if (observed.depths) observed.depths[2 * k] = observed.depths[2 * k + 1] = 0;
            }
            continue;
        }
        const uint64_t row = runs.row_of(k);
        if (row_ok[row]) continue;
        Probe probe(runs.xy[o], runs.xy[o + 1], k);
        for (uint64_t i = row_blocks[row]; i < row_blocks[row + 1]; ++i) {
            const Block block = blocks[i];
            if (!probe.reaches(block.min_y, block.max_x, block.max_y)) continue;
            const uint64_t v = block.first + lane;
            if (lane >= block.count || !runs.segment(v)) continue;
            probe.add(runs, v, run_curve, weights);
        }
        probe.add_lanes();
        if (lane != 0) continue;
        const long long right = probe.right();
        settle(rule, row, k, probe.representative, right - probe.step, right, probe.error,
               direction, observed, failure);
    }
}

// Rays of listed edges of rows that may propagate (whose segments keep every
// exact predicate in range, so the reported failure does not depend on the
// order segments are met in).
__global__ void cast_kernel(Lines runs, SegmentIndex index, const uint64_t* list,
                            const uint64_t* at, uint64_t count, const uint64_t* run_curve,
                            const int8_t* weights, Rule rule, int8_t* direction,
                            Observed observed, long long* right_depth, Failures failure) {
    __shared__ uint32_t open_nodes[kThreads / 32][64];
    const unsigned lane = threadIdx.x & 31;
    uint32_t* open = open_nodes[threadIdx.x >> 5];
    const uint64_t warps = (uint64_t(gridDim.x) * blockDim.x) >> 5;
    for (uint64_t i = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5; i < count;
         i += warps) {
        const uint64_t k = list[at[i]];
        const uint64_t o = runs.line_points[k];
        const uint64_t row = runs.row_of(k);
        Probe probe(runs.xy[o], runs.xy[o + 1], k, true);
        // The boxes the ray's bounds reach are those meeting the bounds
        // extended to +x infinity.
        const Box ray = relative_box(index.row_origin[row], probe.bounds.min_x,
                                     probe.bounds.min_y, INFINITY, probe.bounds.max_y);
        for_each_segment_warp(
            index, row, [&](const Box& box) { return box_meets(ray, box); },
            [&](uint32_t, uint32_t v) { probe.add(runs, v, run_curve, weights); }, open, lane);
        probe.add_lanes();
        if (lane != 0) continue;
        const long long right = probe.right();
        right_depth[i] = right;
        settle(rule, row, k, probe.representative, right - probe.step, right, probe.error,
               direction, observed, failure);
    }
}

// cast_kernel's rays over groups of `width` warps (2 to kThreads / 32), a
// ray per group: the group's warps split the row's tree
// (for_each_segment_group) and their parts add up as add_lanes adds a
// warp's lanes. Every thread of a block runs the same rounds, so the
// block barriers inside meet.
__global__ void cast_group_kernel(Lines runs, SegmentIndex index, const uint64_t* list,
                                  const uint64_t* at, uint64_t count, unsigned width,
                                  const uint64_t* run_curve, const int8_t* weights, Rule rule,
                                  int8_t* direction, Observed observed, long long* right_depth,
                                  Failures failure) {
    constexpr unsigned kWarps = kThreads / 32;
    __shared__ uint32_t open_nodes[kWarps * 128 + 2 * kWarps];
    __shared__ long long depths[kWarps], steps[kWarps];
    __shared__ uint64_t representatives[kWarps];
    __shared__ uint32_t errors[kWarps];
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31, group = warp / width;
    const uint64_t groups = kWarps / width;
    for (uint64_t first = uint64_t(blockIdx.x) * groups; first < count;
         first += uint64_t(gridDim.x) * groups) {
        const uint64_t i = first + group;
        const bool live = i < count;
        const uint64_t k = live ? list[at[i]] : 0;
        const uint64_t o = live ? runs.line_points[k] : 0;
        const uint64_t row = live ? runs.row_of(k) : kNoRow;
        Probe probe(live ? runs.xy[o] : Point{}, live ? runs.xy[o + 1] : Point{}, k, true);
        const Box ray = live ? relative_box(index.row_origin[row], probe.bounds.min_x,
                                            probe.bounds.min_y, INFINITY, probe.bounds.max_y)
                             : Box{};
        for_each_segment_group(
            index, row, width, [&](const Box& box) { return box_meets(ray, box); },
            [&](uint32_t, uint32_t v) { probe.add(runs, v, run_curve, weights); },
            open_nodes + group * (128 * width + 2));
        probe.add_lanes();
        if (lane == 0) {
            depths[warp] = probe.depth;
            steps[warp] = probe.step;
            representatives[warp] = probe.representative;
            errors[warp] = probe.error;
        }
        __syncthreads();
        if (live && warp % width == 0 && lane == 0) {
            for (unsigned w = warp + 1; w < warp + width; ++w) {
                probe.depth += depths[w];
                probe.step += steps[w];
                if (representatives[w] < probe.representative)
                    probe.representative = representatives[w];
                if (errors[w] > probe.error) probe.error = errors[w];
            }
            const long long right = probe.right();
            right_depth[i] = right;
            settle(rule, row, k, probe.representative, right - probe.step, right, probe.error,
                   direction, observed, failure);
        }
        __syncthreads();
    }
}

// Rows of at most `points` run points leave propagation for block rays.
__global__ void ray_rows_kernel(Lines runs, uint64_t points, uint8_t* row_ok) {
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < runs.rows;
         row += uint64_t(gridDim.x) * blockDim.x) {
        if (runs.line_points[runs.row_lines[row + 1]] - runs.row_point_begin(row) <= points)
            row_ok[row] = 0;
    }
}

}  // namespace

int ray_rows(const Lines& runs, uint64_t points, uint8_t* row_ok, cudaStream_t stream,
             uint64_t* launches) {
    if (!runs.rows || !points) return 0;
    ray_rows_kernel<<<grid(runs.rows, kThreads), kThreads, 0, stream>>>(runs, points, row_ok);
    ++*launches;
    return int(cudaGetLastError());
}

int probe_runs(const Lines& runs, const Block* blocks, const uint64_t* row_blocks,
               const uint64_t* run_curve, const int8_t* weights, const Rule& rule,
               const uint8_t* row_ok, int8_t* direction, const Observed& observed,
               Failures failure, cudaStream_t stream, uint64_t* launches) {
    if (!runs.lines) return 0;
    probe_kernel<<<grid(runs.lines, kThreads / 32), kThreads, 0, stream>>>(
        runs, blocks, row_blocks, run_curve, weights, rule, row_ok, direction, observed, failure);
    ++*launches;
    return int(cudaGetLastError());
}

int cast_runs(const Lines& runs, const SegmentIndex& index, const uint64_t* list,
              const uint64_t* at, uint64_t count, unsigned warps, const uint64_t* run_curve,
              const int8_t* weights, const Rule& rule, int8_t* direction,
              const Observed& observed, long long* right_depth, Failures failure,
              cudaStream_t stream, uint64_t* launches) {
    if (!count) return 0;
    unsigned width = warps;
    if (width == 0) {
        int device = 0, sms = 0;
        if (const auto status = cudaGetDevice(&device)) return int(status);
        if (const auto status =
                cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device))
            return int(status);
        width = 1;
        while (width < kThreads / 32 && count * width * 2 <= 32 * uint64_t(sms)) width *= 2;
    }
    if (width > kThreads / 32 || (width & (width - 1)) != 0) return int(cudaErrorInvalidValue);
    if (width == 1)
        cast_kernel<<<grid(count, kThreads / 32), kThreads, 0, stream>>>(
            runs, index, list, at, count, run_curve, weights, rule, direction, observed,
            right_depth, failure);
    else
        cast_group_kernel<<<grid(count, kThreads / 32 / width), kThreads, 0, stream>>>(
            runs, index, list, at, count, width, run_curve, weights, rule, direction, observed,
            right_depth, failure);
    ++*launches;
    return int(cudaGetLastError());
}

}  // namespace cugeo_geometry_cuda::region_union::detail
