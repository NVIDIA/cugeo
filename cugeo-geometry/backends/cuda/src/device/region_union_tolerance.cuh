// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the tolerance noder's world-coordinate representatives (its snap
// index) and its events: the nodes of the vertex-snapped curves, from
// near vertices, intersections and snapped crossings
// (contracts/region-union.md, "Tolerance noder").
// Does not own: the split at the nodes (region_union_noder.cu) or the
// segment index (region_union_index.cuh).
#include "region_union_noder.cuh"
#include "segments/readback.h"

#include "cugeo/geometry/cuda/api.h"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_segmented_reduce.cuh>
#include <cuda/atomic>

#include <algorithm>
#include <cmath>
#include <memory>

namespace cugeo_geometry_cuda::region_union::detail::tolerance_detail {

namespace planar = geometry::planar;
using segments::thread_count;
using segments::thread_index;

// Options::tolerance_grid_blocks, the tolerance passes' launch cap, or 0
// when it is outside [1, 65536].
inline int block_limit(const Options& options) {
    const uint32_t cap = options.tolerance_grid_blocks;
    return cap != 0 && cap <= (1u << 16) ? int(cap) : 0;
}

inline int launch_grid(uint64_t items, int threads, int limit) {
    return std::min(grid(items, uint64_t(threads)), limit);
}

// A proper crossing of the segments starting at points a < b of one row.
// has_crossing is 0 when its computed point is not finite: the row fails
// with kNumericRange and the crossing adds no node.
struct Event {
    uint64_t a, b;
    uint32_t has_crossing;
};

// Snap index: each nonempty row r snaps at its tolerance t. within(p, q)
// iff |p - q| <= t, decided in binary64 on differences scaled by
// 2^-ilogb(t), so neither the squares overflow nor a point pair underflows
// into a snap (a pair within about an ulp of t may go either way; t = 0 joins
// only points equal by value). A pool's representatives are the greedy
// maximal set of its members pairwise not within, taken in `precedes` order;
// every member maps to its nearest representative of the pool and of the
// covering pool (equal distances: lower x, then lower y), a representative to
// itself. Candidates are the points of the 3 x 3 power-of-two cells around a
// point, cells no smaller than t, found by binary search in the pool's cell
// keys (a 32-bit hash of row and cell, radix sorted; a collision only adds
// candidates). The greedy set is found in data-parallel rounds: a point is IN
// when no preceding point within t is IN or undecided, OUT when one is IN.
constexpr uint32_t kNoKey = 0xffffffffu;
enum : uint32_t { kUndecided = 0, kIn = 1, kOut = 2 };

// A nonempty row's tolerance t, the factors a * b = 2^-ilogb(t) (1 when
// t = 0), (t a b)^2, and the largest PointExponent of its points.
struct SnapRow {
    double t, a, b, t2;
    int magnitude;
};

__host__ __device__ inline uint64_t snap_mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

__device__ inline uint64_t point_bits(double v) { return uint64_t(__double_as_longlong(v)); }

// The snap order: by snap_mix(bits(x) ^ rotl(bits(y), 32)), then bits(x),
// then bits(y) as unsigned integers; points with equal bits by item, which
// leaves the representatives' coordinates unchanged.
__device__ inline bool precedes(Point p, uint64_t i, Point q, uint64_t j) {
    const uint64_t px = point_bits(p.x), py = point_bits(p.y);
    const uint64_t qx = point_bits(q.x), qy = point_bits(q.y);
    const uint64_t hp = snap_mix(px ^ (py << 32 | py >> 32));
    const uint64_t hq = snap_mix(qx ^ (qy << 32 | qy >> 32));
    if (hp != hq) return hp < hq;
    if (px != qx) return px < qx;
    if (py != qy) return py < qy;
    return i < j;
}

__device__ inline double scaled_distance2(Point p, Point q, const SnapRow& row) {
    const double sx = fabs(p.x - q.x) * row.a * row.b, sy = fabs(p.y - q.y) * row.a * row.b;
    return sx * sx + sy * sy;
}

__device__ inline bool within(Point p, Point q, const SnapRow& row) {
    if (!(fabs(p.x - q.x) <= row.t && fabs(p.y - q.y) <= row.t)) return false;
    return scaled_distance2(p, q, row) <= row.t2;
}

// Cells are 2^e wide, e the least exponent with 2^e > t and with every
// cell index of the row below 2^62, so two points within t lie in the same
// or adjacent cells.
__device__ inline int cell_exponent(const SnapRow& row) {
    const int by_magnitude = row.magnitude - 61;
    return row.t > 0 ? max(ilogb(row.t) + 1, by_magnitude) : by_magnitude;
}

__device__ inline uint32_t cell_key(uint64_t row, long long cx, long long cy) {
    const uint32_t key =
        uint32_t(snap_mix(snap_mix(snap_mix(row) ^ uint64_t(cx)) ^ uint64_t(cy)) >> 32);
    return key == kNoKey ? kNoKey - 1 : key;
}

__device__ inline uint64_t snap_row(const SnapGrid& g, uint64_t item) {
    return last_at_most(g.first, g.rows, item);
}

// Visits the items within t of p (row r) in the 3 x 3 cells around it until
// visit(position, item, point) returns false.
template <class Visit>
__device__ void visit_near(const SnapGrid& g, uint64_t r, const SnapRow& row, Point p,
                           Visit visit) {
    const int e = cell_exponent(row);
    const long long cx = (long long)floor(scalbn(p.x, -e));
    const long long cy = (long long)floor(scalbn(p.y, -e));
    const uint64_t begin = g.first[r], end = g.first[r + 1];
    for (long long dy = -1; dy <= 1; ++dy)
        for (long long dx = -1; dx <= 1; ++dx) {
            const uint32_t key = cell_key(r, cx + dx, cy + dy);
            for (uint64_t j = segments::first_at_least(0, g.count, key,
                                                       [&](uint64_t m) { return g.keys[m]; });
                 j < g.count && g.keys[j] == key; ++j) {
                const uint64_t item = g.items[j];
                if (item < begin || item >= end) continue;
                const Point q = g.xy[item];
                if (within(p, q, row) && !visit(j, item, q)) return;
            }
        }
}

__device__ inline uint32_t load_status(uint32_t* status, uint64_t j) {
    return cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(status[j])
        .load(cuda::memory_order_relaxed);
}
__device__ inline void store_status(uint32_t* status, uint64_t j, uint32_t value) {
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(status[j])
        .store(value, cuda::memory_order_relaxed);
}

// Position j's status from the statuses it reads: kUndecided while a
// preceding point within t is undecided and none is IN. `cover` (crossings:
// the vertex pool, final) is read on the first round only.
__device__ uint32_t decide(const SnapGrid& g, const SnapRow* rows, const SnapGrid& cover,
                           uint64_t j, bool first_round) {
    if (g.keys[j] == kNoKey) return kOut;
    const uint64_t item = g.items[j];
    const Point p = g.xy[item];
    const uint64_t r = snap_row(g, item);
    const SnapRow row = rows[r];
    if (first_round && cover.count) {
        bool covered = false;
        visit_near(cover, r, row, p, [&](uint64_t k, uint64_t, Point) {
            covered = cover.status[k] == kIn;
            return !covered;
        });
        if (covered) return kOut;
    }
    uint32_t result = kIn;
    visit_near(g, r, row, p, [&](uint64_t k, uint64_t other, Point q) {
        if (k == j || !precedes(q, other, p, item)) return true;
        const uint32_t s = load_status(g.status, k);
        if (s == kIn) result = kOut;
        else if (s == kUndecided) result = kUndecided;
        return s != kIn;
    });
    return result;
}

// ilogb of a point's largest |ordinate|; -1075 for 0.
struct PointExponent {
    const Point* xy;
    __device__ int operator()(uint64_t i) const {
        const double m = fmax(fabs(xy[i].x), fabs(xy[i].y));
        return m > 0 ? ilogb(m) : -1075;
    }
};
struct RowPointBegin {
    Lines input;
    __device__ uint64_t operator()(uint64_t r) const { return input.row_point_begin(r); }
};

__global__ void snap_rows_kernel(Lines input, const double* tolerance, const int* magnitude,
                                 SnapRow* rows, uint64_t* first) {
    for (uint64_t r = segments::thread_index(); r <= input.rows; r += segments::thread_count()) {
        first[r] = input.row_point_begin(r);
        if (r == input.rows || input.row_point_begin(r) == input.row_point_begin(r + 1)) continue;
        SnapRow row{tolerance[r], 1, 1, 0, magnitude[r]};
        if (row.t > 0) {
            const int k = -ilogb(row.t);
            row.a = ldexp(1.0, k / 2);
            row.b = ldexp(1.0, k - k / 2);
            const double s = row.t * row.a * row.b;
            row.t2 = s * s;
        }
        rows[r] = row;
    }
}

__global__ void snap_keys_kernel(SnapGrid g, const SnapRow* rows, const Event* events,
                                 uint32_t* keys, uint64_t* items, uint32_t* status,
                                 uint64_t* counters) {
    for (uint64_t i = segments::thread_index(); i < g.count; i += segments::thread_count()) {
        items[i] = i;
        status[i] = kUndecided;
        const Point p = g.xy[i];
        const bool member = events ? events[i].has_crossing != 0 : isfinite(p.x) && isfinite(p.y);
        if (!member) {
            keys[i] = kNoKey;
            continue;
        }
        const uint64_t r = snap_row(g, i);
        const int e = cell_exponent(rows[r]);
        keys[i] = cell_key(r, (long long)floor(scalbn(p.x, -e)), (long long)floor(scalbn(p.y, -e)));
    }
    if (segments::thread_index() < 2) counters[segments::thread_index()] = 0;
}

// One round over the undecided positions (all positions without a list);
// those still undecided are appended to `next`.
__global__ void snap_round_kernel(SnapGrid g, const SnapRow* rows, SnapGrid cover,
                                  const uint64_t* list, const uint64_t* list_count,
                                  uint64_t* next, uint64_t* next_count) {
    const uint64_t n = list ? *list_count : g.count;
    for (uint64_t k = segments::thread_index(); k < n; k += segments::thread_count()) {
        const uint64_t j = list ? list[k] : k;
        const uint32_t s = decide(g, rows, cover, j, !list);
        if (s == kUndecided) next[atomicAdd(reinterpret_cast<unsigned long long*>(next_count), 1ull)] = j;
        else store_status(g.status, j, s);
    }
}

// The remaining positions, one block: each pass decides at least the
// first of them in snap order, whose preceding points are all decided.
__global__ void snap_finish_kernel(SnapGrid g, const SnapRow* rows, const uint64_t* list,
                                   const uint64_t* list_count) {
    const uint64_t n = *list_count;
    bool pending = true;
    while (__syncthreads_or(pending)) {
        pending = false;
        for (uint64_t k = threadIdx.x; k < n; k += blockDim.x) {
            const uint64_t j = list[k];
            if (load_status(g.status, j) != kUndecided) continue;
            const uint32_t s = decide(g, rows, SnapGrid{}, j, false);
            if (s == kUndecided) pending = true;
            else store_status(g.status, j, s);
        }
    }
}

__global__ void snap_assign_kernel(SnapGrid g, const SnapRow* rows, SnapGrid cover,
                                   Point* snapped) {
    for (uint64_t j = segments::thread_index(); j < g.count; j += segments::thread_count()) {
        const uint64_t item = g.items[j];
        const Point p = g.xy[item];
        if (g.keys[j] == kNoKey || g.status[j] == kIn) {
            snapped[item] = p;
            continue;
        }
        const uint64_t r = snap_row(g, item);
        const SnapRow row = rows[r];
        Point best = p;
        double best_d = INFINITY;
        auto nearest = [&](const SnapGrid& pool) {
            visit_near(pool, r, row, p, [&](uint64_t k, uint64_t, Point q) {
                if (pool.status[k] != kIn) return true;
                const double d = scaled_distance2(p, q, row);
                if (d < best_d || (d == best_d && (q.x < best.x || (q.x == best.x && q.y < best.y)))) {
                    best = q;
                    best_d = d;
                }
                return true;
            });
        };
        if (cover.count) nearest(cover);
        nearest(g);
        snapped[item] = best;
    }
}

// Snaps every item of `g` (crossings: the items whose event has a crossing;
// vertices: every finite item) into snapped[item]; leaves g's index in
// `scope`.
inline int snap_pool(SnapGrid& g, const SnapRow* rows, const Event* events, const SnapGrid& cover,
                     Scope& scope, Point* snapped, int limit) {
    if (!g.count) return 0;
    Workspace& ws = scope.workspace();
    auto* keys = scope.get<uint32_t>(2 * g.count);
    auto* items = scope.get<uint64_t>(2 * g.count);
    auto* lists = scope.get<uint64_t>(2 * g.count);
    auto* counters = scope.get<uint64_t>(2);
    g.status = scope.get<uint32_t>(g.count);
    const int blocks = launch_grid(g.count, kThreads, limit);
    snap_keys_kernel<<<blocks, kThreads, 0, ws.stream>>>(g, rows, events, keys, items, g.status,
                                                         counters);
    ++ws.launches;
    if (auto s = cudaGetLastError(); s != cudaSuccess) return int(s);
    cub::DoubleBuffer<uint32_t> sorted_keys(keys, keys + g.count);
    cub::DoubleBuffer<uint64_t> sorted_items(items, items + g.count);
    if (int s = segments::cub_call(ws, [&](void* temp, size_t& bytes) {
            return cub::DeviceRadixSort::SortPairs(temp, bytes, sorted_keys, sorted_items,
                                                   int64_t(g.count), 0, 32, ws.stream);
        }))
        return s;
    g.keys = sorted_keys.Current();
    g.items = sorted_items.Current();
    snap_round_kernel<<<blocks, kThreads, 0, ws.stream>>>(g, rows, cover, nullptr, nullptr,
                                                          lists, counters);
    snap_round_kernel<<<blocks, kThreads, 0, ws.stream>>>(g, rows, cover, lists, counters,
                                                          lists + g.count, counters + 1);
    snap_finish_kernel<<<1, 1024, 0, ws.stream>>>(g, rows, lists + g.count, counters + 1);
    snap_assign_kernel<<<blocks, kThreads, 0, ws.stream>>>(g, rows, cover, snapped);
    ws.launches += 4;
    return int(cudaGetLastError());
}

__global__ void kept_kernel(Lines input, const Point* snapped, uint64_t* offsets) {
    for (uint64_t v = segments::thread_index(); v <= input.points; v += segments::thread_count()) {
        if (v == input.points) offsets[v] = 0;
        else offsets[v] = v == input.line_points[input.line_of[v]] ||
                          !geometry::planar::same(snapped[v], snapped[v - 1]);
    }
}

// Point and line offsets are emitted together so a collapsed curve keeps
// its original curve id and an empty curve retains a repeated offset.
__global__ void compact_kernel(Lines input, const Point* snapped, const uint64_t* offsets,
                               Point* xy, uint64_t* lines, uint64_t* owners) {
    for (uint64_t v = segments::thread_index(); v < input.points; v += segments::thread_count()) {
        if (offsets[v] == offsets[v + 1]) continue;
        xy[offsets[v]] = snapped[v];
        owners[offsets[v]] = input.line_of[v];
    }
    for (uint64_t line = segments::thread_index(); line <= input.lines;
         line += segments::thread_count())
        lines[line] = offsets[input.line_points[line]];
}

__global__ void numeric_rows_kernel(Lines input, const double* tolerance, Failures failures,
                                    uint32_t* bad) {
    for (uint64_t v = segments::thread_index(); v < input.points; v += segments::thread_count()) {
        const uint64_t row = input.row_of(input.line_of[v]);
        if (input.states && input.states[row] == CUGEO_GEOMETRY_CUDA_NULL) continue;
        if (isfinite(input.xy[v].x) && isfinite(input.xy[v].y)) continue;
        atomicExch(bad + row, 1u);
        fail(failures, row, kNumericRange);
    }
    for (uint64_t r = segments::thread_index(); r < input.rows; r += segments::thread_count()) {
        if (input.states && input.states[r] == CUGEO_GEOMETRY_CUDA_NULL) {
            atomicExch(bad + r, 1u);
            continue;
        }
        if (input.row_point_begin(r) == input.row_point_begin(r + 1)) continue;
        if (isfinite(tolerance[r]) && tolerance[r] >= 0) continue;
        atomicExch(bad + r, 1u);
        fail(failures, r, kNumericRange);
    }
}

// NULL payloads and failed numeric rows retain their curve/row slots without
// feeding NaNs to later passes. Failure recording and retries stay with D.
__global__ void numeric_points_kernel(Lines input, const uint32_t* bad, uint64_t* offsets) {
    for (uint64_t v = segments::thread_index(); v <= input.points; v += segments::thread_count())
        offsets[v] = v < input.points && !bad[input.row_of(input.line_of[v])];
}

inline int numeric_input(const Lines& input, const double* tolerance, Failures failures,
                          Scope& keep, Lines& out, const Options& options) {
    Workspace& ws = keep.workspace();
    const int limit = block_limit(options);
    if (!limit) return int(cudaErrorInvalidValue);
    Scope scratch(ws);
    auto* bad = scratch.get<uint32_t>(input.rows);
    auto* offsets = scratch.get<uint64_t>(input.points + 1);
    if (auto s = cudaMemsetAsync(bad, 0, input.rows * sizeof(uint32_t), ws.stream); s != cudaSuccess)
        return int(s);
    numeric_rows_kernel<<<launch_grid(input.points + input.rows, kThreads, limit), kThreads, 0, ws.stream>>>(
        input, tolerance, failures, bad);
    numeric_points_kernel<<<launch_grid(input.points + 1, kThreads, limit), kThreads, 0, ws.stream>>>(input, bad, offsets);
    ws.launches += 2;
    if (auto s = cudaGetLastError(); s != cudaSuccess) return int(s);
    uint64_t count = 0;
    if (int s = exclusive_sum(offsets, input.points + 1, ws, count)) return s;
    if (count == input.points) { out = input; return 0; }
    auto* xy = keep.get<Point>(count);
    auto* lines = keep.get<uint64_t>(input.lines + 1);
    auto* owners = keep.get<uint64_t>(count);
    compact_kernel<<<launch_grid(input.points + input.lines + 1, kThreads, limit), kThreads, 0, ws.stream>>>(
        input, input.xy, offsets, xy, lines, owners);
    ++ws.launches;
    if (auto s = cudaGetLastError(); s != cudaSuccess) return int(s);
    out = {xy, lines, input.row_lines, owners, input.rows, input.lines, count, input.states};
    return 0;
}

int prepare_vertices(const Lines& input, const double* tolerance, Scope& keep,
                             Scope& scratch, Lines& out, Representatives& reps, const Options& options) {
    Workspace& ws = keep.workspace();
    const int limit = block_limit(options);
    if (!limit) return int(cudaErrorInvalidValue);
    reps.rows = scratch.get<SnapRow>(input.rows ? input.rows : 1);
    auto* first = scratch.get<uint64_t>(input.rows + 1);
    auto* magnitude = scratch.get<int>(input.rows ? input.rows : 1);
    const cuda::counting_iterator<uint64_t> index{0};
    const auto begins = cuda::make_transform_iterator(index, RowPointBegin{input});
    if (input.rows && input.points)
        if (int s = segments::cub_call(ws, [&](void* temp, size_t& bytes) {
                return cub::DeviceSegmentedReduce::Max(
                    temp, bytes, cuda::make_transform_iterator(index, PointExponent{input.xy}),
                    magnitude, int64_t(input.rows), begins, begins + 1, ws.stream);
            }))
            return s;
    snap_rows_kernel<<<launch_grid(input.rows + 1, kThreads, limit), kThreads, 0, ws.stream>>>(
        input, tolerance, magnitude, reps.rows, first);
    ++ws.launches;
    if (auto s = cudaGetLastError(); s != cudaSuccess) return int(s);
    reps.vertices = {input.xy, first, input.rows, input.points};
    auto* snapped = scratch.get<Point>(input.points);
    if (int s = snap_pool(reps.vertices, reps.rows, nullptr, SnapGrid{}, scratch, snapped, limit))
        return s;
    auto* offsets = scratch.get<uint64_t>(input.points + 1);
    kept_kernel<<<launch_grid(input.points + 1, kThreads, limit), kThreads, 0, ws.stream>>>(input, snapped, offsets);
    ++ws.launches;
    if (auto s = cudaGetLastError(); s != cudaSuccess) return int(s);
    uint64_t points = 0;
    if (int s = exclusive_sum(offsets, input.points + 1, ws, points)) return s;
    auto* xy = keep.get<Point>(points);
    auto* lines = keep.get<uint64_t>(input.lines + 1);
    auto* owners = keep.get<uint64_t>(points);
    compact_kernel<<<launch_grid(input.points + input.lines + 1, kThreads, limit), kThreads, 0, ws.stream>>>(
        input, snapped, offsets, xy, lines, owners);
    ++ws.launches;
    if (auto s = cudaGetLastError(); s != cudaSuccess) return int(s);
    out = {xy, lines, input.row_lines, owners, input.rows, input.lines, points, input.states};
    return 0;
}

// The events of point v of the vertex-snapped curves `c` (v = c.points
// writes the counts' last entry), in v's row at tolerance t, against the
// row's segments whose boxes meet v's segment box (v alone when v starts
// no segment) grown by t:
// - near: v, on a curve with a segment, strictly near a segment's interior
//   (near_segment_interior, false for every segment v's grown box misses)
//   is a node on that segment and on v's curve;
// - contacts of v's segment with each later segment of the row that it
//   meets in exactly one point, the next segment of its curve aside: a
//   point that is not a proper crossing is a vertex, a node on both
//   segments; a proper crossing is an Event, its point in crossings. A
//   collinear overlap adds no node.
// Count pass (!kWrite): node_counts[v] and event_counts[v]. Write pass:
// nodes and events from the scanned counts.
template <bool kWrite>
__global__ void events_kernel(Lines c, SegmentIndex index, const double* tolerance,
                              Failures failures, uint64_t* node_counts, uint64_t* event_counts,
                              Node* nodes, Event* events, Point* crossings) {
    for (uint64_t v = thread_index(); v <= c.points; v += thread_count()) {
        uint64_t n = 0, e = 0;
        if (v < c.points) {
            const uint64_t line = c.line_of[v], row = c.row_of(line);
            const bool starts = c.segment(v);
            const bool nears = c.present(row) && c.line_points[line + 1] - c.line_points[line] > 1;
            const double t = nears ? tolerance[row] : 0.0;
            if (starts || t > 0) {
                const Point p = c.xy[v], q = starts ? c.xy[v + 1] : p;
                const Box box = relative_box(index.row_origin[row],
                    __dsub_rd(fmin(p.x, q.x), t), __dsub_rd(fmin(p.y, q.y), t),
                    __dadd_ru(fmax(p.x, q.x), t), __dadd_ru(fmax(p.y, q.y), t));
                const uint64_t node_at = kWrite ? node_counts[v] : 0;
                const uint64_t event_at = kWrite ? event_counts[v] : 0;
                auto emit = [&](Node node) {
                    if (kWrite) nodes[node_at + n] = node;
                    ++n;
                };
                bool near = false;
                for_each_segment(index, row, [&](const Box& other) { return box_meets(box, other); },
                    [&](uint32_t, uint32_t s) {
                        const Point s0 = c.xy[s], s1 = c.xy[s + 1];
                        if (t > 0 && near_segment_interior(p, s0, s1, t)) {
                            emit(node_on(s, s0, s1, p));
                            near = true;
                        }
                        if (!starts || s <= v) return;
                        const auto hit = planar::intersect<kWrite>(p, q, s0, s1);
                        if (hit.count != 1 || s == v + 1) return;
                        const Point x = hit.at(0);
                        if (!hit.proper) {
                            emit(node_on(v, p, q, x));
                            emit(node_on(s, s0, s1, x));
                            return;
                        }
                        if (kWrite) {
                            const bool finite = isfinite(x.x) && isfinite(x.y);
                            if (!finite) fail(failures, row, kNumericRange);
                            events[event_at + e] = {v, s, finite ? 1u : 0u};
                            crossings[event_at + e] = x;
                        }
                        ++e;
                    });
                if (near) emit({v, p.x, p.y, 0u, 0u});
            }
        }
        if (!kWrite) {
            node_counts[v] = n;
            event_counts[v] = e;
        }
    }
}

// first[r] = the first event of row r (r <= rows): events are in point order.
__global__ void event_rows_kernel(Lines c, const uint64_t* event_offsets, uint64_t* first) {
    for (uint64_t r = thread_index(); r <= c.rows; r += thread_count())
        first[r] = event_offsets[r < c.rows ? c.row_point_begin(r) : c.points];
}

// Each crossing's node on both of its segments at its snapped point;
// a crossing without a finite point gives two nodes of no vertex.
__global__ void crossing_nodes_kernel(Lines c, const Event* events, const Point* snapped,
                                      uint64_t count, Node* nodes) {
    for (uint64_t i = thread_index(); i < count; i += thread_count()) {
        const Event event = events[i];
        if (!event.has_crossing) {
            nodes[2 * i] = nodes[2 * i + 1] = {kNone64, 0.0, 0.0, 0u, 0u};
            continue;
        }
        const Point p = snapped[i];
        nodes[2 * i] = node_on(event.a, c.xy[event.a], c.xy[event.a + 1], p);
        nodes[2 * i + 1] = node_on(event.b, c.xy[event.b], c.xy[event.b + 1], p);
    }
}

// The nodes of the vertex-snapped `curves` (contracts/region-union.md,
// "Tolerance noder"), in nodes[0, count) of an array with room for the 2
// endpoint nodes of each curve after them, allocated in `noding`: each
// proper crossing's two nodes at its representative (`reps`: the vertex
// representatives that crossings snap through), then the intersection and
// near nodes. In no particular order: the node sort orders them, and every
// node's point is a representative, so no two equal nodes differ in the
// sign of a zero. A crossing without a finite point fails its row with
// kNumericRange. Returns a cudaError_t; cudaErrorInvalidValue for an
// invalid launch cap or curves over the segment index's limits.
inline int intersections(const Lines& curves, const double* tolerance, Failures failures,
                         Representatives reps, Scope& noding, Node*& nodes, uint64_t& count,
                         const Options& options) {
    Workspace& ws = noding.workspace();
    const int limit = block_limit(options);
    if (!limit) return int(cudaErrorInvalidValue);
    Scope scratch(ws);
    SegmentIndex index;
    if (int s = build_segment_index(curves, scratch, index)) return s;
    if (!index.usable) return int(cudaErrorInvalidValue);
    auto* node_offsets = scratch.get<uint64_t>(curves.points + 1);
    auto* event_offsets = scratch.get<uint64_t>(curves.points + 1);
    const int blocks = launch_grid(curves.points + 1, kThreads, limit);
    events_kernel<false><<<blocks, kThreads, 0, ws.stream>>>(
        curves, index, tolerance, failures, node_offsets, event_offsets, nullptr, nullptr, nullptr);
    ++ws.launches;
    if (auto s = cudaGetLastError(); s != cudaSuccess) return int(s);
    segments::Readback read(ws);
    if (int s = exclusive_sum(node_offsets, curves.points + 1, ws)) return s;
    if (int s = exclusive_sum(event_offsets, curves.points + 1, ws)) return s;
    if (int s = read.copy(0, node_offsets + curves.points)) return s;
    if (int s = read.copy(1, event_offsets + curves.points)) return s;
    read.fetch();
    const uint64_t found = read[0], crossings = read[1];
    count = 2 * crossings + found;
    nodes = noding.get<Node>(count + 2 * curves.lines);
    auto* events = scratch.get<Event>(crossings);
    auto* points = scratch.get<Point>(crossings);
    events_kernel<true><<<blocks, kThreads, 0, ws.stream>>>(
        curves, index, tolerance, failures, node_offsets, event_offsets, nodes + 2 * crossings,
        events, points);
    ++ws.launches;
    if (auto s = cudaGetLastError(); s != cudaSuccess) return int(s);
    if (!crossings) return 0;
    auto* first = scratch.get<uint64_t>(curves.rows + 1);
    event_rows_kernel<<<launch_grid(curves.rows + 1, kThreads, limit), kThreads, 0, ws.stream>>>(
        curves, event_offsets, first);
    ++ws.launches;
    if (auto s = cudaGetLastError(); s != cudaSuccess) return int(s);
    SnapGrid pool{points, first, curves.rows, crossings};
    auto* snapped = scratch.get<Point>(crossings);
    if (int s = snap_pool(pool, reps.rows, events, reps.vertices, scratch, snapped, limit))
        return s;
    crossing_nodes_kernel<<<launch_grid(crossings, kThreads, limit), kThreads, 0, ws.stream>>>(
        curves, events, snapped, crossings, nodes);
    ++ws.launches;
    return int(cudaGetLastError());
}

}  // namespace cugeo_geometry_cuda::region_union::detail::tolerance_detail
