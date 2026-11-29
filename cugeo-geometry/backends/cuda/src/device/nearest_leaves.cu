// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Exactness (contracts/point-region-nearest.md, "Filter then refine"): the
// rank key is the point_metric value the BVH search measures. Every binary32
// bound is directed outward: a node box and the query's interval contain the
// exact coordinates relative to the box origin, a near bound rounds down and
// a far bound up. T2 bounds the squared exact distance of at least k distinct
// finite Points (or is +infinity). A Point outside the admitted nodes is
// farther than sqrt(T2 * (1 + 2^-20)). point_metric rounds a difference, two
// products, a sum and a root, retaking a sum below DBL_MIN on differences
// scaled by 2^600, so its value is within 2^-50 relative of the exact
// distance and that Point's value exceeds each of the k Points' values: it is
// not among the k nearest by (distance, row), and ties at the kth distance
// are admitted.

#include "nearest_leaves.h"

#include "../fragments/persistent_lanes.cuh"
#include "../geometry/distance.cuh"
#include "../geometry/morton_code.h"
#include "cugeo/geometry/cuda/api.h"
#include "warp_aggregate.cuh"

#include <cub/block/block_merge_sort.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_select.cuh>
#include <cub/warp/warp_merge_sort.cuh>
#include <cuda/iterator>
#include <cuda/std/algorithm>
#include <cuda/std/type_traits>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>

namespace {

namespace distance = cugeo_geometry_cuda::distance;
namespace morton = cugeo_geometry_cuda::geometry::morton_code;
namespace proximity = cugeo_geometry_cuda::proximity;
namespace warp = cugeo_geometry_cuda::warp;
using Box = cugeo_geometry_cuda_nearest_leaf_box;
using Overlay = cugeo_geometry_cuda_nearest_leaves;
using Range = cugeo_geometry_cuda_cpp_nearest_range;
using LeafLane = cugeo_geometry_cuda_cpp_nearest_leaf_lane;
using Lane = cugeo_geometry_cuda_cpp_nearest_lane;
using Key = unsigned __int128;

constexpr unsigned kThreads = 128;
constexpr unsigned kFullMask = 0xffffffffu;
constexpr uint64_t kMaximumGridBlocks = 65535;
constexpr uint64_t kAbsent = UINT64_MAX;
// The largest quantized ordinate: 2^32 - 1 on both axes would encode kAbsent.
constexpr double kQuantized = 4294967294.0;
constexpr uint32_t kStack = kNearestLeafFanout * kNearestLeafLevels;
// The admission slack on T2: 1 + 2^-20 covers the point_metric rounding of
// the k Points T2 bounds and of every excluded Point.
constexpr float kSlack = 0x1.00001p0f;
// Binary32 bits >> 21 of +infinity; no finite edge lies beyond it.
constexpr uint32_t kInfiniteBin = 0x7f800000u >> 21;
constexpr Key kNoKey = ~Key(0);

unsigned blocks(uint64_t threads) {
    return unsigned(std::max<uint64_t>(
        1, std::min(kMaximumGridBlocks, (threads + kThreads - 1) / kThreads)));
}

// Monotone in each ordinate (rounded difference and product, clamped), so a
// Point inside a box has a code between the codes of the box's corners.
__device__ __forceinline__ uint64_t code_of(const Overlay& o, double x, double y) {
    const auto quantize = [&](double v, double v0) {
        return uint32_t(fmin(fmax((v - v0) * o.scale, 0.), kQuantized));
    };
    return morton::encode(quantize(x, o.x0), quantize(y, o.y0));
}

__device__ __forceinline__ Box load(const Overlay& o, uint32_t level, uint64_t node) {
    const float4 v = __ldg(reinterpret_cast<const float4*>(o.boxes[level]) + node);
    return {v.x, v.y, v.z, v.w};
}

// The recentred query as an interval per axis, rounded outward.
struct QueryBox {
    float xmin, ymin, xmax, ymax;
};

__device__ __forceinline__ QueryBox query_box(const Overlay& o, double x, double y) {
    return {__double2float_rd(__dsub_rd(x, o.cx)), __double2float_rd(__dsub_rd(y, o.cy)),
            __double2float_ru(__dsub_ru(x, o.cx)), __double2float_ru(__dsub_ru(y, o.cy))};
}

// Lower bound of |p - q| over p in [lo, hi] and q in [qlo, qhi]. Lower ends
// never hold +infinity nor upper ends -infinity, so no difference is NaN.
__device__ __forceinline__ float gap(float lo, float hi, float qlo, float qhi) {
    return fmaxf(fmaxf(__fsub_rd(lo, qhi), __fsub_rd(qlo, hi)), 0.f);
}

// Upper bound of the same |p - q|.
__device__ __forceinline__ float reach(float lo, float hi, float qlo, float qhi) {
    return fmaxf(__fsub_ru(hi, qlo), __fsub_ru(qhi, lo));
}

__device__ __forceinline__ float near_squared(Box b, QueryBox q) {
    const float gx = gap(b.xmin, b.xmax, q.xmin, q.xmax);
    const float gy = gap(b.ymin, b.ymax, q.ymin, q.ymax);
    return __fadd_rd(__fmul_rd(gx, gx), __fmul_rd(gy, gy));
}

__device__ __forceinline__ float far_squared(Box b, QueryBox q) {
    const float rx = reach(b.xmin, b.xmax, q.xmin, q.xmax);
    const float ry = reach(b.ymin, b.ymax, q.ymin, q.ymax);
    return __fadd_ru(__fmul_ru(rx, rx), __fmul_ru(ry, ry));
}

// The admission limit of threshold T2.
__device__ __forceinline__ float limit_of(float t2) { return __fmul_ru(t2, kSlack); }

// ---------------------------------------------------------------- build

__global__ void __launch_bounds__(kThreads)
    point_codes(cugeo_geometry_cuda_prepared_view view, Overlay frame, uint64_t* keys, uint64_t* order,
                uint64_t* counts) {
    const distance::Side targets{{}, view.regions, true};
    uint64_t finite = 0;
    const auto stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < view.regions.rows;
         i += stride) {
        uint64_t key = kAbsent;
        if (view.regions.states[i] == CUGEO_GEOMETRY_CUDA_NONEMPTY) {
            const auto p = distance::part_of(targets, i, distance::part_begin(targets, i));
            if (isfinite(p.x) && isfinite(p.y)) {
                key = code_of(frame, p.x, p.y);
                ++finite;
            }
        }
        keys[i] = key;
        order[i] = i;
    }
    warp::add(warp::full_warp(), &counts[0], finite);
}

__global__ void __launch_bounds__(kThreads)
    gather_points(cugeo_geometry_cuda_prepared_view view, const uint64_t* order, const uint64_t* counts,
                  cugeo_geometry_cuda_nearest_leaves_storage out) {
    const distance::Side targets{{}, view.regions, true};
    const auto points = counts[0];
    const auto stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < points; i += stride) {
        const auto row = order[i];
        const auto p = distance::part_of(targets, row, distance::part_begin(targets, row));
        out.x[i] = p.x;
        out.y[i] = p.y;
        out.rows[i] = view.source_rows ? view.source_rows[row] : row;
    }
}

// Whether Point i starts a leaf: the first Point at or after a multiple of
// kNearestLeafPoints that starts a run of identical Points, so a leaf never
// splits such a run.
struct LeafStart {
    const double* x;
    const double* y;
    const uint64_t* points;
    __device__ bool starts_run(uint64_t i) const {
        return i == 0 || x[i] != x[i - 1] || y[i] != y[i - 1];
    }
    __device__ bool operator()(uint64_t i) const {
        if (i >= *points || !starts_run(i)) return false;
        for (uint64_t j = i - i % kNearestLeafPoints; j < i; ++j)
            if (starts_run(j)) return false;
        return true;
    }
};

__global__ void __launch_bounds__(kThreads)
    leaf_codes(const uint64_t* keys, const uint64_t* counts, uint64_t capacity,
               cugeo_geometry_cuda_nearest_leaves_storage out) {
    const auto leaves = counts[1];
    const auto stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t l = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; l <= capacity;
         l += stride) {
        if (l < leaves) out.leaf_code[l] = keys[out.leaf_start[l]];
        if (l == leaves) out.leaf_start[l] = counts[0];
    }
}

__global__ void __launch_bounds__(kThreads) leaf_boxes(Overlay o, Box* boxes) {
    const auto stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t l = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; l < o.nodes[0];
         l += stride) {
        double xmin = INFINITY, ymin = INFINITY, xmax = -INFINITY, ymax = -INFINITY;
        for (auto i = o.leaf_start[l]; i < o.leaf_start[l + 1]; ++i) {
            xmin = fmin(xmin, o.x[i]);
            ymin = fmin(ymin, o.y[i]);
            xmax = fmax(xmax, o.x[i]);
            ymax = fmax(ymax, o.y[i]);
        }
        boxes[l] = {__double2float_rd(__dsub_rd(xmin, o.cx)),
                    __double2float_rd(__dsub_rd(ymin, o.cy)),
                    __double2float_ru(__dsub_ru(xmax, o.cx)),
                    __double2float_ru(__dsub_ru(ymax, o.cy))};
    }
}

__global__ void __launch_bounds__(kThreads)
    parent_boxes(const Box* children, uint64_t child_count, Box* parents, uint64_t count) {
    const auto stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t p = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; p < count; p += stride) {
        Box b{INFINITY, INFINITY, -INFINITY, -INFINITY};
        const auto end = cuda::std::min<uint64_t>(child_count, (p + 1) * kNearestLeafFanout);
        for (auto c = p * kNearestLeafFanout; c < end; ++c)
            b = {fminf(b.xmin, children[c].xmin), fminf(b.ymin, children[c].ymin),
                 fmaxf(b.xmax, children[c].xmax), fmaxf(b.ymax, children[c].ymax)};
        parents[p] = b;
    }
}

struct ScratchLayout {
    size_t keys[2], order[2], cub, bytes;
};

size_t align256(size_t bytes) { return (bytes + 255) & ~size_t(255); }

int scratch_layout(uint64_t rows, size_t cub_bytes, ScratchLayout& out) {
    size_t at = 0;
    const auto slot = [&](size_t bytes) {
        const auto offset = at;
        at = align256(at + bytes);
        return offset;
    };
    for (int i = 0; i < 2; ++i) out.keys[i] = slot(rows * 8), out.order[i] = slot(rows * 8);
    out.cub = slot(cub_bytes);
    out.bytes = at;
    return 0;
}

int cub_bytes(uint64_t rows, uint64_t capacity, size_t& bytes) {
    size_t sort = 0, select = 0;
    auto status = cub::DeviceRadixSort::SortPairs(
        nullptr, sort, static_cast<const uint64_t*>(nullptr), static_cast<uint64_t*>(nullptr),
        static_cast<const uint64_t*>(nullptr), static_cast<uint64_t*>(nullptr), rows);
    if (status != cudaSuccess) return int(status);
    status = cub::DeviceSelect::If(nullptr, select, cuda::counting_iterator<uint64_t>{0},
                                   static_cast<uint64_t*>(nullptr),
                                   static_cast<uint64_t*>(nullptr), capacity,
                                   LeafStart{nullptr, nullptr, nullptr});
    if (status != cudaSuccess) return int(status);
    bytes = std::max(sort, select);
    return 0;
}

// ---------------------------------------------------------------- coarse step

// Leaves whose first code is below `code` (warp-collective; 32-ary search).
__device__ uint64_t leaves_below(const uint64_t* codes, uint64_t n, uint64_t code,
                                 unsigned lane) {
    uint64_t lo = 0, hi = n;
    while (hi - lo > 32) {
        const auto step = (hi - lo + 31) / 32;
        const auto probe = lo + lane * step;
        const unsigned below = __popc(__ballot_sync(kFullMask, probe < hi && codes[probe] < code));
        const auto next = below ? lo + (below - 1) * step : lo;
        hi = cuda::std::max(cuda::std::min(hi, lo + below * step + 1), next + 1);
        lo = next;
    }
    const auto probe = lo + lane;
    return lo + __popc(__ballot_sync(kFullMask, probe < hi && codes[probe] < code));
}

struct Less {
    template <class T>
    __device__ __forceinline__ bool operator()(const T& a, const T& b) const {
        return a < b;
    }
};

// The window's (far bound bits, Point count) keys, Window / 32 per lane.
template <unsigned Window>
using WindowSort = cub::WarpMergeSort<uint64_t, Window / 32>;

__device__ __forceinline__ uint64_t inclusive_sum(uint64_t value, unsigned lane) {
    for (unsigned d = 1; d < 32; d <<= 1) {
        const auto other = __shfl_up_sync(kFullMask, value, d);
        if (lane >= d) value += other;
    }
    return value;
}

// One query's coarse step (warp-collective).
struct Coarse {
    const Overlay& o;
    QueryBox q;
    double x, y;
    uint64_t k;
    uint64_t* stack;
    unsigned lane;
    uint64_t visits = 0;

    __device__ uint64_t leaf_size(uint64_t leaf) const {
        return o.leaf_start[leaf + 1] - o.leaf_start[leaf];
    }

    // Calls visit(hit, node, hits) for each 32 consecutive nodes of level
    // `stop` tested against `limit`, reached from the lowest common ancestor
    // of the leaves whose codes can hold a Point within sqrt(limit), while
    // *abort is false.
    template <class Visit>
    __device__ void traverse(float limit, uint32_t stop, Visit&& visit,
                             const bool* abort = nullptr) {
        const double r = __dsqrt_ru(double(limit));
        const auto leaves = o.nodes[0];
        const auto lower = leaves_below(
            o.leaf_code, leaves, code_of(o, __dsub_rd(x, r), __dsub_rd(y, r)), lane);
        const auto upper = leaves_below(
            o.leaf_code, leaves, code_of(o, __dadd_ru(x, r), __dadd_ru(y, r)) + 1, lane);
        const uint64_t first = lower ? lower - 1 : 0, last = upper ? upper - 1 : 0;
        uint32_t ancestor = 0;
        while (ancestor < o.levels && (first >> (5 * ancestor)) != (last >> (5 * ancestor)))
            ++ancestor;
        unsigned depth = 0;
        const auto step = [&](uint32_t level, uint64_t base, uint64_t count) {
            visits += count;
            const auto node = base + lane;
            const bool hit = lane < count && near_squared(load(o, level, node), q) <= limit;
            const unsigned hits = __ballot_sync(kFullMask, hit);
            if (!hits) return;
            if (level == stop) {
                visit(hit, node, hits);
                return;
            }
            if (hit) stack[depth + __popc(hits & ((1u << lane) - 1))] = (uint64_t(level) << 58) | node;
            depth += __popc(hits);
            __syncwarp();
        };
        const auto top = o.levels - 1;
        if (ancestor >= o.levels)
            step(top, 0, o.nodes[top]);
        else if (ancestor <= stop)
            step(stop, first >> (5 * stop), 1);
        else {
            if (lane == 0) stack[0] = (uint64_t(ancestor) << 58) | (first >> (5 * ancestor));
            __syncwarp();
            depth = 1;
        }
        while (depth && !(abort && *abort)) {
            const auto entry = stack[--depth];
            __syncwarp();
            const auto level = uint32_t(entry >> 58);
            const auto base = (entry & ((uint64_t(1) << 58) - 1)) * kNearestLeafFanout;
            step(level - 1, base,
                 cuda::std::min<uint64_t>(kNearestLeafFanout, o.nodes[level - 1] - base));
        }
    }

    // The smallest leaf far bound at which the leaves of a window around the
    // query's code hold k Points, or +infinity.
    template <unsigned Window>
    __device__ float window_threshold(typename WindowSort<Window>::TempStorage& storage) {
        constexpr unsigned kItems = Window / 32;
        const auto leaves = o.nodes[0];
        const auto at = leaves_below(o.leaf_code, leaves, code_of(o, x, y), lane);
        const uint64_t first =
            leaves > Window ? cuda::std::min<uint64_t>(at > Window / 2 ? at - Window / 2 : 0,
                                                       leaves - Window)
                            : 0;
        uint64_t keys[kItems];
        for (unsigned i = 0; i < kItems; ++i) {
            const auto leaf = first + lane * kItems + i;
            keys[i] = leaf < leaves
                          ? (uint64_t(__float_as_uint(far_squared(load(o, 0, leaf), q))) << 32) |
                                cuda::std::min(leaf_size(leaf), k)
                          : UINT64_MAX;
        }
        WindowSort<Window>(storage).Sort(keys, Less{});
        uint64_t mine = 0;
        for (unsigned i = 0; i < kItems; ++i)
            if (keys[i] != UINT64_MAX) mine += keys[i] & 0xffffffffu;
        uint64_t run = inclusive_sum(mine, lane) - mine;
        uint64_t found = UINT64_MAX;
        for (unsigned i = 0; i < kItems && found == UINT64_MAX; ++i) {
            if (keys[i] == UINT64_MAX) break;
            run += keys[i] & 0xffffffffu;
            if (run >= k) found = keys[i];
        }
        const unsigned reached = __ballot_sync(kFullMask, found != UINT64_MAX);
        if (!reached) return INFINITY;
        return __uint_as_float(uint32_t(__shfl_sync(kFullMask, found, __ffs(reached) - 1) >> 32));
    }

    // The first bin of hist[0, 1024) at which `below` plus the bins' counts
    // reach k: (bin, count below it), or bin 1024 when none does.
    __device__ void pick(const uint32_t* hist, uint64_t below, uint32_t& bin,
                         uint64_t& before) const {
        __syncwarp();
        for (unsigned base = 0; base < 1024; base += 32) {
            const uint64_t mine = hist[base + lane];
            const auto total = inclusive_sum(mine, lane);
            const unsigned reached = __ballot_sync(kFullMask, below + total >= k);
            if (reached) {
                const unsigned at = __ffs(reached) - 1;
                bin = base + at;
                before = below + __shfl_sync(kFullMask, total - mine, at);
                return;
            }
            below += __shfl_sync(kFullMask, total, 31);
        }
        bin = 1024;
        before = below;
    }

    // Lowers t2 to a binary32 edge below which nodes of `level` admitted
    // under t2 hold k Points: two count histograms over the far bounds'
    // bits, 1024 bins of their top bits and then 1024 sub-bins of the bin
    // that reaches k. Each node counts at most k Points; a count that wraps
    // only counts fewer, which keeps t2 an upper bound.
    __device__ void tighten(uint32_t level, float& t2, uint32_t* hist) {
        const auto leaves = o.nodes[0];
        const auto weight = [&](uint64_t node) -> uint32_t {
            const auto first = cuda::std::min(node << (5 * level), leaves);
            const auto last = cuda::std::min((node + 1) << (5 * level), leaves);
            return uint32_t(cuda::std::min(o.leaf_start[last] - o.leaf_start[first], k));
        };
        const auto clear = [&] {
            for (unsigned i = lane; i < 1024; i += 32) hist[i] = 0;
            __syncwarp();
        };
        clear();
        traverse(limit_of(t2), level, [&](bool hit, uint64_t node, unsigned) {
            if (hit)
                atomicAdd(&hist[__float_as_uint(far_squared(load(o, level, node), q)) >> 21],
                          weight(node));
        });
        uint32_t coarse = 0, fine = 0;
        uint64_t below = 0, unused = 0;
        pick(hist, 0, coarse, below);
        if (coarse >= kInfiniteBin) return;
        t2 = fminf(t2, __uint_as_float((coarse + 1) << 21));
        __syncwarp();
        clear();
        traverse(limit_of(t2), level, [&](bool hit, uint64_t node, unsigned) {
            if (!hit) return;
            const auto bits = __float_as_uint(far_squared(load(o, level, node), q));
            if ((bits >> 21) == coarse) atomicAdd(&hist[(bits >> 11) & 1023u], weight(node));
        });
        pick(hist, below, fine, unused);
        if (fine < 1024) t2 = fminf(t2, __uint_as_float((((coarse << 10) + fine + 1) << 11)));
        __syncwarp();
    }

    // The leaves admitted under t2 as ranges: the first `capacity` to `out`.
    // Stops early once more than `trigger` Points are admitted.
    __device__ void admit(float t2, Range* out, uint64_t capacity, uint64_t trigger,
                          uint64_t& ranges, uint64_t& points, bool& aborted) {
        ranges = 0;
        points = 0;
        aborted = false;
        traverse(limit_of(t2), 0, [&](bool hit, uint64_t leaf, unsigned hits) {
            const uint64_t size = hit ? leaf_size(leaf) : 0;
            const unsigned starts = hits & ~(hits << 1);
            const auto total = inclusive_sum(size, lane);
            if ((starts >> lane) & 1) {
                const auto rank = ranges + __popc(starts & ((1u << lane) - 1));
                if (rank < capacity) out[rank] = {o.leaf_start[leaf], points + total - size};
            }
            ranges += __popc(starts);
            points += __shfl_sync(kFullMask, total, 31);
            aborted = points > trigger;
        }, &aborted);
    }
};

template <unsigned Window>
struct alignas(16) WarpShared {
    uint64_t stack[kStack];
    union {
        uint32_t hist[1024];
        typename WindowSort<Window>::TempStorage sort;
    };
};

template <unsigned Window>
__global__ void __launch_bounds__(kThreads)
    coarse(cugeo_geometry_cuda_cpp_nearest_query query, Overlay o, const uint64_t* query_rows,
           uint64_t first_query, uint64_t lane_first, uint64_t lane_count, uint64_t tile_lanes,
           uint64_t pool_ranges, uint64_t k, LeafLane* leaf_lanes, Range* ranges,
           cugeo_geometry_cuda_point_region_nearest_control* control) {
    __shared__ WarpShared<Window> shared[kThreads / 32];
    const unsigned lane = threadIdx.x & 31;
    const uint64_t w = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (w >= lane_count) return;
    auto& mine = shared[threadIdx.x >> 5];
    const auto slot = lane_first + w;
    const auto row = query_rows ? query_rows[slot] : first_query + slot;
    const auto& points = query.points;
    LeafLane record{row, slot * kNearestLeafQueryRanges, 0, 0};
    uint64_t visits = 0;
    double x = NAN, y = NAN;
    if (row < query.rows && points.states[points.operand_rows.slot(row)] == CUGEO_GEOMETRY_CUDA_NONEMPTY) {
        x = points.coordinates[4 * points.operand_rows.slot(row)];
        y = points.coordinates[4 * points.operand_rows.slot(row) + 1];
    }
    // A NULL, EMPTY or nonfinite query measures no target (point_metric),
    // nor does any query an overlay without leaves.
    if (isfinite(x) && isfinite(y) && o.nodes[0]) {
        Coarse c{o, query_box(o, x, y), x, y, k, mine.stack, lane};
        float t2 = c.window_threshold<Window>(mine.sort);
        __syncwarp();
        const uint64_t trigger = 8 * (k + 32);
        uint64_t count = 0, candidates = 0;
        bool aborted = false;
        auto* slab = ranges + record.first;
        c.admit(t2, slab, kNearestLeafQueryRanges, trigger, count, candidates, aborted);
        if (aborted && o.levels > 1) {
            c.tighten(1, t2, mine.hist);
            c.admit(t2, slab, kNearestLeafQueryRanges, trigger, count, candidates, aborted);
        }
        if (aborted) {
            c.tighten(0, t2, mine.hist);
            c.admit(t2, slab, kNearestLeafQueryRanges, UINT64_MAX, count, candidates, aborted);
        }
        if (count > kNearestLeafQueryRanges) {
            uint64_t base = 0;
            if (lane == 0) base = atomicAdd(reinterpret_cast<unsigned long long*>(&control->spill_ranges),
                                            static_cast<unsigned long long>(count));
            base = __shfl_sync(kFullMask, base, 0);
            if (base + count > pool_ranges) {
                count = candidates = 0;
            } else {
                const auto claimed = count;
                record.first = tile_lanes * kNearestLeafQueryRanges + base;
                c.admit(t2, ranges + record.first, claimed, UINT64_MAX, count, candidates, aborted);
            }
        }
        record.count = count;
        record.candidates = candidates;
        visits = c.visits;
    }
    if (lane == 0) leaf_lanes[slot] = record;
    // Each admitted Point counts as a visited leaf entry, as a target leaf
    // of the BVH does, so candidates never exceed visits.
    const auto tile = warp::full_warp();
    warp::add(tile, &control->tree_node_visits, lane == 0 ? visits + record.candidates : 0);
    warp::add(tile, &control->bbox_candidates, lane == 0 ? record.candidates : 0);
}

// ---------------------------------------------------------------- refine

template <unsigned G>
__device__ __forceinline__ void group_sync() {
    if constexpr (G == 32)
        __syncwarp();
    else
        __syncthreads();
}

template <unsigned G>
__device__ __forceinline__ bool group_any(bool p) {
    if constexpr (G == 32)
        return __any_sync(kFullMask, p);
    else
        return __syncthreads_or(p);
}

template <unsigned G>
__device__ __forceinline__ unsigned group_count(bool p) {
    if constexpr (G == 32)
        return __popc(__ballot_sync(kFullMask, p));
    else
        return __syncthreads_count(p);
}

// The 2G keys of one query, two per thread: a warp's merge sort for G = 32,
// the block's for G = 128.
template <unsigned G>
using KeySort = cuda::std::conditional_t<G == 32, cub::WarpMergeSort<Key, 2>,
                                         cub::BlockMergeSort<Key, G, 2>>;

// Sorts the 2G keys of `a` ascending; G threads.
template <unsigned G>
__device__ void sort_keys(Key* a, typename KeySort<G>::TempStorage& storage, unsigned t) {
    Key keys[2] = {a[2 * t], a[2 * t + 1]};
    KeySort<G>(storage).Sort(keys, Less{});
    a[2 * t] = keys[0];
    a[2 * t + 1] = keys[1];
    group_sync<G>();
}

// G threads rank one query's admitted Points by (point_metric value,
// original target row). a[0, G) holds the G smallest keys offered so far; a
// chunk of G keys is merged only when one of them precedes the kth.
template <unsigned G>
__global__ void __launch_bounds__(kThreads)
    refine(cugeo_geometry_cuda_cpp_nearest_query query, Overlay o, uint64_t lane_first, uint64_t lane_count,
           uint64_t k, const LeafLane* leaf_lanes, const Range* ranges, Lane* lanes,
           uint64_t* top_targets, double* top_distances,
           cugeo_geometry_cuda_point_region_nearest_control* control) {
    constexpr unsigned Q = kThreads / G;
    __shared__ Key shared[Q][2 * G];
    __shared__ typename KeySort<G>::TempStorage storage[Q];
    const unsigned t = threadIdx.x % G;
    const uint64_t w = uint64_t(blockIdx.x) * Q + threadIdx.x / G;
    if (w >= lane_count) return;
    const auto slot = lane_first + w;
    const auto record = leaf_lanes[slot];
    Key* a = shared[threadIdx.x / G];
    a[t] = a[G + t] = kNoKey;
    group_sync<G>();
    double x = 0, y = 0;
    if (record.candidates) {
        const auto s = query.points.operand_rows.slot(record.query);
        x = query.points.coordinates[4 * s];
        y = query.points.coordinates[4 * s + 1];
    }
    Key kth = kNoKey;
    uint64_t finite = 0;
    for (uint64_t base = 0; base < record.candidates; base += G) {
        const auto j = base + t;
        Key key = kNoKey;
        if (j < record.candidates) {
            uint64_t lo = record.first, hi = record.first + record.count - 1;
            while (lo < hi) {
                const auto mid = lo + (hi - lo + 1) / 2;
                if (ranges[mid].before <= j)
                    lo = mid;
                else
                    hi = mid - 1;
            }
            const auto p = ranges[lo].start + (j - ranges[lo].before);
            double d = proximity::initial_distance;
            proximity::point_metric(d, x, y, o.x[p], o.y[p]);
            if (d < proximity::initial_distance) {
                ++finite;
                key = (Key(uint64_t(__double_as_longlong(d))) << 64) | o.rows[p];
            }
        }
        const bool better = key < kth;
        if (group_any<G>(better)) {
            a[G + t] = better ? key : kNoKey;
            group_sync<G>();
            sort_keys<G>(a, storage[threadIdx.x / G], t);
            kth = a[k - 1];
        }
    }
    const bool kept = t < k && a[t] != kNoKey;
    const unsigned count = group_count<G>(kept);
    if (kept) {
        top_distances[slot * k + t] = __longlong_as_double(static_cast<long long>(a[t] >> 64));
        top_targets[slot * k + t] = uint64_t(a[t]);
    }
    if (t == 0) lanes[slot] = {record.query, count, 0};
    const auto tile = warp::full_warp();
    warp::add(tile, &control->refinements, t == 0 ? record.candidates : 0);
    warp::add(tile, &control->finite_distances, finite);
    warp::add(tile, &control->completed_queries, t == 0 ? 1 : 0);
}

template <class Kernel>
int ready(Kernel kernel) {
    cudaFuncAttributes attributes{};
    return int(cudaFuncGetAttributes(&attributes, reinterpret_cast<const void*>(kernel)));
}

// The coarse variant for `k`: its window spans the leaves that hold about
// four times k Points.
auto coarse_kernel(uint64_t k) {
    const auto window = kNearestLeafPoints * ((k + kNearestLeafPoints - 1) / kNearestLeafPoints);
    return window <= 32 ? coarse<32> : window <= 64 ? coarse<64> : coarse<128>;
}

// Threads of the refine variant for `k` that rank one query.
uint64_t refine_threads(uint64_t k) { return k <= 32 ? 32 : 128; }

auto refine_kernel(uint64_t k) { return k <= 32 ? refine<32> : refine<128>; }

}  // namespace

extern "C" uint64_t cugeo_geometry_cuda_cpp_nearest_leaves_leaf_capacity(uint64_t points) {
    return points / kNearestLeafPoints + (points % kNearestLeafPoints != 0);
}

extern "C" uint32_t cugeo_geometry_cuda_cpp_nearest_leaves_levels(uint64_t leaves,
                                                    uint64_t nodes[kNearestLeafLevels]) {
    uint32_t levels = 0;
    for (;;) {
        nodes[levels++] = leaves;
        if (leaves <= kNearestLeafFanout) return levels;
        leaves = leaves / kNearestLeafFanout + (leaves % kNearestLeafFanout != 0);
    }
}

extern "C" int cugeo_geometry_cuda_cpp_nearest_leaves_scratch_bytes(uint64_t rows, uint64_t capacity,
                                                      size_t* bytes) {
    if (!bytes || capacity > rows) return int(cudaErrorInvalidValue);
    size_t temp = 0;
    if (const auto status = cub_bytes(rows, capacity, temp)) return status;
    ScratchLayout layout{};
    scratch_layout(rows, temp, layout);
    *bytes = layout.bytes;
    return 0;
}

extern "C" int cugeo_geometry_cuda_cpp_nearest_leaves_sort(const cugeo_geometry_cuda_prepared_view* view,
                                             const cugeo_geometry_cuda_nearest_leaves* frame,
                                             const cugeo_geometry_cuda_nearest_leaves_storage* storage,
                                             void* scratch, size_t scratch_bytes,
                                             uint64_t* counts, void* stream) {
    if (!view || !frame || !storage || !scratch || !counts ||
        storage->capacity > view->regions.rows)
        return int(cudaErrorInvalidValue);
    const auto rows = view->regions.rows;
    size_t temp = 0;
    if (const auto status = cub_bytes(rows, storage->capacity, temp)) return status;
    ScratchLayout layout{};
    scratch_layout(rows, temp, layout);
    if (scratch_bytes < layout.bytes) return int(cudaErrorInvalidValue);
    auto* base = static_cast<uint8_t*>(scratch);
    auto* keys_in = reinterpret_cast<uint64_t*>(base + layout.keys[0]);
    auto* keys = reinterpret_cast<uint64_t*>(base + layout.keys[1]);
    auto* order_in = reinterpret_cast<uint64_t*>(base + layout.order[0]);
    auto* order = reinterpret_cast<uint64_t*>(base + layout.order[1]);
    auto* cuda_stream = static_cast<cudaStream_t>(stream);
    auto status = cudaMemsetAsync(counts, 0, 16, cuda_stream);
    if (status != cudaSuccess) return int(status);
    if (rows) {
        point_codes<<<blocks(rows), kThreads, 0, cuda_stream>>>(*view, *frame, keys_in, order_in,
                                                                counts);
        if ((status = cudaGetLastError()) != cudaSuccess) return int(status);
        status = cub::DeviceRadixSort::SortPairs(base + layout.cub, temp, keys_in, keys, order_in,
                                                 order, rows, 0, 64, cuda_stream);
        if (status != cudaSuccess) return int(status);
        gather_points<<<blocks(storage->capacity), kThreads, 0, cuda_stream>>>(*view, order, counts,
                                                                               *storage);
        if ((status = cudaGetLastError()) != cudaSuccess) return int(status);
        status = cub::DeviceSelect::If(base + layout.cub, temp,
                                       cuda::counting_iterator<uint64_t>{0}, storage->leaf_start,
                                       counts + 1, storage->capacity,
                                       LeafStart{storage->x, storage->y, counts}, cuda_stream);
        if (status != cudaSuccess) return int(status);
    }
    const auto capacity = cugeo_geometry_cuda_cpp_nearest_leaves_leaf_capacity(storage->capacity);
    leaf_codes<<<blocks(capacity + 1), kThreads, 0, cuda_stream>>>(keys, counts, capacity,
                                                                   *storage);
    return int(cudaGetLastError());
}

extern "C" int cugeo_geometry_cuda_cpp_nearest_leaves_boxes(const cugeo_geometry_cuda_nearest_leaves* overlay, void* stream) {
    if (!overlay || !overlay->levels) return int(cudaErrorInvalidValue);
    auto* cuda_stream = static_cast<cudaStream_t>(stream);
    auto** boxes = const_cast<Box**>(overlay->boxes);
    leaf_boxes<<<blocks(overlay->nodes[0]), kThreads, 0, cuda_stream>>>(*overlay, boxes[0]);
    auto status = cudaGetLastError();
    for (uint32_t level = 1; status == cudaSuccess && level < overlay->levels; ++level) {
        parent_boxes<<<blocks(overlay->nodes[level]), kThreads, 0, cuda_stream>>>(
            boxes[level - 1], overlay->nodes[level - 1], boxes[level], overlay->nodes[level]);
        status = cudaGetLastError();
    }
    return int(status);
}

extern "C" int cugeo_geometry_cuda_cpp_nearest_leaves_resident_lanes(uint64_t k, uint64_t* lanes) {
    if (!k || k > kNearestLeavesMaximumK) return int(cudaErrorInvalidValue);
    uint64_t coarse_threads = UINT64_MAX, refine_lanes = UINT64_MAX;
    if (const auto status = cugeo_geometry_cuda::fragments::fold_resident_lanes(
            coarse_kernel(k), kThreads, &coarse_threads))
        return status;
    if (const auto status = cugeo_geometry_cuda::fragments::fold_resident_lanes(
            refine_kernel(k), kThreads, &refine_lanes))
        return status;
    *lanes = std::min({*lanes, coarse_threads / 32, refine_lanes / refine_threads(k)});
    return 0;
}

extern "C" int cugeo_geometry_cuda_cpp_nearest_leaves_ready() {
    for (const int status :
         {ready(point_codes), ready(gather_points), ready(leaf_codes), ready(leaf_boxes),
          ready(parent_boxes), ready(coarse<32>), ready(coarse<64>), ready(coarse<128>),
          ready(refine<32>), ready(refine<128>)})
        if (status) return status;
    return 0;
}

extern "C" int cugeo_geometry_cuda_cpp_nearest_leaves_coarse(
    const cugeo_geometry_cuda_cpp_nearest_query* query, const cugeo_geometry_cuda_nearest_leaves* overlay,
    const uint64_t* query_rows, uint64_t first_query, uint64_t lane_first, uint64_t lane_count,
    uint64_t tile_lanes, uint64_t pool_ranges, uint64_t k, cugeo_geometry_cuda_cpp_nearest_leaf_lane* leaf_lanes,
    cugeo_geometry_cuda_cpp_nearest_range* ranges, cugeo_geometry_cuda_point_region_nearest_control* control, void* stream) {
    if (!query || !overlay || !control || !k || k > kNearestLeavesMaximumK || query->region ||
        (lane_count && (!leaf_lanes || !ranges)) || lane_count > kMaximumGridBlocks)
        return int(cudaErrorInvalidValue);
    if (!lane_count) return 0;
    coarse_kernel(k)<<<blocks(lane_count * 32), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        *query, *overlay, query_rows, first_query, lane_first, lane_count, tile_lanes, pool_ranges,
        k, leaf_lanes, ranges, control);
    return int(cudaGetLastError());
}

extern "C" int cugeo_geometry_cuda_cpp_nearest_leaves_refine(
    const cugeo_geometry_cuda_cpp_nearest_query* query, const cugeo_geometry_cuda_nearest_leaves* overlay,
    uint64_t lane_first, uint64_t lane_count, uint64_t k,
    const cugeo_geometry_cuda_cpp_nearest_leaf_lane* leaf_lanes, const cugeo_geometry_cuda_cpp_nearest_range* ranges,
    void* lanes, uint64_t* top_targets, double* top_distances,
    cugeo_geometry_cuda_point_region_nearest_control* control, void* stream) {
    if (!query || !overlay || !control || !k || k > kNearestLeavesMaximumK ||
        lane_count > kMaximumGridBlocks ||
        (lane_count && (!leaf_lanes || !ranges || !lanes || !top_targets || !top_distances)))
        return int(cudaErrorInvalidValue);
    if (!lane_count) return 0;
    refine_kernel(k)<<<blocks(lane_count * refine_threads(k)), kThreads, 0,
                       static_cast<cudaStream_t>(stream)>>>(
        *query, *overlay, lane_first, lane_count, k, leaf_lanes, ranges, static_cast<Lane*>(lanes),
        top_targets, top_distances, control);
    return int(cudaGetLastError());
}
