// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Removing repeated points keeps a ring's box and each point's nearest
// distinct neighbours, so the ring's peak is folded over its stored
// vertices and its orientation decided at the peak's deduplicated point.
#include "buffer_internal.cuh"

#include <cub/block/block_reduce.cuh>
#include <cub/device/device_segmented_reduce.cuh>
#include <cuda/iterator>

#include <algorithm>
#include <cmath>
#include <limits>

namespace cugeo_geometry_cuda::buffer::detail {
namespace {

__device__ uint64_t ring_of_vertex(const Source& source, uint64_t v) {
    const auto& column = source.s.column;
    return source.s.region ? last_at_most(column.ring_coordinates, column.rings, v) : v;
}

__global__ void mark_kernel(Source source, uint64_t vertices, uint64_t* keep) {
    for (uint64_t v = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; v <= vertices;
         v += uint64_t(gridDim.x) * blockDim.x) {
        if (v == vertices) {
            keep[v] = 0;
            continue;
        }
        const bool first = v == source.vertex_begin(ring_of_vertex(source, v));
        keep[v] = first || !planar::same(source.vertex(v), source.vertex(v - 1));
    }
}

__global__ void deduplicate_kernel(Source source, uint64_t vertices, const uint64_t* position,
                                   Point* deduplicated) {
    for (uint64_t v = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; v < vertices;
         v += uint64_t(gridDim.x) * blockDim.x)
        if (position[v + 1] != position[v]) deduplicated[position[v]] = source.vertex(v);
}

struct Deduplicated {
    const Point* p;
    __device__ Point operator[](uint64_t i) const { return p[i]; }
};

struct Stored {
    const Source* source;
    uint64_t begin;
    __device__ Point operator[](uint64_t i) const { return source->vertex(begin + i); }
};

// Widths and limits from sweeps of the fold (any give the same boxes,
// candidates and orientations). Tiles are the stored vertices
// [t kTile, (t + 1) kTile); one thread folds a ring's piece of at most
// kThreadPiece vertices. Tiles fold a column only where the sweeps, of equal
// rings and of medium or long rings among short ones, found them faster than
// a block per ring (CUB) on every column: kShortRingsPerSm or more rings per
// SM of at most kShortMean stored vertices on average (their blocks outlast
// the tiles' longest warp), or at most one ring per kLongSms SMs of more
// than kLongMean on average (one block outlasts the tiles' whole pass).
constexpr uint64_t kTile = 2048, kThreadPiece = 20;
constexpr uint64_t kShortRingsPerSm = 128, kShortMean = 64, kLongMean = 1 << 15, kLongSms = 4;
// Any other column folds by segments of W = fold_width stored vertices:
// kSegmentMin times the greatest power of two with kSegmentsPerSm segments
// per SM within the column's stored vertices (kSegmentMin when none fits),
// where the column holds W stored vertices per SM, or 2 W per ring when it
// has fewer rings than SMs / 2. Below that gate a column of more than
// kCutWidths W stored vertices folds by fold_by_cut, which cuts only rings
// longer than kCutWidths W and puts their tails after the rings, so that the
// rings' blocks keep the places of a block per ring; any other column folds
// a block per ring. These are tuning heuristics: the GPU hands an SM
// consecutive blocks, so the order decides which heavy blocks share an SM,
// and on the sweeps a ring of at most kCutWidths W among short rings lost
// more to its pieces sharing one than it gained from the cut.
constexpr uint64_t kSegmentMin = 1 << 14, kSegmentsPerSm = 4, kCutWidths = 2;
// A thread joins a ring fold_by_cut cut into at most kThreadTails tails. A
// warp joins its lanes' rings of more, one at a time, unless a lane's join
// of the most of them takes at most as many fold steps.
constexpr uint64_t kThreadTails = 8;
// Threads of segment_kernel's block.
constexpr int kSegmentThreads = 256;

// Twice the signed area of the triangle (a, b, b + (dx, dy)) from
// (x, y) = b - a and the edge (dx, dy): x dy - dx y, rounded once after the
// exact x dy, and |x dy| + |dx y|, the magnitude its rounding scales with.
struct FanTerm {
    double sum, magnitude;
};

__device__ __forceinline__ FanTerm fan_term(double x, double y, double dx, double dy) {
    const double across = dx * y;
    return {fma(x, dy, -across), fabs(x * dy) + fabs(across)};
}

// The fold of stored vertex v alone (at: of ring r, which holds it): its box,
// its peak candidate (segments::peak_of), the fan term k of the
// deduplicated ring p (RingFold, fold_orientation), from p[k] - p[0] and
// p[k + 1] - p[k], when v is kept as its point k, 1 <= k <= n - 2, and a
// NaN magnitude when v has a NaN ordinate.
struct FoldLeaf {
    Source source;
    const uint64_t* position;
    const Point* deduplicated;
    __device__ RingFold at(uint64_t r, uint64_t v) const {
        const Point p = source.vertex(v);
        RingFold f{segments::point_box(p.x, p.y), segments::peak_of(p, v), 0.0, 0.0};
        const uint64_t begin = position[source.vertex_begin(r)], k = position[v];
        if (k > begin && k + 1 < position[source.vertex_end(r)] && position[v + 1] != k) {
            const Point o = deduplicated[begin], q = deduplicated[k + 1];
            const FanTerm t = fan_term(p.x - o.x, p.y - o.y, q.x - p.x, q.y - p.y);
            f.sum = t.sum;
            f.magnitude = t.magnitude;
        }
        if (isnan(p.x) || isnan(p.y)) f.magnitude = NAN;
        return f;
    }
    __device__ RingFold operator()(uint64_t v) const { return at(ring_of_vertex(source, v), v); }
};

struct FoldOp {
    __device__ RingFold operator()(const RingFold& a, const RingFold& b) const {
        return {segments::merge(a.box, b.box), segments::higher_peak(a.peak, b.peak),
                a.sum + b.sum, a.magnitude + b.magnitude};
    }
};

// The fold of no vertex: a NaN box (merge keeps the other's), no peak and
// zero sums.
__device__ __forceinline__ RingFold empty_fold() {
    return {{NAN, NAN, NAN, NAN}, segments::no_peak(), 0.0, 0.0};
}

// The fold of the warp's 32 folds, on every lane.
__device__ RingFold warp_fold(RingFold f) {
    constexpr unsigned full = 0xffffffffu;
    for (int o = 16; o; o >>= 1) {
        const RingFold other{
            {__shfl_xor_sync(full, f.box.min_x, o), __shfl_xor_sync(full, f.box.min_y, o),
             __shfl_xor_sync(full, f.box.max_x, o), __shfl_xor_sync(full, f.box.max_y, o)},
            {__shfl_xor_sync(full, f.peak.y, o), __shfl_xor_sync(full, f.peak.x, o),
             uint64_t(__shfl_xor_sync(full, static_cast<unsigned long long>(f.peak.v), o))},
            __shfl_xor_sync(full, f.sum, o),
            __shfl_xor_sync(full, f.magnitude, o)};
        f = FoldOp{}(f, other);
    }
    return f;
}

// How a deduplicated ring p of n >= 4 points is oriented
// (contracts/region-union.md "Buffer curves"). S, twice its signed area (the
// shoelace sum, the ring closed from p[n - 1] to p[0]), is the sum of its
// fan triangles about p[0]: S = sum over k = 1 .. n - 2 of
// T_k = X_k dy_k - dx_k Y_k, (X_k, Y_k) = p[k] - p[0] and
// (dx_k, dy_k) = p[k + 1] - p[k] (fan_term). Each factor is one rounded
// difference, so a computed term lies within (4 u + 3 u^2) q_k + 1.01 eta
// of T_k, q_k = |X_k dy_k| + |dx_k Y_k| <= W (|dx_k| + |dy_k|), W the box's
// larger side (u = 2^-53, eta = 2^-1074): the error scales with W times the
// ring's length, as the contract's near-tie band does, not with the ring's
// distance from the origin.
// planar::counterclockwise orients the ring when its box's width times
// height is not finite or a stored vertex has a NaN ordinate. Else
// the fold proves the sign of S when |sum - S| <= E_f =
// 2 (n + 4) u magnitude + n 2^-1073: summing the n - 2 terms in any order
// adds gamma(n - 3) of their absolute sum, and the fold's magnitude, its
// rounded q_k summed, is at least (1 - (n - 1) u) (sum of q_k - n eta);
// with (n + 4) u <= 1/8 (n <= 2^49) the error is then within
// 1.4 (n + 1) u magnitude + 1.4 n eta. A counterclockwise proof also needs
// the sum beyond 2 E_s 2^2e, E_s the bound orientation_kernel states: then
// orientation_kernel answers counterclockwise too, so a ring one fold
// strategy proves and another leaves to orientation_kernel gets one
// orientation. A product can underflow in one sum and not the other (a
// square of side 2^-538 has magnitude 0 and P = 2), so
// P 2^2e <= 1.07 (magnitude + n eta) + 9 n eta 2^2e, and with 2^2e <= W^2
// the margin 18 u magnitude + 5 (m + 10)^2 u^2 magnitude + n 2^-1067 W^2
// falls short of 2 E_s 2^2e by at most 2^-15 n eta + eta (the n eta
// allowance, and the rounding of n 2^-1067 W^2 where it underflows). E_f
// exceeds the fold's error by at least 0.59 n eta >= 2.3 eta, which covers
// that. Else orientation_kernel decides.
enum class Orientation : uint8_t { kClockwise, kCounterclockwise, kTurn, kUnproven };

constexpr double kU = 0x1p-53;

// An upper bound on m + 10, m the most terms a lane of orientation_kernel
// adds for a ring of n points.
__device__ __forceinline__ double recount_depth(uint64_t n) { return double(n) * 0x1p-5 + 11.0; }

__device__ Orientation fold_orientation(const RingFold& fold, uint64_t n) {
    const double w = fold.box.max_x - fold.box.min_x, h = fold.box.max_y - fold.box.min_y;
    if (!isfinite(w * h) || isnan(fold.magnitude)) return Orientation::kTurn;
    if (n > (uint64_t(1) << 49)) return Orientation::kUnproven;
    const double m = double(n), side = fmax(w, h), depth = recount_depth(n);
    const double error = 2.0 * (m + 4.0) * kU * fold.magnitude + m * 0x1p-1073;
    const double summed = (18.0 * kU + 5.0 * depth * depth * kU * kU) * fold.magnitude +
                          m * 0x1p-1067 * side * side;
    if (fold.sum < -error) return Orientation::kClockwise;
    if (fold.sum > error + summed) return Orientation::kCounterclockwise;
    return Orientation::kUnproven;
}

// Ring r's piece: its stored vertices outside the whole tiles
// [ceil(vb / kTile), floor(ve / kTile)), or all of them when there are none;
// at(i) is its vertex i, i < n.
struct Piece {
    uint64_t vb, head, tail, n;
    __device__ Piece(const uint64_t* offsets, uint64_t r) : vb(offsets[r]) {
        const uint64_t ve = offsets[r + 1];
        const uint64_t tb = (vb + kTile - 1) / kTile, te = ve / kTile;
        head = tb < te ? tb * kTile : ve;
        tail = tb < te ? te * kTile : ve;
        n = (head - vb) + (ve - tail);
    }
    __device__ uint64_t at(uint64_t i) const {
        return vb + i < head ? vb + i : tail + (vb + i - head);
    }
};

// The fold of every ring's piece into folds[r], and of every whole tile t
// into tiles[t] when one ring holds all of it. Warp w < groups: a lane per
// ring of [32 w, 32 w + 32) whose piece has at most kThreadPiece vertices;
// warp groups + r: ring r's longer piece; warp groups + rings + t: tile t.
__global__ void piece_kernel(Source source, uint64_t rings, uint64_t tile_count,
                             const uint64_t* position, const Point* deduplicated,
                             RingFold* folds, RingFold* tiles) {
    const unsigned lane = threadIdx.x % 32;
    const uint64_t warps = segments::thread_count() / 32;
    const uint64_t groups = (rings + 31) / 32;
    const uint64_t* offsets = source.s.column.ring_coordinates;
    const FoldLeaf leaf{source, position, deduplicated};
    for (uint64_t w = segments::thread_index() / 32; w < groups + rings + tile_count;
         w += warps) {
        if (w < groups) {
            const uint64_t r = 32 * w + lane;
            if (r >= rings) continue;
            const Piece piece(offsets, r);
            if (piece.n > kThreadPiece) continue;
            RingFold f = empty_fold();
            for (uint64_t i = 0; i < piece.n; ++i) f = FoldOp{}(f, leaf.at(r, piece.at(i)));
            folds[r] = f;
            continue;
        }
        RingFold f = empty_fold();
        if (w < groups + rings) {
            const uint64_t r = w - groups;
            const Piece piece(offsets, r);
            if (piece.n <= kThreadPiece) continue;  // warp-uniform
            for (uint64_t i = lane; i < piece.n; i += 32) f = FoldOp{}(f, leaf.at(r, piece.at(i)));
            f = warp_fold(f);
            if (lane == 0) folds[r] = f;
        } else {
            const uint64_t t = w - groups - rings, b = t * kTile;
            const uint64_t r = last_at_most(offsets, rings, b);
            if (offsets[r] > b || offsets[r + 1] < b + kTile) continue;  // warp-uniform
            for (uint64_t v = b + lane; v < b + kTile; v += 32) f = FoldOp{}(f, leaf.at(r, v));
            f = warp_fold(f);
            if (lane == 0) tiles[t] = f;
        }
    }
}

// folds[r] of every ring holding a whole tile: its piece's fold, then its
// tiles' (a warp per ring).
__global__ void join_kernel(const uint64_t* offsets, uint64_t rings, const RingFold* tiles,
                            RingFold* folds) {
    const unsigned lane = threadIdx.x % 32;
    const uint64_t warps = segments::thread_count() / 32;
    for (uint64_t r = segments::thread_index() / 32; r < rings; r += warps) {
        const uint64_t tb = (offsets[r] + kTile - 1) / kTile, te = offsets[r + 1] / kTile;
        if (tb >= te) continue;  // warp-uniform
        RingFold f = lane == 0 ? folds[r] : empty_fold();
        for (uint64_t t = tb + lane; t < te; t += 32) f = FoldOp{}(f, tiles[t]);
        f = warp_fold(f);
        if (lane == 0) folds[r] = f;
    }
}

// piece_kernel, then join_kernel when the column has a tile.
int fold_by_tile(const Operand& source, const uint64_t* position, const Point* deduplicated,
                 RingFold* folds, Workspace& workspace) {
    const uint64_t rings = source.column.rings;
    const uint64_t tile_count = source.column.vertices / kTile;
    Scope scope(workspace);
    RingFold* tiles = tile_count ? scope.get<RingFold>(tile_count) : nullptr;
    piece_kernel<<<grid(32 * ((rings + 31) / 32 + rings + tile_count)), kThreads, 0,
                   workspace.stream>>>(
        Source{source}, rings, tile_count, position, deduplicated, folds, tiles);
    ++workspace.launches;
    if (tile_count) {
        join_kernel<<<grid(32 * rings), kThreads, 0, workspace.stream>>>(
            source.column.ring_coordinates, rings, tiles, folds);
        ++workspace.launches;
    }
    return int(cudaGetLastError());
}

// The segments of the fold at a width of 2^shift stored vertices, which
// cut each ring longer than the width at the multiples of the width past
// its first vertex: tail t, segment t < tails = (vertices - 1) / width, is
// the vertices from b = (t + 1) width to the earlier of b + width and the
// end of the ring holding b when it cuts that ring, else empty; segment
// tails + r is ring r, or its vertices before its first cut. Tails come
// first so that a long ring's blocks start first.
struct SegmentBounds {
    const uint64_t* offsets;
    uint64_t rings, tails;
    unsigned shift;
    __device__ bool cut(uint64_t r) const {
        return offsets[r + 1] - offsets[r] > uint64_t(1) << shift;
    }
    __device__ uint64_t begin(uint64_t s) const {
        return s < tails ? (s + 1) << shift : offsets[s - tails];
    }
    __device__ uint64_t end(uint64_t s) const {
        if (s >= tails) {
            const uint64_t r = s - tails;
            return cut(r) ? ((offsets[r] >> shift) + 1) << shift : offsets[r + 1];
        }
        const uint64_t b = (s + 1) << shift, r = last_at_most(offsets, rings, b);
        return offsets[r] < b && cut(r) ? min(offsets[r + 1], b + (uint64_t(1) << shift)) : b;
    }
};

struct SegmentBegin {
    SegmentBounds bounds;
    __device__ uint64_t operator()(uint64_t s) const { return bounds.begin(s); }
};

struct SegmentEnd {
    SegmentBounds bounds;
    __device__ uint64_t operator()(uint64_t s) const { return bounds.end(s); }
};

// Segment s's fold: tail t into tails[t] with the ring holding its vertex
// (t + 1) width in tail_rings[t], ring r's first segment into folds[r].
struct StoreSegment {
    SegmentBounds bounds;
    RingFold* folds;
    RingFold* tails;
    uint64_t* tail_rings;
    __device__ void operator()(int64_t s, const RingFold& f) const {
        const uint64_t t = uint64_t(s);
        if (t >= bounds.tails) {
            folds[t - bounds.tails] = f;
            return;
        }
        tails[t] = f;
        tail_rings[t] = last_at_most(bounds.offsets, bounds.rings, (t + 1) << bounds.shift);
    }
};

// folds[r] of every ring longer than the width 2^shift: its first
// segment's fold, then its tails' (a warp per ring, from its first tail);
// joins[r] counts ring r's joins when joins is set.
__global__ void join_tails_kernel(const uint64_t* offsets, unsigned shift, uint64_t tail_count,
                                  const RingFold* tails, const uint64_t* tail_rings,
                                  RingFold* folds, unsigned* joins) {
    const unsigned lane = threadIdx.x % 32;
    const uint64_t warps = segments::thread_count() / 32;
    for (uint64_t t = segments::thread_index() / 32; t < tail_count; t += warps) {
        const uint64_t r = tail_rings[t];
        if (offsets[r] >> shift != t || offsets[r + 1] - offsets[r] <= uint64_t(1) << shift)
            continue;  // warp-uniform
        if (joins && lane == 0) atomicAdd(&joins[r], 1u);
        const uint64_t end = (offsets[r + 1] - 1) >> shift;
        RingFold f = lane == 0 ? folds[r] : empty_fold();
        for (uint64_t i = t + lane; i < end; i += 32) f = FoldOp{}(f, tails[i]);
        f = warp_fold(f);
        if (lane == 0) folds[r] = f;
    }
}

// The segments of fold_by_cut at a width of 2^shift stored vertices, which
// cut each ring of more than `whole` stored vertices at the multiples of the
// width past its first vertex: segment r < rings is ring r, or its vertices
// before its first cut; segment rings + t is tail t < tails =
// (vertices - 1) / width, the vertices from b = (t + 1) width to the earlier
// of b + width and the end of the ring holding b when it cuts that ring,
// else none.
struct CutBounds {
    const uint64_t* offsets;
    uint64_t rings, tails, whole;
    unsigned shift;
    float density;
    // The ring tail t cuts, or rings when the tail holds no vertex. The ring
    // holding b is first sought where a column of equal rings holds it.
    __device__ uint64_t cut_ring(uint64_t t) const {
        const uint64_t b = (t + 1) << shift;
        uint64_t r = min(rings - 1, uint64_t(float(b) * density));
        if (offsets[r] > b || offsets[r + 1] <= b) r = last_at_most(offsets, rings, b);
        return offsets[r] < b && offsets[r + 1] - offsets[r] > whole ? r : rings;
    }
    // Segment s's vertices [begin, end) of ring `ring` and its fold's slot: s,
    // or rings + tails for a tail that holds no vertex.
    struct Segment {
        uint64_t begin, end, slot, ring;
    };
    __device__ Segment at(uint64_t s) const {
        if (s >= rings) {
            const uint64_t r = cut_ring(s - rings), b = (s - rings + 1) << shift;
            if (r == rings) return {0, 0, rings + tails, 0};
            return {b, min(offsets[r + 1], b + (uint64_t(1) << shift)), s, r};
        }
        const uint64_t b = offsets[s], e = offsets[s + 1];
        return {b, e - b > whole ? ((b >> shift) + 1) << shift : e, s, s};
    }
};

// cub::DeviceSegmentedReduce over CutBounds' functors repeats the ring/bounds
// lookup per vertex; this kernel resolves it once per block.
template <int Threads>
__global__ void __launch_bounds__(Threads)
    segment_kernel(FoldLeaf leaf, CutBounds bounds, uint64_t segments, RingFold* folds,
                   RingFold* tails) {
    using Reduce = cub::BlockReduce<RingFold, Threads>;
    __shared__ typename Reduce::TempStorage temp;
    __shared__ CutBounds::Segment shared;
    for (uint64_t s = blockIdx.x; s < segments; s += gridDim.x) {
        if (threadIdx.x == 0) shared = bounds.at(s);
        __syncthreads();
        const CutBounds::Segment segment = shared;
        if (segment.slot < bounds.rings + bounds.tails) {  // block-uniform
            // Only threads holding a vertex fold: FP64 throughput bounds a short
            // segment's block on GPUs of low FP64 rate.
            const uint64_t n = segment.end - segment.begin;
            uint64_t v = segment.begin + threadIdx.x;
            RingFold f = v < segment.end ? leaf.at(segment.ring, v) : empty_fold();
            for (v += Threads; v < segment.end; v += Threads)
                f = FoldOp{}(f, leaf.at(segment.ring, v));
            if (n) f = Reduce(temp).Reduce(f, FoldOp{}, int(min(n, uint64_t(Threads))));
            if (threadIdx.x == 0 && segment.slot < bounds.rings)
                folds[segment.slot] = f;
            else if (threadIdx.x == 0)
                tails[segment.slot - bounds.rings] = f;
        }
        __syncthreads();
    }
}

// Every fact but the orientation of a ring its fold does not decide
// (fold_orientation): that ring has `unproven` set until orientation_kernel
// decides it.
// The fold of a ring fold_by_cut cut is its first segment's joined with its
// tails' into folds[r] when Join (by the thread, or by its warp as
// kThreadTails states), counted as FactsHooks states.
template <bool Join>
__global__ void __launch_bounds__(kThreads, 4) facts_kernel(Source source, uint64_t rings, double offset,
                             const uint64_t* position, const Point* deduplicated,
                             RingFold* folds, Tails tails, RingFacts* facts, FactsHooks hooks) {
    const unsigned lane = threadIdx.x % 32;
    // A warp's lanes leave the loop together, so the warp joins any of their rings.
    for (uint64_t r = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         Join ? r - lane < rings : r < rings; r += uint64_t(gridDim.x) * blockDim.x) {
        const bool held = !Join || r < rings;
        const uint64_t vb = held ? source.vertex_begin(r) : 0, ve = held ? source.vertex_end(r) : 0;
        if constexpr (Join) {
            const bool cut = ve - vb > tails.whole;
            const uint64_t first = vb >> tails.shift, end = cut ? (ve - 1) >> tails.shift : first;
            unsigned many = __ballot_sync(~0u, end - first > kThreadTails);
            if (many) {
                // A warp's join of n tails takes about n / 32 + 5 fold steps, a lane's n.
                const unsigned n = end - first > kThreadTails ? unsigned(end - first) : 0;
                if (__reduce_add_sync(~0u, n ? (n + 31) / 32 + 5 : 0) >= __reduce_max_sync(~0u, n))
                    many = 0;
            }
            if (cut && !(many >> lane & 1)) {
                RingFold f = folds[r];
                for (uint64_t t = first; t < end; ++t) f = FoldOp{}(f, tails.folds[t]);
                folds[r] = f;
            }
            for (; many; many &= many - 1) {
                const unsigned l = __ffs(many) - 1;
                const uint64_t joined = __shfl_sync(~0u, r, l), b = __shfl_sync(~0u, first, l),
                               e = __shfl_sync(~0u, end, l);
                RingFold f = lane == 0 ? folds[joined] : empty_fold();
                for (uint64_t t = b + lane; t < e; t += 32) f = FoldOp{}(f, tails.folds[t]);
                f = warp_fold(f);
                if (lane == 0) folds[joined] = f;
                if (lane == 0 && hooks.warp_joins) atomicAdd(hooks.warp_joins, 1u);
                __syncwarp();
            }
            if (cut && hooks.joins) atomicAdd(&hooks.joins[r], 1u);
        }
        if (!held) continue;
        const RingFold fold = folds[r];
        RingFacts f{};
        f.begin = position[vb];
        f.n = position[ve] - f.begin;
        const Deduplicated ring{deduplicated + f.begin};
        f.closed = f.n >= 1 && planar::same(ring[0], ring[f.n - 1]);
        if (f.n >= 4) {
            switch (fold_orientation(fold, f.n)) {
                case Orientation::kCounterclockwise: f.ccw = 1; break;
                case Orientation::kTurn:
                    f.ccw = segments::counterclockwise_from(
                        ring, f.n,
                        segments::Peak{fold.peak.y, fold.peak.x, position[fold.peak.v + 1] - 1},
                        f.begin);
                    break;
                case Orientation::kUnproven: f.unproven = 1; break;
                case Orientation::kClockwise: break;
            }
        }
        const uint64_t stored = ve - vb;
        f.eroded = stored <= 4 ? curve::eroded(Stored{&source, vb}, stored, offset)
                               : curve::box_eroded(fold.box, offset);
        f.line_eroded = f.n <= 4 ? curve::eroded(ring, f.n, offset)
                                 : curve::box_eroded(fold.box, offset);
        facts[r] = f;
    }
}

// The orientation of every ring its fold left unproven, a warp per ring:
// the fan terms of fold_orientation recounted from differences scaled by
// 2^-e (2^e <= W < 2^(e + 1); two factors, neither subnormal), so every
// factor lies within 2 and no sum overflows, and only a factor or product
// below 2^-1022 loses bits, eta at most. Lane l adds the terms
// k = 1 + l, 33 + l, ..., at most m = ceil((n - 2) / 32) of them, with
// Neumaier's compensation; the lanes' sums meet in a butterfly of
// error-free sums whose errors join the compensation. For n <= 2^52 the
// sum plus its compensation lies within
// E_s = (8 u + 2 (m + 10)^2 u^2) P + n 2^-1070 of S 2^-2e, P the summed
// magnitudes: each term within (4 u + 3 u^2) q_k + 12 eta of its exact
// value, the compensation's roundings within (m + 10)^2 u^2 times the
// terms' absolute sum, and the final rounding within u times it.
// Counterclockwise iff the sum exceeds E_s, so S <= 0 is clockwise. The
// terms, their lanes and the butterfly do not depend on the fold, so every
// fold strategy and SM count gives the ring one orientation.
__global__ void __launch_bounds__(kThreads, 6) orientation_kernel(uint64_t rings, const RingFold* folds,
                                   const Point* deduplicated, RingFacts* facts) {
    constexpr unsigned full = 0xffffffffu;
    const unsigned lane = threadIdx.x % 32;
    const uint64_t warps = segments::thread_count() / 32;
    for (uint64_t r = segments::thread_index() / 32; r < rings; r += warps) {
        if (!facts[r].unproven) continue;  // warp-uniform
        const uint64_t n = facts[r].n;
        const Point* d = deduplicated + facts[r].begin;
        const segments::Box box = folds[r].box;
        const int e = ilogb(fmax(box.max_x - box.min_x, box.max_y - box.min_y));
        const double c1 = ldexp(1.0, -(e / 2)), c2 = ldexp(1.0, -(e - e / 2));
        const Point first = d[0];
        double sum = 0.0, compensation = 0.0, magnitude = 0.0;
        for (uint64_t k = 1 + lane; k + 1 < n; k += 32) {
            const Point p = d[k], q = d[k + 1];
            const FanTerm t = fan_term(((p.x - first.x) * c1) * c2, ((p.y - first.y) * c1) * c2,
                                       ((q.x - p.x) * c1) * c2, ((q.y - p.y) * c1) * c2);
            const double s = sum + t.sum;
            compensation += fabs(sum) >= fabs(t.sum) ? (sum - s) + t.sum : (t.sum - s) + sum;
            sum = s;
            magnitude += t.magnitude;
        }
        for (int o = 16; o; o >>= 1) {
            const double other = __shfl_xor_sync(full, sum, o);
            const double t = sum + other, back = t - sum;
            compensation = (compensation + __shfl_xor_sync(full, compensation, o)) +
                           ((sum - (t - back)) + (other - back));
            sum = t;
            magnitude += __shfl_xor_sync(full, magnitude, o);
        }
        const double depth = recount_depth(n);
        const double bound =
            (8.0 * kU + 2.0 * depth * depth * kU * kU) * magnitude + double(n) * 0x1p-1070;
        if (lane == 0) facts[r].ccw = sum + compensation > bound;
    }
}


// The curves of ring r in slots 2r and 2r + 1 (contracts/region-union.md,
// "Buffer curves"): a thread per ring, which reads its part's shell facts.
struct Chooser {
    Source source;
    double distance, tolerance;  // tolerance: the simplifier's r / 100
    const RingFacts* facts;
    const Point* deduplicated;
    Slot* slots;

    __device__ Slot circle(Point center, bool reverse) const {
        Slot slot{};
        slot.kind = kPoint;
        slot.center = center;
        slot.reverse = reverse;
        return slot;
    }

    __device__ Slot line(const RingFacts& f, bool reverse) const {
        Slot slot{};
        slot.kind = kLine;
        slot.in = f.begin;
        slot.n = f.n;
        slot.out = 2 * f.begin;
        slot.tolerance = tolerance;
        slot.reverse = reverse;
        return slot;
    }

    __device__ Slot ring(const RingFacts& f, int side, bool reverse, uint64_t out) const {
        Slot slot{};
        slot.kind = kRing;
        slot.in = f.begin;
        slot.n = f.n;
        slot.out = out;
        slot.side = int8_t(side);
        slot.tolerance = side * tolerance;
        slot.reverse = reverse;
        return slot;
    }

    // A polygon ring: `shell` its part's first; its curve's side and
    // direction leave the buffered material on its right.
    __device__ Slot polygon_ring(const RingFacts& f, const RingFacts& shell_facts,
                                 bool shell) const {
        Slot none{};
        if (distance < 0.0 && shell_facts.eroded) return none;
        if (distance <= 0.0 && shell_facts.n < 3) return none;
        if (!shell && distance > 0.0 && f.eroded) return none;
        const bool ccw = f.n >= 4 && f.ccw;
        if (f.n == 0 || (distance == 0.0 && f.n < 4)) return none;
        if (distance == 0.0) {
            Slot slot{};
            slot.kind = kCopy;
            slot.in = f.begin;
            slot.n = f.n;
            slot.reverse = shell == ccw;
            return slot;
        }
        if (f.n == 1) return circle(deduplicated[f.begin], !shell);
        if (f.n == 2) return line(f, !shell);
        const bool left = (distance > 0.0) == (shell != ccw);
        return ring(f, left ? curve::kLeft : curve::kRight, shell == ccw, 2 * f.begin);
    }

    __device__ void run(uint64_t r) const {
        Slot first{}, second{};
        const auto& column = source.s.column;
        const uint64_t part = source.s.region ? last_at_most(column.part_rings, column.parts, r) : r;
        const uint64_t row = source.row_of_part(part);
        if (source.state(row) == CUGEO_GEOMETRY_CUDA_NONEMPTY) {
            // Family codes 1 .. 6: Point, LineString, Polygon and their Multi forms.
            const uint8_t family = source.family(row);
            if (!source.s.region) {
                if (distance > 0.0) first = circle(source.vertex(r), false);
            } else if (family == 1 || family == 4) {
                if (distance > 0.0 && facts[r].n > 0)
                    first = circle(deduplicated[facts[r].begin], false);
            } else if (family == 2 || family == 5) {
                const RingFacts f = facts[r];
                if (distance > 0.0 && f.n == 1) {
                    first = circle(deduplicated[f.begin], false);
                } else if (distance > 0.0 && f.closed && f.n >= 4) {
                    if (!(f.ccw && f.line_eroded))
                        first = ring(f, curve::kLeft, false, 2 * f.begin);
                    if (!(!f.ccw && f.line_eroded))
                        second = ring(f, curve::kRight, true, 2 * f.begin + f.n);
                } else if (distance > 0.0 && f.n >= 2) {
                    first = line(f, false);
                }
            } else {
                const uint64_t shell = source.ring_begin(part);
                first = polygon_ring(facts[r], facts[shell], r == shell);
            }
        }
        slots[2 * r] = first;
        slots[2 * r + 1] = second;
    }
};

__global__ void choose_kernel(Chooser chooser, uint64_t rings) {
    for (uint64_t r = segments::thread_index(); r < rings; r += segments::thread_count())
        chooser.run(r);
}
}  // namespace

int mark_repeats(const Operand& source, uint64_t vertices, uint64_t* keep,
                 cudaStream_t stream, uint64_t* launches) {
    mark_kernel<<<grid(vertices + 1), kThreads, 0, stream>>>(Source{source}, vertices, keep);
    ++*launches;
    return int(cudaGetLastError());
}

int write_deduplicated(const Operand& source, uint64_t vertices,
                       const uint64_t* position, Point* deduplicated, cudaStream_t stream,
                       uint64_t* launches) {
    if (!vertices) return 0;
    deduplicate_kernel<<<grid(vertices), kThreads, 0, stream>>>(Source{source}, vertices,
                                                                position, deduplicated);
    ++*launches;
    return int(cudaGetLastError());
}

bool folds_by_tile(uint64_t rings, uint64_t vertices, uint64_t sms) {
    return (vertices > kLongMean * rings && kLongSms * rings <= sms) ||
           (rings >= kShortRingsPerSm * sms && vertices <= kShortMean * rings);
}

uint64_t segment_width(uint64_t vertices, uint64_t sms) {
    uint64_t width = kSegmentMin;
    while (2 * width * kSegmentsPerSm * sms <= vertices) width *= 2;
    return width;
}

uint64_t fold_width(uint64_t rings, uint64_t vertices, uint64_t sms) {
    const uint64_t width = segment_width(vertices, sms);
    return vertices >= width * std::min(sms, 2 * rings) ? width : 0;
}

int fold_by_segment(const Operand& source, const uint64_t* position, const Point* deduplicated,
                    RingFold* folds, uint64_t width, Workspace& workspace, SegmentHooks hooks) {
    const uint64_t rings = source.column.rings, vertices = source.column.vertices;
    const unsigned shift = width ? unsigned(__builtin_ctzll(width)) : 0;
    const uint64_t tail_count = width && vertices ? (vertices - 1) >> shift : 0;
    const uint64_t* offsets = source.column.ring_coordinates;
    const auto leaves = cuda::make_transform_iterator(cuda::counting_iterator<uint64_t>{0},
                                                      FoldLeaf{Source{source}, position,
                                                               deduplicated});
    const RingFold empty{{NAN, NAN, NAN, NAN}, segments::no_peak(), 0.0, 0.0};
    if (!tail_count)
        return segments::cub_call(workspace, [&](void* temp, size_t& bytes) {
            return cub::DeviceSegmentedReduce::Reduce(temp, bytes, leaves, folds, int64_t(rings),
                                                      offsets, offsets + 1, FoldOp{}, empty,
                                                      workspace.stream);
        });
    Scope scope(workspace);
    RingFold* tails = hooks.tails ? hooks.tails : scope.get<RingFold>(tail_count);
    uint64_t* tail_rings = scope.get<uint64_t>(tail_count);
    const SegmentBounds bounds{offsets, rings, tail_count, shift};
    const auto begins = cuda::make_transform_iterator(cuda::counting_iterator<uint64_t>{0},
                                                      SegmentBegin{bounds});
    const auto ends = cuda::make_transform_iterator(cuda::counting_iterator<uint64_t>{0},
                                                    SegmentEnd{bounds});
    const auto out =
        cuda::make_tabulate_output_iterator(StoreSegment{bounds, folds, tails, tail_rings});
    const int status = segments::cub_call(workspace, [&](void* temp, size_t& bytes) {
        return cub::DeviceSegmentedReduce::Reduce(temp, bytes, leaves, out,
                                                  int64_t(rings + tail_count), begins, ends,
                                                  FoldOp{}, empty, workspace.stream);
    });
    if (status != 0) return status;
    const int join_blocks = hooks.join_blocks ? int(hooks.join_blocks) : grid(32 * tail_count);
    join_tails_kernel<<<join_blocks, kThreads, 0, workspace.stream>>>(
        offsets, shift, tail_count, tails, tail_rings, folds, hooks.joins);
    ++workspace.launches;
    return int(cudaGetLastError());
}

int fold_by_cut(const Operand& source, const uint64_t* position, const Point* deduplicated,
                RingFold* folds, const Tails& tails, Workspace& workspace) {
    const uint64_t rings = source.column.rings, vertices = source.column.vertices;
    const uint64_t tail_count = vertices ? (vertices - 1) >> tails.shift : 0;
    const CutBounds bounds{source.column.ring_coordinates, rings, tail_count, tails.whole,
                           tails.shift, float(rings) / float(vertices)};
    const uint64_t segments = rings + tail_count;
    if (!segments) return 0;
    const int blocks = int(std::min<uint64_t>(segments, std::numeric_limits<int>::max()));
    segment_kernel<kSegmentThreads><<<blocks, kSegmentThreads, 0, workspace.stream>>>(
        FoldLeaf{Source{source}, position, deduplicated}, bounds, segments, folds, tails.folds);
    ++workspace.launches;
    return int(cudaGetLastError());
}

int fold_rings(const Operand& source, const uint64_t* position, const Point* deduplicated,
               RingFold* folds, Tails& tails, Scope& scope, Workspace& workspace) {
    tails = {};
    const uint64_t rings = source.column.rings;
    if (!rings) return 0;
    int device = 0, sms = 0;
    if (const auto status = cudaGetDevice(&device)) return int(status);
    if (const auto status = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device))
        return int(status);
    const uint64_t vertices = source.column.vertices;
    if (folds_by_tile(rings, vertices, uint64_t(sms)))
        return fold_by_tile(source, position, deduplicated, folds, workspace);
    if (const uint64_t width = fold_width(rings, vertices, uint64_t(sms)))
        return fold_by_segment(source, position, deduplicated, folds, width, workspace);
    const uint64_t width = segment_width(vertices, uint64_t(sms));
    if (vertices <= kCutWidths * width)
        return fold_by_segment(source, position, deduplicated, folds, 0, workspace);
    tails = {scope.get<RingFold>((vertices - 1) / width), kCutWidths * width,
             unsigned(__builtin_ctzll(width))};
    return fold_by_cut(source, position, deduplicated, folds, tails, workspace);
}

int ring_facts(const Operand& source, uint64_t rings, double distance,
               const uint64_t* position, const Point* deduplicated, RingFold* folds,
               const Tails& tails, RingFacts* facts, cudaStream_t stream, uint64_t* launches,
               FactsHooks hooks) {
    if (!rings) return 0;
    const int blocks = hooks.blocks ? int(hooks.blocks) : grid(rings);
    (tails.folds ? facts_kernel<true> : facts_kernel<false>)<<<blocks, kThreads, 0, stream>>>(
        Source{source}, rings, std::fabs(distance), position, deduplicated, folds, tails, facts,
        hooks);
    orientation_kernel<<<grid(32 * rings), kThreads, 0, stream>>>(rings, folds, deduplicated,
                                                                  facts);
    *launches += 2;
    return int(cudaGetLastError());
}

int choose_slots(const Operand& source, const Params& params, const RingFacts* facts,
                 const Point* deduplicated, Slot* slots, cudaStream_t stream,
                 uint64_t* launches) {
    const uint64_t rings = source.region ? source.column.rings : source.column.rows;
    if (!rings) return 0;
    const double tolerance = std::fabs(params.distance) / curve::kSimplifyDivisor;
    const Chooser chooser{Source{source}, params.distance, tolerance, facts, deduplicated, slots};
    choose_kernel<<<grid(rings), kThreads, 0, stream>>>(chooser, rings);
    ++*launches;
    return int(cudaGetLastError());
}

}  // namespace cugeo_geometry_cuda::buffer::detail
