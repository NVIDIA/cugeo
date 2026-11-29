// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the exact planar convex hull of points sorted by X, then Y, as its
// two monotone chains: the sort key of that order (order_key), a chain of a
// sorted range with repeats skipped (half_chain), the merge of the chains of
// two consecutive ranges (bridge) and the lowest vertex of a lower chain
// (lowest). The segmented pass that builds every hull from these
// (device/segments/convex_hulls.cu) serves the grouped Point hull and the
// CONVEX_HULL derivation.
// Does not own: the orientation predicate (region_region::orient_finite),
// the sorts, or the passes.
//
// A Points accessor maps a sorted position to its point, `double x(uint64_t
// position) const` and `double y(uint64_t position) const`, finite.
// Positions of equal XY are adjacent and the first of them represents the
// point (signed zeros are equal).
//
// The lower chain (Turn = +1) of a sorted set is its first point, its strict
// extreme points below the segment from the first to the last, and its last
// point, in sorted order: each interior vertex makes a strict left turn. The
// upper chain (Turn = -1) is the same above, each interior vertex a strict
// right turn. A set of one distinct point has the chains (p); otherwise
// both run from the first point to the last, and a collinear set's chains
// are those two points. Each chain is a unique function of the set, so
// Andrew's monotone chain, which builds it in one pass, and the merge of
// chains of parts give the same positions.

#include "region_region.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace cugeo_geometry_cuda::geometry::monotone_hull {

// The monotone binary64-to-uint64 map of the X-then-Y order, under which
// -0.0 and +0.0, equal as coordinates, share a key. The zero collapse is on
// the bit pattern because `if (value == 0.0) value = 0.0;` may be folded
// away. Coordinates are finite, so NaN never reaches the order.
__device__ __forceinline__ uint64_t order_key(double value) {
    uint64_t pattern = static_cast<uint64_t>(__double_as_longlong(value));
    if ((pattern << 1) == 0) pattern = 0;
    return (pattern & (UINT64_C(1) << 63)) ? ~pattern : (pattern | (UINT64_C(1) << 63));
}

template <class Points>
__device__ __forceinline__ bool same(const Points& p, uint64_t a, uint64_t b) {
    return p.x(a) == p.x(b) && p.y(a) == p.y(b);
}

// Whether a, b, c turn strictly the chain's way: left for Turn = +1, right
// for Turn = -1. Exact for every finite coordinate.
template <int Turn, class Points>
__device__ __forceinline__ bool turns(const Points& p, uint64_t a, uint64_t b, uint64_t c) {
    return Turn * region_region::orient_finite(p.x(a), p.y(a), p.x(b), p.y(b), p.x(c), p.y(c)) >
           0;
}

// Andrew's monotone chain of the sorted positions [begin, end) of a set
// whose first position is `first` (first <= begin < end): a position equal
// to the one before it, from `first` on, is a repeat and is skipped. Writes
// the chain's positions to chain[0, count) and returns count (0 when every
// position repeats); *distinct receives the number of points not skipped.
template <int Turn, class Points>
__device__ uint64_t half_chain(const Points& p, uint64_t first, uint64_t begin, uint64_t end,
                               uint64_t* chain, uint64_t* distinct) {
    uint64_t count = 0, kept = 0;
    for (uint64_t position = begin; position < end; ++position) {
        if (position > first && same(p, position - 1, position)) continue;
        ++kept;
        while (count >= 2 && !turns<Turn>(p, chain[count - 2], chain[count - 1], position))
            --count;
        chain[count++] = position;
    }
    *distinct = kept;
    return count;
}

// The vertex of the chain a[0, m), m > 0, that precedes q in the chain of
// a's points and q, q after every point of a: the last k with k == 0 or
// turns(a[k - 1], a[k], q). The k that pass form a prefix, so a binary
// search finds it.
template <int Turn, class Points>
__device__ uint64_t tangent(const Points& p, const uint64_t* a, uint64_t m, uint64_t q) {
    uint64_t low = 0, high = m - 1;
    while (low < high) {
        const uint64_t mid = high - (high - low) / 2;
        if (turns<Turn>(p, a[mid - 1], a[mid], q)) low = mid;
        else high = mid - 1;
    }
    return low;
}

// The first j in [low, high] where pred holds, pred false and then true
// over the range and true at high: every lane of a full warp calls this with
// the same arguments, and each round tests 32 evenly spaced j, one a lane.
template <class Pred>
__device__ uint64_t warp_first(uint64_t low, uint64_t high, unsigned lane, Pred pred) {
    constexpr unsigned full = 0xffffffffu;
    while (low < high) {
        const uint64_t span = high - low;
        const uint64_t j = low + span / 33 * (lane + 1) + span % 33 * (lane + 1) / 33;
        const unsigned holds = __ballot_sync(full, pred(j));
        const unsigned first = holds ? unsigned(__ffs(int(holds))) - 1 : 32;
        const uint64_t at_first = __shfl_sync(full, j, first & 31);
        const uint64_t before = __shfl_sync(full, j, (first + 31) & 31);
        if (first < 32) high = at_first;
        if (first > 0) low = before + 1;
    }
    return low;
}

// The chain of the points of two chains a[0, m) and b[0, r), every point of
// b after every point of a and none equal to one of a: a[0, *keep) followed
// by b[*skip, r). b[j] is in it exactly when j == r - 1 or a[t], b[j],
// b[j + 1] turn, t the tangent of b[j] on a; the j that are form a suffix,
// and a[0 .. t] of its first precede it. Every lane of a full warp calls
// this with the same arguments and all receive the cut: each lane runs
// O(log_33(r) log2(m) + log_33(m)) orientations in sequence.
template <int Turn, class Points>
__device__ void warp_bridge(const Points& p, const uint64_t* a, uint64_t m, const uint64_t* b,
                            uint64_t r, unsigned lane, uint64_t* keep, uint64_t* skip) {
    if (m == 0 || r == 0) {
        *keep = m;
        *skip = 0;
        return;
    }
    const uint64_t j = warp_first(0, r - 1, lane, [&](uint64_t j) {
        return j == r - 1 || turns<Turn>(p, a[tangent<Turn>(p, a, m, b[j])], b[j], b[j + 1]);
    });
    const uint64_t q = b[j];
    *keep = warp_first(0, m - 1, lane, [&](uint64_t k) {
               return k == m - 1 || !turns<Turn>(p, a[k], a[k + 1], q);
           }) + 1;
    *skip = j;
}

// Index in the lower chain lower[0, m), m > 0, of its lowest vertex (least
// Y, then least X): Y falls along the chain, then rises, so the first k
// whose successor is not below it.
template <class Points>
__device__ uint64_t lowest(const Points& p, const uint64_t* lower, uint64_t m) {
    uint64_t low = 0, high = m - 1;
    while (low < high) {
        const uint64_t mid = low + (high - low) / 2;
        if (p.y(lower[mid + 1]) >= p.y(lower[mid])) high = mid;
        else low = mid + 1;
    }
    return low;
}

// The hull of a set as a ring from its chains lower[0, lower) and
// upper[0, upper): clockwise from the lowest vertex, lower[low], down the
// lower chain to its first vertex, along the upper chain to its last and
// back along the lower chain. One distinct point is one vertex; two, or
// collinear points, the two ends, the lowest first; else the strict extreme
// points, closed on the lowest at slot vertices().
struct RingOrder {
    uint64_t low, lower, upper;
    __host__ __device__ uint64_t vertices() const { return lower == 1 ? 1 : lower + upper - 2; }
    // The slot of lower[i], and of upper[i] for 0 < i < upper - 1.
    __host__ __device__ uint64_t lower_slot(uint64_t i) const {
        return i <= low ? low - i : low + upper - 2 + lower - i;
    }
    __host__ __device__ uint64_t upper_slot(uint64_t i) const { return low + i; }
    // The chain vertex at slot j < vertices(): its index, and in *on_lower
    // which chain holds it.
    __host__ __device__ uint64_t at(uint64_t j, bool* on_lower) const {
        *on_lower = j <= low || j >= low + upper - 1;
        if (j <= low) return low - j;
        return *on_lower ? low + upper - 2 + lower - j : j - low;
    }
    // The chain vertex at counterclockwise position k < vertices() from the
    // first point in the sort order, lower[0]: the lower chain, then the
    // upper chain back from its last but one entry.
    __host__ __device__ uint64_t from_first(uint64_t k, bool* on_lower) const {
        *on_lower = k < lower;
        return *on_lower ? k : lower + upper - 2 - k;
    }
    // Writes the ring of the chains' entries to ring[0 .. vertices()], the
    // closing slot only for three or more vertices.
    __device__ void write(const uint64_t* lower_chain, const uint64_t* upper_chain,
                          uint64_t* ring) const {
        for (uint64_t i = 0; i < lower; ++i) ring[lower_slot(i)] = lower_chain[i];
        for (uint64_t i = 1; i + 1 < upper; ++i) ring[upper_slot(i)] = upper_chain[i];
        if (vertices() >= 3) ring[vertices()] = lower_chain[low];
    }
};

}  // namespace cugeo_geometry_cuda::geometry::monotone_hull
