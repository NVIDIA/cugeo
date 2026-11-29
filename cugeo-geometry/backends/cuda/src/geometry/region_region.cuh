// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the exact orientation sign: for Region/Region (orient) a
// range-guarded floating filter (filtered_sign), the expansion and, outside
// its exponent window, an absolute-error filter, with an unsupported-numeric
// answer where neither decides; for every other caller (orient_finite,
// orient_finite_inline) an fma filter decided on exponents (finite_filter),
// then the integer predicate of unbounded_orientation.cuh over the whole
// finite range; and region-region
// predicates over RegionView rows: point-on-segment and segment contact,
// ring and row point location (binary64 reference probes or the ring rule,
// and the point/region rule for the Points of a mixed column), row bounds
// and profiles, and region Intersects.
// Does not own: the relate matrix (region_relate*.cuh), warp-cooperative
// variants (region_region_warp.cuh), the planar binary64 primitives
// (planar_numerics.cuh), or the error-free transformations
// (double_double.cuh).

#include "cugeo/geometry/cuda/device/ring_classification.cuh"
#include "double_double.cuh"
#include "region_view.cuh"
#include "unbounded_orientation.cuh"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

// Region Intersects tests exact segment contact, then family-aware
// point-in-polygon probes, over RegionView and uint64 topology offsets.
namespace cugeo_geometry_cuda::geometry::region_region {

enum class OrientationSupport : uint8_t { supported = 0, unsupported_numeric = 1 };

struct Orientation {
    int sign;
    OrientationSupport support;
};

namespace detail {

__device__ __forceinline__ int grow_expansion(int length,
                                               const double* expansion,
                                               double scalar,
                                               double* output) {
    double accumulator = scalar;
    int output_length = 0;
    for (int index = 0; index < length; ++index) {
        const auto [sum, roundoff] = planar::two_sum(accumulator, expansion[index]);
        if (roundoff != 0.0) output[output_length++] = roundoff;
        accumulator = sum;
    }
    if (accumulator != 0.0 || output_length == 0) output[output_length++] = accumulator;
    return output_length;
}

__device__ __forceinline__ int add_product(int length,
                                            double* expansion,
                                            double* scratch,
                                            double a,
                                            double b) {
    const auto [product, roundoff] = planar::two_product(a, b);
    const int scratch_length = grow_expansion(length, expansion, roundoff, scratch);
    return grow_expansion(scratch_length, scratch, product, expansion);
}

__device__ __forceinline__ bool safe_product(double left, double right) {
    if (!isfinite(left) || !isfinite(right)) return false;
    if (left == 0.0 || right == 0.0) return true;
    const int exponent = ilogb(fabs(left)) + ilogb(fabs(right));
    // The expansion path is exact only while product and residual arithmetic
    // avoid both overflow and the subnormal underflow tail. Extreme inputs are
    // reported as unsupported instead of accepting an approximate sign.
    return exponent >= -895 && exponent <= 895;
}

// Sign of the exact D = X +- Y from value = fl(left +- right), where left and
// right are the rounded products of rounded coordinate differences (X and Y
// their exact values), at any scale where the products stay finite: 0
// (undecided) unless |value| exceeds c * fl(|left| + |right|) + 2^-1073 with
// c = 3u + 64u^2 (u = 2^-53). A difference has relative error at most u; a
// product u more, or instead an absolute 2^-1075 when it rounds below
// DBL_MIN. So |(left +- right) - D| <= 3u / (1 - 6u) * (|left| + |right|) +
// 2^-1074 (1 + 4u), which the threshold, rounded down by its three
// operations, still exceeds after the rounding of value itself. Unlike the
// relative filters it holds where products are subnormal, so it decides
// there before the expansion's exponent window refuses. A NaN or infinite
// value or threshold never decides.
__device__ __forceinline__ int underflow_safe_sign(double value, double left, double right) {
    const double bound =
        __dadd_rn(__dmul_rn(0x1.8000000000010p-52, __dadd_rn(fabs(left), fabs(right))),
                  0x1p-1073);
    return int(value > bound) - int(value < -bound);
}

static __device__ __noinline__ Orientation orient_exact(double ax,
                                                        double ay,
                                                        double bx,
                                                        double by,
                                                        double cx,
                                                        double cy) {
    const auto [acx, acx_tail] = planar::two_diff(ax, cx);
    const auto [bcx, bcx_tail] = planar::two_diff(bx, cx);
    const auto [acy, acy_tail] = planar::two_diff(ay, cy);
    const auto [bcy, bcy_tail] = planar::two_diff(by, cy);

    if (!safe_product(acx, bcy) || !safe_product(acx, bcy_tail) ||
        !safe_product(acx_tail, bcy) || !safe_product(acx_tail, bcy_tail) ||
        !safe_product(acy, bcx) || !safe_product(acy, bcx_tail) ||
        !safe_product(acy_tail, bcx) || !safe_product(acy_tail, bcx_tail)) {
        const double left = __dmul_rn(acx, bcy), right = __dmul_rn(acy, bcx);
        const int sign = underflow_safe_sign(__dsub_rn(left, right), left, right);
        if (sign != 0) return {sign, OrientationSupport::supported};
        return {0, OrientationSupport::unsupported_numeric};
    }

    double expansion[32];
    double scratch[32];
    int length = 1;
    expansion[0] = 0.0;
    length = add_product(length, expansion, scratch, acx, bcy);
    length = add_product(length, expansion, scratch, acx, bcy_tail);
    length = add_product(length, expansion, scratch, acx_tail, bcy);
    length = add_product(length, expansion, scratch, acx_tail, bcy_tail);
    length = add_product(length, expansion, scratch, acy, -bcx);
    length = add_product(length, expansion, scratch, acy, -bcx_tail);
    length = add_product(length, expansion, scratch, acy_tail, -bcx);
    length = add_product(length, expansion, scratch, acy_tail, -bcx_tail);
    for (int index = length - 1; index >= 0; --index) {
        if (expansion[index] > 0.0) return {1, OrientationSupport::supported};
        if (expansion[index] < 0.0) return {-1, OrientationSupport::supported};
    }
    return {0, OrientationSupport::supported};
}

// Whether a floating filter over the products left = l0 * l1 and right =
// r0 * r1 may decide. Its bound is relative to the products, so it fails for
// a product that rounded into the subnormal range or to zero; an overflowed
// product makes the bound infinite and the filter declines unaided, though
// rounded_normally (unbounded_orientation.cuh) declines it too. Integer tests
// of the products' exponent fields only; a zero field also checks the factors.
__device__ __forceinline__ bool filter_applies(double left, double l0, double l1, double right,
                                               double r0, double r1) {
    return unbounded_detail::rounded_normally(left, l0, l1) &&
           unbounded_detail::rounded_normally(right, r0, r1);
}

}  // namespace detail

// orient's floating filter and exact-zero test: whether they decide, and
// then the sign.
__device__ __forceinline__ bool filtered_sign(double ax,
                                              double ay,
                                              double bx,
                                              double by,
                                              double cx,
                                              double cy,
                                              int& sign) {
    const double acx = ax - cx;
    const double bcx = bx - cx;
    const double acy = ay - cy;
    const double bcy = by - cy;
    const double left = acx * bcy;
    const double right = acy * bcx;
    // Shewchuk's bound holds while neither product overflowed nor rounded
    // into the subnormal range; otherwise an exact path decides.
    if (detail::filter_applies(left, acx, bcy, right, acy, bcx)) {
        const double determinant = left - right;
        const double error_bound = 3.3306690738754716e-16 * (fabs(left) + fabs(right));
        sign = int(determinant > error_bound) - int(determinant < -error_bound);
        if (sign != 0) return true;
    }
    // A zero factor in both products is an exact zero: a difference of finite
    // doubles rounds to zero only when they are equal (no flush to zero), so
    // the true product is zero too. That holds for c on a or on b (a shared
    // vertex) and for three points on one axis-parallel line; orient_exact
    // would say so too, at expansion cost. Infinite or NaN differences fall
    // through.
    if (isfinite(acx) && isfinite(acy) && isfinite(bcx) && isfinite(bcy) &&
        (acx == 0.0 || bcy == 0.0) && (acy == 0.0 || bcx == 0.0)) {
        sign = 0;
        return true;
    }
    return false;
}

// Exact sign of (ax - cx) * (by - cy) - (ay - cy) * (bx - cx), or
// unsupported_numeric where the expansion's exponent window ends
// (detail::safe_product) and detail::underflow_safe_sign cannot decide;
// never a wrong sign.
__device__ __forceinline__ Orientation orient(double ax,
                                                double ay,
                                                double bx,
                                                double by,
                                                double cx,
                                                double cy) {
    int sign = 0;
    if (filtered_sign(ax, ay, bx, by, cx, cy, sign)) return {sign, OrientationSupport::supported};
    return detail::orient_exact(ax, ay, bx, by, cx, cy);
}

// Whether o = fma(ex, sy, -b), b = ey * sx, over the rounded differences
// e = B - A and s = C - A, has the sign of the exact (B - A) x (C - A). The
// differences are exact or within u = 2^-53 relative, b within u relative
// plus 2^-1075 absolute, the fma one more rounding: |o - D| < 3u|o| + 5u|b|
// + 2^-1074 to first order, which 2^-50 |b| + 2^-1070 covers with margin.
// Decided on the biased exponents: o normal and finite with field Eo, b
// finite with field Eb <= Eo + 48. Then |o| >= 2^(Eo-1023) >= 2^-1022 and
// 2^-50 |b| < 2^(Eb-1072) <= |o| / 2, so |o| > 2^-50 |b| + 2^-1070. A NaN or
// infinite o or b decides nothing: an overflowed difference or product
// reaches o as an infinity or a NaN. Integer instructions only, which run at
// the full rate where binary64 runs at a fraction of it.
__device__ __forceinline__ bool certain(double o, double b) {
    const unsigned eo = (unsigned(__double2hiint(o)) & 0x7fffffffu) >> 20;
    const unsigned eb = (unsigned(__double2hiint(b)) & 0x7fffffffu) >> 20;
    return eo - 1u < 0x7feu && eb < 0x7ffu && eb <= eo + 48u;
}

// The first stage of orient_finite: whether the sign of (B - A) x (C - A),
// which is orient's determinant, is decided by the certain() filter or as an
// exact zero, and then that sign. A rounded difference of finite doubles is
// zero exactly when its operands are equal, so a zero factor in both
// products is an exact zero (C on A or B, or three points on one
// axis-parallel line). Callers that keep the integer tail out of a hot loop
// call this, then orient_finite_inline where it declines.
__device__ __forceinline__ bool finite_filter(double ax, double ay, double bx, double by,
                                              double cx, double cy, int& sign) {
    const double ex = bx - ax, ey = by - ay, sx = cx - ax, sy = cy - ay;
    const double b = ey * sx, o = __fma_rn(ex, sy, -b);
    if (certain(o, b)) {
        sign = (__double2hiint(o) >> 31) | 1;
        return true;
    }
    sign = 0;
    return (ex == 0. || sy == 0.) && (ey == 0. || sx == 0.);
}

// The exact sign of orient's determinant for finite inputs (a precondition)
// over the whole binary64 range, never refused: finite_filter, then the
// integer predicate of unbounded_orientation.cuh. Every Point/Region
// location, DWithin membership and planar::orientation_index decides with it;
// orient keeps its filter, the expansion and its refusal for the
// Region/Region relations. orient_finite keeps the integer tail out of line;
// orient_finite_inline holds it in registers for kernels that admit no local
// memory.
__device__ __forceinline__ int orient_finite(double ax, double ay, double bx, double by,
                                             double cx, double cy) {
    int sign = 0;
    if (finite_filter(ax, ay, bx, by, cx, cy, sign)) return sign;
    return orient_unbounded(ax, ay, bx, by, cx, cy);
}

__device__ __forceinline__ int orient_finite_inline(double ax, double ay, double bx, double by,
                                                    double cx, double cy) {
    int sign = 0;
    if (finite_filter(ax, ay, bx, by, cx, cy, sign)) return sign;
    return orient_unbounded_inline(ax, ay, bx, by, cx, cy);
}

__device__ __forceinline__ bool point_on_segment(double px,
                                                  double py,
                                                  double ax,
                                                  double ay,
                                                  double bx,
                                                  double by,
                                                  OrientationSupport& support) {
    const auto side = orient(ax, ay, bx, by, px, py);
    support = side.support;
    return side.support == OrientationSupport::supported && side.sign == 0 &&
           px >= fmin(ax, bx) && px <= fmax(ax, bx) && py >= fmin(ay, by) &&
           py <= fmax(ay, by);
}

__device__ __forceinline__ bool segments_intersect_or_touch(double ax,
                                                             double ay,
                                                             double bx,
                                                             double by,
                                                             double cx,
                                                             double cy,
                                                             double dx,
                                                             double dy,
                                                             OrientationSupport& support) {
    if (fmax(ax, bx) < fmin(cx, dx) || fmax(cx, dx) < fmin(ax, bx) ||
        fmax(ay, by) < fmin(cy, dy) || fmax(cy, dy) < fmin(ay, by)) {
        support = OrientationSupport::supported;
        return false;
    }
    const auto o1 = orient(ax, ay, bx, by, cx, cy);
    const auto o2 = orient(ax, ay, bx, by, dx, dy);
    const auto o3 = orient(cx, cy, dx, dy, ax, ay);
    const auto o4 = orient(cx, cy, dx, dy, bx, by);
    if (o1.support != OrientationSupport::supported ||
        o2.support != OrientationSupport::supported ||
        o3.support != OrientationSupport::supported ||
        o4.support != OrientationSupport::supported) {
        support = OrientationSupport::unsupported_numeric;
        return false;
    }
    support = OrientationSupport::supported;
    if (o1.sign * o2.sign < 0 && o3.sign * o4.sign < 0) return true;
    OrientationSupport ignored = OrientationSupport::supported;
    return (o1.sign == 0 && point_on_segment(cx, cy, ax, ay, bx, by, ignored)) ||
           (o2.sign == 0 && point_on_segment(dx, dy, ax, ay, bx, by, ignored)) ||
           (o3.sign == 0 && point_on_segment(ax, ay, cx, cy, dx, dy, ignored)) ||
           (o4.sign == 0 && point_on_segment(bx, by, cx, cy, dx, dy, ignored));
}

using PointLocation = cugeo::geometry::cuda::device::PointLocation;

__device__ __forceinline__ bool is_areal(uint8_t family) {
    return family == 3 || family == 6;
}

__device__ __forceinline__ bool point_sequence(uint8_t family, uint64_t size) {
    return family == 1 || ((family == 2 || family == 5) && size == 1);
}

// Segments and probe vertices of one coordinate sequence. A Point or
// singleton linear component of a mixed region-layout column is one
// degenerate segment (v, v), on which segments_intersect_or_touch reduces to
// point-on-segment and point equality, and its vertex is its only probe.
// Every other sequence has the segments (v - 1, v) and probes every vertex
// but the last (a ring's closing vertex, or a LineString's end, which some
// segment already reaches).
__device__ __forceinline__ uint64_t first_segment_end(uint64_t begin, bool point) {
    return point ? begin : begin + 1;
}
__device__ __forceinline__ uint64_t segment_start(uint64_t begin, uint64_t vertex) {
    return vertex > begin ? vertex - 1 : vertex;
}
__device__ __forceinline__ bool probed(uint64_t vertex, uint64_t end, bool point) {
    return point ? vertex < end : vertex + 1 < end;
}

// Location against one ring: boundary, else eastward-ray interior by parity
// or (Winding) nonzero winding. The default uses adaptive orientation and may
// report unsupported_numeric; Finite uses orient_finite_inline, which decides
// every finite ring and point without local memory. Binary64Probes requires a closed finite-XY ring
// and parity: GDAL LinearRing's separately rounded boundary/crossing arithmetic,
// including overflow for finite probes and computed infinite probes.
template <bool Winding = false, bool Binary64Probes = false, bool Finite = false>
__device__ __forceinline__ PointLocation classify_ring(const RegionView& regions,
                                                        uint64_t ring,
                                                        double px,
                                                        double py,
                                                        OrientationSupport& support) {
    const auto begin = regions.ring_coordinates[ring];
    const auto end = regions.ring_coordinates[ring + 1];
    if constexpr (Binary64Probes) {
        static_assert(!Winding, "binary64 probes require parity");
        support = OrientationSupport::supported;
        return cugeo::geometry::cuda::device::classify_ring_binary64(end - begin,
            [&](uint64_t v) { return make_double2(xy(regions, begin + v, 0),
                                                 xy(regions, begin + v, 1)); }, px, py);
    } else {
        int winding = 0;
        if (begin >= end) return PointLocation::outside;
        double ax = xy(regions, end - 1, 0);
        double ay = xy(regions, end - 1, 1);
        double bx = 0.0;
        double by = 0.0;
        for (uint64_t current = begin; current < end; ax = bx, ay = by, ++current) {
            bx = xy(regions, current, 0);
            by = xy(regions, current, 1);
            if constexpr (Winding) {
                if (ax == bx && ay == by && isfinite(ax) && isfinite(ay)) continue;
            }
            const bool crosses_ray = (ay > py) != (by > py);
            const bool boundary_box = py >= fmin(ay, by) && py <= fmax(ay, by) &&
                                      px >= fmin(ax, bx) && px <= fmax(ax, bx);
            if (!crosses_ray && !boundary_box) continue;
            if (crosses_ray && px < fmin(ax, bx)) {
                winding += by > ay ? 1 : -1;
                continue;
            }
            if (crosses_ray && px > fmax(ax, bx)) continue;
            Orientation side{0, OrientationSupport::supported};
            if constexpr (Finite) side.sign = orient_finite_inline(ax, ay, bx, by, px, py);
            else side = orient(ax, ay, bx, by, px, py);
            if (side.support != OrientationSupport::supported) {
                support = side.support;
                return PointLocation::outside;
            }
            if (boundary_box && side.sign == 0) return PointLocation::boundary;
            if (crosses_ray && ((side.sign > 0) == (by > ay))) winding += by > ay ? 1 : -1;
        }
        return (Winding ? winding != 0 : (winding & 1) != 0) ? PointLocation::interior
                                                             : PointLocation::outside;
    }
}

// The ring rule: a part's interior is its shell's interior less its holes'
// interiors, each ring even-odd on its own, so a hole subtracts only inside
// its shell. Any ring's edge is boundary, and the first part whose boundary
// or interior holds the point decides. On a valid row this is the even-odd
// parity of the part's rings. ShellFirst skips holes outside the shell and
// stops at the first containing hole, preserving part order. Finite is classify_ring's.
template <bool Finite = false, bool ShellFirst = false>
__device__ __forceinline__ PointLocation classify_row(const RegionView& regions,
                                                       uint64_t row,
                                                       double px,
                                                       double py,
                                                       OrientationSupport& support) {
    for (uint64_t part = regions.row_parts[regions.operand_rows.offset(row, false)]; part < regions.row_parts[regions.operand_rows.offset(row, true)];
         ++part) {
        const auto shell = regions.part_rings[part];
        bool inside = false;
        for (uint64_t ring = shell; ring < regions.part_rings[part + 1]; ++ring) {
            const auto location = classify_ring<false, false, Finite>(regions, ring, px, py, support);
            if (support != OrientationSupport::supported) return PointLocation::outside;
            if (location == PointLocation::boundary) return location;
            if (location == PointLocation::interior) inside = ring == shell;
            if constexpr (ShellFirst) {
                if ((ring == shell && location == PointLocation::outside) ||
                    (ring != shell && location == PointLocation::interior)) break;
            }
        }
        if (inside) return PointLocation::interior;
    }
    return PointLocation::outside;
}

// The point/region rule (contracts/validity.md) for a Point of a mixed
// region-layout column against areal row `row`, with exact orientation: each
// ring by its nonzero winding number; a part whose shell leaves the point
// outside, or one of whose holes holds it, is skipped, rings after that
// unread; any edge of a ring read before that is boundary; the first part not
// skipped decides. On a valid row this is classify_row's answer.
__device__ __forceinline__ PointLocation locate_point(const RegionView& regions,
                                                       uint64_t row,
                                                       double px,
                                                       double py,
                                                       OrientationSupport& support) {
    for (uint64_t part = regions.row_parts[regions.operand_rows.offset(row, false)]; part < regions.row_parts[regions.operand_rows.offset(row, true)];
         ++part) {
        const auto shell = regions.part_rings[part];
        const auto end = regions.part_rings[part + 1];
        bool skipped = shell == end;
        for (uint64_t ring = shell; ring < end && !skipped; ++ring) {
            const auto location = classify_ring<true>(regions, ring, px, py, support);
            if (support != OrientationSupport::supported) return PointLocation::outside;
            if (location == PointLocation::boundary) return location;
            skipped = (location == PointLocation::interior) != (ring == shell);
        }
        if (!skipped) return PointLocation::interior;
    }
    return PointLocation::outside;
}

// Conservative bounding-box pruning for the pairwise traversal below.
//
// A rejection may only discard work that provably cannot contribute a contact:
//   * `fmin`/`fmax` over doubles are exact, so a box accumulated with them
//     encloses its vertices with no rounding slack to compensate for. No
//     outward widening is required, and none is applied.
//   * Every separation test is strict (`<`). Boxes that touch along an edge or
//     at a single corner are therefore never separated, so shared-edge and
//     shared-vertex contacts still reach the exact predicates.
//   * The containment probes are pruned against the whole *row* box, not
//     against boundary segments, so a ring lying entirely inside another row
//     is never rejected. Hole subtraction stays inside `classify_row`.
//
// Pruning is additionally gated on a coordinate magnitude band. `orient` falls
// back to `detail::orient_exact`, which declines inputs `detail::safe_product`
// considers out of envelope; skipping work could therefore turn an
// `unsupported_numeric` report into a plain `false`. Inside the band that
// cannot happen (see `prunable_coordinate`), and outside it the original
// unpruned traversal runs unchanged.
struct Bounds {
    double xmin;
    double ymin;
    double xmax;
    double ymax;
};

__device__ __forceinline__ Bounds empty_bounds() {
    return {INFINITY, INFINITY, -INFINITY, -INFINITY};
}

__device__ __forceinline__ Bounds extend(Bounds bounds, double x, double y) {
    return {fmin(bounds.xmin, x), fmin(bounds.ymin, y), fmax(bounds.xmax, x),
            fmax(bounds.ymax, y)};
}

__device__ __forceinline__ bool occupied(const Bounds& bounds) {
    return bounds.xmin <= bounds.xmax && bounds.ymin <= bounds.ymax;
}

// Strict on every axis: touching boxes are not separated. An unoccupied box
// holds no vertices and therefore no segment and no interior.
__device__ __forceinline__ bool separated(const Bounds& a, const Bounds& b) {
    if (!occupied(a) || !occupied(b)) return true;
    return a.xmax < b.xmin || b.xmax < a.xmin || a.ymax < b.ymin || b.ymax < a.ymin;
}

// Non-strict: a point on the box boundary is retained.
__device__ __forceinline__ bool outside_bounds(const Bounds& bounds, double x, double y) {
    if (!occupied(bounds)) return true;
    return x < bounds.xmin || x > bounds.xmax || y < bounds.ymin || y > bounds.ymax;
}

// `detail::safe_product` accepts ilogb(u) + ilogb(v) in [-895, 895]. With every
// coordinate zero or inside this band, each coordinate is an integer multiple
// of 2^(-380 - 52); differences and their two_diff tails are exact multiples of
// that same unit, so a nonzero factor has ilogb >= -432, while no factor
// exceeds 2 * 2^400 and so has ilogb <= 401. Every product the expansion forms
// therefore lands in [-864, 802] and is accepted; the filter's two products
// lie in the same range, so its range guard always passes. NaN and infinity
// fail both comparisons and disable pruning, which keeps their
// `unsupported_numeric` reports intact.
__device__ __forceinline__ bool prunable_coordinate(double value) {
    if (value == 0.0) return true;
    const double magnitude = fabs(value);
    return magnitude >= 0x1p-380 && magnitude <= 0x1p400;
}

__device__ __forceinline__ Bounds ring_bounds(const RegionView& regions, uint64_t ring) {
    auto bounds = empty_bounds();
    const auto end = regions.ring_coordinates[ring + 1];
    for (uint64_t vertex = regions.ring_coordinates[ring]; vertex < end; ++vertex)
        bounds = extend(bounds, xy(regions, vertex, 0), xy(regions, vertex, 1));
    return bounds;
}

struct RowProfile {
    Bounds bounds;
    bool prunable;
};

// Bounds are only meaningful when `prunable` holds; the scan stops at the first
// out-of-band coordinate because the caller then prunes nothing.
__device__ __forceinline__ RowProfile row_profile(const RegionView& regions, uint64_t row) {
    RowProfile profile{empty_bounds(), true};
    for (uint64_t part = regions.row_parts[regions.operand_rows.offset(row, false)]; part < regions.row_parts[regions.operand_rows.offset(row, true)];
         ++part) {
        for (uint64_t ring = regions.part_rings[part];
             ring < regions.part_rings[part + 1]; ++ring) {
            const auto end = regions.ring_coordinates[ring + 1];
            for (uint64_t vertex = regions.ring_coordinates[ring]; vertex < end;
                 ++vertex) {
                const double x = xy(regions, vertex, 0);
                const double y = xy(regions, vertex, 1);
                if (!prunable_coordinate(x) || !prunable_coordinate(y)) {
                    profile.prunable = false;
                    return profile;
                }
                profile.bounds = extend(profile.bounds, x, y);
            }
        }
    }
    return profile;
}

// Whether a Point of row `point_row` (GeometryColumn::points: the first
// vertex of each of its sequences) is not outside areal row `areal_row` by
// locate_point. An EMPTY row meets nothing.
__device__ __forceinline__ bool point_meets(const RegionView& point,
                                             uint64_t point_row,
                                             const RegionView& areal,
                                             uint64_t areal_row,
                                             OrientationSupport& support) {
    const auto last = point.part_rings[point.row_parts[point.operand_rows.offset(point_row, true)]];
    for (uint64_t ring = point.part_rings[point.row_parts[point.operand_rows.offset(point_row, false)]];
         ring < last; ++ring) {
        const auto begin = point.ring_coordinates[ring];
        if (begin == point.ring_coordinates[ring + 1]) continue;
        if (locate_point(areal, areal_row, xy(point, begin, 0), xy(point, begin, 1), support) !=
            PointLocation::outside)
            return true;
        if (support != OrientationSupport::supported) return false;
    }
    return false;
}

__device__ __forceinline__ bool intersects(const RegionView& left,
                                            uint64_t left_row,
                                            const RegionView& right,
                                            uint64_t right_row,
                                            OrientationSupport& support) {
    const auto left_slot = left.operand_rows.slot(left_row);
    const auto right_slot = right.operand_rows.slot(right_row);
    const bool left_areal = is_areal(left.families[left_slot]);
    const bool right_areal = is_areal(right.families[right_slot]);
    const auto left_profile = row_profile(left, left_row);
    const auto right_profile = row_profile(right, right_row);
    // All or nothing per row pair. A row carrying an out-of-band coordinate
    // replays the unpruned traversal so its numeric refusals survive.
    const bool prune = left_profile.prunable && right_profile.prunable;
    if (prune && separated(left_profile.bounds, right_profile.bounds)) return false;
    // Points take the ring rule against an areal row that is not imaged, and
    // the region rule of the traversal below against any other row.
    if (left.points(left_slot) && right_areal && !right.imaged(right_slot))
        return point_meets(left, left_row, right, right_row, support);
    if (right.points(right_slot) && left_areal && !left.imaged(left_slot))
        return point_meets(right, right_row, left, left_row, support);

    for (uint64_t left_part = left.row_parts[left.operand_rows.offset(left_row, false)];
         left_part < left.row_parts[left.operand_rows.offset(left_row, true)]; ++left_part) {
        for (uint64_t left_ring = left.part_rings[left_part];
             left_ring < left.part_rings[left_part + 1]; ++left_ring) {
            if (prune && separated(ring_bounds(left, left_ring), right_profile.bounds))
                continue;
            const auto left_begin = left.ring_coordinates[left_ring];
            const auto left_end = left.ring_coordinates[left_ring + 1];
            for (uint64_t left_vertex = first_segment_end(left_begin, point_sequence(left.families[left_slot], left_end - left_begin));
                 left_vertex < left_end; ++left_vertex) {
                const auto left_start = segment_start(left_begin, left_vertex);
                const double ax = xy(left, left_start, 0);
                const double ay = xy(left, left_start, 1);
                const double bx = xy(left, left_vertex, 0);
                const double by = xy(left, left_vertex, 1);
                if (prune) {
                    const Bounds segment{fmin(ax, bx), fmin(ay, by), fmax(ax, bx),
                                         fmax(ay, by)};
                    if (separated(segment, right_profile.bounds)) continue;
                }
                for (uint64_t right_part = right.row_parts[right.operand_rows.offset(right_row, false)];
                     right_part < right.row_parts[right.operand_rows.offset(right_row, true)]; ++right_part) {
                    for (uint64_t right_ring = right.part_rings[right_part];
                         right_ring < right.part_rings[right_part + 1]; ++right_ring) {
                        const auto right_begin = right.ring_coordinates[right_ring];
                        const auto right_end = right.ring_coordinates[right_ring + 1];
                        for (uint64_t right_vertex =
                                 first_segment_end(right_begin, point_sequence(right.families[right_slot], right_end - right_begin));
                             right_vertex < right_end; ++right_vertex) {
                            const auto right_start = segment_start(right_begin, right_vertex);
                            if (segments_intersect_or_touch(
                                    ax, ay, bx, by,
                                    xy(right, right_start, 0),
                                    xy(right, right_start, 1),
                                    xy(right, right_vertex, 0),
                                    xy(right, right_vertex, 1), support)) {
                                return true;
                            }
                            if (support != OrientationSupport::supported) return false;
                        }
                    }
                }
            }
        }
    }

    if (right_areal) {
        for (uint64_t part = left.row_parts[left.operand_rows.offset(left_row, false)];
             part < left.row_parts[left.operand_rows.offset(left_row, true)]; ++part) {
            for (uint64_t ring = left.part_rings[part];
                 ring < left.part_rings[part + 1]; ++ring) {
                if (prune && separated(ring_bounds(left, ring), right_profile.bounds))
                    continue;
                const auto begin = left.ring_coordinates[ring];
                const auto end = left.ring_coordinates[ring + 1];
                for (uint64_t vertex = begin; probed(vertex, end, point_sequence(left.families[left_slot], end - begin)); ++vertex) {
                    const double px = xy(left, vertex, 0);
                    const double py = xy(left, vertex, 1);
                    // A point outside the row box is outside every ring of that
                    // row, boundary included.
                    if (prune && outside_bounds(right_profile.bounds, px, py)) continue;
                    if (classify_row(right, right_row, px, py, support) !=
                        PointLocation::outside) {
                        return true;
                    }
                    if (support != OrientationSupport::supported) return false;
                }
            }
        }
    }

    if (left_areal) {
        // Deliberately recomputed rather than held across the traversal above:
        // keeping a second box live pushes this kernel past the register count
        // that fits four 128-thread blocks per SM.
        const auto left_bounds = row_profile(left, left_row).bounds;
        for (uint64_t part = right.row_parts[right.operand_rows.offset(right_row, false)];
             part < right.row_parts[right.operand_rows.offset(right_row, true)]; ++part) {
            for (uint64_t ring = right.part_rings[part];
                 ring < right.part_rings[part + 1]; ++ring) {
                if (prune && separated(ring_bounds(right, ring), left_bounds))
                    continue;
                const auto begin = right.ring_coordinates[ring];
                const auto end = right.ring_coordinates[ring + 1];
                for (uint64_t vertex = begin; probed(vertex, end, point_sequence(right.families[right_slot], end - begin)); ++vertex) {
                    const double px = xy(right, vertex, 0);
                    const double py = xy(right, vertex, 1);
                    if (prune && outside_bounds(left_bounds, px, py)) continue;
                    if (classify_row(left, left_row, px, py, support) !=
                        PointLocation::outside) {
                        return true;
                    }
                    if (support != OrientationSupport::supported) return false;
                }
            }
        }
    }
    return false;
}

}  // namespace cugeo_geometry_cuda::geometry::region_region
