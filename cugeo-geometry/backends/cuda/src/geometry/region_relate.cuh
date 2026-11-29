// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the exact arithmetic of the region containment predicates
// (Contains/Covers and their converses, region_relate_warp.cuh): the sign
// of a sum of two products of coordinate differences, and the symbolic
// probe point and its edge test for the crossing-number location.
// Does not own: traversal or the predicates themselves.
//
// A probe is a vertex `(x, y)` displaced by an infinitesimal amount: first
// by eps toward a second vertex `(tx, ty)`, then (side != 0) by eps^2 along
// the left (+1) or right (-1) normal of that motion. Every comparison and
// orientation below takes the sign the true displaced point has for all
// small enough eps, so the crossing-number location of a probe is the
// location of the open piece of segment (or of the open face beside it)
// that starts at the vertex. Each sign is exact: coordinate comparisons,
// region_region::orient and sum_of_products, whose fallback is an exact
// floating-point expansion (outside its exponent window, which in-band rows
// never leave, an absolute-error filter decides or the sign is unsupported).

#include "double_double.cuh"
#include "region_region.cuh"

#include <cstdint>

namespace cugeo_geometry_cuda::geometry::region_relate {

using region_region::OrientationSupport;

struct Sign {
    int sign;
    OrientationSupport support;
};

namespace detail {

namespace rr = region_region::detail;

static __device__ __noinline__ Sign sum_of_products_exact(double a1, double a2, double b1,
                                                          double b2, double c1, double c2,
                                                          double d1, double d2) {
    const auto [a, a_tail] = planar::two_diff(a1, a2);
    const auto [b, b_tail] = planar::two_diff(b1, b2);
    const auto [c, c_tail] = planar::two_diff(c1, c2);
    const auto [d, d_tail] = planar::two_diff(d1, d2);
    if (!rr::safe_product(a, b) || !rr::safe_product(a, b_tail) ||
        !rr::safe_product(a_tail, b) || !rr::safe_product(a_tail, b_tail) ||
        !rr::safe_product(c, d) || !rr::safe_product(c, d_tail) ||
        !rr::safe_product(c_tail, d) || !rr::safe_product(c_tail, d_tail)) {
        const double left = __dmul_rn(a, b), right = __dmul_rn(c, d);
        const int sign = rr::underflow_safe_sign(__dadd_rn(left, right), left, right);
        if (sign != 0) return {sign, OrientationSupport::supported};
        return {0, OrientationSupport::unsupported_numeric};
    }
    double expansion[32];
    double scratch[32];
    int length = 1;
    expansion[0] = 0.0;
    length = rr::add_product(length, expansion, scratch, a, b);
    length = rr::add_product(length, expansion, scratch, a, b_tail);
    length = rr::add_product(length, expansion, scratch, a_tail, b);
    length = rr::add_product(length, expansion, scratch, a_tail, b_tail);
    length = rr::add_product(length, expansion, scratch, c, d);
    length = rr::add_product(length, expansion, scratch, c, d_tail);
    length = rr::add_product(length, expansion, scratch, c_tail, d);
    length = rr::add_product(length, expansion, scratch, c_tail, d_tail);
    for (int index = length - 1; index >= 0; --index) {
        if (expansion[index] > 0.0) return {1, OrientationSupport::supported};
        if (expansion[index] < 0.0) return {-1, OrientationSupport::supported};
    }
    return {0, OrientationSupport::supported};
}

}  // namespace detail

// sign((a1 - a2) * (b1 - b2) + (c1 - c2) * (d1 - d2)). The filter is
// orient's: the same two products of rounded differences, under the same
// range guard.
__device__ __forceinline__ Sign sum_of_products(double a1, double a2, double b1, double b2,
                                                double c1, double c2, double d1, double d2) {
    const double a = a1 - a2, b = b1 - b2, c = c1 - c2, d = d1 - d2;
    const double left = a * b;
    const double right = c * d;
    if (region_region::detail::filter_applies(left, a, b, right, c, d)) {
        const double sum = left + right;
        const double bound = 3.3306690738754716e-16 * (fabs(left) + fabs(right));
        if (sum > bound) return {1, OrientationSupport::supported};
        if (sum < -bound) return {-1, OrientationSupport::supported};
    }
    return detail::sum_of_products_exact(a1, a2, b1, b2, c1, c2, d1, d2);
}

struct Probe {
    double x, y;
    double tx, ty;
    int side;
    bool moving;
};

__device__ __forceinline__ Probe at(double x, double y) { return {x, y, x, y, 0, false}; }

__device__ __forceinline__ Probe toward(double x, double y, double tx, double ty, int side) {
    return {x, y, tx, ty, side, true};
}

__device__ __forceinline__ int compare(double a, double b) { return (a > b) - (a < b); }

// sign(P.x - c): the motion's x, then the normal's x, -(ty - y).
__device__ __forceinline__ int compare_x(const Probe& p, double c) {
    if (p.x != c || !p.moving) return compare(p.x, c);
    if (p.tx != p.x) return compare(p.tx, p.x);
    return p.side * compare(p.y, p.ty);
}

// sign(P.y - c): the motion's y, then the normal's y, tx - x.
__device__ __forceinline__ int compare_y(const Probe& p, double c) {
    if (p.y != c || !p.moving) return compare(p.y, c);
    if (p.ty != p.y) return compare(p.ty, p.y);
    return p.side * compare(p.tx, p.x);
}

// orient(a, b, P) = orient(a, b, base) + eps cross(b - a, t - base)
//                 + eps^2 side dot(b - a, t - base).
__device__ __forceinline__ Sign orient(const Probe& p, double ax, double ay, double bx,
                                       double by) {
    const auto base = region_region::orient(ax, ay, bx, by, p.x, p.y);
    if (base.support != OrientationSupport::supported || base.sign || !p.moving)
        return {base.sign, base.support};
    const auto motion = sum_of_products(bx, ax, p.ty, p.y, by, ay, p.x, p.tx);
    if (motion.support != OrientationSupport::supported || motion.sign || !p.side)
        return motion;
    const auto normal = sum_of_products(bx, ax, p.tx, p.x, by, ay, p.ty, p.y);
    return {p.side * normal.sign, normal.support};
}

// P lies on segment (a, b).
__device__ __forceinline__ bool on_segment(const Probe& p, double ax, double ay, double bx,
                                           double by, OrientationSupport& support) {
    if (compare_x(p, fmin(ax, bx)) < 0 || compare_x(p, fmax(ax, bx)) > 0 ||
        compare_y(p, fmin(ay, by)) < 0 || compare_y(p, fmax(ay, by)) > 0)
        return false;
    const auto side = orient(p, ax, ay, bx, by);
    if (side.support != OrientationSupport::supported) support = side.support;
    return side.support == OrientationSupport::supported && side.sign == 0;
}

enum class Edge : uint8_t { none, toggle, boundary, refused };

// region_region::classify_ring's arithmetic for the directed edge (a, b),
// with the probe's symbolic signs.
__device__ __forceinline__ Edge edge(const Probe& p, double ax, double ay, double bx, double by) {
    const bool crosses_ray = (compare_y(p, ay) < 0) != (compare_y(p, by) < 0);
    const int west = compare_x(p, fmin(ax, bx));
    const int east = compare_x(p, fmax(ax, bx));
    const bool boundary_box = compare_y(p, fmin(ay, by)) >= 0 &&
                              compare_y(p, fmax(ay, by)) <= 0 && west >= 0 && east <= 0;
    if (!crosses_ray && !boundary_box) return Edge::none;
    if (crosses_ray && west < 0) return Edge::toggle;
    if (crosses_ray && east > 0) return Edge::none;
    const auto side = orient(p, ax, ay, bx, by);
    if (side.support != OrientationSupport::supported) return Edge::refused;
    if (boundary_box && side.sign == 0) return Edge::boundary;
    return crosses_ray && ((side.sign > 0) == (by > ay)) ? Edge::toggle : Edge::none;
}

}  // namespace cugeo_geometry_cuda::geometry::region_relate
