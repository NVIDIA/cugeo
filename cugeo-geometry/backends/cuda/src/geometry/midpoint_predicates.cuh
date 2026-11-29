// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: exact signs at the midpoint m = (a + b) / 2 of a segment, without
// rounding m: the sign of p.y - m.y, and the side of m relative to a line
// p -> q, 2 orient(p, q, m) = orient(p, q, a) + orient(p, q, b). A double
// filter decides most cases (only while its products rounded normally); the
// rest use Shewchuk expansions. Outward intervals enclose the exact midpoint
// over the finite binary64 range; non-finite operands leave the interval unbounded.
// Does not own: the expansion arithmetic (region_region.cuh) or what a
// caller concludes from the signs (the region union depth probes).

#include "double_double.cuh"
#include "region_region.cuh"

#include <cmath>

namespace cugeo_geometry_cuda::geometry::midpoint {

namespace rr = cugeo_geometry_cuda::geometry::region_region::detail;

struct Interval {
    double lower, upper;
};

__device__ __forceinline__ Interval enclosure(double a, double b) {
    if (!isfinite(a) || !isfinite(b)) return {-INFINITY, INFINITY};
    // Halving before adding avoids overflow; directed rounding also encloses
    // half a subnormal when it is not representable in binary64.
    return {__dadd_rd(__dmul_rd(a, 0.5), __dmul_rd(b, 0.5)),
            __dadd_ru(__dmul_ru(a, 0.5), __dmul_ru(b, 0.5))};
}

__device__ __forceinline__ int expansion_sign(const double* e, int n) {
    for (int i = n - 1; i >= 0; --i) {
        if (e[i] > 0.0) return 1;
        if (e[i] < 0.0) return -1;
    }
    return 0;
}

// sign(p_y - (a_y + b_y) / 2).
__device__ __forceinline__ int compare_y(double py, double ay, double by) {
    if (py > fmax(ay, by)) return 1;
    if (py < fmin(ay, by)) return -1;
    const auto [sum, error] = planar::two_sum(ay, by);
    double e[3], t[3];
    e[0] = -error;
    int n = rr::grow_expansion(1, e, -sum, t);
    n = rr::grow_expansion(n, t, 2.0 * py, e);
    return expansion_sign(e, n);
}

// Exact sign of orient(p, q, a) + orient(p, q, b); `supported` is false when
// a product would leave the exact range of binary64. The region union relies
// on that refusal: it sends the pair to its snap-rounding noder, whose
// arithmetic, unlike the floating noder's, holds at any finite scale.
static __device__ __noinline__ int orient_sum_exact(double px, double py, double qx, double qy,
                                                    double ax, double ay, double bx, double by,
                                                    bool& supported) {
    const auto [dx, dx_tail] = planar::two_diff(qx, px);
    const auto [dy, dy_tail] = planar::two_diff(qy, py);
    double e[40], scratch[40];
    int n = 1;
    e[0] = 0.0;
    const double points[2][2] = {{ax, ay}, {bx, by}};
    for (const auto& c : points) {
        const auto [cy, cy_tail] = planar::two_diff(c[1], py);
        const auto [cx, cx_tail] = planar::two_diff(c[0], px);
        const double left[4][2] = {{dx, cy}, {dx, cy_tail}, {dx_tail, cy}, {dx_tail, cy_tail}};
        const double right[4][2] = {{dy, cx}, {dy, cx_tail}, {dy_tail, cx}, {dy_tail, cx_tail}};
        for (int i = 0; i < 4; ++i) {
            if (!rr::safe_product(left[i][0], left[i][1]) ||
                !rr::safe_product(right[i][0], right[i][1])) {
                supported = false;
                return 0;
            }
            n = rr::add_product(n, e, scratch, left[i][0], left[i][1]);
            n = rr::add_product(n, e, scratch, right[i][0], -right[i][1]);
        }
    }
    supported = true;
    return expansion_sign(e, n);
}

// sign(orient(p, q, m)): 1 when m is left of p -> q.
__device__ __forceinline__ int orient(double px, double py, double qx, double qy, double ax,
                                      double ay, double bx, double by, bool& supported) {
    const double dx = qx - px, dy = qy - py;
    const double ady = ay - py, adx = ax - px, bdy = by - py, bdx = bx - px;
    const double la = dx * ady, ra = dy * adx;
    const double lb = dx * bdy, rb = dy * bdx;
    supported = true;
    // The bound is relative to the products, so it holds only while none
    // overflowed or rounded into the subnormal range.
    if (rr::filter_applies(la, dx, ady, ra, dy, adx) &&
        rr::filter_applies(lb, dx, bdy, rb, dy, bdx)) {
        const double sum = (la - ra) + (lb - rb);
        const double bound = 6.7e-16 * (fabs(la) + fabs(ra) + fabs(lb) + fabs(rb));
        if (sum > bound) return 1;
        if (sum < -bound) return -1;
    }
    return orient_sum_exact(px, py, qx, qy, ax, ay, bx, by, supported);
}

}  // namespace cugeo_geometry_cuda::geometry::midpoint
