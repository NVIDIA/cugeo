// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "profile_bounds.cuh"
#include "proximity.cuh"

// Optional index policies. These are not changes to the numerical admission
// domain: unknown coordinates always retain the unpruned metric path.
namespace cugeo_geometry_cuda::proximity_index {
constexpr double scale=32.;
constexpr double limit=0x1p19;
constexpr uint8_t fixed_lattice=1;
constexpr uint8_t finite_bounds=2;

// Relative shave for the lattice policy. Its exact differences, products and
// sums leave the rounded terminal metric at least (1-u)^3 of the true distance
// with u=2^-53; eight units in the last place cover that, the rounded square
// root of the gap, and the subnormal projection overshoot. See
// contracts/proximity-index-proof.md.
constexpr double lattice_shave=1.-0x1p-50;

__device__ __forceinline__ bool lattice_coordinate(double value) {
    // Multiplication by this power of two is exact inside the finite bound.
    // Compare to truncation, never convert an unchecked floating value to int.
    return fabs(value)<=limit && trunc(value*scale)==value*scale;
}
__device__ __forceinline__ uint8_t coordinate_policies(double value) {
    // profile_bounds stores outward FP32 bounds. Coordinates beyond its finite
    // range and all non-finite values retain the baseline traversal.
    const auto general=uint8_t(fabs(value)<=double(FLT_MAX) ? finite_bounds:0);
    return uint8_t(general | (lattice_coordinate(value) ? fixed_lattice:0));
}
__device__ __forceinline__ uint8_t point_policies(double x,double y) {
    return coordinate_policies(x)&coordinate_policies(y);
}

// Lower bound on the exact Euclidean distance from the point to the outward
// bound rectangle. Each axis separation is a directed-down subtraction and the
// square, sum and square root all round downward, so the result never exceeds
// the exact L2 gap. The larger per-axis separation is itself a lower bound on
// that distance, so taking it as a floor keeps the result at or above the
// retired L-infinity gap and makes the single-axis case exact.
__device__ __forceinline__ double euclidean_gap(cugeo_geometry_cuda::geometry::Box box,double px,double py) {
    const double gx=fmax(0.,fmax(__dsub_rd(double(box.xmin),px),__dsub_rd(px,double(box.xmax))));
    const double gy=fmax(0.,fmax(__dsub_rd(double(box.ymin),py),__dsub_rd(py,double(box.ymax))));
    const double chebyshev=fmax(gx,gy);
    if (gx==0. || gy==0.) return chebyshev;
    return fmax(chebyshev,__dsqrt_rd(__dadd_rd(__dmul_rd(gx,gx),__dmul_rd(gy,gy))));
}

// policies are trusted metadata obtained by checking EVERY original XY vertex
// below this node; an internal node uses the AND of its children's flags.
// Bounds are authoritative outward bounds of those same immutable vertices.
// The lattice policy has the exact proof in contracts/proximity-index-proof.md.
// The general policy subtracts a translation-scale ULP guard that covers both
// the rounded terminal metric and the rounded membership determinant sign.
__device__ __forceinline__ bool rejects(cugeo_geometry_cuda::geometry::Box box,uint8_t policies,
                                       double px,double py,double radius) {
    policies&=point_policies(px,py);
    if (!policies || !(radius>=0) ||
        radius>=cugeo_geometry_cuda::proximity::initial_distance || !cugeo_geometry_cuda::geometry::present(box)) return false;
    const double gap=euclidean_gap(box,px,py);
    if (policies&fixed_lattice) return radius<__dmul_rd(gap,lattice_shave);
    const double magnitude=fmax(1.,fmax(fmax(fabs(px),fabs(py)),
        fmax(fmax(fabs(double(box.xmin)),fabs(double(box.xmax))),
             fmax(fabs(double(box.ymin)),fabs(double(box.ymax))))));
    // gap_guard(magnitude) is 128u*magnitude, above the 73u*magnitude the
    // rounded evaluator needs, and above the 12u*magnitude that keeps the
    // membership determinant sign exact for a point outside the rectangle.
    const double guard=cugeo_geometry_cuda::proximity::gap_guard(magnitude);
    return radius<fmax(0.,__dsub_rd(gap,guard));
}

// A binary32 value above `radius`, or NaN when `rejects` never prunes at it.
__device__ __forceinline__ float radius_above(double radius) {
    return radius>=0 && radius<cugeo_geometry_cuda::proximity::initial_distance
        ? nextafterf(__double2float_ru(radius),INFINITY) : NAN;
}

// Binary32 bounds of a radius that, with a Point's outward box
// geometry::point_box(px, py), decide `rejects` for most boxes without
// binary64 arithmetic (`decide`): above > radius and lower2 <= radius^2,
// both NaN at a radius `rejects` never prunes at, where `decide` returns 0
// for every box.
struct Filter {
    float above, lower2;
};
__device__ __forceinline__ Filter filter(double radius) {
    const float above=radius_above(radius);
    const float low=__double2float_rd(radius);
    return {above,above==above ? __fmul_rd(low,low) : NAN};
}

// -1 when rejects(box, policies, px, py, radius) holds for the Point of
// `point` = geometry::point_box(px, py), the radius of `f` and any policies
// with finite_bounds, +1 when it does not, 0 when binary32 cannot tell.
// point_box clamps coordinates beyond binary32 range to +-FLT_MAX and bounds
// a NaN coordinate by -FLT_MAX and FLT_MAX, and an EMPTY lane carries
// geometry::empty_box(); each
// puts the magnitude at or above FLT_MAX, where `decide` returns 0. Below
// that magnitude `point` brackets a finite Point, which then has the
// finite-bounds policy. Each binary32 operation rounds toward the side its
// bound needs, and binary64 rounding in the same direction of a value at
// least as large (small) gives a result at least as large (small), since
// every binary32 value is a binary64 value. Hence:
//  * gxl, gyl and s = rd(gxl^2 + gyl^2) below are at most the binary64 gx,
//    gy and rounded sum of squares of euclidean_gap, so its gap >=
//    rd(sqrt(s)) (when gx or gy is 0, gap is the Chebyshev gap and s <= its
//    square). The guard of `rejects`, cugeo_geometry_cuda::proximity::gap_guard, is
//    exactly 2^-46 * magnitude <= g = its binary32 form at this magnitude, a
//    scaling by a power of two of a value >= 1, so exact. With t = ru(above + g) and ru(t^2) < s, gap >= t
//    >= above + g, so rd(gap - guard) >= above > radius: the general policy
//    rejects, and so does the lattice one, whose bound gap * (1 - 2^-50)
//    exceeds gap - guard because the Point and the box lie within
//    magnitude, so gap <= 2 * sqrt(2) * magnitude.
//  * gxu and gyu are at least the exact axis gaps, so the exact Euclidean
//    gap, which bounds the binary64 gap from above, is at most sqrt(ru(gxu^2
//    + gyu^2)). When that is at most sqrt(lower2) <= radius, neither policy
//    can reject: rd(gap - guard) and rd(gap * (1 - 2^-50)) are at most gap.
// NaN thresholds, an absent box and overflow to infinity all compare false.
__device__ __forceinline__ int decide(const Filter& f,cugeo_geometry_cuda::geometry::Box point,
                                      cugeo_geometry_cuda::geometry::Box box) {
    if (!cugeo_geometry_cuda::geometry::present(box)) return 0;
    const float magnitude=fmaxf(1.f,fmaxf(
        fmaxf(fmaxf(fabsf(point.xmin),fabsf(point.xmax)),fmaxf(fabsf(point.ymin),fabsf(point.ymax))),
        fmaxf(fmaxf(fabsf(box.xmin),fabsf(box.xmax)),fmaxf(fabsf(box.ymin),fabsf(box.ymax)))));
    if (!(magnitude<FLT_MAX)) return 0;
    const float gxl=fmaxf(0.f,fmaxf(__fsub_rd(box.xmin,point.xmax),__fsub_rd(point.xmin,box.xmax)));
    const float gyl=fmaxf(0.f,fmaxf(__fsub_rd(box.ymin,point.ymax),__fsub_rd(point.ymin,box.ymax)));
    const float t=__fadd_ru(f.above,cugeo_geometry_cuda::proximity::gap_guard(magnitude));
    if (__fmul_ru(t,t)<__fadd_rd(__fmul_rd(gxl,gxl),__fmul_rd(gyl,gyl))) return -1;
    const float gxu=fmaxf(0.f,fmaxf(__fsub_ru(box.xmin,point.xmin),__fsub_ru(point.xmax,box.xmax)));
    const float gyu=fmaxf(0.f,fmaxf(__fsub_ru(box.ymin,point.ymin),__fsub_ru(point.ymax,box.ymax)));
    if (__fadd_ru(__fmul_ru(gxu,gxu),__fmul_ru(gyu,gyu))<=f.lower2) return 1;
    return 0;
}

// rejects(box, policies, px, py, radius) for the Point of `point` and the
// radius of `f`, with `decide` answering first.
__device__ __forceinline__ bool rejects(cugeo_geometry_cuda::geometry::Box box,uint8_t policies,
                                       const Filter& f,cugeo_geometry_cuda::geometry::Box point,
                                       double px,double py,double radius) {
    if (policies&finite_bounds) {
        const int decided=decide(f,point,box);
        if (decided) return decided<0;
    }
    return rejects(box,policies,px,py,radius);
}

// The largest radius bound `rejects` proves for a node: rejects(box, policies,
// px, py, r) holds for every r with 0 <= r < lower_distance(...), so every
// target under the node has an exact rounded distance of at least this value.
// It is +0 when nothing is proved. Containment keeps it monotone: a child box
// lies inside its parent's, its policies include the parent's AND, and both
// the gap and the guard move in the proved direction (see
// contracts/point-region-knn-bound.md).
__device__ __forceinline__ double lower_distance(cugeo_geometry_cuda::geometry::Box box,uint8_t policies,
                                                 double px,double py) {
    policies&=point_policies(px,py);
    if (!policies || !cugeo_geometry_cuda::geometry::present(box)) return 0.;
    const double gap=euclidean_gap(box,px,py);
    double lower;
    if (policies&fixed_lattice) {
        lower=__dmul_rd(gap,lattice_shave);
    } else {
        const double magnitude=fmax(1.,fmax(fmax(fabs(px),fabs(py)),
            fmax(fmax(fabs(double(box.xmin)),fabs(double(box.xmax))),
                 fmax(fabs(double(box.ymin)),fabs(double(box.ymax))))));
        lower=__dsub_rd(gap,cugeo_geometry_cuda::proximity::gap_guard(magnitude));
    }
    // rejects never fires at or above initial_distance.
    return lower>0. ? fmin(lower,cugeo_geometry_cuda::proximity::initial_distance) : 0.;
}
}
