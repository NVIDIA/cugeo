// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the Point/Region proximity candidates and their resumable traversal.
// point_metric (point/point), segment_metric (point/segment) and
// membership_edge (one ring edge's winding contribution) take binary64
// coordinates as exact reals. Every decision is exact for every finite input:
// whether two points are equal, whether a point lies on a closed segment, and
// the sign that places it left or right of an edge. A published distance is
// +0 exactly when the true distance is 0, otherwise positive and within
// 2^-48 * E + 2^-511 of the true distance, E being the largest distance from
// the point to a vertex of the candidate. Every candidate of finite
// coordinates has a value; one above DBL_MAX leaves the accumulator
// unchanged, and a candidate that lowers it is never NaN or -0.
// Coordinates that are integer multiples of 2^-5 with magnitude at most 2^19
// also measure at least (1 - 3 * 2^-53) times the true distance. Non-finite
// input: a point IEEE-equal to an edge's endpoint measures +0 and lies on
// every edge through that vertex; every other candidate that reads NaN or an
// infinity, point/point included, leaves the accumulator unchanged and
// contributes no winding.
// The units use no local memory and make no calls: the Point/Region kernels
// that run them admit none.
// Does not own: the row and part pairing of distance.cuh or pruning policies
// (fragments/proximity_traversal.cuh, proximity_index.cuh).

#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include "region_region.cuh"
#include "region_view.cuh"

namespace cugeo_geometry_cuda::proximity {

enum Guard : int { Evaluate=-4, NegativeRadius=-3, CrsMismatch=-2, Null=-1, False=0 };
__device__ __forceinline__ Guard guard(uint8_t left_state,uint8_t right_state,
                                     bool radius_valid,double radius,bool same_crs) {
    if (!left_state || !right_state || !radius_valid) return Null;
    if (radius<0) return NegativeRadius;
    if (!same_crs) return CrsMismatch;
    if (left_state==1 || right_state==1) return False;
    return Evaluate;
}

__device__ __forceinline__ double difference(double a,double b) { return __dsub_rn(a,b); }
__device__ __forceinline__ double product(double a,double b) { return __dmul_rn(a,b); }
__device__ __forceinline__ double sum(double a,double b) { return __dadd_rn(a,b); }

// This is the pinned distance accumulator sentinel, not a finite-input limit.
// Overflow and NaN candidates do not lower it. DWithin compares its radius to
// this accumulator even when ST_Distance would expose NULL for the sentinel.
constexpr double initial_distance=double(FLT_MAX);

// Scale of gap_guard: 64*DBL_EPSILON, 2^-46. A power of two, so it is exact in
// binary32 too.
constexpr double gap_guard_scale=64.*DBL_EPSILON;
static_assert(double(float(gap_guard_scale))==gap_guard_scale,
              "gap_guard_scale converts to binary32 exactly");

// The translation-scale rounding guard of the general finite-bounds policy
// (the fixed-lattice policy shaves with lattice_shave instead):
// gap_guard_scale * `magnitude` rounded up, where `magnitude` is the largest
// coordinate magnitude in play, at least 1. Lower bounds subtract it from a
// directed-down gap (contracts/proximity-index-proof.md); upper bounds and
// reaches add it to a directed-up distance or to the radius
// (contracts/point-region-knn-bound.md, "Witness bound").
__device__ __forceinline__ double gap_guard(double magnitude) {
    return __dmul_ru(gap_guard_scale,magnitude);
}

// The binary32 form of gap_guard, for binary32 pre-screens of the same
// bounds. For `magnitude` >= 1 below FLT_MAX the product is exact, so it is
// gap_guard(double(magnitude)).
__device__ __forceinline__ float gap_guard(float magnitude) {
    return magnitude*float(gap_guard_scale);
}

namespace candidate {

constexpr double kNoCandidate = __builtin_nan("");

// The high word of |v|: the biased exponent above 20 fraction bits. The
// decisions below read it with integer instructions, which run at the full
// rate where binary64 runs at a fraction of it.
__device__ __forceinline__ unsigned magnitude_bits(double v) {
    return unsigned(__double2hiint(v)) & 0x7fffffffu;
}

// Every argument finite with magnitude below 2^510: products of two such
// values, and sums of two products, stay finite.
__device__ __forceinline__ bool moderate(double a, double b, double c, double d) {
    return max(max(magnitude_bits(a), magnitude_bits(b)),
               max(magnitude_bits(c), magnitude_bits(d))) < 0x5fd00000u;
}

// The exact power of two that brings every difference of finite coordinates
// below 2^510 (|difference| < 2^1025): 2^-600, or 1 when they already are.
// A scaled coordinate rounds only below 2^-1074, which moves a candidate by
// less than 2^-473 where the bound is at least 2^-48 * 2^509.
constexpr double kDownscale = 0x1p-600, kUpscale = 0x1p600;

__device__ __forceinline__ bool finite(double a, double b, double c, double d, double e = 0.,
                                       double f = 0.) {
    return max(max(max(magnitude_bits(a), magnitude_bits(b)),
                   max(magnitude_bits(c), magnitude_bits(d))),
               max(magnitude_bits(e), magnitude_bits(f))) < 0x7ff00000u;
}

__device__ __forceinline__ bool any_nan(double a, double b, double c, double d) {
    return isnan(a) || isnan(b) || isnan(c) || isnan(d);
}

__device__ __forceinline__ bool within(double v, double a, double b) {
    return (a <= v && v <= b) || (b <= v && v <= a);
}

// Whether o is negative, for an o known to be nonzero.
__device__ __forceinline__ bool sign_bit(double o) { return __double2hiint(o) < 0; }

// Distance from P to [A, B] from the offsets s = P - A, q = P - B, the edge
// e = B - A (every component below 2^510 in magnitude) and o = e x s, for a P
// known not to lie on the segment. One reciprocal square root (CUDA rsqrt,
// within 1 ulp) per evaluation, operands selected by case: an interior foot
// gives |o| / |e|, an endpoint |u|^2 / |u|. An edge shorter than 2^-511
// (squared length below DBL_MIN) is measured as its point A. A result that
// rounds to 0 (an underflowed offset) publishes the smallest subnormal.
__device__ __forceinline__ double offset_distance(double sx, double sy, double qx, double qy,
                                                  double ex, double ey, double o) {
    const double length2 = __fma_rn(ex, ex, ey * ey);
    const double t = __fma_rn(sx, ex, sy * ey);
    const bool edge = length2 >= DBL_MIN;
    const bool interior = edge && t > 0. && t < length2;
    const bool far = edge && !(t < length2);
    const double ux = far ? qx : sx, uy = far ? qy : sy;
    const double u2 = __fma_rn(ux, ux, uy * uy);
    const double d = (interior ? fabs(o) : u2) * rsqrt(interior ? length2 : u2);
    return d > 0. ? d : DBL_TRUE_MIN;
}

// segment_metric for inputs the inline filter does not settle: a non-finite
// coordinate, a coordinate difference of 2^510 or more (measured on the
// coordinates scaled by kDownscale), or P within rounding of the line through
// A and B. Non-finite input: +0 when P equals A or B and no coordinate is
// NaN, else no candidate.
__device__ __forceinline__ double segment_exact(double px, double py, double ax, double ay,
                                                double bx, double by) {
    if (!finite(px, py, ax, ay, bx, by))
        return !any_nan(px, py, ax, ay) && !isnan(bx) && !isnan(by) &&
                       ((px == ax && py == ay) || (px == bx && py == by))
                   ? 0.
                   : kNoCandidate;
    // The exact test first, so that the measure scales the coordinates in
    // place; that keeps the Point/Region kernels that inline this path within
    // 128 registers.
    if (within(px, ax, bx) && within(py, ay, by) &&
        geometry::region_region::orient_finite_inline(ax, ay, bx, by, px, py) == 0)
        return 0.;
    const bool scaled = !moderate(bx - ax, by - ay, px - ax, py - ay);
    const double k = scaled ? kDownscale : 1.;
    px *= k, py *= k, ax *= k, ay *= k, bx *= k, by *= k;
    const double ex = bx - ax, ey = by - ay, sx = px - ax, sy = py - ay;
    return offset_distance(sx, sy, px - bx, py - by, ex, ey, __fma_rn(ex, sy, -(ey * sx))) *
           (scaled ? kUpscale : 1.);
}

}  // namespace candidate

// Distance from P to Q into `best` for finite P and Q: sqrt(dx*dx + dy*dy),
// each operation rounded to nearest; +0 exactly when P == Q. A sum below
// DBL_MIN is taken again on the differences scaled by 2^600 (exact, below
// 2^89) and its root scaled back, so a distinct pair measures at least the
// smallest subnormal. A NaN or infinite coordinate leaves `best` unchanged.
__device__ __forceinline__ void point_metric(double& best, double px, double py, double qx,
                                             double qy) {
    const double dx = px - qx, dy = py - qy;
    const double s = __dadd_rn(__dmul_rn(dx, dx), __dmul_rn(dy, dy));
    double d = sqrt(s);
    if (s < DBL_MIN) {
        const double ux = dx * 0x1p600, uy = dy * 0x1p600;
        d = sqrt(__dadd_rn(__dmul_rn(ux, ux), __dmul_rn(uy, uy))) * 0x1p-600;
    }
    if (px == qx && py == qy) d = 0.;
    if (d < best && candidate::finite(px, py, qx, qy)) best = d;
}

// Distance from P to the closed segment [A, B] into `best` (A == B measures
// the point A); +0 exactly when P lies on the segment.
__device__ __forceinline__ void segment_metric(double& best, double px, double py, double ax,
                                               double ay, double bx, double by) {
    const double ex = bx - ax, ey = by - ay, sx = px - ax, sy = py - ay;
    const double b = ey * sx, o = __fma_rn(ex, sy, -b);
    const double d = candidate::moderate(ex, ey, sx, sy) && geometry::region_region::certain(o, b)
                         ? candidate::offset_distance(sx, sy, px - bx, py - by, ex, ey, o)
                         : candidate::segment_exact(px, py, ax, ay, bx, by);
    if (d < best) best = d;
}

// One ring edge's contribution to the winding number of the ring about P.
struct MembershipEdge { int crossing; bool boundary; };

// `boundary`: A != B and P lies on [A, B]. `crossing`: +1 for an edge going up
// (Ay <= Py < By) with P strictly left of it, -1 for one going down
// (By <= Py < Ay) with P strictly right of it, else 0; over a closed ring
// whose curve misses P the crossings sum to the winding number. An edge whose
// closed y-range misses Py contributes {0, false}. Non-finite input: {0,
// false}, except a boundary when P equals A or B, A != B and no coordinate is
// NaN.
__device__ __forceinline__ MembershipEdge membership_edge(double px, double py, double ax,
                                                          double ay, double bx, double by) {
    const bool a_low = ay <= py, b_low = by <= py;
    if (!((a_low && py <= by) || (b_low && py <= ay))) return {0, false};
    if (px > ax && px > bx) return {0, false};
    // Py lies between ay and by, so it is finite when they are.
    if (!candidate::finite(px, ax, ay, bx, by))
        return {0, ((px == ax && py == ay) || (px == bx && py == by)) &&
                       !(ax == bx && ay == by) && !isnan(ax) && !isnan(bx)};
    const int crossing = int(a_low) - int(b_low);
    if (px < ax && px < bx) return {crossing, false};
    const int s = geometry::region_region::orient_finite_inline(ax, ay, bx, by, px, py);
    if (s != 0) return {s == crossing ? crossing : 0, false};
    return {0, !(ax == bx && ay == by)};
}

enum Phase : int { Component=0, Membership=1, FirstVertex=2, Segments=3, Finished=4 };
struct RegionState {
    uint64_t zone=0,part=0,ring=0,edge=0;
    int64_t winding=0;
    double best=initial_distance;
    Phase phase=Component;
};

// A member/boundary shell advances through holes. An outside shell or the
// first member/boundary hole selects exactly one ring for metric evaluation.
template<class Regions>
__device__ __forceinline__ void finish_membership(RegionState& s,const Regions& z,bool member) {
    const bool shell=s.ring==z.part_rings[s.part];
    s.edge=0;s.winding=0;
    if ((shell && !member) || (!shell && member)) { s.phase=FirstVertex;return; }
    if (++s.ring==z.part_rings[s.part+1]) {s.best=0;s.phase=Finished;}
}

namespace detail {

struct DWithinTraversal {
    double radius;

    __device__ __forceinline__ int finished(const RegionState& s) const {
        return radius>=s.best;
    }

    __device__ __forceinline__ int after_segment(RegionState& s) const {
        if (s.best<=radius) {s.phase=Finished;return 1;}
        return -1;
    }
};

struct ExactDistanceTraversal {
    __device__ __forceinline__ int finished(const RegionState&) const { return 1; }
    __device__ __forceinline__ int after_segment(RegionState&) const { return -1; }
};

// No accelerator: every part, membership edge and metric edge is evaluated.
struct NoPruning {
    template<class Regions>
    __device__ __forceinline__ uint64_t skip_parts(const Regions&,uint64_t,uint64_t) const { return 0; }
    template<class Regions>
    __device__ __forceinline__ bool shell_outside(const Regions&,uint64_t,uint64_t) const { return false; }
    __device__ __forceinline__ uint64_t membership(uint64_t,uint64_t,uint64_t) const { return 0; }
    __device__ __forceinline__ uint64_t metric(uint64_t,uint64_t,uint64_t,uint64_t) const { return 0; }
};

// One bounded structural transition, membership edge, or metric edge. The
// return value is -1 while resumable, -2 for malformed ring extents, otherwise
// policy-specific finished result. The caller validates geometry descriptors,
// finite XY, and threshold/CRS guards.
// Original component, ring and edge order is retained. A Pruning policy may
// only remove work whose outcome is provably a no-op for this traversal: a
// run of whole parts, or a run of membership or metric edges, each skip
// taking one step, or the membership walk of a single-ring part whose shell
// it has proven the Point is outside of, which then goes straight to the
// metric exactly as finish_membership(s,z,false) would
// (fragments/proximity_traversal.cuh; NoPruning removes nothing).
template<class Traversal,class Regions,class Pruning=NoPruning>
__device__ __forceinline__ int traversal_step(RegionState& s,const Regions& z,
                                              double px,double py,
                                              const Traversal& traversal,
                                              const Pruning& pruning=Pruning{}) {
    if (s.phase==Finished) return traversal.finished(s);
    if (s.phase==Component) {
        if (s.part==z.row_parts[z.operand_rows.offset(s.zone, true)]) {s.phase=Finished;return traversal.finished(s);}
        s.ring=z.part_rings[s.part];s.edge=0;s.winding=0;
        if (s.ring==z.part_rings[s.part+1]) {++s.part;return -1;}
        if (const auto skip=pruning.skip_parts(z,s.zone,s.part)) {s.part+=skip;return -1;}
        s.phase=pruning.shell_outside(z,s.zone,s.part) ? FirstVertex : Membership;
        return -1;
    }
    const auto begin=z.ring_coordinates[s.ring],end=z.ring_coordinates[s.ring+1];
    // A single-vertex ring is a Point row of a mixed region-layout column
    // (family 1). It has no edge, so membership finishes Outside and the
    // metric is the Point/Point distance to its vertex.
    const bool point_row=end-begin==1 && z.families[z.operand_rows.slot(s.zone)]==1;
    if(end<begin || end>z.vertices || (end-begin<4 && !point_row)) return -2;
    if (s.phase==Membership) {
        if (s.edge==end-begin-1) {finish_membership(s,z,s.winding!=0);return -1;}
        if (const auto skip=pruning.membership(begin+s.edge,s.edge,end-begin-1-s.edge)) {
            s.edge+=skip;return -1;
        }
        const auto vertex=begin+s.edge++;
        const double ax=cugeo_geometry_cuda::geometry::xy(z,vertex,0),ay=cugeo_geometry_cuda::geometry::xy(z,vertex,1);
        const double bx=cugeo_geometry_cuda::geometry::xy(z,vertex+1,0),by=cugeo_geometry_cuda::geometry::xy(z,vertex+1,1);
        const MembershipEdge contribution=membership_edge(px,py,ax,ay,bx,by);
        if (contribution.boundary) {finish_membership(s,z,true);return -1;}
        s.winding+=contribution.crossing;
        return -1;
    }
    if (s.phase==FirstVertex) {
        point_metric(s.best,px,py,cugeo_geometry_cuda::geometry::xy(z,begin,0),cugeo_geometry_cuda::geometry::xy(z,begin,1));
        s.phase=Segments;s.edge=0;return -1;
    }
    if (s.edge==end-begin-1) {++s.part;s.phase=Component;return -1;}
    if (const auto skip=pruning.metric(s.part,begin+s.edge,s.edge,end-begin-1-s.edge)) {
        s.edge+=skip;return -1;
    }
    const auto vertex=begin+s.edge++;
    segment_metric(s.best,px,py,cugeo_geometry_cuda::geometry::xy(z,vertex,0),cugeo_geometry_cuda::geometry::xy(z,vertex,1),
                   cugeo_geometry_cuda::geometry::xy(z,vertex+1,0),cugeo_geometry_cuda::geometry::xy(z,vertex+1,1));
    return traversal.after_segment(s);
}

} // namespace detail

// Bounded DWithin traversal. A radius hit after an evaluated segment ends the
// search; membership-derived zero is published on the following step.
template<class Regions>
__device__ __forceinline__ int step(RegionState& s,const Regions& z,double px,double py,double radius) {
    return detail::traversal_step(s,z,px,py,detail::DWithinTraversal{radius});
}
// The same DWithin traversal with a pruning policy that only skips parts and
// edges whose every candidate distance provably exceeds the radius, or
// membership edges the step itself would discard, so its result is step's.
template<class Regions,class Pruning>
__device__ __forceinline__ int pruned_step(RegionState& s,const Regions& z,double px,double py,
                                           double radius,const Pruning& pruning) {
    return detail::traversal_step(s,z,px,py,detail::DWithinTraversal{radius},pruning);
}

// Exact Point-to-Region distance refinement for nearest-neighbor selection.
// The state machine intentionally shares the DWithin arithmetic and component
// selection above, but never stops merely because an intermediate distance is
// below a search radius.  Callers initialize best to +infinity.  A return of 1
// publishes the exact finite-or-nonfinite binary64 result in state.best; -1 is
// resumable and -2 denotes malformed private topology.
template<class Regions>
__device__ __forceinline__ int distance_step(RegionState& s,const Regions& z,
                                             double px,double py) {
    return detail::traversal_step(s,z,px,py,detail::ExactDistanceTraversal{});
}
}
