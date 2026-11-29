// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the candidate test of the prepared Region pair cursor, which every
// candidate strategy applies to each (left, right) row pair it reaches: the
// operation's box rule and the key relation.
// Does not own: the traversals that reach the pairs (region_pair_cursor.cu,
// region_pair_candidates.cu) or exact refinement.

#include "region_pair_cursor.h"

#include "../geometry/box_gap.cuh"
#include "../geometry/profile_bounds.cuh"
#include "cugeo/geometry/cuda/api.h"

#include <cfloat>
#include <cstdint>

namespace cugeo_geometry_cuda::region_pair {

// Which row must hold the other for `operation` (left op right).
enum Containment : uint8_t { kAnyOverlap = 0, kLeftHolds = 1, kRightHolds = 2 };

__host__ __device__ __forceinline__ Containment containment(uint32_t operation) {
    if (operation == CUGEO_GEOMETRY_CUDA_CONTAINS || operation == CUGEO_GEOMETRY_CUDA_COVERS) return kLeftHolds;
    if (operation == CUGEO_GEOMETRY_CUDA_WITHIN || operation == CUGEO_GEOMETRY_CUDA_COVERED_BY) return kRightHolds;
    return kAnyOverlap;
}

// Which right boxes a left row's box can pair with: boxes that meet (and,
// under containment, one holding the other), or under ST_DWithin boxes
// within the radius of each other.
struct Reach {
    Containment holds;
    bool dwithin;
    double radius;
};

inline Reach reach_of(const cugeo_geometry_cuda_region_pair_predicate& predicate) {
    const bool dwithin = predicate.operation == CUGEO_GEOMETRY_CUDA_DWITHIN;
    return {containment(predicate.operation), dwithin, dwithin ? predicate.radius : 0.};
}

// Whether every pair of present rows is within `radius`'s reach.
__device__ __forceinline__ bool reaches_every_row(double radius) {
    return radius >= double(FLT_MAX);
}

// Whether two rows bounded by these boxes may be within `radius`
// (distance::gap_lower_bound: a box at the binary32 clamp proves nothing).
__device__ __forceinline__ bool within_reach(geometry::Box a, geometry::Box b, double radius) {
    if (!geometry::present(a) || !geometry::present(b) || !(radius >= 0.)) return false;
    if (reaches_every_row(radius)) return true;
    return distance::gap_lower_bound(a, b) <= radius;
}

// The margin that, added to present, unclamped box `left` along each axis
// with outward rounding, holds every box within_reach of it under a radius
// below reaches_every_row whose coordinates do not exceed `right_magnitude`
// in magnitude. Outside it the directed-down gap less lower_bound's guard
// exceeds the radius: the margin is one step past the rounded-up sum of the
// radius and the guard of the larger magnitude.
__device__ __forceinline__ double reach_margin(geometry::Box left, double radius,
                                               double right_magnitude) {
    const double magnitude =
        fmax(1., fmax(distance::box_magnitude(distance::bounds_of(left)), right_magnitude));
    return nextafter(__dadd_ru(radius, proximity::gap_guard(magnitude)), double(INFINITY));
}

__device__ __forceinline__ bool reaches(geometry::Box left, geometry::Box right,
                                        const Reach& reach) {
    return reach.dwithin ? within_reach(left, right, reach.radius)
                         : geometry::overlaps(left, right);
}

// The binary32 box an index node box must meet (node_reaches) to hold a
// right row that `left` reaches, for right rows whose coordinates do not
// exceed `right_magnitude` in magnitude: `left` itself outside ST_DWithin;
// under it, `left` widened once by reach_margin with outward rounding, the
// empty box when within_reach admits no row, and the whole plane when it
// admits every present row.
__device__ __forceinline__ geometry::Box reach_box(geometry::Box left, const Reach& reach,
                                                   double right_magnitude) {
    if (!reach.dwithin) return left;
    if (!geometry::present(left) || !(reach.radius >= 0.)) return geometry::empty_box();
    if (distance::clamped(left) || reaches_every_row(reach.radius))
        return {-INFINITY, -INFINITY, INFINITY, INFINITY};
    const double margin = reach_margin(left, reach.radius, right_magnitude);
    return {geometry::profile_down(__dsub_rd(left.xmin, margin)),
            geometry::profile_down(__dsub_rd(left.ymin, margin)),
            geometry::profile_up(__dadd_ru(left.xmax, margin)),
            geometry::profile_up(__dadd_ru(left.ymax, margin))};
}

// Whether an index node with box `node`, which holds the box of every row
// beneath it, may hold a row that `reaches` admits against a left box whose
// reach_box is `box`. It prunes no node above such a row:
//  - Outside ST_DWithin, and when `box` is empty or the plane, each row's
//    test is an overlap with a box inside `node`, or never or always passes.
//    An empty `box` (an absent left box, or a NaN or negative radius) enters
//    no node.
//  - Under a radius that is not NaN and not negative, with a present left
//    box, a node at the binary32 clamp may hold a present row at the clamp,
//    which within_reach admits, so it is entered.
//  - Otherwise every row b beneath `node` is unclamped, with magnitude at
//    most `right_magnitude`. When `node` misses `box` along an axis, say
//    node.xmin > box.xmax, then box.xmax >= ru(left.xmax + margin) (profile_up
//    rounds up; at its clamp no unclamped node lies beyond it), so
//    rd(b.xmin - left.xmax) >= margin and lower_bound's gap is at least the
//    margin. Its guard is at most reach_margin's, at the larger magnitude,
//    and margin - that guard >= nextafter(radius, +inf), as the margin is a
//    step past an upward-rounded sum at least the radius. So the guarded gap
//    exceeds the radius and within_reach rejects b.
__device__ __forceinline__ bool node_reaches(geometry::Box box, geometry::Box node,
                                             const Reach& reach) {
    return geometry::overlaps(box, node) || (reach.dwithin && geometry::present(box) &&
                                             geometry::present(node) && distance::clamped(node));
}

struct Telemetry {
    uint64_t visits = 0, candidates = 0, null_keys = 0, key_order = 0;
};

// Whether right row `right` of `view`, whose box the left box reaches, is a
// candidate of a left row with these boxes and key (`keyed`: the right key
// must be strictly above it).
__device__ __forceinline__ bool admits(const cugeo_geometry_cuda_prepared_view& view,
                                       const geometry::Box* shells, geometry::Box left_box,
                                       geometry::Box left_shell, bool keyed, int64_t left_key,
                                       const Reach& reach, uint64_t right,
                                       Telemetry& telemetry) {
    const auto* bounds = static_cast<const geometry::Box*>(view.bounds);
    const auto& regions = view.regions;
    // The container's box holds the other row's shell box under every
    // answer: relate's, which needs all of the other row's vertices
    // inside, and the rectangle rule, which reads its shells
    // (region_relate_warp::rectangle_rule). Outward fp32 rounding is
    // monotone, so the rounded boxes keep every containment the exact
    // boxes have.
    if (reach.holds == kLeftHolds && !geometry::contains(left_box, shells[right])) return false;
    if (reach.holds == kRightHolds && !geometry::contains(bounds[right], left_shell))
        return false;
    ++telemetry.candidates;
    if (keyed && !regions.id_valid[right]) {
        ++telemetry.null_keys;
        return false;
    }
    if (keyed && !(left_key < regions.ids[right])) {
        ++telemetry.key_order;
        return false;
    }
    // Empty/NULL right rows have empty prepared bounds and cannot reach a
    // leaf overlap; the guard fails closed on a malformed private view.
    return regions.states[right] == CUGEO_GEOMETRY_CUDA_NONEMPTY;
}

__device__ __forceinline__ bool active_left(const cugeo_geometry_cuda_prepared_view& view, uint64_t left,
                                            bool keyed) {
    return view.regions.states[left] == CUGEO_GEOMETRY_CUDA_NONEMPTY && (!keyed || view.regions.id_valid[left]);
}

__device__ __forceinline__ int64_t left_key(const cugeo_geometry_cuda_prepared_view& view, uint64_t left,
                                            bool keyed) {
    return keyed ? view.regions.ids[left] : 0;
}

}  // namespace cugeo_geometry_cuda::region_pair
