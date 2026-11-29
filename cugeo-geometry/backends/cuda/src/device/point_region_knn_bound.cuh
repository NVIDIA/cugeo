// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Device helpers shared by the seeded register certificate
// (point_region_knn_bound.cu) and the tree-walk certificate
// (point_region_knn_bound_walk.cu). Owns the admission tests for the
// prepared index and the directed-up witness bound of one target box; does not
// own any fold, selection or launch policy.

#include "point_region_knn_bound.h"
#include "../fragments/prepared_view.h"
#include "../geometry/proximity_index.cuh"
#include "../geometry/tree_bounds.cuh"
#include "cugeo/geometry/cuda/api.h"

#include <cfloat>
#include <cstdint>

namespace cugeo_geometry_cuda::knn_bound {

using cugeo_geometry_cuda::geometry::Box;

__device__ __forceinline__ Box root_box(
    const cugeo_geometry_cuda_prepared_view& view) {
    if (!view.tree_leaves) return cugeo_geometry_cuda::geometry::empty_box();
    return cugeo_geometry_cuda::geometry::tree_box(
        static_cast<const Box*>(view.tree),
        static_cast<const Box*>(view.bounds), view.order,
        view.tree_leaves, 1);
}

__device__ __forceinline__ bool finite_box(Box box) {
    return cugeo_geometry_cuda::geometry::present(box) && isfinite(box.xmin) &&
           isfinite(box.ymin) && isfinite(box.xmax) &&
           isfinite(box.ymax);
}

// A target that can carry an UPPER witness: in range, eligible, with a
// finite prepared box.
__device__ __forceinline__ bool witness_target(
    const cugeo_geometry_cuda_prepared_view& view, const Box* bounds, uint64_t target) {
    return target < view.regions.rows &&
           view.regions.states[target] == CUGEO_GEOMETRY_CUDA_NONEMPTY &&
           finite_box(bounds[target]);
}

__device__ __forceinline__ bool admitted_index(
    const cugeo_geometry_cuda_prepared_view& view, const uint8_t* index_flags) {
    // The outward FP32 prepared bounds are authoritative only after the
    // retained proximity scan proves they enclose every source coordinate.
    // A finite-looking saturated root without that evidence is not a proof.
    return index_flags && view.tree_leaves &&
           (index_flags[1] & cugeo_geometry_cuda::proximity_index::finite_bounds) &&
           finite_box(root_box(view));
}


// Upper bound on the distance from (x, y) to a region whose prepared box is
// `box` and none of whose parts holds a hole. The box sides are the outward
// FP32 (RD/RU) roundings of the region's extreme vertex coordinates, so each
// side's one-ULP-thick strip holds a vertex of the region, and the farthest
// corner of any strip bounds the distance to that vertex. The evaluated
// distance of a part is to one of its rings (the shell, a hole holding the
// point, or zero), so a vertex bounds it only when its part has one ring;
// bbox_corner_distance_up bounds a region with holes. The strip is chosen by a float estimate of
// which side faces (x, y) most closely; the choice only affects tightness,
// since every strip is valid. Its farthest corner is taken with directed-up
// FP64 steps (RU is monotone, so per axis it is max(RU(p - lo),
// RU(hi - p))), and selects instead of branches keep a warp converged.
// Against the box's farthest corner this is as cheap and far tighter
// whenever the box is not small next to the distance.
//
// The corner bounds the exact distance to that vertex, but the exact outputs
// are the evaluator's distances, which can exceed the exact region distance
// by the candidate bound of contracts/distance-pairs.md. The result therefore
// adds the translation guard of proximity_index::rejects, 2^-46 times the
// magnitude of the query and box, which covers that excess; see
// contracts/point-region-knn-bound.md.
__device__ __forceinline__ double bbox_max_distance_up(double x,
                                                        double y,
                                                        Box box) {
    const float xf = float(x);
    const float yf = float(y);
    const float left = box.xmin - xf;
    const float right = xf - box.xmax;
    const float below = box.ymin - yf;
    const float above = yf - box.ymax;
    const float gap_x = fmaxf(fmaxf(left, right), 0.0f);
    const float gap_y = fmaxf(fmaxf(below, above), 0.0f);
    const float reach_x = fmaxf(fabsf(xf - box.xmin), fabsf(xf - box.xmax));
    const float reach_y = fmaxf(fabsf(yf - box.ymin), fabsf(yf - box.ymax));
    // A vertical strip spans the box height; a horizontal one its width.
    const bool vertical =
        gap_x * gap_x + reach_y * reach_y <= gap_y * gap_y + reach_x * reach_x;
    const bool low_side = vertical ? left >= right : below >= above;
    const float side_low = vertical ? box.xmin : box.ymin;
    const float side_high = vertical ? box.xmax : box.ymax;
    const double thin_lo =
        low_side ? double(side_low) : double(nextafterf(side_high, -INFINITY));
    const double thin_hi =
        low_side ? double(nextafterf(side_low, INFINITY)) : double(side_high);
    const double across = vertical ? x : y;
    const double along = vertical ? y : x;
    const double along_lo = vertical ? double(box.ymin) : double(box.xmin);
    const double along_hi = vertical ? double(box.ymax) : double(box.xmax);
    const double thin =
        fmax(__dsub_ru(across, thin_lo), __dsub_ru(thin_hi, across));
    const double span =
        fmax(__dsub_ru(along, along_lo), __dsub_ru(along_hi, along));
    const double corner =
        __dsqrt_ru(__dadd_ru(__dmul_ru(thin, thin), __dmul_ru(span, span)));
    const double magnitude = fmax(
        1.0, fmax(fmax(fabs(x), fabs(y)),
                  fmax(fmax(fabs(double(box.xmin)), fabs(double(box.xmax))),
                       fmax(fabs(double(box.ymin)), fabs(double(box.ymax))))));
    return __dadd_ru(corner, proximity::gap_guard(magnitude));
}

// The directed-up distance from (x, y) to the farthest corner of `box` plus
// the translation guard of bbox_max_distance_up. Every vertex of every ring
// lies in the box, so this bounds the evaluated distance to any region in
// it, whichever ring that distance is measured to.
__device__ __forceinline__ double bbox_corner_distance_up(double x, double y,
                                                          Box box) {
    const double reach_x = fmax(__dsub_ru(x, double(box.xmin)),
                                __dsub_ru(double(box.xmax), x));
    const double reach_y = fmax(__dsub_ru(y, double(box.ymin)),
                                __dsub_ru(double(box.ymax), y));
    const double corner = __dsqrt_ru(
        __dadd_ru(__dmul_ru(reach_x, reach_x), __dmul_ru(reach_y, reach_y)));
    const double magnitude = fmax(
        1.0, fmax(fmax(fabs(x), fabs(y)),
                  fmax(fmax(fabs(double(box.xmin)), fabs(double(box.xmax))),
                       fmax(fabs(double(box.ymin)), fabs(double(box.ymax))))));
    return __dadd_ru(corner, proximity::gap_guard(magnitude));
}

// Every target of an admitted index lies in its root box, so the directed-up
// distance from (x, y) to the root's farthest corner plus the translation
// guard of bbox_max_distance_up over the root's magnitude bounds every
// evaluated distance of the query, as a strip corner bounds one target's
// ("Witness bound", contracts/point-region-knn-bound.md). Below the binary32
// maximum it proves that every NONEMPTY target is an eligible nearest pair.
// Otherwise a pair can have an ST_Distance of NULL, the nearest request can
// emit fewer than k pairs, and no k-output proof bounds the query.
__device__ __forceinline__ bool every_target_eligible(double x, double y,
                                                      Box root) {
    return bbox_corner_distance_up(x, y, root) < double(FLT_MAX);
}

// The seed-directory cell of one axis coordinate inside the root extent.
__device__ __forceinline__ uint64_t grid_axis(double coordinate,
                                               double lower,
                                               double upper) {
    if (!(upper > lower) || coordinate <= lower) return 0;
    if (coordinate >= upper)
        return CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_GRID_SIDE - 1;
    const double scaled =
        (coordinate - lower) / (upper - lower) *
        double(CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_GRID_SIDE);
    const auto cell = static_cast<uint64_t>(scaled);
    return cell < CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_GRID_SIDE
               ? cell
               : CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_GRID_SIDE - 1;
}


// Witnesses are nonnegative doubles or +INFINITY, so their IEEE-754 bit
// patterns order exactly as the values do and an integer compare-exchange
// sorts them without FP64 comparisons.
__device__ __forceinline__ uint64_t witness_bits(double value) {
    return uint64_t(__double_as_longlong(value));
}

__device__ __forceinline__ double witness_value(uint64_t bits) {
    return __longlong_as_double(static_cast<long long>(bits));
}

}  // namespace cugeo_geometry_cuda::knn_bound
