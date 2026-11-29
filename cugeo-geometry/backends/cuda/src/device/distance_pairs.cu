// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "distance_pairs.h"

#include "../geometry/distance.cuh"
#include "../geometry/point_geography.cuh"
#include "../geometry/point_within.cuh"
#include "../geometry/zones_view.h"
#include "geographic_rows.cuh"
#include "pair_rows.cuh"
#include "cugeo/geometry/cuda/cuda_interop/geometry_operations.h"

#include <cuda_runtime.h>

#include <algorithm>

namespace {

namespace distance = cugeo_geometry_cuda::distance;
namespace geographic = cugeo_geometry_cuda::geometry::geographic_rows;

constexpr unsigned kThreads = 128;

distance::Side side_of(const cugeo_geometry_cuda_cpp_distance_operand& operand) {
    distance::Side side;
    side.points = operand.points;
    side.regions = cugeo_geometry_cuda::geometry::region_view(operand.zones);
    side.region = operand.region != 0;
    return side;
}

// The operand row of pair `i`: UINT64_MAX for a missing operand (NULL).
__device__ __forceinline__ uint64_t operand_row(const cugeo_geometry_cuda_cpp_distance_operand& operand,
                                                uint64_t i) {
    return operand.rows ? operand.rows[i] : operand.row;
}

__device__ __forceinline__ int32_t operand_label(const cugeo_geometry_cuda_cpp_distance_operand& operand,
                                                uint64_t row) {
    const auto* labels=operand.region ? operand.zones.row_srid : operand.points.row_srid;
    const auto scalar=operand.region ? operand.zones.identity.srid : operand.points.identity.srid;
    const auto slot=operand.region ? operand.zones.operand_rows.slot(row) : operand.points.operand_rows.slot(row);
    return labels ? labels[slot] : scalar;
}

template<bool geography_shapes>
__device__ __forceinline__ uint8_t operand_state(const cugeo_geometry_cuda_cpp_distance_operand& operand,
                                                  const distance::Side& side, uint64_t row) {
    if constexpr (geography_shapes) {
        if (operand.encoded.states) return operand.encoded.states[row];
    }
    return distance::state(side, row);
}


// One warp measures each planar region pair; with kPoints each lane
// measures its own Point pair, in either metric mode. Every
// lane of a warp runs the same steps, so the ballots see the whole warp.
template <bool kPoints, bool kGeography = false>
__global__ void __launch_bounds__(kThreads)
    pairs(cugeo_geometry_cuda_cpp_distance_operand left, distance::Side left_side,
          cugeo_geometry_cuda_cpp_distance_operand right, distance::Side right_side, uint64_t count,
          uint32_t mode, uint32_t distance_mode, const uint8_t* modes, bool presence_only,
          cugeo_geometry_cuda_cpp_distance_radius radius, void* values, uint8_t* valid, uint8_t* raised,
          cugeo_geometry_cuda_cpp_distance_control* control) {
    constexpr uint64_t width = kPoints ? 32 : 1;
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = (uint64_t(gridDim.x) * blockDim.x) >> 5;
    const bool dwithin = mode == CUGEO_GEOMETRY_CUDA_CPP_DISTANCE_DWITHIN;
    bool mixed_seen = false, negative = false;
    unsigned long long written_valid = 0;
    for (uint64_t base = ((uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5) * width;
         base < count; base += warps * width) {
        const uint64_t i = kPoints ? base + lane : base;
        const bool owner = i < count && (kPoints || lane == 0);
        const auto l = i < count ? operand_row(left, i) : UINT64_MAX;
        const auto r = i < count ? operand_row(right, i) : UINT64_MAX;
        const auto bad = cugeo_geometry_cuda::pair_rows::bad_key(l, left.extent, r, right.extent, i);
        if (bad != ~0ull && owner) atomicMin(&control->bad_key, bad);
        const bool in_range = i < count && bad == ~0ull;
        const uint8_t ls =
            !in_range || l == UINT64_MAX ? CUGEO_GEOMETRY_CUDA_NULL : operand_state<kGeography && !kPoints>(left, left_side, l);
        const uint8_t rs =
            !in_range || r == UINT64_MAX ? CUGEO_GEOMETRY_CUDA_NULL : operand_state<kGeography && !kPoints>(right, right_side, r);
        const uint32_t pair_mode = modes && in_range ? modes[i] : distance_mode;
        const bool known_mode = pair_mode == CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHERE ||
                                pair_mode == CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHEROID;
        if (modes && in_range && owner && pair_mode && !known_mode)
            atomicMin(&control->first_bad_mode, static_cast<unsigned long long>(i));
        const bool here = ls != CUGEO_GEOMETRY_CUDA_NULL && rs != CUGEO_GEOMETRY_CUDA_NULL &&
                          (!dwithin || !radius.valid || radius.valid[i]) &&
                          (!modes || known_mode);
        const double tolerance =
            here && dwithin && radius.radii ? radius.radii[i] : radius.value;
        const bool refused = here && dwithin && !kGeography && tolerance < 0;
        // Only per-value operands carry row labels; differing uniform SRIDs
        // arrive as presence_only.
        const bool labelled=(left.region ? left.zones.row_srid : left.points.row_srid) ||
                            (right.region ? right.zones.row_srid : right.points.row_srid);
        const bool mixed=here && !refused &&
            (presence_only || (labelled && operand_label(left,l)!=operand_label(right,r)));
        // Pairs rise with the lane, so the lowest set lane is the step's
        // earliest pair.
        const unsigned mixes = __ballot_sync(~0u, mixed), refusals = __ballot_sync(~0u, refused);
        if (mixes && lane == 0 && !mixed_seen)
            atomicMin(&control->first_mixed, base + __ffs(mixes) - 1);
        if (refusals && lane == 0 && !negative)
            atomicMin(&control->first_negative, base + __ffs(refusals) - 1);
        mixed_seen = mixed_seen || mixes;
        negative = negative || refusals;
        bool defined = here && !refused && !mixed;
        double best = cugeo_geometry_cuda::proximity::initial_distance;
        bool geography_within = false;
        bool evaluation_failure=false;
        auto evaluated_left=left_side,evaluated_right=right_side;
        evaluated_left.evaluation_failure=&evaluation_failure;
        evaluated_right.evaluation_failure=&evaluation_failure;
        if (defined && ls == CUGEO_GEOMETRY_CUDA_NONEMPTY && rs == CUGEO_GEOMETRY_CUDA_NONEMPTY) {
            if constexpr (kGeography && !kPoints) {
                const geographic::Row a{&left_side, left.encoded.states ? &left.encoded : nullptr, l};
                const geographic::Row b{&right_side, right.encoded.states ? &right.encoded : nullptr, r};
                const bool sphere = pair_mode == CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHERE;
                const auto result = geographic::measure(a, b, lane, geographic::Metric{sphere, dwithin, tolerance});
                const bool needs_refinement = dwithin
                    ? tolerance >= 0. && !result.inside_radius && result.unresolved
                    : !result.inside_radius && (sphere ? result.unresolved
                        : result.topology_unresolved ||
                          !(result.upper - result.lower <= cugeo_geometry_cuda::geometry::spheroid_arc::tolerance));
                if (owner) {
                    if (result.invalid) atomicMin(&control->first_unsupported, static_cast<unsigned long long>(i));
                    if (result.antipodal) atomicMin(&control->first_antipodal, static_cast<unsigned long long>(i));
                    if (needs_refinement) atomicMin(&control->first_refinement, static_cast<unsigned long long>(i));
                }
                defined &= !result.invalid && !result.antipodal && !needs_refinement;
                geography_within = tolerance >= 0. && result.inside_radius;
                if (!dwithin && defined) best = result.lower + (result.upper - result.lower) * .5;
            } else if constexpr (kGeography) {
                const auto lp = distance::part_of(left_side, l, distance::part_begin(left_side, l));
                const auto rp = distance::part_of(right_side, r, distance::part_begin(right_side, r));
                const cugeo_geometry_cuda::geography::Point a{lp.x, lp.y}, b{rp.x, rp.y};
                if (cugeo_geometry_cuda::geography::normalized(a) && cugeo_geometry_cuda::geography::normalized(b)) {
                    const bool sphere = pair_mode == CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHERE;
                    if (!dwithin) {
                        best = cugeo_geometry_cuda::geography::distance(a, b, sphere);
                    } else if (tolerance >= 0) {
                        if (isinf(tolerance)) {
                            geography_within = true;
                        } else {
                            const auto answer = cugeo_geometry_cuda::geography::point_within(a, b, tolerance, sphere);
                            if (answer == cugeo_geometry_cuda::geography::PointWithin::refine) {
                                atomicMin(&control->first_refinement,
                                          static_cast<unsigned long long>(i));
                                defined = false;
                            } else {
                                geography_within = answer == cugeo_geometry_cuda::geography::PointWithin::within;
                            }
                        }
                    }
                } else {
                    atomicMin(&control->first_unsupported, static_cast<unsigned long long>(i));
                    defined = false;
                }
            } else if constexpr (kPoints) {
                const auto lp=left.points.operand_rows.slot(l);
                const auto rp=right.points.operand_rows.slot(r);
                cugeo_geometry_cuda::proximity::point_metric(best, left.points.coordinates[4 * lp],
                                               left.points.coordinates[4 * lp + 1],
                                               right.points.coordinates[4 * rp],
                                               right.points.coordinates[4 * rp + 1]);
            } else {
                best = distance::rows(evaluated_left, l, evaluated_right, r,
                                      dwithin ? distance::dwithin_goal(tolerance)
                                              : distance::distance_goal(),
                                      lane);
            }
        }
        if (evaluation_failure && owner && !raised)
            atomicMin(&control->first_evaluation_failure,static_cast<unsigned long long>(i));
        defined=defined && !evaluation_failure;
        // EMPTY operands and the sentinel make ST_Distance NULL.
        if (!dwithin) defined = defined && best < cugeo_geometry_cuda::proximity::initial_distance;
        const unsigned written = __ballot_sync(~0u, owner && in_range && defined);
        if (lane == 0) written_valid += __popc(written);
        if (!owner || !in_range) continue;
        if (raised) raised[i] = evaluation_failure;
        if (dwithin) {
            const bool empty = ls == CUGEO_GEOMETRY_CUDA_EMPTY || rs == CUGEO_GEOMETRY_CUDA_EMPTY;
            static_cast<uint8_t*>(values)[i] = defined && !empty &&
                (kGeography ? geography_within : tolerance >= best);
        } else {
            static_cast<double*>(values)[i] = defined ? best : 0.;
        }
        valid[i] = defined;
    }
    if (written_valid) atomicAdd(&control->valid_pairs, written_valid);
}

}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_distance_pairs_ready() {
    cudaFuncAttributes attributes{};
    for (const void* kernel : {reinterpret_cast<const void*>(pairs<false>),
                               reinterpret_cast<const void*>(pairs<true>),
                               reinterpret_cast<const void*>(pairs<true, true>),
                               reinterpret_cast<const void*>(pairs<false, true>)}) {
        if (const auto status = cudaFuncGetAttributes(&attributes, kernel)) return int(status);
    }
    return 0;
}

extern "C" int cugeo_geometry_cuda_cpp_distance_control_init(cugeo_geometry_cuda_cpp_distance_control* control,
                                               void* stream) {
    const auto on = static_cast<cudaStream_t>(stream);
    if (const auto status = cudaMemsetAsync(control, 0xff, sizeof(*control), on)) return int(status);
    return int(cudaMemsetAsync(&control->valid_pairs, 0, sizeof(control->valid_pairs), on));
}

extern "C" int cugeo_geometry_cuda_cpp_distance_pairs(cugeo_geometry_cuda_cpp_distance_operand left,
                                        cugeo_geometry_cuda_cpp_distance_operand right, uint64_t count,
                                        uint32_t mode, uint32_t distance_mode, const uint8_t* modes,
                                        bool presence_only, bool geography_shapes,
                                        cugeo_geometry_cuda_cpp_distance_radius radius, void* values,
                                        uint8_t* valid, uint8_t* raised,
                                        cugeo_geometry_cuda_cpp_distance_control* control, void* stream) {
    if (!count) return 0;
    const bool geography = distance_mode != CUGEO_GEOMETRY_CUDA_DISTANCE_PLANAR;
    const bool points = geography ? !geography_shapes : !left.region && !right.region;
    const uint64_t pairs_per_block = points ? kThreads : kThreads / 32;
    const auto blocks = static_cast<unsigned>(
        std::min<uint64_t>((count + pairs_per_block - 1) / pairs_per_block, uint64_t{1} << 20));
    const auto kernel = geography ? (points ? pairs<true, true> : pairs<false, true>)
                                  : (points ? pairs<true> : pairs<false>);
    kernel<<<blocks, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        left, side_of(left), right, side_of(right), count, mode, distance_mode, modes, presence_only, radius, values,
        valid, raised, control);
    return int(cudaGetLastError());
}
