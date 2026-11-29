// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Tree-walk KNN bound certificates. Owns the per-query walk of the prepared
// tree that ranks targets by their proved lower distance, k ranks at a time
// in register tiles of at most 32; the subtree path of UPPER certificates
// beyond the seeded register path; and the folds of every LOWER certificate
// and of those UPPER certificates. Does not own seed selection, the seeded
// k <= 32 UPPER fold, page reduction or cursor admission
// (point_region_knn_bound.cu and the provider).

#include "point_region_knn_bound.h"
#include "point_region_knn_bound.cuh"
#include "point_region_knn_witness.cuh"

#include "../geometry/proximity_index.cuh"
#include "../geometry/tree_bounds.cuh"
#include "cugeo/geometry/cuda/api.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cstdint>

namespace {

using cugeo_geometry_cuda::geometry::Box;
using namespace cugeo_geometry_cuda::knn_bound;

constexpr int kWalkThreads = 128;

// A ranked target: the bits of its proved lower distance (nonnegative, so
// the bits order like the values) and its leaf slot, which is unique, so
// equal distances still order totally and a pass can resume after the last
// key it consumed.
struct Key {
    uint64_t value;
    uint64_t node;
};

__device__ __forceinline__ bool before(Key left, Key right) {
    return left.value < right.value ||
           (left.value == right.value && left.node < right.node);
}

// The query point between two floats, lo <= p <= hi on each axis.
struct FloatPoint {
    float xlo, xhi, ylo, yhi;
};

// A float lower bound on the proved FP64 lower distance of every target
// under a node whose policies admit the query (see
// contracts/point-region-knn-bound.md). Every step rounds downward from the
// exact box gap, and the translation guard, twice the general policy's
// (cugeo_geometry_cuda::proximity::gap_guard), covers both that guard and the FP64 gap's
// rounding.
__device__ __forceinline__ float node_lower_float(Box box, FloatPoint p) {
    const float gx = fmaxf(0.0f, fmaxf(__fsub_rd(box.xmin, p.xhi),
                                       __fsub_rd(p.xlo, box.xmax)));
    const float gy = fmaxf(0.0f, fmaxf(__fsub_rd(box.ymin, p.yhi),
                                       __fsub_rd(p.ylo, box.ymax)));
    float gap = fmaxf(gx, gy);
    if (gx != 0.0f && gy != 0.0f)
        gap = fmaxf(gap, __fsqrt_rd(__fadd_rd(__fmul_rd(gx, gx),
                                              __fmul_rd(gy, gy))));
    const float magnitude = fmaxf(
        1.0f,
        fmaxf(fmaxf(fmaxf(fabsf(p.xlo), fabsf(p.xhi)),
                    fmaxf(fabsf(p.ylo), fabsf(p.yhi))),
              fmaxf(fmaxf(fabsf(box.xmin), fabsf(box.xmax)),
                    fmaxf(fabsf(box.ymin), fabsf(box.ymax)))));
    constexpr float twice_scale =
        2.0f * float(cugeo_geometry_cuda::proximity::gap_guard_scale);
    return __fsub_rd(gap, __fmul_ru(twice_scale, magnitude));
}

// A float upper bound on the distance from the query to the farthest point
// of `box`. Every target under a node lies in its box, so its proved lower
// distance, which never exceeds its box gap, is at most this value.
__device__ __forceinline__ float node_far_float(Box box, FloatPoint p) {
    const float dx = fmaxf(__fsub_ru(p.xhi, box.xmin),
                           __fsub_ru(box.xmax, p.xlo));
    const float dy = fmaxf(__fsub_ru(p.yhi, box.ymin),
                           __fsub_ru(box.ymax, p.ylo));
    return __fsqrt_ru(__fadd_ru(__fmul_ru(dx, dx), __fmul_ru(dy, dy)));
}

// Inserts a leaf into an ascending tile when it is eligible, follows the
// last consumed key, precedes the tile's last key and is not already held.
template <int Tile>
__device__ __forceinline__ void offer(Key (&tile)[Tile], Key last,
                                      Key candidate, uint64_t target,
                                      const cugeo_geometry_cuda_prepared_view& view) {
    if (target == UINT64_MAX ||
        view.regions.states[target] != CUGEO_GEOMETRY_CUDA_NONEMPTY ||
        !before(last, candidate) || !before(candidate, tile[Tile - 1]))
        return;
    bool held = false;
#pragma unroll
    for (int rank = 0; rank < Tile; ++rank)
        held = held || tile[rank].node == candidate.node;
    if (held) return;
    tile[Tile - 1] = candidate;
#pragma unroll
    for (int rank = Tile - 1; rank > 0; --rank) {
        if (before(tile[rank], tile[rank - 1])) {
            const auto swap = tile[rank];
            tile[rank] = tile[rank - 1];
            tile[rank - 1] = swap;
        }
    }
}

// Sequential RN addition of n nonnegative terms is at most their exact sum
// times (1 + 2^-53)^(n - 1) <= 1 + (n - 1) * 2^-52 for n <= 2^51, whatever
// the order, so an RU sum of dominating witnesses scaled by this factor
// dominates PostgreSQL's ascending RN float8 sum of the exact outputs.
__device__ __forceinline__ double rounding_margin_up(uint64_t k) {
    return __dadd_ru(1.0, __dmul_ru(double(k - 1), 0x1p-52));
}

// Witnesses whose largest value times k is at most 2^505 keep every
// PostgreSQL float8_accum intermediate finite: each exact output is at most
// the largest witness, so N*x and Sx stay near 2^505, their squares near
// 2^1010, and Sxx at most about 2k times the squared largest witness.
constexpr double kSxxFiniteScaledWitness = 0x1p505;

struct Folds {
    uint64_t taken = 0;
    double lower_sum = 0.0;
    double lower_first = 0.0;
    double lower_kth = 0.0;
    double upper_sum = 0.0;
    double upper_min = INFINITY;
    double upper_max = 0.0;
    bool upper_finite = true;
};

// Sequential RN addition of n nonnegative terms is at least their exact sum
// times (1 - 2^-53)^(n - 1) >= 1 - (n - 1) * 2^-53, whatever the order, so a
// lower sum scaled by this factor stays below PostgreSQL's float8 sum however
// the consumer orders the exact outputs. (n - 1) * 2^-53 is exact.
__device__ __forceinline__ double rounding_margin_down(uint64_t k) {
    return __dsub_rd(1.0, double(k - 1) * 0x1p-53);
}

// Folds one ranked target: its proved lower distance and, for UPPER, the
// directed-up witness bound of the same target.
__device__ __forceinline__ void fold_key(Folds& folds, double distance,
                                         double witness, bool lower) {
    folds.lower_sum = __dadd_rd(folds.lower_sum, distance);
    if (!folds.taken) folds.lower_first = distance;
    folds.lower_kth = distance;
    if (!lower) {
        folds.upper_finite =
            folds.upper_finite && witness >= 0.0 && isfinite(witness);
        folds.upper_sum = __dadd_ru(folds.upper_sum, witness);
        folds.upper_min = fmin(folds.upper_min, witness);
        folds.upper_max = fmax(folds.upper_max, witness);
    }
    ++folds.taken;
}

__device__ __forceinline__ double lower_result(const Folds& folds,
                                               uint64_t k,
                                               uint32_t aggregate) {
    const double sum =
        __dmul_rd(folds.lower_sum, rounding_margin_down(k));
    switch (aggregate) {
    case CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG:
        return __ddiv_rd(sum, double(k));
    case CUGEO_GEOMETRY_CUDA_KNN_BOUND_SUM:
        return sum;
    case CUGEO_GEOMETRY_CUDA_KNN_BOUND_MIN:
        return folds.lower_first;
    default:
        return folds.lower_kth;
    }
}

__device__ __forceinline__ double upper_result(const Folds& folds,
                                               uint64_t k,
                                               uint32_t aggregate) {
    if (!folds.upper_finite) return INFINITY;
    if (aggregate == CUGEO_GEOMETRY_CUDA_KNN_BOUND_MIN) return folds.upper_min;
    if (aggregate == CUGEO_GEOMETRY_CUDA_KNN_BOUND_MAX) return folds.upper_max;
    const double sum = __dmul_ru(folds.upper_sum, rounding_margin_up(k));
    if (!isfinite(sum)) return INFINITY;
    if (aggregate == CUGEO_GEOMETRY_CUDA_KNN_BOUND_SUM) return sum;
    if (!(__dmul_ru(folds.upper_max, double(k)) <= kSxxFiniteScaledWitness))
        return INFINITY;
    return __ddiv_ru(sum, double(k));
}

// The key of one leaf: its proved lower distance (LOWER) or its witness
// bound (UPPER, point_region_knn_witness.cuh). An UPPER leaf the float
// screen shows cannot precede the tile's last key gets +INFINITY.
template <bool Upper, bool Refine>
__device__ __forceinline__ uint64_t leaf_key(
    const cugeo_geometry_cuda_prepared_view& view, uint64_t target, Box box,
    uint8_t policies, double x, double y, uint64_t bound) {
    if (!Upper)
        return witness_bits(
            cugeo_geometry_cuda::proximity_index::lower_distance(box, policies, x, y));
    return witness_bits(upper_witness<Refine>(view, target, box, x, y,
                                              witness_value(bound)));
}

// One query walks the tree once per tile of ranks, nearer child first, so
// the tile's last key, and with it the pruning bound, turns local within
// the first descent. Pass p keeps, in an ascending register tile, the
// smallest keys after the last key of pass p - 1: a node whose proved lower
// distance exceeds the tile's last key can hold none of them (every key is
// at least its leaf's lower distance), and for LOWER, from the second pass
// on, a node whose farthest point is nearer than the last consumed distance
// holds only consumed keys. The passes therefore yield the k smallest keys
// in ascending order: the k smallest proved lower distances, or the k
// smallest witness bounds over all eligible targets. Tile slots beyond this
// pass's quota hold (0, 0), which precedes every leaf key, so the last slot
// is always the quota-th real key.
//
// A LOWER range caps every tile's empty slots at the range: the walk never
// descends beyond it, and when a tile ends short, every target not yet taken
// lies beyond the range and folds as the range itself.
template <int Tile, bool Upper, bool Refine>
__global__ void __launch_bounds__(kWalkThreads, 1) walk_certificates(
    cugeo_geometry_cuda_rt_points points, cugeo_geometry_cuda_prepared_view view, CertificatePage page,
    uint64_t position_begin, uint64_t query_count, uint64_t k,
    uint32_t aggregate, double lower_range, bool coordinate_compatible,
    const uint8_t* index_flags, const uint64_t* seed_targets,
    uint64_t* query_rows, double* certificates) {
    const auto extent = root_box(view);
    const bool index_admitted = admitted_index(view, index_flags);
    const auto* bounds = static_cast<const Box*>(view.bounds);
    const auto* internal = static_cast<const Box*>(view.tree);
    const auto leaves = view.tree_leaves;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;

    for (uint64_t position = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         position < query_count; position += stride) {
        const auto output = page.output(position_begin + position);
        const auto query = page.query(output);
        bool admitted = coordinate_compatible && index_admitted &&
                        points.states[points.operand_rows.slot(query)] == CUGEO_GEOMETRY_CUDA_NONEMPTY;
        double x = 0.0;
        double y = 0.0;
        if (admitted) {
            x = points.coordinates[4 * points.operand_rows.slot(query)];
            y = points.coordinates[4 * points.operand_rows.slot(query) + 1];
        }
        // Coordinates inside the FP32 range keep every exact distance finite
        // (below 2^130) against targets the admitted index encloses; a root
        // within reach keeps every target eligible.
        const auto query_policies =
            cugeo_geometry_cuda::proximity_index::point_policies(x, y);
        admitted = admitted &&
                   (query_policies & cugeo_geometry_cuda::proximity_index::finite_bounds) &&
                   every_target_eligible(x, y, extent);
        const FloatPoint point{
            __double2float_rd(x), __double2float_ru(x),
            __double2float_rd(y), __double2float_ru(y)};
        Folds folds;
        Key last{0, 0};
        const bool ranged = !Upper && lower_range > 0.0 && isfinite(lower_range);
        const uint64_t empty = ranged ? witness_bits(lower_range) : UINT64_MAX;
        while (admitted && folds.taken < k) {
            const uint64_t quota = min(uint64_t(Tile), k - folds.taken);
            Key tile[Tile];
#pragma unroll
            for (int rank = 0; rank < Tile; ++rank)
                tile[rank] = uint64_t(rank) + quota < uint64_t(Tile)
                                 ? Key{0, 0}
                                 : Key{empty, UINT64_MAX};
            // Below the float image of the last consumed distance, a node
            // holds only consumed keys.
            const float consumed =
                __double2float_rd(witness_value(last.value));
            const auto xf = float(x);
            const auto yf = float(y);
            // UPPER keys name the target row (plus one, so no key collides
            // with the empty slot), which lets the grid cell's seed targets
            // enter the first tile before the descent: their witnesses bound
            // the walk from its first node, and a seed the walk reaches again
            // is already held.
            if (Upper && seed_targets && !folds.taken) {
                const auto base =
                    (grid_axis(y, double(extent.ymin), double(extent.ymax)) *
                         CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_GRID_SIDE +
                     grid_axis(x, double(extent.xmin), double(extent.xmax))) *
                    k;
                for (uint64_t rank = 0; rank < k; ++rank) {
                    const auto target = seed_targets[base + rank];
                    if (target >= view.regions.rows ||
                        !finite_box(bounds[target]))
                        continue;
                    offer(tile, last,
                          Key{leaf_key<true, Refine>(
                                  view, target, bounds[target], 0, x, y,
                                  tile[Tile - 1].value),
                              target + 1},
                          target, view);
                }
            }
            uint64_t node = 1;
            uint64_t first_right = 0;
            while (node) {
                const auto box = cugeo_geometry_cuda::geometry::tree_box(
                    internal, bounds, view.order, leaves, node);
                // A float bound above the tile's last key proves every key
                // under the node follows it; the tile's last key is below
                // the lower-distance cap, so the capped keys do too.
                const bool bounded =
                    tile[Tile - 1].value <
                    witness_bits(cugeo_geometry_cuda::proximity::initial_distance);
                if (!cugeo_geometry_cuda::geometry::present(box) ||
                    (bounded && (index_flags[node] & query_policies) &&
                     node_lower_float(box, point) >
                         __double2float_ru(
                             witness_value(tile[Tile - 1].value))) ||
                    (!Upper && folds.taken &&
                     node_far_float(box, point) < consumed)) {
                    node = cugeo_geometry_cuda::geometry::next_ordered(node, first_right);
                    continue;
                }
                if (node < leaves) {
                    node = cugeo_geometry_cuda::geometry::nearer_child(
                        internal, bounds, view.order, leaves, node, xf, yf,
                        first_right);
                    continue;
                }
                const auto target = view.order[node - leaves];
                if (target != UINT64_MAX &&
                    view.regions.states[target] == CUGEO_GEOMETRY_CUDA_NONEMPTY)
                    offer(tile, last,
                          Key{leaf_key<Upper, Refine>(view, target, box,
                                                      index_flags[node], x,
                                                      y, tile[Tile - 1].value),
                              Upper ? target + 1 : node},
                          target, view);
                node = cugeo_geometry_cuda::geometry::next_ordered(node, first_right);
            }
            uint64_t found = 0;
#pragma unroll
            for (int rank = 0; rank < Tile; ++rank) {
                const auto key = tile[rank];
                if (!key.node || key.node == UINT64_MAX) continue;
                ++found;
                const double value = witness_value(key.value);
                fold_key(folds, value, value, !Upper);
                last = key;
            }
            // Fewer keys than the quota: the rest lie beyond the range, or
            // the query has fewer than k eligible targets and no certificate
            // is proved.
            if (found < quota) {
                while (ranged && folds.taken < k)
                    fold_key(folds, lower_range, lower_range, true);
                break;
            }
        }
        double certificate = Upper ? INFINITY : -INFINITY;
        if (admitted && folds.taken == k)
            certificate = Upper ? upper_result(folds, k, aggregate)
                                : lower_result(folds, k, aggregate);
        query_rows[output] = query;
        certificates[output] = certificate;
    }
}

// Orders the children for the subtree descent: the gap to the box, then,
// for a query inside both boxes, the distance to the box centre, so the
// descent follows the query rather than the left child.
__device__ __forceinline__ float2 descent_key(float x, float y, Box box) {
    if (!cugeo_geometry_cuda::geometry::present(box)) return make_float2(INFINITY, INFINITY);
    const float cx = 0.5f * (box.xmin + box.xmax) - x;
    const float cy = 0.5f * (box.ymin + box.ymax) - y;
    return make_float2(cugeo_geometry_cuda::geometry::approx_near_squared(x, y, box),
                       cx * cx + cy * cy);
}

__device__ __forceinline__ bool descends_before(float2 left, float2 right) {
    return left.x < right.x || (left.x == right.x && left.y < right.y);
}

// UPPER beyond the seeded register path without TIGHT: any k distinct
// eligible targets bound the k nearest, so each query takes them from its
// grid cell's k seeds and one nearby subtree instead of walking the tree,
// as the seeded register path does for k <= 32. The subtree descends toward
// the nearer child while the child still spans k leaves and climbs back
// while it holds fewer than k eligible targets. The k candidates with the
// smallest float witness estimates are kept in tiles of at most 32 ranks (a
// pass per tile over the seeds and the subtree's leaves, resuming after the
// last key taken; a target among both has one key, so it is taken once).
// Only the kept candidates pay for the FP64 witness, and the order-free
// fold makes their order immaterial.
template <int Tile>
__global__ void __launch_bounds__(kWalkThreads, 1) subtree_certificates(
    cugeo_geometry_cuda_rt_points points, cugeo_geometry_cuda_prepared_view view, CertificatePage page,
    uint64_t position_begin, uint64_t query_count, uint64_t k,
    uint32_t aggregate, bool coordinate_compatible,
    const uint8_t* index_flags, const uint64_t* seed_targets,
    uint64_t* query_rows, double* certificates) {
    const auto extent = root_box(view);
    const bool index_admitted = admitted_index(view, index_flags);
    const auto* bounds = static_cast<const Box*>(view.bounds);
    const auto* internal = static_cast<const Box*>(view.tree);
    const auto leaves = view.tree_leaves;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;

    for (uint64_t position = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         position < query_count; position += stride) {
        const auto output = page.output(position_begin + position);
        const auto query = page.query(output);
        bool admitted = coordinate_compatible && index_admitted &&
                        points.states[points.operand_rows.slot(query)] == CUGEO_GEOMETRY_CUDA_NONEMPTY;
        double x = 0.0;
        double y = 0.0;
        if (admitted) {
            x = points.coordinates[4 * points.operand_rows.slot(query)];
            y = points.coordinates[4 * points.operand_rows.slot(query) + 1];
        }
        admitted = admitted &&
                   (cugeo_geometry_cuda::proximity_index::point_policies(x, y) &
                    cugeo_geometry_cuda::proximity_index::finite_bounds) &&
                   every_target_eligible(x, y, extent);
        Folds folds;
        if (admitted) {
            const auto xf = float(x);
            const auto yf = float(y);
            const auto* seeds =
                seed_targets +
                (grid_axis(y, double(extent.ymin), double(extent.ymax)) *
                     CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_GRID_SIDE +
                 grid_axis(x, double(extent.xmin), double(extent.xmax))) *
                    k;
            uint64_t node = 1;
            uint64_t span = leaves;
            while (span / 2 >= k) {
                const auto left = 2 * node;
                const auto near_left = descent_key(
                    xf, yf,
                    cugeo_geometry_cuda::geometry::tree_box(internal, bounds, view.order,
                                              leaves, left));
                const auto near_right = descent_key(
                    xf, yf,
                    cugeo_geometry_cuda::geometry::tree_box(internal, bounds, view.order,
                                              leaves, left + 1));
                node = descends_before(near_right, near_left) ? left + 1
                                                              : left;
                span /= 2;
            }
            for (;;) {
                uint64_t eligible = 0;
                for (uint64_t leaf = node * span; leaf < (node + 1) * span;
                     ++leaf)
                    eligible += witness_target(view, bounds,
                                               view.order[leaf - leaves]);
                if (eligible >= k || node == 1) break;
                node /= 2;
                span *= 2;
            }
            Key last{0, 0};
            while (folds.taken < k) {
                const uint64_t quota = min(uint64_t(Tile), k - folds.taken);
                Key tile[Tile];
#pragma unroll
                for (int rank = 0; rank < Tile; ++rank)
                    tile[rank] = uint64_t(rank) + quota < uint64_t(Tile)
                                     ? Key{0, 0}
                                     : Key{UINT64_MAX, UINT64_MAX};
                for (uint64_t rank = 0; rank < k + span; ++rank) {
                    const auto target =
                        rank < k ? seeds[rank]
                                 : view.order[node * span + (rank - k) -
                                              leaves];
                    if (!witness_target(view, bounds, target)) continue;
                    offer(tile, last,
                          Key{__float_as_uint(witness_estimate(
                                  view, target, bounds[target], x, y)),
                              target + 1},
                          target, view);
                }
                uint64_t found = 0;
#pragma unroll
                for (int rank = 0; rank < Tile; ++rank) {
                    const auto key = tile[rank];
                    if (!key.node || key.node == UINT64_MAX) continue;
                    ++found;
                    const auto target = key.node - 1;
                    const double witness = upper_witness<false>(
                        view, target, bounds[target], x, y, INFINITY);
                    fold_key(folds, witness, witness, false);
                    last = key;
                }
                if (found < quota) break;
            }
        }
        query_rows[output] = query;
        certificates[output] = admitted && folds.taken == k
                                   ? upper_result(folds, k, aggregate)
                                   : INFINITY;
    }
}

__global__ void fold_for_test(const double* distances,
                              const double* witnesses, uint64_t k,
                              uint32_t aggregate, bool lower,
                              double* output) {
    Folds folds;
    for (uint64_t rank = 0; rank < k; ++rank)
        fold_key(folds, distances[rank], witnesses[rank], lower);
    output[0] = lower ? lower_result(folds, k, aggregate)
                      : upper_result(folds, k, aggregate);
    output[1] = lower ? folds.lower_sum : folds.upper_sum;
}

// One thread per probe: the float node bound, the FP64 leaf key and the
// witness bound of each (box, point, policies) triple.
__global__ void probe_for_test(const Box* boxes, const double* points,
                               const uint8_t* policies, uint64_t count,
                               float* node_lower, double* leaf_key,
                               double* witness) {
    const uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= count) return;
    const double x = points[2 * row];
    const double y = points[2 * row + 1];
    const FloatPoint point{__double2float_rd(x), __double2float_ru(x),
                           __double2float_rd(y), __double2float_ru(y)};
    node_lower[row] = node_lower_float(boxes[row], point);
    leaf_key[row] = cugeo_geometry_cuda::proximity_index::lower_distance(
        boxes[row], policies[row], x, y);
    witness[row] = bbox_max_distance_up(x, y, boxes[row]);
}

unsigned blocks_for_queries(uint64_t rows) {
    return static_cast<unsigned>(std::max<uint64_t>(
        1, std::min<uint64_t>(8192, (rows + kWalkThreads - 1) /
                                        kWalkThreads)));
}

}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_point_region_knn_bound_walk_ready(
    uint64_t k, uint32_t direction, int refine, int subtree, uint32_t* tile) {
    if (!tile) return int(cudaErrorInvalidValue);
    *tile = 0;
    if (!k || (direction != CUGEO_GEOMETRY_CUDA_KNN_BOUND_LOWER &&
               direction != CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER))
        return int(cudaErrorInvalidValue);
    const void* kernels[] = {
        reinterpret_cast<const void*>(walk_certificates<8, false, false>),
        reinterpret_cast<const void*>(walk_certificates<16, false, false>),
        reinterpret_cast<const void*>(walk_certificates<32, false, false>),
        reinterpret_cast<const void*>(walk_certificates<8, true, false>),
        reinterpret_cast<const void*>(walk_certificates<16, true, false>),
        reinterpret_cast<const void*>(walk_certificates<32, true, false>),
        reinterpret_cast<const void*>(walk_certificates<8, true, true>),
        reinterpret_cast<const void*>(walk_certificates<16, true, true>),
        reinterpret_cast<const void*>(walk_certificates<32, true, true>),
        reinterpret_cast<const void*>(subtree_certificates<8>),
        reinterpret_cast<const void*>(subtree_certificates<16>),
        reinterpret_cast<const void*>(subtree_certificates<32>)};
    const auto base = subtree ? 9 :
        (direction == CUGEO_GEOMETRY_CUDA_KNN_BOUND_LOWER ? 0 : refine ? 6 : 3);
    // Tile width is an optimization. Retain the proven narrow traversal when
    // this compiler/device spills the wider variant; k and its folds are
    // unchanged. Choose once at cursor creation, before publishing outputs.
    const int preferred = k <= 8 ? 0 : 2;
    for (int width = preferred; width >= 0; --width) {
        cudaFuncAttributes attributes{};
        const auto status = cudaFuncGetAttributes(&attributes, kernels[base + width]);
        if (status != cudaSuccess) return int(status);
        if (!attributes.localSizeBytes) {
            *tile = uint32_t{8} << width;
            return 0;
        }
    }
    return int(cudaErrorInvalidConfiguration);
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_knn_bound_walk(
    const cugeo_geometry_cuda_rt_points* points, const cugeo_geometry_cuda_prepared_view* view,
    const CertificatePage* page, uint64_t position_begin,
    uint64_t query_count, uint64_t k, uint32_t aggregate,
    uint32_t direction, double lower_range, int refine,
    int coordinate_compatible, const uint8_t* index_flags,
    const uint64_t* seed_targets, uint64_t* query_rows,
    double* certificates, uint32_t tile, void* stream) {
    if (!points || !view || !page || !stream || !k || (tile != 8 && tile != 16 && tile != 32) ||
        aggregate < CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG || aggregate > CUGEO_GEOMETRY_CUDA_KNN_BOUND_MAX ||
        (direction != CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER &&
         direction != CUGEO_GEOMETRY_CUDA_KNN_BOUND_LOWER) || !(lower_range >= 0.0) ||
        position_begin > page->rows ||
        query_count > page->rows - position_begin ||
        (query_count && (!query_rows || !certificates)) ||
        (seed_targets && k > CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_SEEDED_MAX_K))
        return int(cudaErrorInvalidValue);
    if (!query_count) return 0;
    const bool lower = direction == CUGEO_GEOMETRY_CUDA_KNN_BOUND_LOWER;
    auto launch = [&](auto kernel) {
        kernel<<<blocks_for_queries(query_count), kWalkThreads, 0,
                 static_cast<cudaStream_t>(stream)>>>(
            *points, *view, *page, position_begin, query_count, k,
            aggregate, lower ? lower_range : 0.0, coordinate_compatible != 0,
            index_flags, lower ? nullptr : seed_targets, query_rows,
            certificates);
    };
    auto tiled = [&](auto narrow, auto medium, auto wide) {
        if (tile == 8) launch(narrow);
        else if (tile == 16) launch(medium);
        else launch(wide);
    };
    if (lower)
        tiled(walk_certificates<8, false, false>, walk_certificates<16, false, false>,
              walk_certificates<32, false, false>);
    else if (refine)
        tiled(walk_certificates<8, true, true>, walk_certificates<16, true, true>,
              walk_certificates<32, true, true>);
    else
        tiled(walk_certificates<8, true, false>, walk_certificates<16, true, false>,
              walk_certificates<32, true, false>);
    return int(cudaGetLastError());
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_knn_bound_subtree(
    const cugeo_geometry_cuda_rt_points* points, const cugeo_geometry_cuda_prepared_view* view,
    const CertificatePage* page, uint64_t position_begin,
    uint64_t query_count, uint64_t k, uint32_t aggregate,
    int coordinate_compatible, const uint8_t* index_flags,
    const uint64_t* seed_targets, uint64_t* query_rows,
    double* certificates, uint32_t tile, void* stream) {
    if (!points || !view || !page || !stream || !k || (tile != 8 && tile != 16 && tile != 32) || !seed_targets ||
        k > CUGEO_GEOMETRY_CUDA_POINT_REGION_KNN_BOUND_SEED_DIRECTORY_MAX_K ||
        aggregate < CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG || aggregate > CUGEO_GEOMETRY_CUDA_KNN_BOUND_MAX ||
        position_begin > page->rows ||
        query_count > page->rows - position_begin ||
        (query_count && (!query_rows || !certificates)))
        return int(cudaErrorInvalidValue);
    if (!query_count) return 0;
    auto launch = [&](auto kernel) {
        kernel<<<blocks_for_queries(query_count), kWalkThreads,
                 0, static_cast<cudaStream_t>(stream)>>>(
            *points, *view, *page, position_begin, query_count, k, aggregate,
            coordinate_compatible != 0, index_flags, seed_targets, query_rows,
            certificates);
    };
    if (tile == 8) launch(subtree_certificates<8>);
    else if (tile == 16) launch(subtree_certificates<16>);
    else launch(subtree_certificates<32>);
    return int(cudaGetLastError());
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_knn_bound_walk_fold_for_test(
    const double* distances, const double* witnesses, uint64_t k,
    uint32_t aggregate, uint32_t direction, double* output, void* stream) {
    if (!distances || !witnesses || !output || !stream || !k ||
        aggregate < CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG || aggregate > CUGEO_GEOMETRY_CUDA_KNN_BOUND_MAX ||
        (direction != CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER &&
         direction != CUGEO_GEOMETRY_CUDA_KNN_BOUND_LOWER))
        return int(cudaErrorInvalidValue);
    fold_for_test<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(
        distances, witnesses, k, aggregate,
        direction == CUGEO_GEOMETRY_CUDA_KNN_BOUND_LOWER, output);
    return int(cudaGetLastError());
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_knn_bound_walk_probe_for_test(
    const void* boxes, const double* points, const uint8_t* policies,
    uint64_t count, float* node_lower, double* leaf_key, double* witness,
    void* stream) {
    if (!stream ||
        (count && (!boxes || !points || !policies || !node_lower ||
                   !leaf_key || !witness)))
        return int(cudaErrorInvalidValue);
    if (!count) return 0;
    probe_for_test<<<unsigned((count + 127) / 128), 128, 0,
                     static_cast<cudaStream_t>(stream)>>>(
        static_cast<const Box*>(boxes), points, policies, count, node_lower,
        leaf_key, witness);
    return int(cudaGetLastError());
}
