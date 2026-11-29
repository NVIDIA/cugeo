// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns the per-target UPPER witness of the KNN bound certificates: the box
// strip bound, or the box corner bound for a target with a hole, a
// coverage-certified interior zero, and directed-up distances to vertices
// found by a budgeted search guided by the target's prepared part,
// edge-block and superblock bounds. The evaluated distance of a part is to
// one of its rings: the shell for a point outside it, else the first hole
// holding the point, else zero. A vertex therefore bounds only the distance
// to its own ring, and a part's distance is bounded by the largest of its
// rings' bounds. Does not own candidate selection, the folds or any launch
// policy (point_region_knn_bound.cu, point_region_knn_bound_walk.cu).

#include "point_region_knn_bound.cuh"

#include "../fragments/prepared_view.h"
#include "../geometry/edge_block_size.h"
#include "../geometry/point_region.cuh"
#include "../geometry/point_region_coverage.cuh"
#include "../geometry/region_layout.h"

#include <cfloat>
#include <cstdint>

namespace cugeo_geometry_cuda::knn_bound {

// Vertices and edge blocks one witness search may examine. A part bounds the
// target once each of its rings has an examined vertex, so the budget only
// trades tightness for time.
constexpr uint32_t kWitnessSearchBudget = 256;

// The target-box translation guard of bbox_max_distance_up
// (contracts/point-region-knn-bound.md, "Witness bound").
__device__ __forceinline__ double witness_guard(double x, double y, Box box) {
    const double magnitude = fmax(
        1.0, fmax(fmax(fabs(x), fabs(y)),
                  fmax(fmax(fabs(double(box.xmin)), fabs(double(box.xmax))),
                       fmax(fabs(double(box.ymin)), fabs(double(box.ymax))))));
    return proximity::gap_guard(magnitude);
}

// Directed-up distance to one vertex plus the guard: it bounds the evaluated
// distance to the vertex's ring exactly as a strip corner does, with the
// vertex itself in place of the corner.
__device__ __forceinline__ double vertex_witness_up(double x, double y,
                                                    double vx, double vy,
                                                    double guard) {
    const double dx = fmax(__dsub_ru(x, vx), __dsub_ru(vx, x));
    const double dy = fmax(__dsub_ru(y, vy), __dsub_ru(vy, y));
    return __dadd_ru(
        __dsqrt_ru(__dadd_ru(__dmul_ru(dx, dx), __dmul_ru(dy, dy))), guard);
}

// A float estimate of the distance from (x, y) to a run of edges whose Y
// range and right end the block records; the part's box supplies the left
// end. It only orders and skips the search, never a witness.
__device__ __forceinline__ float block_gap(float x, float y,
                                           geometry::EdgeBounds block,
                                           float part_xmin) {
    const float gx = fmaxf(fmaxf(part_xmin - x, x - block.xmax), 0.0f);
    const float gy = fmaxf(fmaxf(block.ymin - y, y - block.ymax), 0.0f);
    return __fsqrt_rn(__fadd_rn(__fmul_rn(gx, gx), __fmul_rn(gy, gy)));
}

__device__ __forceinline__ float box_gap(float x, float y, Box box) {
    const float gx = fmaxf(fmaxf(box.xmin - x, x - box.xmax), 0.0f);
    const float gy = fmaxf(fmaxf(box.ymin - y, y - box.ymax), 0.0f);
    return __fsqrt_rn(__fadd_rn(__fmul_rn(gx, gx), __fmul_rn(gy, gy)));
}

// A float estimate of bbox_max_distance_up, or of bbox_corner_distance_up
// when `corner`. It only screens targets whose witness cannot enter the tile;
// a screened target is simply not used.
__device__ __forceinline__ float approx_strip(float x, float y, Box box,
                                              bool corner) {
    const float wx = fmaxf(fabsf(x - box.xmin), fabsf(x - box.xmax));
    const float wy = fmaxf(fabsf(y - box.ymin), fabsf(y - box.ymax));
    if (corner)
        return __fsqrt_rn(__fadd_rn(__fmul_rn(wx, wx), __fmul_rn(wy, wy)));
    const float gx = fminf(fabsf(x - box.xmin), fabsf(x - box.xmax));
    const float gy = fminf(fabsf(y - box.ymin), fabsf(y - box.ymax));
    return __fsqrt_rn(fminf(__fadd_rn(__fmul_rn(gx, gx), __fmul_rn(wy, wy)),
                            __fadd_rn(__fmul_rn(gy, gy), __fmul_rn(wx, wx))));
}

// Whether `target` has a part with a hole, whose distance the box strip does
// not bound (bbox_max_distance_up).
__device__ __forceinline__ bool has_hole(const cugeo_geometry_cuda_prepared_view& view,
                                         uint64_t target) {
    const auto& z = view.regions;
    return geometry::holed_part(z.part_rings, z.row_parts[target],
                                z.row_parts[target + 1]);
}

// The smallest of `best` and the part witnesses of `target` from up to
// kWitnessSearchBudget vertices and edge blocks, in ring order. A part's
// witness is the largest over its rings of the smallest vertex witness of the
// ring; a ring with no examined vertex leaves its part unbounded. A part,
// superblock or block whose float gap already reaches `best` is skipped, and
// so is the rest of a part once a ring reaches `best`; the gaps only steer
// the search.
__device__ __forceinline__ double vertex_witness(
    const cugeo_geometry_cuda_prepared_view& view, uint64_t target, Box box, double x,
    double y, double best) {
    const auto& z = view.regions;
    const auto* parts = static_cast<const Box*>(view.part_bounds);
    const auto* blocks =
        static_cast<const geometry::EdgeBounds*>(view.edges);
    const auto* supers =
        static_cast<const geometry::EdgeBounds*>(view.edge_superblocks);
    constexpr uint64_t kBlock = geometry::edge_block_size;
    constexpr uint64_t kSuper = geometry::edge_superblock_size;
    const float xf = float(x);
    const float yf = float(y);
    const double guard = witness_guard(x, y, box);
    uint32_t budget = kWitnessSearchBudget;
    for (auto part = z.row_parts[target];
         part < z.row_parts[target + 1] && budget; ++part) {
        if (geometry::ringless_part(z.part_rings, part)) continue;
        const Box part_box = parts ? parts[part] : box;
        if (double(box_gap(xf, yf, part_box)) >= best) continue;
        double part_witness = 0.0;
        for (auto ring = z.part_rings[part];
             ring < z.part_rings[part + 1] && part_witness < best; ++ring) {
            const auto first = z.ring_coordinates[ring];
            const auto last = z.ring_coordinates[ring + 1];
            double ring_witness = INFINITY;
            auto vertex = first;
            while (vertex < last && budget) {
                const bool super_start =
                    vertex == first || vertex % kSuper == 0;
                if (supers && super_start &&
                    double(block_gap(xf, yf, supers[vertex / kSuper],
                                     part_box.xmin)) >= best) {
                    vertex = min(last, (vertex / kSuper + 1) * kSuper);
                    continue;
                }
                if (blocks && (vertex == first || vertex % kBlock == 0)) {
                    --budget;
                    if (double(block_gap(xf, yf, blocks[vertex / kBlock],
                                         part_box.xmin)) >= best) {
                        vertex = min(last, (vertex / kBlock + 1) * kBlock);
                        continue;
                    }
                }
                if (!budget) break;
                --budget;
                ring_witness = fmin(
                    ring_witness,
                    vertex_witness_up(x, y, geometry::xy(z, vertex, 0),
                                      geometry::xy(z, vertex, 1), guard));
                ++vertex;
            }
            part_witness = fmax(part_witness, ring_witness);
        }
        best = fmin(best, part_witness);
    }
    return best;
}

// A float estimate of the UPPER witness that only ranks candidates: zero
// inside a certified-interior coverage cell, the strip or corner estimate
// otherwise.
__device__ __forceinline__ float witness_estimate(
    const cugeo_geometry_cuda_prepared_view& view, uint64_t target, Box box, double x,
    double y) {
    const float xf = float(x);
    const float yf = float(y);
    if (box_gap(xf, yf, box) == 0.0f && view.coverage.grids &&
        geometry::coverage_location(view.coverage, target, box, x, y) ==
            geometry::Interior)
        return 0.0f;
    return approx_strip(xf, yf, box, has_hole(view, target));
}

// The UPPER witness of one eligible target with a finite box, or +INFINITY
// when the float screen shows it cannot fall below `bound`. A query inside
// the target's box whose coverage cell is certified Interior has the exact
// distance zero (contracts/proximity-index-proof.md, "Coverage
// certificates"). Otherwise the witness is the strip bound, or the corner
// bound for a target with a hole; with `Refine`, one that is loose against
// the box gap is tightened by the vertex search.
template <bool Refine>
__device__ __forceinline__ double upper_witness(
    const cugeo_geometry_cuda_prepared_view& view, uint64_t target, Box box, double x,
    double y, double bound) {
    const float xf = float(x);
    const float yf = float(y);
    const float gap = box_gap(xf, yf, box);
    if (gap == 0.0f && view.coverage.grids &&
        geometry::coverage_location(view.coverage, target, box, x, y) ==
            geometry::Interior)
        return 0.0;
    const bool corner = has_hole(view, target);
    const float strip_estimate = approx_strip(xf, yf, box, corner);
    const bool loose = Refine && strip_estimate > 1.5f * gap;
    if (!loose && strip_estimate > float(bound) * 1.001f) return INFINITY;
    double witness = corner ? bbox_corner_distance_up(x, y, box)
                            : bbox_max_distance_up(x, y, box);
    if (!(witness >= 0.0) || !isfinite(witness)) return INFINITY;
    if (loose) witness = vertex_witness(view, target, box, x, y, witness);
    return witness >= 0.0 && isfinite(witness) ? witness : INFINITY;
}

}  // namespace cugeo_geometry_cuda::knn_bound
