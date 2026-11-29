// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "scalar_region_point_count.h"

#include "../geometry/point_region.cuh"
#include "../geometry/predicate.cuh"
#include "../geometry/profile_bounds.cuh"
#include "../geometry/proximity.cuh"
#include "cugeo/geometry/cuda/api.h"

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cub/block/block_reduce.cuh>

#include <cfloat>
#include <initializer_list>

// Fused scalar-region Point count (and, with a mask output, the per-Point
// predicate values of the same evaluation).
//
// One selected region row is evaluated against a contiguous Point range with
// no prepared index: a strict/CRS/typed-empty guard, the operation-specific
// coarse box test, then the exact point-region location and predicate. The
// exact arithmetic is geometry::step / geometry::edge_step from
// point_region.cuh, unchanged; this file only schedules it.
//
// Two exact schedules produce the same location:
//  * light regions: one thread per candidate runs the sequential
//    geometry::step state machine;
//  * heavy regions: one warp per candidate splits every ring's edges across
//    the lanes. Within a ring the sequential machine returns Boundary at the
//    first boundary edge and otherwise needs only the integer winding sum, so
//    a warp OR of boundary hits plus an exact int64 winding reduction is the
//    same value. Ring/part transitions are then applied in the original
//    sequential order (shell outside -> next part; hole interior -> next
//    part; all rings passed -> Interior; parts exhausted -> Outside).
//
// DWithin (operation CUGEO_GEOMETRY_CUDA_DWITHIN, one scalar radius) is a separate kernel
// with the same schedule shape but the proximity profile of the pairs
// classifier (cugeo_geometry_cuda_evaluate_dwithin_pairs), not the topology location:
// its guard is proximity::guard (strict NULL incl. a NULL radius, then a
// negative radius, then CRS, then typed empties), and its exact value is
// proximity::step's traversal. That traversal selects per part one ring by
// distance-specific membership (an outside shell, or the first hole holding
// the point), folds that ring's first-vertex and segment metrics into one
// running minimum starting at the binary32-maximum sentinel, and publishes
// radius >= minimum (0 once the point lies inside a part):
//  * light regions run proximity::step itself, one thread per candidate;
//  * heavy regions split every ring across the warp. Membership is the warp
//    OR of boundary hits plus the exact int64 crossing sum (the sequential
//    ring stops at its first boundary edge, which only makes it a member).
//    Every metric update is `best = min(best, d)` with NaN never lowering
//    the minimum and no negative zero, so lane minima reduced by fmin give
//    the same double in any order. The sequential early exit (best <= radius
//    after a segment) is taken per part instead; the minimum only decreases,
//    so the published value is the same.
// The coarse test is the region box widened by the radius plus a margin
// that provably dominates every rounding of that arithmetic (see
// dwithin_rejects), and is skipped whenever its premises do not hold.
namespace {
namespace cg = cooperative_groups;
using cugeo_geometry_cuda::geometry::Box;
using cugeo_geometry_cuda::geometry::RegionView;
using cugeo_geometry_cuda::geometry::ZonesView;

constexpr unsigned kBlock = 256;
constexpr unsigned kWarpsPerBlock = kBlock / 32;
constexpr unsigned kBoundsBlocks = 32;
constexpr unsigned kMaximumCountBlocks = 65535;
// Rows at or below this vertex count use the per-thread sequential schedule.
constexpr unsigned long long kThreadPathVertices = 64;

// Region rows whose DWithin box rejection is sound: every coordinate inside
// the finite binary32 box profile and every non-degenerate consecutive vertex
// step at least 2^-400 in one axis (so every edge's squared length is a normal
// binary64). Checked over consecutive stored vertices, which includes the
// joins between rings: that is only stricter.
constexpr double kMinimumEdgeExtent = 0x1p-400;

struct MergeBounds {
    __device__ Box operator()(Box a, Box b) const { return cugeo_geometry_cuda::geometry::merge(a, b); }
};

struct RowExtent {
    uint64_t part_begin, part_end, vertex_begin, vertex_end;
    uint8_t state;
};

__device__ __forceinline__ RowExtent row_extent(const RegionView& z, uint64_t row) {
    RowExtent e{};
    e.state = z.states[z.operand_rows.slot(row)];
    e.part_begin = z.row_parts[z.operand_rows.offset(row, false)];
    e.part_end = z.row_parts[z.operand_rows.offset(row, true)];
    e.vertex_begin = z.ring_coordinates[z.part_rings[e.part_begin]];
    e.vertex_end = z.ring_coordinates[z.part_rings[e.part_end]];
    return e;
}

// Identical profile to preparation::region_bounds for one row:
// NULL/EMPTY or partless rows publish an empty box (never admitted), otherwise
// the outward-rounded float box of every vertex in the row. With
// `conditioning`, `flags[block]` also reports a vertex step below
// kMinimumEdgeExtent (DWithin box rejection is then disabled).
__global__ void region_bounds(RegionView z, uint64_t row, Box* partials, int* flags,
                              bool conditioning) {
    using Reduction = cub::BlockReduce<Box, kBlock>;
    __shared__ typename Reduction::TempStorage storage;
    const auto e = row_extent(z, row);
    auto local = cugeo_geometry_cuda::geometry::empty_box();
    int fine_edge = 0;
    if (e.state == CUGEO_GEOMETRY_CUDA_NONEMPTY && e.part_begin != e.part_end) {
        const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
        for (uint64_t v = e.vertex_begin + uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
             v < e.vertex_end; v += stride) {
            const double x = cugeo_geometry_cuda::geometry::xy(z, v, 0), y = cugeo_geometry_cuda::geometry::xy(z, v, 1);
            local = cugeo_geometry_cuda::geometry::merge(local, cugeo_geometry_cuda::geometry::point_box(x, y));
            if (conditioning && v + 1 < e.vertex_end) {
                const double dx = __dsub_rn(cugeo_geometry_cuda::geometry::xy(z, v + 1, 0), x);
                const double dy = __dsub_rn(cugeo_geometry_cuda::geometry::xy(z, v + 1, 1), y);
                fine_edge |= (dx != 0 || dy != 0) && fmax(fabs(dx), fabs(dy)) < kMinimumEdgeExtent;
            }
        }
    }
    const auto tile = Reduction(storage).Reduce(local, MergeBounds{});
    // Every thread reaches this block-wide vote (no divergent early return).
    const int fine_block = __syncthreads_or(fine_edge);
    if (!threadIdx.x) {
        partials[blockIdx.x] = tile;
        flags[blockIdx.x] = fine_block;
    }
}

// Sequential authority: the geometry::step state machine. Images and Exact
// are geometry::step's: without Exact, Undecided when the orientation filter
// leaves an edge undecided.
template <bool Images, bool Exact>
__device__ __forceinline__ int thread_location(const RegionView& z, uint64_t row,
                                               double px, double py) {
    cugeo_geometry_cuda::geometry::State s{};
    s.zone = row;
    s.done = 0;
    cugeo_geometry_cuda::geometry::begin_part<false>(s, z.row_parts[z.operand_rows.offset(row, false)]);
    int location;
    do {
        location = cugeo_geometry_cuda::geometry::step<false, Images, Exact>(s, z, px, py,
                                                              cugeo_geometry_cuda::geometry::NoSkip{});
    } while (location == -1);
    return location;
}

// Warp-cooperative schedule of the same edge_step arithmetic. Every lane of
// the warp must call this with identical (px, py). Images and Exact are
// thread_location's; Undecided is warp-uniform.
template <bool Images, bool Exact>
__device__ int warp_location(const cg::thread_block_tile<32>& warp, const RegionView& z,
                             uint64_t row, const RowExtent& e, double px, double py) {
    if constexpr (Images)
        if (z.imaged(z.operand_rows.slot(row))) return cugeo_geometry_cuda::geometry::imaged_location(z, row, px, py);
    const unsigned lane = warp.thread_rank();
    for (uint64_t part = e.part_begin; part < e.part_end; ++part) {
        const auto first = z.part_rings[part], last = z.part_rings[part + 1];
        for (uint64_t ring = first; ring < last; ++ring) {
            const auto begin = z.ring_coordinates[ring];
            const auto edges = z.ring_coordinates[ring + 1] - begin - 1;
            int64_t winding = 0;
            bool boundary = false, undecided = false;
            for (uint64_t edge = lane; edge < edges; edge += 32) {
                const int step = cugeo_geometry_cuda::geometry::edge_step<Exact>(winding, z, begin + edge, px, py);
                boundary |= step == cugeo_geometry_cuda::geometry::Boundary;
                undecided |= step == cugeo_geometry_cuda::geometry::Undecided;
            }
            if (warp.any(undecided)) return cugeo_geometry_cuda::geometry::Undecided;
            if (warp.any(boundary)) return cugeo_geometry_cuda::geometry::Boundary;
            const bool inside = cg::reduce(warp, winding, cg::plus<int64_t>()) != 0;
            // finish_ring: an outside shell or an interior hole ends this part.
            if ((ring == first) != inside) break;
            if (ring + 1 == last) return cugeo_geometry_cuda::geometry::Interior;
        }
    }
    return cugeo_geometry_cuda::geometry::Outside;
}

// With `values`/`validity` (both or neither), every Point offset also gets
// its SQL value: validity 0 for strict NULL, else the predicate (typed
// empties and coarse-box rejections are FALSE). Each offset is written only
// by the lane that owns it. Images: reads_images.
//
// A Point whose walk the orientation filter leaves undecided is neither
// counted nor marked TRUE here: bit offset % 32 of deferred[offset / 32]
// (zeroed by the launch) records it, and control->undecided is set.
// resolve_points then walks only those Points with the exact sign, so the
// integer tail adds nothing to the registers of the launch every count makes.
template <bool Images>
__global__ void count_points(
    cugeo_geometry_cuda_rt_points p, RegionView z, int32_t region_srid, uint64_t row, uint64_t first_point,
    uint64_t point_count, uint32_t operation, uint32_t operand_order, const Box* partials,
    uint32_t* deferred, cugeo_geometry_cuda_scalar_region_point_count_control* control, uint8_t* values,
    uint8_t* validity) {
    __shared__ Box region_box;
    __shared__ RowExtent extent;
    if (!threadIdx.x) {
        auto box = cugeo_geometry_cuda::geometry::empty_box();
        for (unsigned i = 0; i < kBoundsBlocks; ++i) box = cugeo_geometry_cuda::geometry::merge(box, partials[i]);
        region_box = box;
        extent = row_extent(z, row);
    }
    __syncthreads();
    const auto box = region_box;
    const auto e = extent;
    const bool cooperative = e.vertex_end - e.vertex_begin > kThreadPathVertices;

    auto warp = cg::tiled_partition<32>(cg::this_thread_block());
    const unsigned lane = warp.thread_rank();
    const uint64_t warp_id = uint64_t(blockIdx.x) * kWarpsPerBlock + threadIdx.x / 32;
    const uint64_t warp_stride = uint64_t(gridDim.x) * kWarpsPerBlock * 32;

    unsigned long long matches = 0, evaluated = 0, refinements = 0;
    unsigned long long crs_row = UINT64_MAX;
    bool undecided = false;
    // Warp-uniform tile loop so every lane reaches the warp collectives.
    for (uint64_t base = warp_id * 32; base < point_count; base += warp_stride) {
        const uint64_t offset = base + lane;
        bool candidate = false;
        double px = 0, py = 0;
        if (offset < point_count) {
            const uint64_t point = first_point + offset;
            const bool strict=p.states[p.operand_rows.slot(point)]==CUGEO_GEOMETRY_CUDA_NULL || e.state==CUGEO_GEOMETRY_CUDA_NULL ||
                (operation==CUGEO_GEOMETRY_CUDA_COVERS && (p.states[p.operand_rows.slot(point)]==CUGEO_GEOMETRY_CUDA_EMPTY || e.state==CUGEO_GEOMETRY_CUDA_EMPTY));
            const bool same=strict || (p.row_srid ? p.row_srid[p.operand_rows.slot(point)] : p.identity.srid)==(z.row_srid ? z.row_srid[z.operand_rows.slot(row)] : region_srid);
            const auto guarded = cugeo_geometry_cuda::geometry::guard(operation, p.states[p.operand_rows.slot(point)], e.state, same);
            if (values != nullptr) {
                values[offset] = 0;
                validity[offset] = guarded != cugeo_geometry_cuda::geometry::NullValue;
            }
            if (guarded == cugeo_geometry_cuda::geometry::CrsError) {
                crs_row = min(crs_row, static_cast<unsigned long long>(point));
            } else if (guarded == cugeo_geometry_cuda::geometry::Evaluate) {
                ++evaluated;
                px = p.coordinates[4 * p.operand_rows.slot(point)];
                py = p.coordinates[4 * p.operand_rows.slot(point) + 1];
                candidate = cugeo_geometry_cuda::geometry::coarse_admits(
                    operation, cugeo_geometry_cuda::geometry::point_region_box(px, py), box);
                refinements += candidate;
            }
        }
        if (!cooperative) {
            if (candidate) {
                const int location = thread_location<Images, false>(z, row, px, py);
                if (location == cugeo_geometry_cuda::geometry::Undecided) {
                    atomicOr(&deferred[offset / 32], 1u << lane);
                    undecided = true;
                    continue;
                }
                if (cugeo_geometry_cuda::geometry::predicate(location, operation, operand_order,
                                               z.families[z.operand_rows.slot(row)])) {
                    ++matches;
                    if (values != nullptr) values[offset] = 1;
                }
            }
            continue;
        }
        for (unsigned pending = warp.ballot(candidate); pending; pending &= pending - 1) {
            const unsigned source = __ffs(pending) - 1;
            const double qx = warp.shfl(px, source), qy = warp.shfl(py, source);
            const int location = warp_location<Images, false>(warp, z, row, e, qx, qy);
            if (location == cugeo_geometry_cuda::geometry::Undecided) {
                if (!lane) {
                    atomicOr(&deferred[base / 32], 1u << source);
                    undecided = true;
                }
                continue;
            }
            if (lane == source &&
                cugeo_geometry_cuda::geometry::predicate(location, operation, operand_order, z.families[z.operand_rows.slot(row)])) {
                ++matches;
                if (values != nullptr) values[offset] = 1;
            }
        }
    }
    if (undecided) atomicOr(&control->undecided, 1u);

    using Sum = cub::BlockReduce<unsigned long long, kBlock>;
    __shared__ typename Sum::TempStorage storage;
    const auto block_matches = Sum(storage).Sum(matches);
    __syncthreads();
    const auto block_evaluated = Sum(storage).Sum(evaluated);
    __syncthreads();
    const auto block_refinements = Sum(storage).Sum(refinements);
    if (!threadIdx.x) {
        if (block_matches) atomicAdd(&control->matches, block_matches);
        if (block_evaluated) atomicAdd(&control->evaluated, block_evaluated);
        if (block_refinements) atomicAdd(&control->refinements, block_refinements);
        if (!blockIdx.x) {
            control->region_vertices = e.vertex_end - e.vertex_begin;
            control->warp_cooperative = cooperative;
        }
    }
    // CRS mismatches are rare terminal errors; one atomic per offending thread.
    if (crs_row != UINT64_MAX) atomicMin(&control->crs_error_row, crs_row);
}

// Counts and marks the Points count_points<Images> deferred, on the same
// stream after it: returns at once unless control->undecided is set, else
// reads the range's deferred words and walks only the Points they hold, with
// the exact sign and count_points' schedule (a held Point passed its guard and
// coarse box there).
template <bool Images>
__global__ void resolve_points(
    cugeo_geometry_cuda_rt_points p, RegionView z, uint64_t row, uint64_t first_point, uint64_t point_count,
    uint32_t operation, uint32_t operand_order, const uint32_t* deferred,
    cugeo_geometry_cuda_scalar_region_point_count_control* control, uint8_t* values) {
    if (!*static_cast<volatile uint32_t*>(&control->undecided)) return;
    __shared__ RowExtent extent;
    if (!threadIdx.x) extent = row_extent(z, row);
    __syncthreads();
    const auto e = extent;
    const bool cooperative = e.vertex_end - e.vertex_begin > kThreadPathVertices;
    const auto family = z.families[z.operand_rows.slot(row)];

    auto warp = cg::tiled_partition<32>(cg::this_thread_block());
    const unsigned lane = warp.thread_rank();
    const uint64_t warp_id = uint64_t(blockIdx.x) * kWarpsPerBlock + threadIdx.x / 32;
    const uint64_t warp_stride = uint64_t(gridDim.x) * kWarpsPerBlock * 32;

    unsigned long long matches = 0;
    for (uint64_t base = warp_id * 32; base < point_count; base += warp_stride) {
        const unsigned word = deferred[base / 32];
        if (!word) continue;
        const uint64_t offset = base + lane;
        const bool held = (word >> lane) & 1u;
        double px = 0, py = 0;
        if (held) {
            const auto slot = p.operand_rows.slot(first_point + offset);
            px = p.coordinates[4 * slot];
            py = p.coordinates[4 * slot + 1];
        }
        if (!cooperative) {
            if (held && cugeo_geometry_cuda::geometry::predicate(thread_location<Images, true>(z, row, px, py),
                                                   operation, operand_order, family)) {
                ++matches;
                if (values != nullptr) values[offset] = 1;
            }
            continue;
        }
        for (unsigned pending = word; pending; pending &= pending - 1) {
            const unsigned source = __ffs(pending) - 1;
            const double qx = warp.shfl(px, source), qy = warp.shfl(py, source);
            const int location = warp_location<Images, true>(warp, z, row, e, qx, qy);
            if (lane == source && cugeo_geometry_cuda::geometry::predicate(location, operation, operand_order, family)) {
                ++matches;
                if (values != nullptr) values[offset] = 1;
            }
        }
    }
    using Sum = cub::BlockReduce<unsigned long long, kBlock>;
    __shared__ typename Sum::TempStorage storage;
    const auto block_matches = Sum(storage).Sum(matches);
    if (!threadIdx.x && block_matches) atomicAdd(&control->matches, block_matches);
}

// ---- DWithin ------------------------------------------------------------

// Sequential authority: the pairs classifier's own proximity::step, run to
// completion by one thread. Returns 1/0, or -2 for a malformed ring extent.
__device__ __forceinline__ int thread_dwithin(const RegionView& z, uint64_t row, double px,
                                              double py, double radius) {
    cugeo_geometry_cuda::proximity::RegionState s{};
    s.zone = row;
    s.part = z.row_parts[z.operand_rows.offset(row, false)];
    int value;
    do {
        value = cugeo_geometry_cuda::proximity::step(s, z, px, py, radius);
    } while (value == -1);
    return value;
}

// Warp-cooperative schedule of thread_dwithin's traversal; every lane of the
// warp must call this with identical (row, px, py, radius). Per part, the
// rings the traversal reaches are located in its order (lanes split the
// edges; a warp OR of boundary edges and an exact int64 crossing sum), the
// ring it selects is measured as its first vertex and every edge reduced by
// a warp minimum, and the walk ends once the minimum reaches the radius. A
// ring extent the traversal would reject returns -2.
__device__ int warp_dwithin(const cg::thread_block_tile<32>& warp, const RegionView& z,
                            uint64_t row, const RowExtent& e, double px, double py,
                            double radius) {
    const unsigned lane = warp.thread_rank();
    const bool point_family = z.families[z.operand_rows.slot(row)] == 1;
    double best = cugeo_geometry_cuda::proximity::initial_distance;
    for (uint64_t part = e.part_begin; part < e.part_end; ++part) {
        const auto first = z.part_rings[part], last = z.part_rings[part + 1];
        if (first == last) continue;
        uint64_t selected = last;
        for (uint64_t ring = first; ring < last; ++ring) {
            const auto begin = z.ring_coordinates[ring], end = z.ring_coordinates[ring + 1];
            const bool point_row = end - begin == 1 && point_family;
            if (end < begin || end > z.vertices || (end - begin < 4 && !point_row)) return -2;
            long long crossings = 0;
            bool boundary = false;
            for (uint64_t v = begin + lane; v + 1 < end; v += 32) {
                const auto edge = cugeo_geometry_cuda::proximity::membership_edge(
                    px, py, cugeo_geometry_cuda::geometry::xy(z, v, 0), cugeo_geometry_cuda::geometry::xy(z, v, 1),
                    cugeo_geometry_cuda::geometry::xy(z, v + 1, 0), cugeo_geometry_cuda::geometry::xy(z, v + 1, 1));
                crossings += edge.crossing;
                boundary = boundary || edge.boundary;
            }
            const bool member =
                warp.any(boundary) || cg::reduce(warp, crossings, cg::plus<long long>()) != 0;
            // finish_membership: an outside shell or a member hole is measured.
            if ((ring == first) != member) {
                selected = ring;
                break;
            }
        }
        if (selected == last) return radius >= 0.;
        const auto begin = z.ring_coordinates[selected], end = z.ring_coordinates[selected + 1];
        double local = best;
        cugeo_geometry_cuda::proximity::point_metric(local, px, py, cugeo_geometry_cuda::geometry::xy(z, begin, 0),
                                       cugeo_geometry_cuda::geometry::xy(z, begin, 1));
        for (uint64_t v = begin + lane; v + 1 < end; v += 32)
            cugeo_geometry_cuda::proximity::segment_metric(
                local, px, py, cugeo_geometry_cuda::geometry::xy(z, v, 0), cugeo_geometry_cuda::geometry::xy(z, v, 1),
                cugeo_geometry_cuda::geometry::xy(z, v + 1, 0), cugeo_geometry_cuda::geometry::xy(z, v + 1, 1));
        best = cg::reduce(warp, local, cg::less<double>());
        if (best <= radius) return 1;
    }
    return radius >= best;
}

// Coarse DWithin rejection: a Point whose gap to the region box exceeds
//   limit = radius + (radius + M) * 2^-40 + 2^-300,
// M the largest magnitude among the box bounds and the Point, is FALSE under
// proximity::step. Premises (else nothing is rejected): 0 <= radius <
// FLT_MAX; a present box with every bound strictly inside the finite binary32
// range (so it holds every vertex exactly; clamped profiles are excluded);
// M <= 2^400; every non-degenerate vertex step of the row at least 2^-400 in
// one axis (the argument below needs only the first three). The gaps are
// rounded down and the limit up, so the true gap G exceeds the exact limit.
// Then:
//  * membership is exact (proximity::membership_edge): a Point outside the
//    box lies on no edge and outside every ring, so every shell is outside,
//    holes are never visited, and no part publishes the inside zero.
//  * metric: every candidate's true distance is at least G, and its
//    published value is within 2^-48 * E + 2^-511 of it, E <= 2*sqrt(2)*M
//    the largest distance from the Point to a vertex of the candidate
//    (proximity.cuh). So it exceeds G - 2^-46 * M - 2^-511.
// Every computed distance therefore exceeds the radius by the 2^-40 margin,
// far above those terms, and the traversal publishes FALSE.
struct DWithinBox {
    double xmin, ymin, xmax, ymax, scale, radius;
    bool active;
};

__device__ DWithinBox dwithin_box(Box box, double radius, bool conditioned) {
    DWithinBox b{box.xmin, box.ymin, box.xmax, box.ymax, 0, radius, false};
    b.scale = fmax(fmax(fabs(b.xmin), fabs(b.xmax)), fmax(fabs(b.ymin), fabs(b.ymax)));
    b.active = conditioned && cugeo_geometry_cuda::geometry::present(box) && b.scale < double(FLT_MAX) &&
               radius >= 0 && radius < double(FLT_MAX);
    return b;
}

__device__ __forceinline__ bool dwithin_rejects(const DWithinBox& b, double px, double py) {
    if (!b.active) return false;
    const double m = fmax(b.scale, fmax(fabs(px), fabs(py)));
    if (!(m <= 0x1p400)) return false;
    const double limit =
        __dadd_ru(b.radius, __dadd_ru(__dmul_ru(__dadd_ru(b.radius, m), 0x1p-40), 0x1p-300));
    return __dsub_rd(b.xmin, px) > limit || __dsub_rd(px, b.xmax) > limit ||
           __dsub_rd(b.ymin, py) > limit || __dsub_rd(py, b.ymax) > limit;
}

// Per-Point ST_DWithin(point, region row, radius) with the pairs classifier's
// guard order: strict NULL (point, region or radius) -> NULL; a negative
// radius on any present pair fails the call; then CRS; typed empties FALSE.
__global__ void dwithin_points(
    cugeo_geometry_cuda_rt_points p, RegionView z, int32_t region_srid, uint64_t row, uint64_t first_point,
    uint64_t point_count, double radius, bool radius_valid, const Box* partials, const int* flags,
    cugeo_geometry_cuda_scalar_region_point_count_control* control, uint8_t* values, uint8_t* validity) {
    __shared__ Box region_box;
    __shared__ RowExtent extent;
    __shared__ int conditioned;
    if (!threadIdx.x) {
        auto box = cugeo_geometry_cuda::geometry::empty_box();
        int fine = 0;
        for (unsigned i = 0; i < kBoundsBlocks; ++i) {
            box = cugeo_geometry_cuda::geometry::merge(box, partials[i]);
            fine |= flags[i];
        }
        region_box = box;
        conditioned = !fine;
        extent = row_extent(z, row);
    }
    __syncthreads();
    const auto e = extent;
    const auto filter = dwithin_box(region_box, radius, conditioned != 0);
    const bool cooperative = e.vertex_end - e.vertex_begin > kThreadPathVertices;

    auto warp = cg::tiled_partition<32>(cg::this_thread_block());
    const unsigned lane = warp.thread_rank();
    const uint64_t warp_id = uint64_t(blockIdx.x) * kWarpsPerBlock + threadIdx.x / 32;
    const uint64_t warp_stride = uint64_t(gridDim.x) * kWarpsPerBlock * 32;

    unsigned long long matches = 0, evaluated = 0, refinements = 0;
    unsigned long long crs_row = UINT64_MAX, malformed_row = UINT64_MAX;
    bool negative_radius = false;
    // Warp-uniform tile loop so every lane reaches the warp collectives.
    for (uint64_t base = warp_id * 32; base < point_count; base += warp_stride) {
        const uint64_t offset = base + lane;
        bool candidate = false;
        double px = 0, py = 0;
        if (offset < point_count) {
            const uint64_t point = first_point + offset;
            const bool strict=p.states[p.operand_rows.slot(point)]==CUGEO_GEOMETRY_CUDA_NULL || e.state==CUGEO_GEOMETRY_CUDA_NULL || !radius_valid || radius<0;
            const bool same=strict || (p.row_srid ? p.row_srid[p.operand_rows.slot(point)] : p.identity.srid)==(z.row_srid ? z.row_srid[z.operand_rows.slot(row)] : region_srid);
            const auto guarded = cugeo_geometry_cuda::proximity::guard(p.states[p.operand_rows.slot(point)], e.state, radius_valid, radius, same);
            if (values != nullptr) {
                values[offset] = 0;
                validity[offset] = guarded != cugeo_geometry_cuda::proximity::Null;
            }
            if (guarded == cugeo_geometry_cuda::proximity::NegativeRadius) {
                negative_radius = true;
            } else if (guarded == cugeo_geometry_cuda::proximity::CrsMismatch) {
                crs_row = min(crs_row, static_cast<unsigned long long>(point));
            } else if (guarded == cugeo_geometry_cuda::proximity::Evaluate) {
                ++evaluated;
                px = p.coordinates[4 * p.operand_rows.slot(point)];
                py = p.coordinates[4 * p.operand_rows.slot(point) + 1];
                candidate = !dwithin_rejects(filter, px, py);
                refinements += candidate;
            }
        }
        if (!cooperative) {
            if (candidate) {
                const int value = thread_dwithin(z, row, px, py, radius);
                if (value < 0) {
                    malformed_row = min(malformed_row, static_cast<unsigned long long>(first_point + offset));
                } else if (value) {
                    ++matches;
                    if (values != nullptr) values[offset] = 1;
                }
            }
            continue;
        }
        for (unsigned pending = warp.ballot(candidate); pending; pending &= pending - 1) {
            const unsigned source = __ffs(pending) - 1;
            const double qx = warp.shfl(px, source), qy = warp.shfl(py, source);
            const int value = warp_dwithin(warp, z, row, e, qx, qy, radius);
            if (lane == source) {
                if (value < 0) {
                    malformed_row = min(malformed_row, static_cast<unsigned long long>(first_point + offset));
                } else if (value) {
                    ++matches;
                    if (values != nullptr) values[offset] = 1;
                }
            }
        }
    }

    using Sum = cub::BlockReduce<unsigned long long, kBlock>;
    __shared__ typename Sum::TempStorage storage;
    const auto block_matches = Sum(storage).Sum(matches);
    __syncthreads();
    const auto block_evaluated = Sum(storage).Sum(evaluated);
    __syncthreads();
    const auto block_refinements = Sum(storage).Sum(refinements);
    const int block_negative = __syncthreads_or(negative_radius);
    if (!threadIdx.x) {
        if (block_matches) atomicAdd(&control->matches, block_matches);
        if (block_evaluated) atomicAdd(&control->evaluated, block_evaluated);
        if (block_refinements) atomicAdd(&control->refinements, block_refinements);
        if (block_negative) atomicOr(&control->negative_radius, 1u);
        if (!blockIdx.x) {
            control->region_vertices = e.vertex_end - e.vertex_begin;
            control->warp_cooperative = cooperative;
        }
    }
    // CRS mismatches and malformed rings are rare terminal errors.
    if (crs_row != UINT64_MAX) atomicMin(&control->crs_error_row, crs_row);
    if (malformed_row != UINT64_MAX) atomicMin(&control->malformed_row, malformed_row);
}

// Scratch: region box partials and their conditioning flags, then (topology)
// count_points' deferred words, one per 32 Points.
constexpr uint64_t kBoundsScratchBytes = uint64_t(kBoundsBlocks) * (sizeof(Box) + sizeof(int));

uint64_t deferred_bytes(uint64_t point_count) {
    return sizeof(uint32_t) * (point_count / 32 + (point_count % 32 != 0));
}

unsigned count_blocks(uint64_t n, uint32_t max_blocks) {
    const uint64_t per_block = uint64_t(kBlock);
    const uint64_t cap = max_blocks && max_blocks < kMaximumCountBlocks ? max_blocks : kMaximumCountBlocks;
    const uint64_t blocks = n / per_block + (n % per_block != 0);
    return static_cast<unsigned>(blocks > cap ? cap : (blocks ? blocks : 1));
}
}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_scalar_region_point_count_ready(uint32_t operation) {
    // Only the kernels this operation launches are checked, so a local-memory
    // spill in the DWithin kernel cannot reject topology counts (or vice versa).
    const bool dwithin = operation == CUGEO_GEOMETRY_CUDA_DWITHIN;
    const void* evaluate = dwithin ? reinterpret_cast<const void*>(dwithin_points)
                                   : reinterpret_cast<const void*>(count_points<false>);
    const void* imaged = dwithin ? evaluate : reinterpret_cast<const void*>(count_points<true>);
    const void* exact = dwithin ? evaluate : reinterpret_cast<const void*>(resolve_points<false>);
    const void* imaged_exact = dwithin ? evaluate : reinterpret_cast<const void*>(resolve_points<true>);
    for (const void* kernel :
         {reinterpret_cast<const void*>(region_bounds), evaluate, imaged, exact, imaged_exact}) {
        cudaFuncAttributes a{};
        const auto e = cudaFuncGetAttributes(&a, kernel);
        if (e || a.localSizeBytes) return e ? int(e) : int(cudaErrorInvalidConfiguration);
    }
    return 0;
}

extern "C" uint64_t cugeo_geometry_cuda_cpp_scalar_region_point_count_scratch_bytes(uint32_t operation,
                                                                       uint64_t point_count) {
    return kBoundsScratchBytes + (operation == CUGEO_GEOMETRY_CUDA_DWITHIN ? 0 : deferred_bytes(point_count));
}

extern "C" uint64_t cugeo_geometry_cuda_cpp_scalar_region_point_count_launches(uint32_t operation,
                                                                  uint64_t point_count) {
    return point_count ? (operation == CUGEO_GEOMETRY_CUDA_DWITHIN ? 2 : 3) : 0;
}

extern "C" int cugeo_geometry_cuda_cpp_scalar_region_point_count_launch(
    const cugeo_geometry_cuda_rt_points* points, const ZonesView* regions, uint64_t region_row,
    uint64_t first_point, uint64_t point_count, uint32_t operation,
    uint32_t operand_order, double radius, uint32_t radius_valid, uint32_t max_blocks,
    uint32_t initialize,
    void* scratch, cugeo_geometry_cuda_scalar_region_point_count_control* control, uint8_t* values,
    uint8_t* validity, void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    if (initialize) {
        auto e = cudaMemsetAsync(control, 0, sizeof(*control), s);
        if (e) return e;
        e = cudaMemsetAsync(&control->crs_error_row, 255, sizeof(control->crs_error_row), s);
        if (e) return e;
        e = cudaMemsetAsync(&control->malformed_row, 255, sizeof(control->malformed_row), s);
        if (e) return e;
    }
    if (!point_count) return 0;
    auto* partials = static_cast<Box*>(scratch);
    auto* flags = reinterpret_cast<int*>(partials + kBoundsBlocks);
    auto* deferred = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(scratch) + kBoundsScratchBytes);
    const bool dwithin = operation == CUGEO_GEOMETRY_CUDA_DWITHIN;
    if (!dwithin) {
        auto e = cudaMemsetAsync(deferred, 0, deferred_bytes(point_count), s);
        if (e) return e;
        if (!initialize) e = cudaMemsetAsync(&control->undecided, 0, sizeof(control->undecided), s);
        if (e) return e;
    }
    region_bounds<<<kBoundsBlocks, kBlock, 0, s>>>(*regions, region_row, partials, flags, dwithin);
    const auto blocks = count_blocks(point_count, max_blocks);
    if (dwithin)
        dwithin_points<<<blocks, kBlock, 0, s>>>(
            *points, *regions, regions->identity.srid, region_row, first_point, point_count, radius,
            radius_valid != 0, partials, flags, control, values, validity);
    else {
        const bool images = cugeo_geometry_cuda::geometry::reads_images(regions->source_families, operation);
        (images ? count_points<true> : count_points<false>)<<<blocks, kBlock, 0, s>>>(
            *points, *regions, regions->identity.srid, region_row, first_point, point_count, operation,
            operand_order, partials, deferred, control, values, validity);
        (images ? resolve_points<true> : resolve_points<false>)<<<blocks, kBlock, 0, s>>>(
            *points, *regions, region_row, first_point, point_count, operation, operand_order,
            deferred, control, values);
    }
    return cudaGetLastError();
}
