// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the per-row passes of cugeo_geometry_cuda_geometry_overlay_device before the
// curves: the referenced operand rows' ring facts and boxes, each output
// row's plan, and each clipped row's clip box (contracts/geometry-overlay.md,
// "Clip box").
// Does not own: the curves (region_overlay_curves.cu), the engine
// (region_union.cu), lower-dimension contacts (region_overlay_contacts.cu)
// or the output column (region_overlay_assemble.cu).
#include "region_overlay.h"

#include "../geometry/planar_numerics.cuh"
#include "region_overlay_clip.cuh"
#include "segments/primitives.cuh"
#include "segments/readback.h"
#include "cugeo/geometry/cuda/api.h"
#include "cugeo/geometry/cuda/cuda_interop.h"

#include <cuda/atomic>

#include <algorithm>
#include <optional>

namespace cugeo_geometry_cuda::overlay {
namespace {

namespace planar = cugeo_geometry_cuda::geometry::planar;
using planar::Point;

using segments::grid;
using segments::kThreads;
using segments::last_at_most;
using segments::thread_count;
using segments::thread_index;

__device__ void refuse(Control* control, uint64_t row, Refusal reason) {
    atomicMin(reinterpret_cast<unsigned long long*>(&control->refusal),
              static_cast<unsigned long long>((row << 4) | reason));
}

__device__ uint64_t rings_of(const GeometryColumn& z, uint64_t row) {
    return z.part_rings[z.row_parts[z.operand_rows.offset(row, true)]] - z.part_rings[z.row_parts[z.operand_rows.offset(row, false)]];
}

// Whether a nonempty operand row is overlaid: a Polygon or MultiPolygon in
// XY (else the refusal).
__device__ Refusal overlay_operand(const GeometryColumn& z, uint64_t row) {
    const uint8_t family = z.families[z.operand_rows.slot(row)];
    if (family != 3 && family != 6) return Refusal(kFamily | (family & 7u));
    if (z.dimensions[z.operand_rows.slot(row)] != CUGEO_GEOMETRY_CUDA_XY) return kDimension;
    return kNoRefusal;
}

__global__ void plan_kernel(Operands op, uint32_t operation, const double* left_boxes,
                            const double* right_boxes, Plan* plans, uint64_t* ring_counts,
                            Control* control) {
    for (uint64_t i = thread_index(); i < op.rows; i += thread_count()) {
        Plan plan{};
        ring_counts[i] = 0;
        if (i == 0) ring_counts[op.rows] = 0;
        const uint64_t a = op.left_rows ? op.left_rows[i] : i;
        const uint64_t b = op.right_rows ? op.right_rows[i] : i;
        plan.row[0] = a;
        plan.row[1] = b;
        plan.source[0] = kLeft;
        plan.source[1] = kRight;
        const bool null_row = a == CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW || b == CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW;
        if (!null_row && (a >= op.left.rows || b >= op.right.rows)) {
            refuse(control, i, kRowRange);
            plans[i] = plan;
            continue;
        }
        if (null_row || op.left.states[op.left.operand_rows.slot(a)] == CUGEO_GEOMETRY_CUDA_NULL || op.right.states[op.right.operand_rows.slot(b)] == CUGEO_GEOMETRY_CUDA_NULL) {
            plan.kind = kNullRow;
            plans[i] = plan;
            continue;
        }
        const bool empty_a = op.left.states[op.left.operand_rows.slot(a)] == CUGEO_GEOMETRY_CUDA_EMPTY;
        const bool empty_b = op.right.states[op.right.operand_rows.slot(b)] == CUGEO_GEOMETRY_CUDA_EMPTY;
        // The reference returns an operand verbatim when one is EMPTY: the
        // EMPTY operand (intersection, b first), the left operand
        // (difference) or the other operand (union: b when a is EMPTY;
        // symmetric difference: a when b is EMPTY).
        int copy = -1;
        if (empty_a || empty_b) {
            switch (operation) {
                case kIntersection: copy = empty_b ? kRight : kLeft; break;
                case kDifference: copy = kLeft; break;
                case kUnion: copy = empty_a ? kRight : kLeft; break;
                default: copy = empty_b ? kLeft : kRight; break;
            }
        }
        if (copy >= 0) {
            plan.kind = kCopy;
            plan.source[0] = uint8_t(copy);
            plan.row[0] = copy == kLeft ? a : b;
            plans[i] = plan;
            continue;
        }
        Refusal reason = overlay_operand(op.left, a);
        if (reason == kNoRefusal) reason = overlay_operand(op.right, b);
        if (reason != kNoRefusal) {
            refuse(control, i, reason);
            plans[i] = plan;
            continue;
        }
        const double* p = left_boxes + 4 * op.left.operand_rows.slot(a);
        const double* q = right_boxes + 4 * op.right.operand_rows.slot(b);
        const bool disjoint = q[0] > p[2] || q[2] < p[0] || q[1] > p[3] || q[3] < p[1];
        if (disjoint && (operation == kUnion || operation == kSymDifference)) {
            // The reference returns both operands' parts as one collection,
            // verbatim.
            plan.kind = kConcat;
        } else {
            plan.kind = kOverlay;
            plan.source[0] = kEngine;
            plan.row[0] = i;
            // Operands with disjoint boxes intersect in EMPTY.
            if (!(disjoint && operation == kIntersection)) {
                ring_counts[i] = rings_of(op.left, a) + rings_of(op.right, b);
                atomicAdd(reinterpret_cast<unsigned long long*>(&control->overlay_rows), 1ull);
            }
        }
        plans[i] = plan;
    }
}

// The intersection area plan: curves only where the intersection may have
// area (see plan_area_rows).
__global__ void area_plan_kernel(Operands op, const double* left_boxes,
                                 const double* right_boxes, uint64_t* ring_counts,
                                 Control* control) {
    for (uint64_t i = thread_index(); i < op.rows; i += thread_count()) {
        ring_counts[i] = 0;
        if (i == 0) ring_counts[op.rows] = 0;
        const uint64_t a = op.left_rows ? op.left_rows[i] : i;
        const uint64_t b = op.right_rows ? op.right_rows[i] : i;
        if (a == CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW || b == CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW) continue;
        if (a >= op.left.rows || b >= op.right.rows) {
            refuse(control, i, kRowRange);
            continue;
        }
        if (op.left.states[op.left.operand_rows.slot(a)] != CUGEO_GEOMETRY_CUDA_NONEMPTY || op.right.states[op.right.operand_rows.slot(b)] != CUGEO_GEOMETRY_CUDA_NONEMPTY)
            continue;
        const auto areal = [](uint8_t family) { return family == 3 || family == 6; };
        if (!areal(op.left.families[op.left.operand_rows.slot(a)]) || !areal(op.right.families[op.right.operand_rows.slot(b)])) continue;
        const double* p = left_boxes + 4 * op.left.operand_rows.slot(a);
        const double* q = right_boxes + 4 * op.right.operand_rows.slot(b);
        if (!(p[2] > q[0] && q[2] > p[0] && p[3] > q[1] && q[3] > p[1])) continue;
        ring_counts[i] = rings_of(op.left, a) + rings_of(op.right, b);
        atomicAdd(reinterpret_cast<unsigned long long*>(&control->overlay_rows), 1ull);
    }
}

constexpr unsigned kFull = 0xffffffffu;
constexpr int kWarps = kThreads / 32;

using clip::Box;

// Full-warp fold (every lane calls it).
__device__ Box warp_box(Box b) {
    for (int o = 16; o; o >>= 1) {
        b = segments::merge(b, Box{__shfl_xor_sync(kFull, b.min_x, o),
                                   __shfl_xor_sync(kFull, b.min_y, o),
                                   __shfl_xor_sync(kFull, b.max_x, o),
                                   __shfl_xor_sync(kFull, b.max_y, o)});
    }
    return b;
}

// The rows output rows reference (an out-of-range row is refused by the
// plan).
__global__ void mark_rows_kernel(Operands op, uint8_t* left_rows, uint8_t* right_rows) {
    for (uint64_t i = thread_index(); i < op.rows; i += thread_count()) {
        const uint64_t a = op.left_rows ? op.left_rows[i] : i;
        const uint64_t b = op.right_rows ? op.right_rows[i] : i;
        if (a < op.left.rows) left_rows[op.left.operand_rows.slot(a)] = 1;
        if (b < op.right.rows) right_rows[op.right.operand_rows.slot(b)] = 1;
    }
}

// The rings of marked rows. A warp per row, its lanes striding over the
// row's rings.
__global__ void wanted_rings_kernel(GeometryColumn z, const uint8_t* rows, uint8_t* wanted) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = thread_count() >> 5;
    for (uint64_t row = thread_index() >> 5; row < z.storage_rows(); row += warps) {
        if (!rows[row]) continue;
        const uint64_t end = z.part_rings[z.row_parts[row + 1]];
        for (uint64_t ring = z.part_rings[z.row_parts[row]] + lane; ring < end; ring += 32)
            wanted[ring] = 1;
    }
}

// The XY box of every referenced row (+-inf when not NONEMPTY): the fold of
// its rings' boxes. A warp per row, its lanes striding over the row's rings.
__global__ void boxes_kernel(GeometryColumn zones, const uint8_t* referenced,
                             const Box* ring_boxes, double* boxes) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = thread_count() >> 5;
    for (uint64_t row = thread_index() >> 5; row < zones.storage_rows(); row += warps) {
        if (!referenced[row]) continue;
        Box box = segments::empty_box();
        if (zones.states[row] == CUGEO_GEOMETRY_CUDA_NONEMPTY) {
            const uint64_t end = zones.part_rings[zones.row_parts[row + 1]];
            for (uint64_t r = zones.part_rings[zones.row_parts[row]] + lane; r < end; r += 32)
                box = segments::merge(box, ring_boxes[r]);
        }
        box = warp_box(box);
        if (lane == 0) {
            boxes[4 * row] = box.min_x;
            boxes[4 * row + 1] = box.min_y;
            boxes[4 * row + 2] = box.max_x;
            boxes[4 * row + 3] = box.max_y;
        }
    }
}


// Order-preserving image of a binary64 that is not NaN as an unsigned
// integer (-0 below +0), so atomicMin folds sides in any order to the same
// bits. The identity of the fold, all ones, is a NaN as a value, which
// fmin and fmax ignore.
__device__ uint64_t ordered(double v) {
    const uint64_t u = uint64_t(__double_as_longlong(v));
    return u >> 63 ? ~u : u | (1ull << 63);
}
__device__ double value_of(uint64_t k) {
    return __longlong_as_double((long long)(k >> 63 ? k & ~(1ull << 63) : ~k));
}

// R of output row i: env(a) and env(b) intersected (intersection) or env(a)
// (difference).
__device__ Box result_bound(const Operands& op, uint32_t operation, const double* left_boxes,
                            const double* right_boxes, uint64_t i) {
    const uint64_t a = op.left_rows ? op.left_rows[i] : i;
    const double* p = left_boxes + 4 * op.left.operand_rows.slot(a);
    Box r{p[0], p[1], p[2], p[3]};
    if (operation == kIntersection) {
        const uint64_t b = op.right_rows ? op.right_rows[i] : i;
        const double* q = right_boxes + 4 * op.right.operand_rows.slot(b);
        r = {fmax(r.min_x, q[0]), fmax(r.min_y, q[1]), fmin(r.max_x, q[2]), fmin(r.max_y, q[3])};
    }
    return r;
}

__device__ Box target_of(const Box& r) { return clip::grow(r, clip::margin(clip::magnitude(r))); }

// One operand row's rings and chunks.
struct RowChunks {
    uint64_t ring_begin, ring_end, begin, end;
};
__device__ RowChunks row_chunks(const GeometryColumn& z, const segments::RingFacts& f,
                                uint64_t row) {
    RowChunks c;
    c.ring_begin = z.part_rings[z.row_parts[z.operand_rows.offset(row, false)]];
    c.ring_end = z.part_rings[z.row_parts[z.operand_rows.offset(row, true)]];
    c.begin = f.ring_chunks[c.ring_begin];
    c.end = f.ring_chunks[c.ring_end];
    return c;
}

// The arrays a row's widening reads from one operand: its coordinates
// (stride 4), ring offsets, and ring facts.
struct Side {
    const double* coordinates;
    const uint64_t* ring_coordinates;
    const uint64_t* ring_chunks;
    const Box* group_box;
    const Box* chunk_box;
};
__device__ Side side_of(const GeometryColumn& z, const segments::RingFacts& f) {
    return {z.coordinates, z.ring_coordinates, f.ring_chunks, f.group_box, f.chunk_box};
}

// Folds into w the box of every segment of chunk `chunk` (a segment per
// lane) that meets t.
__device__ void widen_chunk(const Side& s, const RowChunks& rc, uint64_t chunk, const Box& t,
                            Box& w, unsigned lane) {
    const uint64_t ring =
        rc.ring_begin + last_at_most(s.ring_chunks + rc.ring_begin, rc.ring_end - rc.ring_begin,
                                     chunk);
    const uint64_t begin = s.ring_coordinates[ring];
    const uint64_t n = s.ring_coordinates[ring + 1] - begin;
    const uint64_t j = (chunk - s.ring_chunks[ring]) * segments::kChunkPoints + lane;
    if (j + 1 >= n) return;
    const double* xy = s.coordinates + 4 * (begin + j);
    const Point p{xy[0], xy[1]}, q{xy[4], xy[5]};
    if (!clip::meets_segment(t, p, q)) return;
    w = segments::merge(w, segments::merge(segments::point_box(p.x, p.y),
                                           segments::point_box(q.x, q.y)));
}

// Pass one of clip_boxes: item k is slice k % slices of output row
// k / slices, a warp each. A slice takes every slices-th chunk group of the
// row's widened operand rows (both for an intersection, b for a
// difference: a lies in R), skips a group or chunk whose box misses T or
// lies in T (its segments add nothing beyond T), and folds the boxes of the
// segments of the other chunks that meet T. The row's fold is kept as
// ordered (min_x, min_y, -max_x, -max_y) under atomicMin in clips.
// Three blocks an SM: up to 80 registers a thread, which it fits unspilled.
__global__ void __launch_bounds__(kThreads, 3)
    widen_kernel(Operands op, segments::RingFacts left, segments::RingFacts right,
                 uint32_t operation, const double* left_boxes, const double* right_boxes,
                 const uint64_t* row_rings, uint64_t slices, uint64_t* keys) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = thread_count() >> 5;
    const uint64_t items = op.rows * slices;
    for (uint64_t item = thread_index() >> 5; item < items; item += warps) {
        const uint64_t i = item / slices, slice = item % slices;
        if (row_rings[i + 1] == row_rings[i]) continue;
        const Box r = result_bound(op, operation, left_boxes, right_boxes, i);
        if (clip::empty(r)) continue;
        const Box t = target_of(r);
        const uint64_t a = op.left_rows ? op.left_rows[i] : i;
        const uint64_t b = op.right_rows ? op.right_rows[i] : i;
        const RowChunks rb = row_chunks(op.right, right, b);
        const RowChunks ra = operation == kIntersection ? row_chunks(op.left, left, a) : RowChunks{};
        const uint64_t gb0 = rb.begin / segments::kGroupChunks;
        const uint64_t ga0 = ra.begin / segments::kGroupChunks;
        const uint64_t groups_b =
            rb.end == rb.begin ? 0 : (rb.end - 1) / segments::kGroupChunks + 1 - gb0;
        const uint64_t groups_a =
            ra.end == ra.begin ? 0 : (ra.end - 1) / segments::kGroupChunks + 1 - ga0;
        const Side sb = side_of(op.right, right), sa = side_of(op.left, left);
        Box w = segments::empty_box();
        for (uint64_t k = slice; k < groups_b + groups_a; k += slices) {
            const bool in_a = k >= groups_b;
            const Side s{in_a ? sa.coordinates : sb.coordinates,
                         in_a ? sa.ring_coordinates : sb.ring_coordinates,
                         in_a ? sa.ring_chunks : sb.ring_chunks,
                         in_a ? sa.group_box : sb.group_box, in_a ? sa.chunk_box : sb.chunk_box};
            const RowChunks rc{in_a ? ra.ring_begin : rb.ring_begin,
                               in_a ? ra.ring_end : rb.ring_end, in_a ? ra.begin : rb.begin,
                               in_a ? ra.end : rb.end};
            const uint64_t g = in_a ? ga0 + (k - groups_b) : gb0 + k;
            const Box gb = s.group_box[g];
            if (!clip::meets(t, gb) || clip::contains(t, gb)) continue;
            const uint64_t chunk = g * segments::kGroupChunks + lane;
            bool straddles = false;
            if (chunk >= rc.begin && chunk < rc.end) {
                const Box cb = s.chunk_box[chunk];
                straddles = clip::meets(t, cb) && !clip::contains(t, cb);
            }
            for (unsigned mask = __ballot_sync(kFull, straddles); mask; mask &= mask - 1)
                widen_chunk(s, rc, g * segments::kGroupChunks + __ffs(mask) - 1, t, w, lane);
        }
        w = warp_box(w);
        if (lane == 0 && !(w.min_x > w.max_x && w.min_y > w.max_y)) {
            auto* row = reinterpret_cast<unsigned long long*>(keys + 4 * i);
            atomicMin(row, ordered(w.min_x));
            atomicMin(row + 1, ordered(w.min_y));
            atomicMin(row + 2, ordered(-w.max_x));
            atomicMin(row + 3, ordered(-w.max_y));
        }
    }
}

// Pass two of clip_boxes, a thread per output row: C = W grown by the
// margin of W's magnitude, W = T widened by the row's fold; an empty box for
// an empty R and for a row without rings.
__global__ void finish_kernel(Operands op, uint32_t operation, const double* left_boxes,
                              const double* right_boxes, const uint64_t* row_rings,
                              double* clips) {
    for (uint64_t i = thread_index(); i < op.rows; i += thread_count()) {
        double* out = clips + 4 * i;
        const uint64_t* keys = reinterpret_cast<const uint64_t*>(out);
        Box c = segments::empty_box();
        if (row_rings[i + 1] != row_rings[i]) {
            const Box r = result_bound(op, operation, left_boxes, right_boxes, i);
            if (!clip::empty(r)) {
                const Box w = segments::merge(
                    target_of(r), Box{value_of(keys[0]), value_of(keys[1]), -value_of(keys[2]),
                                      -value_of(keys[3])});
                c = clip::grow(w, clip::margin(clip::magnitude(w)));
            }
        }
        out[0] = c.min_x;
        out[1] = c.min_y;
        out[2] = c.max_x;
        out[3] = c.max_y;
    }
}

// A side of a row's clip box that slices of the row share in certify_kernel.
using Clip = cuda::atomic_ref<double, cuda::thread_scope_device>;

// Pass three of clip_boxes: item k is slice k % slices of output row
// k / slices, a warp each, over the chunk groups of the rings C may clip
// (both operands' for an intersection, b's for a difference: a's lie in C).
// A group or chunk whose box holds no segment whose cut computes a
// crossing or an orientation (no NaN, and a box clip::straddles does not
// pass) is skipped; a chunk of a ring C drops or keeps whole is skipped;
// every other segment, a lane each, replays the clip's cut of it
// (clip::certified), its last read to point 0 as the clip reads it. A row
// with a crossing that is not certified gets the whole plane as its clip
// box: each of its rings is kept whole. Warps of other slices of the row may read the clip box while
// one writes it (Clip): a warp that reads some sides of the whole plane
// certifies against a box that holds C, and the row ends with the whole
// plane either way. Two blocks an SM: at three (80 registers a thread) the
// exact orientations of the replay spill.
__global__ void __launch_bounds__(kThreads, 2)
    certify_kernel(Operands op, segments::RingFacts left, segments::RingFacts right,
                   uint32_t operation, const double* left_boxes, const double* right_boxes,
                   const uint64_t* row_rings, uint64_t slices, double* clips) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = thread_count() >> 5;
    const uint64_t items = op.rows * slices;
    for (uint64_t item = thread_index() >> 5; item < items; item += warps) {
        const uint64_t i = item / slices, slice = item % slices;
        if (row_rings[i + 1] == row_rings[i]) continue;
        const Box c{Clip(clips[4 * i]).load(cuda::memory_order_relaxed),
                    Clip(clips[4 * i + 1]).load(cuda::memory_order_relaxed),
                    Clip(clips[4 * i + 2]).load(cuda::memory_order_relaxed),
                    Clip(clips[4 * i + 3]).load(cuda::memory_order_relaxed)};
        if (clip::empty(c)) continue;
        const double m = clip::margin(clip::magnitude(result_bound(op, operation, left_boxes,
                                                                   right_boxes, i)));
        const uint64_t a = op.left_rows ? op.left_rows[i] : i;
        const uint64_t b = op.right_rows ? op.right_rows[i] : i;
        const RowChunks rb = row_chunks(op.right, right, b);
        const RowChunks ra = operation == kIntersection ? row_chunks(op.left, left, a) : RowChunks{};
        const uint64_t gb0 = rb.begin / segments::kGroupChunks;
        const uint64_t ga0 = ra.begin / segments::kGroupChunks;
        const uint64_t groups_b =
            rb.end == rb.begin ? 0 : (rb.end - 1) / segments::kGroupChunks + 1 - gb0;
        const uint64_t groups_a =
            ra.end == ra.begin ? 0 : (ra.end - 1) / segments::kGroupChunks + 1 - ga0;
        bool bad = false;
        for (uint64_t k = slice; k < groups_b + groups_a && !__any_sync(kFull, bad); k += slices) {
            const bool in_a = k >= groups_b;
            const double* coordinates = in_a ? op.left.coordinates : op.right.coordinates;
            const uint64_t* ring_coordinates =
                in_a ? op.left.ring_coordinates : op.right.ring_coordinates;
            const uint64_t* ring_chunks = in_a ? left.ring_chunks : right.ring_chunks;
            const Box* ring_box = in_a ? left.box : right.box;
            const uint64_t ring_begin = in_a ? ra.ring_begin : rb.ring_begin;
            const uint64_t ring_end = in_a ? ra.ring_end : rb.ring_end;
            const uint64_t begin_chunk = in_a ? ra.begin : rb.begin;
            const uint64_t end_chunk = in_a ? ra.end : rb.end;
            const uint64_t g = in_a ? ga0 + (k - groups_b) : gb0 + k;
            if (!(in_a ? left.group_nan[g] : right.group_nan[g]) &&
                !clip::straddles(c, in_a ? left.group_box[g] : right.group_box[g]))
                continue;
            const uint64_t chunk = g * segments::kGroupChunks + lane;
            uint64_t ring = 0;
            bool cut = false;
            if (chunk >= begin_chunk && chunk < end_chunk &&
                ((in_a ? left.chunk_nan[chunk] : right.chunk_nan[chunk]) ||
                 clip::straddles(c, in_a ? left.chunk_box[chunk] : right.chunk_box[chunk]))) {
                ring = ring_begin +
                       last_at_most(ring_chunks + ring_begin, ring_end - ring_begin, chunk);
                cut = !clip::disjoint(c, ring_box[ring]) && !clip::covers(c, ring_box[ring]);
            }
            for (unsigned mask = __ballot_sync(kFull, cut); mask; mask &= mask - 1) {
                const unsigned owner = __ffs(mask) - 1;
                const uint64_t r = __shfl_sync(kFull, ring, owner);
                const uint64_t begin = ring_coordinates[r];
                const uint64_t n = ring_coordinates[r + 1] - begin;
                const uint64_t j =
                    (g * segments::kGroupChunks + owner - ring_chunks[r]) * segments::kChunkPoints +
                    lane;
                if (j + 1 >= n) continue;
                const double* xy = coordinates + 4 * (begin + j);
                const double* to = j + 2 == n ? coordinates + 4 * begin : xy + 4;
                bad = bad || !clip::certified(c, m, Point{xy[0], xy[1]}, Point{to[0], to[1]});
            }
        }
        if (__any_sync(kFull, bad) && lane == 0) {
            Clip(clips[4 * i]).store(-INFINITY, cuda::memory_order_relaxed);
            Clip(clips[4 * i + 1]).store(-INFINITY, cuda::memory_order_relaxed);
            Clip(clips[4 * i + 2]).store(INFINITY, cuda::memory_order_relaxed);
            Clip(clips[4 * i + 3]).store(INFINITY, cuda::memory_order_relaxed);
        }
    }
}

int launched(uint64_t* launches) {
    ++*launches;
    return int(cudaGetLastError());
}

}  // namespace

region_union::Rule rule_of(uint32_t operation) {
    region_union::Rule rule;
    rule.valid_depths = kValidDepths;
    switch (operation) {
        case kIntersection: rule.low = rule.high = kLeftWeight + kRightWeight; break;
        case kDifference: rule.low = rule.high = kLeftWeight; break;
        case kUnion: rule.low = kLeftWeight; rule.high = kLeftWeight + kRightWeight; break;
        default: rule.low = kLeftWeight; rule.high = kRightWeight; break;  // 2 and 3 never occur
    }
    return rule;
}

int operand_facts(const Operands& op, OperandFacts& facts, region_union::Workspace& ws,
                  uint64_t* launches, segments::Readback* shared) {
    facts = OperandFacts{};
    const GeometryColumn& l = op.left;
    const GeometryColumn& r = op.right;
    facts.shared = l.coordinates == r.coordinates && l.row_parts == r.row_parts &&
                   l.part_rings == r.part_rings && l.ring_coordinates == r.ring_coordinates &&
                   l.rows == r.rows && l.rings == r.rings;
    const int columns = facts.shared ? 1 : 2;
    const GeometryColumn* zones[2] = {&l, &r};
    uint8_t* rows[2] = {nullptr, nullptr};
    uint8_t* wanted[2] = {nullptr, nullptr};
    int status = 0;
    for (int c = 0; c < columns && status == 0; ++c) {
        rows[c] = static_cast<uint8_t*>(ws.allocate(zones[c]->storage_rows() ? zones[c]->storage_rows() : 1));
        wanted[c] = static_cast<uint8_t*>(ws.allocate(zones[c]->rings ? zones[c]->rings : 1));
        status = int(cudaMemsetAsync(rows[c], 0, zones[c]->storage_rows(), ws.stream));
        if (status == 0) status = int(cudaMemsetAsync(wanted[c], 0, zones[c]->rings, ws.stream));
    }
    if (status == 0 && op.rows) {
        mark_rows_kernel<<<grid(op.rows), kThreads, 0, ws.stream>>>(op, rows[0],
                                                                    rows[columns - 1]);
        status = launched(launches);
    }
    // Both columns' chunk totals (words 0 and 1) and the longest referenced
    // ring (word 2) in one read.
    static_assert(kFactsWords == 3);
    std::optional<segments::Readback> own;
    segments::Readback& read = shared ? *shared : own.emplace(ws);
    if (status == 0) status = read.fill(2, 1, 0);
    for (int c = 0; c < columns && status == 0; ++c) {
        if (zones[c]->rows) {
            wanted_rings_kernel<<<grid(zones[c]->storage_rows(), kWarps), kThreads, 0, ws.stream>>>(
                *zones[c], rows[c], wanted[c]);
            status = launched(launches);
        }
        auto& column = facts.columns.column[c];
        column = {zones[c]->coordinates, zones[c]->ring_coordinates, zones[c]->rings, 4};
        if (status == 0)
            status = segments::ring_chunks(column, wanted[c], facts.columns.facts[c], ws, launches,
                                           read.word(2));
        if (status == 0) status = read.copy(c, facts.columns.facts[c].ring_chunks + zones[c]->rings);
    }
    if (status == 0) read.fetch();
    facts.longest = read[2];
    for (int c = 0; c < columns && status == 0; ++c) {
        facts.columns.facts[c].chunks = read[c];
        status = segments::ring_chunk_facts(facts.columns.column[c], segments::empty_box(),
                                            facts.columns.facts[c], ws, launches);
    }
    if (facts.shared) {
        facts.columns.column[1] = facts.columns.column[0];
        facts.columns.facts[1] = facts.columns.facts[0];
    }
    facts.referenced[0] = rows[0];
    facts.referenced[1] = rows[columns - 1];
    for (int c = 0; c < columns; ++c)
        if (wanted[c]) ws.release(wanted[c]);
    return status;
}

void release_referenced(OperandFacts& facts, region_union::Workspace& ws) {
    for (int c = 0; c < (facts.shared ? 1 : 2); ++c)
        if (facts.referenced[c]) ws.release(facts.referenced[c]);
    facts.referenced[0] = facts.referenced[1] = nullptr;
}

void release(OperandFacts& facts, region_union::Workspace& ws) {
    segments::release(facts.columns.facts[0], ws);
    if (!facts.shared) segments::release(facts.columns.facts[1], ws);
    release_referenced(facts, ws);
    facts = OperandFacts{};
}

int row_boxes(const Operands& op, const OperandFacts& facts, double* left_boxes,
              double* right_boxes, cudaStream_t stream, uint64_t* launches) {
    const GeometryColumn* zones[2] = {&op.left, &op.right};
    double* boxes[2] = {left_boxes, right_boxes};
    for (int c = 0; c < 2; ++c) {
        if (!zones[c]->rows) continue;
        boxes_kernel<<<grid(zones[c]->storage_rows(), kWarps), kThreads, 0, stream>>>(
            *zones[c], facts.referenced[c], facts.columns.facts[c].box, boxes[c]);
        if (int status = launched(launches)) return status;
    }
    return 0;
}

int plan_rows(const Operands& operands, uint32_t operation, const double* left_boxes,
              const double* right_boxes, Plan* plans, uint64_t* ring_counts, Control* control,
              cudaStream_t stream, uint64_t* launches) {
    if (!operands.rows) return int(cudaMemsetAsync(ring_counts, 0, sizeof(uint64_t), stream));
    plan_kernel<<<grid(operands.rows), kThreads, 0, stream>>>(
        operands, operation, left_boxes, right_boxes, plans, ring_counts, control);
    ++*launches;
    return int(cudaGetLastError());
}

int plan_area_rows(const Operands& operands, const double* left_boxes, const double* right_boxes,
                   uint64_t* ring_counts, Control* control, cudaStream_t stream,
                   uint64_t* launches) {
    if (!operands.rows) return int(cudaMemsetAsync(ring_counts, 0, sizeof(uint64_t), stream));
    area_plan_kernel<<<grid(operands.rows), kThreads, 0, stream>>>(
        operands, left_boxes, right_boxes, ring_counts, control);
    ++*launches;
    return int(cudaGetLastError());
}

int clip_boxes(const Operands& operands, const OperandFacts& facts, uint32_t operation,
               const double* left_boxes, const double* right_boxes, const uint64_t* row_rings,
               double* clips, cudaStream_t stream, uint64_t* launches, uint64_t slices) {
    if (!operands.rows) return 0;
    const segments::RingFacts& left = facts.columns.facts[0];
    const segments::RingFacts& right = facts.columns.facts[1];
    if (slices == 0) {
        // Enough warps per row to hold the device when rows are few, never
        // more than the chunk groups of the operand columns.
        int device = 0, sms = 0, threads = 0;
        int status = int(cudaGetDevice(&device));
        if (status == 0)
            status = int(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
        if (status == 0)
            status = int(cudaDeviceGetAttribute(&threads, cudaDevAttrMaxThreadsPerMultiProcessor,
                                                device));
        if (status) return status;
        const uint64_t resident = uint64_t(sms) * uint64_t(threads) / 32;
        const uint64_t groups = left.groups + (facts.shared ? 0 : right.groups);
        slices = std::max<uint64_t>(1, std::min(resident / operands.rows, groups));
    }
    if (int status = int(cudaMemsetAsync(clips, 0xFF, 32 * operands.rows, stream))) return status;
    widen_kernel<<<grid(operands.rows * slices, kWarps), kThreads, 0, stream>>>(
        operands, left, right, operation, left_boxes, right_boxes, row_rings, slices,
        reinterpret_cast<uint64_t*>(clips));
    if (int status = launched(launches)) return status;
    finish_kernel<<<grid(operands.rows), kThreads, 0, stream>>>(
        operands, operation, left_boxes, right_boxes, row_rings, clips);
    if (int status = launched(launches)) return status;
    certify_kernel<<<grid(operands.rows * slices, kWarps), kThreads, 0, stream>>>(
        operands, left, right, operation, left_boxes, right_boxes, row_rings, slices, clips);
    return launched(launches);
}

}  // namespace cugeo_geometry_cuda::overlay
