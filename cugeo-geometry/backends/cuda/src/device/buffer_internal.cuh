// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the records and stage launchers shared by the buffer curve passes
// (geometry_buffer.cu sequences them): the rows of an operand as
// parts, rings and vertices, each ring's facts, the curve slots (two per
// input ring), the simplification jobs and the point layout between stages.
// Does not own: the per-item curve units (geometry/buffer_curve.cuh) or the
// union of the curves.

#include "geometry_buffer.h"
#include "segments/primitives.cuh"
#include "segments/ring_facts.cuh"
#include "workspace_scope.h"

#include "../geometry/buffer_curve.cuh"
#include "cugeo/geometry/cuda/api.h"

#include <cuda_runtime.h>
#include <stdint.h>

namespace cugeo_geometry_cuda::buffer::detail {

namespace curve = cugeo_geometry_cuda::geometry::buffer_curve;
namespace planar = cugeo_geometry_cuda::geometry::planar;
using planar::Point;
using segments::exclusive_sum;
using region_union::Scope;
using segments::grid;
using segments::kThreads;
using segments::last_at_most;

#ifdef __CUDACC__
// The rows of an operand as parts, rings and vertices; a point column has
// one part and one one-vertex ring per row.
struct Source {
    Operand s;
    __device__ uint8_t state(uint64_t row) const {
        if (row >= s.column.rows || (s.selected != nullptr && s.selected[row] == 0))
            return CUGEO_GEOMETRY_CUDA_NULL;
        return s.column.states[s.column.operand_rows.slot(row)];
    }
    __device__ uint8_t family(uint64_t row) const {
        return s.region ? s.column.families[s.column.operand_rows.slot(row)] : 1;
    }
    __device__ uint64_t parts() const { return s.region ? s.column.parts : s.column.rows; }
    __device__ uint64_t rings() const { return s.region ? s.column.rings : s.column.rows; }
    __device__ uint64_t row_of_part(uint64_t part) const {
        if (!s.region) return part;
        const auto slot = last_at_most(s.column.row_parts, s.column.storage_rows(), part);
        return s.column.operand_rows.source(slot);
    }
    __device__ uint64_t ring_begin(uint64_t part) const {
        return s.region ? s.column.part_rings[part] : part;
    }
    __device__ uint64_t ring_end(uint64_t part) const {
        return s.region ? s.column.part_rings[part + 1] : part + 1;
    }
    __device__ uint64_t vertex_begin(uint64_t ring) const {
        return s.region ? s.column.ring_coordinates[ring] : ring;
    }
    __device__ uint64_t vertex_end(uint64_t ring) const {
        return s.region ? s.column.ring_coordinates[ring + 1] : ring + 1;
    }
    __device__ Point vertex(uint64_t v) const {
        const double* c = s.column.coordinates;
        if (!s.region) v = s.column.operand_rows.slot(v);
        return {c[4 * v], c[4 * v + 1]};
    }
};
#endif

enum Kind : uint8_t { kNone = 0, kPoint = 1, kRing = 2, kLine = 3, kCopy = 4 };

// The fold of a ring's stored vertices (fold_rings): their box, their peak
// (segments::Peak), and over the deduplicated ring p of n points the sum of
// its fan terms X dy - dx Y, (X, Y) = p[k] - p[0] and
// (dx, dy) = p[k + 1] - p[k], k = 1 .. n - 2, whose exact sum is twice its signed area (the ring closed
// from its last point to its first), each from rounded differences with one
// rounded product and one fma, and the sum of their magnitudes
// |X dy| + |dx Y| (`magnitude`, NaN when a stored vertex has a NaN
// ordinate).
// Merging two folds merges boxes and peaks and adds the sums, in any
// order.
struct RingFold {
    segments::Box box;
    segments::Peak peak;
    double sum, magnitude;
};

// What the curve choice needs of an input ring: its repeated-point-free
// sequence (deduplicated[begin, begin + n)), whether that sequence is
// closed, its orientation (ccw, n >= 4; contracts/region-union.md "Buffer
// curves"), and whether |distance| erodes its inner side, measured on the
// stored ring (a polygon's shell or hole) and on the sequence (a closed
// line; line_eroded). `unproven`: the fold's sums did not decide the
// orientation, so a warp per ring did.
struct RingFacts {
    uint64_t begin, n;
    uint8_t closed, ccw, eroded, line_eroded, unproven, reserved[3];
};

// One curve: a ring's offset curve over simplified[out, out + first) on
// `side` (curve::Side); a line's curve over its forward simplification
// (simplified[out, out + first)) and its back simplification
// (simplified[out + n, out + n + second)); a point's circle at `center`; or
// the deduplicated sequence [in, in + n) itself (zero distance). `reverse`:
// written last point first, so the buffered material lies on its right.
struct Slot {
    uint64_t in, n, out, first, second;
    Point center;
    double tolerance;  // simplification tolerance, its sign the ring's side (+ left); a line's > 0
    uint8_t kind;
    int8_t side;
    uint8_t reverse, reserved[5];
};

// The simplification of deduplicated[in, in + n) at |tolerance| on the
// side of its sign into simplified[out, ...); the count lands in
// slot.first (which == 0) or slot.second.
struct Job {
    uint64_t in, n, out, slot;
    double tolerance;
    uint32_t which, reserved;
};

// --- launchers (return a cudaError_t) ---------------------------------------
// Selection (buffer_rows.cu): the rows the curve passes read. `operand`
// itself (rank null) when it has no selection or the selection reads more
// than half its vertices; a compact mapped subrange always gathers. The
// selected rows become a column of their own
// (no selection; its arrays allocated in `scope`) and rank[row] the number
// of selected rows before `row` (rows + 1 entries, in `rank_scope`).
// Downloads the selection's totals (the workspace synchronizes its stream).
struct Selected {
    Operand operand;
    const uint64_t* rank;
};
int select_rows(const Operand& operand, Scope& rank_scope, Scope& scope, Selected& out);

// Rings (buffer_rings.cu).

// keep[v] = 1 when vertex v is not a repeat of the previous vertex of its
// ring (vertices + 1 entries, last 0).
int mark_repeats(const Operand& source, uint64_t vertices, uint64_t* keep,
                 cudaStream_t stream, uint64_t* launches);
// deduplicated[position[v]] = vertex v for every kept vertex (position:
// the scanned keep flags).
int write_deduplicated(const Operand& source, uint64_t vertices,
                       const uint64_t* position, Point* deduplicated, cudaStream_t stream,
                       uint64_t* launches);
// The tails of a column folded by fold_by_cut at a width W = 2^shift stored
// vertices, whole >= W: a ring of at most `whole` stored vertices is one
// segment; a longer one is cut at the multiples of W past its first vertex
// into a first segment of at most W and tails of at most W. Tail t's fold
// is in folds[t], t < (vertices - 1) >> shift, written where the tail holds
// vertices (the segments of a ring after each cut). A non-null folds
// selects ring_facts' join of the tails, whether or not a ring was cut; a
// null one selects none.
struct Tails {
    RingFold* folds = nullptr;
    uint64_t whole = 0;
    unsigned shift = 0;
};
// folds[r] for every ring r: by tiles of stored vertices when folds_by_tile
// holds for the column's rings, stored vertices and the device's SMs, else
// fold_by_segment at fold_width of the same when it is nonzero, else
// fold_by_cut at segment_width cutting rings past kCutWidths widths into
// `tails` from `scope` when the column holds more stored vertices, else
// fold_by_segment a block per ring. The fold of a ring fold_by_cut cut is
// that of its first segment until ring_facts joins its tails.
bool folds_by_tile(uint64_t rings, uint64_t vertices, uint64_t sms);
uint64_t segment_width(uint64_t vertices, uint64_t sms);
uint64_t fold_width(uint64_t rings, uint64_t vertices, uint64_t sms);
// folds[r] for every ring r by one CUB block per segment of at most `width`
// (a power of two) stored vertices, each ring longer than the width cut at
// the multiples of the width past its first vertex, then a warp per cut
// ring that joins its segments' folds; a block per ring when `width` is 0
// or the column has fewer stored vertices than 1 + width.
// SegmentHooks, for tests: join_blocks, when nonzero, launches the join on
// that many blocks instead of a warp per tail; tails, when set, receives
// the (vertices - 1) / width tail folds (the segments after each cut) in
// place of workspace scratch; joins, when set, counts each ring's joins in
// joins[r] (zeroed by the caller).
struct SegmentHooks {
    uint64_t join_blocks = 0;
    RingFold* tails = nullptr;
    unsigned* joins = nullptr;
};
int fold_by_segment(const Operand& source, const uint64_t* position, const Point* deduplicated,
                    RingFold* folds, uint64_t width, Workspace& workspace,
                    SegmentHooks hooks = {});
// folds[r] for every ring r by one block per segment as Tails states (a
// whole ring of at most tails.whole stored vertices, or a cut ring's first
// segment), the tails into tails.folds (non-null). Requires
// tails.whole >= 2^tails.shift.
int fold_by_cut(const Operand& source, const uint64_t* position, const Point* deduplicated,
                RingFold* folds, const Tails& tails, Workspace& workspace);
int fold_rings(const Operand& source, const uint64_t* position, const Point* deduplicated,
               RingFold* folds, Tails& tails, Scope& scope, Workspace& workspace);
// facts[r] for every ring r from its fold (contracts/region-union.md
// "Buffer curves"): a thread per ring, which first joins the tails of a
// ring fold_by_cut cut (tails.folds non-null), then a warp per ring whose
// fold does not decide its orientation.
// FactsHooks, for tests: blocks, when nonzero, launches the thread-per-ring
// pass, which joins, on that many blocks instead of a thread per ring;
// joins, when set, counts each ring's joins in joins[r], and warp_joins,
// when set, the joins by a warp (zeroed by the caller).
struct FactsHooks {
    uint64_t blocks = 0;
    unsigned* joins = nullptr;
    unsigned* warp_joins = nullptr;
};
int ring_facts(const Operand& source, uint64_t rings, double distance,
               const uint64_t* position, const Point* deduplicated, RingFold* folds,
               const Tails& tails, RingFacts* facts, cudaStream_t stream, uint64_t* launches,
               FactsHooks hooks = {});
// The curves of every ring, a thread per ring: slots[2 * ring] and
// slots[2 * ring + 1].
int choose_slots(const Operand& source, const Params& params,
                 const RingFacts* facts, const Point* deduplicated, Slot* slots,
                 cudaStream_t stream, uint64_t* launches);

// Simplification (buffer_simplify.cu): every ring and line slot's
// simplified sequences and their counts.
int simplify_slots(Slot* slots, uint64_t slot_count, const Point* deduplicated, Point* simplified,
                   Workspace& workspace, uint64_t* passes);

// Curve points (buffer_points.cu). Candidates: every point of every curve
// before the vertex filter, slot by slot (slot_begin: slots + 1).
struct Candidates {
    Point* points;
    uint64_t* slot_begin;
    uint64_t count;
};
// The candidates of every slot (a thread per item, then a thread per
// candidate), allocated in `scope`.
int write_candidates(const Params& params, const Slot* slots, uint64_t slot_count,
                     const Point* deduplicated, const Point* simplified, Candidates& out,
                     Scope& scope);
// The vertex filter's tiles: `width` candidates each (a power of two), a
// tile far enough into a long run without anchors walked from at most
// `entries` states it may be entered in (the last kept candidate before it
// at most that far back), any other tile by one thread. valid(): width in
// [32, 32768], entries a multiple of 32 and at most the width, so a tile's
// exit (b - 1 - its last kept candidate, below width + entries) fits 16
// bits and its 2-byte exits, entries per tile, fit rank's 8 bytes per
// candidate.
struct FilterShape {
    uint32_t width, entries;
};
bool valid(FilterShape shape);
// The current device's resident lanes of the entry walks and the cost of a
// wave of them in lone tile walks, and the shape write_curves picks from
// them (filter_shape); a CUDA status.
struct FilterDevice {
    uint64_t lanes, wave;
    FilterShape shape;
};
int filter_device(FilterDevice& out);
// The shape of least cost (buffer_points.cu run_cost) over long runs at
// `lanes` and `wave` (each taken as at least 1): width a power of two in
// [32, 32768], entries = width.
FilterShape filter_shape(uint64_t lanes, uint64_t wave);
// The cutoff entry_kernel's blocks choose (buffer_points.cu choose) from a
// budget of work[0..63] (the lanes walking the tiles (2^j, 2^(j+1)] after
// their run's tile with an anchor) and `longest` at `device`'s lanes, wave
// and width, into `cutoff` (`longest` for no entry walks): the tests'
// entry; a CUDA status.
int filter_cutoff(const uint64_t* work, uint64_t longest, const FilterDevice& device,
                  Workspace& workspace, uint64_t& cutoff);
// The vertex filter and closure over the candidates, then the discard of
// an inverted ring curve (curve::Inversion, against the ring's
// deduplicated sequence), then the curves: curve_points
// (slots + 1, scanned here), *xy allocated from the workspace (released with
// the curves) and written, *points its total. The filter's shape is the
// current device's (filter_device).
int write_curves(const Params& params, const Slot* slots, uint64_t slot_count,
                 const Candidates& candidates, const Point* deduplicated,
                 uint64_t* curve_points, double** xy, uint64_t* points, Workspace& workspace);
// write_curves in tiles of `shape` (the tests' entry; same result for every
// valid shape); cudaErrorInvalidValue for an invalid one.
int write_curves(const Params& params, const Slot* slots, uint64_t slot_count,
                 const Candidates& candidates, const Point* deduplicated,
                 uint64_t* curve_points, double** xy, uint64_t* points, FilterShape shape,
                 Workspace& workspace);

}  // namespace cugeo_geometry_cuda::buffer::detail
