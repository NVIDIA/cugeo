// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Snap-rounded curves must meet only at shared vertices or whole shared
// segments before floating noding. Floating attempts of either composition
// are validated before depths or labelling; a ray at a non-noded contact
// fails its row with kNodingMismatch.

#include "region_union_index.cuh"
#include "../geometry/grid_predicates.cuh"

#include <stdint.h>

namespace cugeo_geometry_cuda::region_union::detail {

#ifdef __CUDACC__
// p within `tolerance` of the closed box of a and b on each axis, both ways
// with outward rounding: p's interval grown by `tolerance` meets the box's,
// and p lies in the box's interval grown by `tolerance`. Every point closer
// than `tolerance` to the segment passes, so a segment index query of
// either grown box meets the segment's leaf.
__device__ inline bool near_box(Point p, Point a, Point b, double tolerance) {
    auto axis = [&](double v, double lo, double hi) {
        return __dsub_rd(v, tolerance) <= hi && __dadd_ru(v, tolerance) >= lo &&
               __dsub_rd(lo, tolerance) <= v && __dadd_ru(hi, tolerance) >= v;
    };
    return axis(p.x, fmin(a.x, b.x), fmax(a.x, b.x)) && axis(p.y, fmin(a.y, b.y), fmax(a.y, b.y));
}

// p strictly near the interior of segment [a, b]: near_box, closer than
// `tolerance` to the segment and no closer than `tolerance` to either end.
// near_box rejects the points that point_to_segment places near when its
// squared length overflows or its cross product underflows.
__device__ inline bool near_segment_interior(Point p, Point a, Point b, double tolerance) {
    namespace planar = geometry::planar;
    return near_box(p, a, b, tolerance) && planar::point_to_segment(p, a, b) < tolerance &&
           !(planar::distance(p, a) < tolerance || planar::distance(p, b) < tolerance);
}

// The node of a point on a segment: on the next vertex when it is that
// point, else interior unless it is the first point, with the octant of the
// segment's direction for the order along it.
__device__ inline Node node_on(uint64_t vertex, Point first, Point next, Point p) {
    namespace planar = geometry::planar;
    if (planar::same(p, next)) return {vertex + 1, p.x, p.y, 0u, 0u};
    const bool interior = !planar::same(p, first);
    const int octant = planar::same(first, next)
                           ? 0 : planar::octant(planar::sub(next.x, first.x), planar::sub(next.y, first.y));
    return {vertex, p.x, p.y, interior ? 1u : 0u, interior ? uint32_t(octant) : 0u};
}
#endif

// Noded coordinates are world coordinates when both pointers are null.
// Otherwise they are row-local units. Binary units scale by ldexp; decimal
// units use the normalized fixed-precision model, multiplying coarse grid
// sizes and dividing by scale for fine grids. Exactly one pointer may be
// nonnull. The locator's operand geometry stays in attempt-input coordinates.
struct CoordinateFrame {
    const int32_t* binary_unit = nullptr;
    const double* decimal_scale = nullptr;
#ifdef __CUDACC__
    __device__ Point world(Point p, uint64_t row) const {
        if (binary_unit) {
            const int unit = binary_unit[row];
            return unit == geometry::grid::kNoFrame ? p
                : Point{std::ldexp(p.x, unit), std::ldexp(p.y, unit)};
        }
        if (decimal_scale) {
            const double scale = decimal_scale[row];
            return {geometry::grid::decimal_world(p.x, scale),
                    geometry::grid::decimal_world(p.y, scale)};
        }
        return p;
    }
#endif
};

// Edges are ordered by curve, then node; runs shorter than two points have
// run_curve=kNone64.
struct NodedEdges {
    Lines runs{};
    uint64_t* run_curve = nullptr;
    CoordinateFrame frame{};
};

namespace tolerance_detail {
struct SnapRow;

// A pool of points, items [first[r], first[r + 1]) in row r; after
// snap_pool, its members' cell keys ascending with their items and statuses.
struct SnapGrid {
    const Point* xy = nullptr;
    const uint64_t* first = nullptr;
    uint64_t rows = 0, count = 0;
    const uint32_t* keys = nullptr;
    const uint64_t* items = nullptr;
    uint32_t* status = nullptr;
};

// The vertex pool's snap index, which crossings snap through.
struct Representatives {
    SnapGrid vertices;
    SnapRow* rows = nullptr;
};

// Vertex representatives and snapped curves for numerically prepared input
// (finite present coordinates and per-row tolerances; no NULL payload).
// Curves retain row/curve IDs and use keep; representatives use scratch.
// Both scopes share a stream; borrowed input outlives the queued work.
// Returns cudaErrorInvalidValue for an invalid launch cap, else a CUDA status.
int prepare_vertices(const Lines& input, const double* tolerance, Scope& keep,
                     Scope& scratch, Lines& out, Representatives& reps, const Options& options);
}  // namespace tolerance_detail

// The certification of noded edges: uncertified[k] = 1 for every edge of a
// certified row (row_ok) that touches another edge of the row anywhere but
// at an edge end both share (a crossing the floating-point noding left, a
// vertex on another edge's interior, a partial overlap, or an identical
// copy that is not a whole one-segment edge on both sides), else 0; *count
// (a device word the caller reads with its next batch) is their number.
struct Certification {
    uint8_t* uncertified = nullptr;
    uint64_t* count = nullptr;
};

class FloatingNoder {
  public:
    // Curves of at most Options::block_noding_points points node by blocks
    // whatever the selected strategy. `crossing` selects how a proper
    // crossing's point is computed (planar::Crossing).
    explicit FloatingNoder(const Options& options,
                           geometry::planar::Crossing crossing = geometry::planar::Crossing::kDoubleDouble)
        : strategy_(options.noding), chunk_pairs_(options.chunk_pairs),
          block_points_(options.block_noding_points), crossing_(crossing), options_(options) {}
    // The noded edges of `curves`, allocated in `keep`; the curves must fit
    // a segment index (Options::max_points). With `proper` (a byte per
    // curve, zeroed by the caller), proper[c] = 1 for every curve with a
    // segment that crosses another segment of its row properly. Returns a
    // cudaError_t.
    int node(const Lines& curves, const CoordinateFrame& frame, Scope& keep, NodedEdges& out,
             uint8_t* proper = nullptr) const;
    // World-coordinate tolerance noding with one tolerance per input row.
    // Rows and source curve ids, including EMPTY/collapse, are retained;
    // output has a world frame and uses keep. Invalid numeric inputs record
    // kNumericRange in fresh attempt failures; NULL/empty rows do not read tolerance.
    // NULL stored payload is removed without changing row or curve association.
    // Allocation/CUDA errors stay distinct. Input fits the segment-index
    // budget; work and releases use keep's stream, with input valid through
    // its last queued use. Parent owns retry decisions and failure restoration.
    int node_tolerance(const Lines& curves, const double* tolerance, Failures failures,
                       Scope& keep, NodedEdges& out) const;
    // The certification of the edges of rows with row_ok[row], through an
    // index of the edges; out.uncertified holds an entry per edge. With
    // `validated` (validation_rows' rows; null: none), the same pass over
    // the index validates every pair of those rows as validate does, failing
    // their rows through `failures`. Returns a cudaError_t.
    int certify(const NodedEdges& edges, const SegmentIndex& index, const uint8_t* row_ok,
                const uint8_t* validated, Failures failures, Certification& out,
                Workspace& ws) const;
    // Validation's rows: wanted[row] = 1 for a present row whose curves are
    // finite, else 0; a present row with a nonfinite coordinate fails
    // kNumericRange. Returns a cudaError_t.
    int validation_rows(const Lines& curves, uint8_t* wanted, Failures failures,
                        Workspace& ws) const;
    // Validate floating noding before depths or labelling. Two edges of a
    // row meeting anywhere but at an edge end both share (exact
    // orientations) fail their original row with kNodingMismatch; nonfinite
    // demanded coordinates fail with kNumericRange. NULL rows read no
    // coordinates. Scratch and queued uses belong to scope and its stream;
    // driver owns retry policy.
    int validate(const Lines& curves, const NodedEdges& edges, Failures failures,
                 Scope& scope) const;

  private:
    int intersections(const Lines& curves, uint8_t* proper, Scope& noding, Node*& nodes,
                      uint64_t& count) const;

    NodingStrategy strategy_;
    uint64_t chunk_pairs_;
    uint64_t block_points_;
    geometry::planar::Crossing crossing_;
    Options options_;
};

// The snap-rounding noder's snapping: each row of `curves` rounded to
// multiples of its frame's unit 2^u (u = e - 53 for the row's largest
// |ordinate| below 2^e), then every segment replaced by the centres of the
// hot pixels it passes through (pixels 2^7 units wide, half-open), in the
// order it meets them. Snapped curves keep the rows and curves (a curve may
// collapse to one point) and are written in units (integers below 2^53,
// so every later predicate is exact and in range); unit[row] is the row's
// u, or grid::kNoFrame for a row with a non-finite ordinate, which keeps
// its points. The snapped curves and units (allocated in `keep`) are noded
// by FloatingNoder; unscale_ring_points takes the result back.
class SnapRounder {
  public:
    explicit SnapRounder(const Options& options) : chunk_pairs_(options.chunk_pairs), options_(options) {}
    // Returns a cudaError_t; the curves must fit a segment index.
    int snap(const Lines& curves, Scope& keep, Lines& snapped, const int32_t*& unit) const;
    // Decimal snap rounding from original world segments, using exact row/grid
    // pixel identity. scale[row] is the normalized SafeScale from the supplied
    // original operand-pair facts; zero denotes zero-magnitude complete collapse,
    // and NULL/EMPTY rows do not read it. NULL stored payload is removed
    // without changing row or curve association. Output whole runs
    // retain input curve/row ids and carry an owned decimal CoordinateFrame.
    // Fresh failures record numeric rows; allocation/CUDA errors stay distinct.
    // Input fits the existing index budget and lives through its last queued use.
    // Storage, scratch and releases use keep's Workspace stream. Caller owns
    // original-source map composition, certification, retries and restoration.
    int node_decimal(const Lines& curves, const double* scale, Failures failures,
                     Scope& keep, NodedEdges& out) const;

  private:
    uint64_t chunk_pairs_;
    Options options_;
};

// Ring points (ring r spans [offsets[r], offsets[r + 1]) of xy) of a run
// whose curves were snapped, from units back to coordinates: times 2^u of
// their ring's row (exact).
int unscale_ring_points(const Ring* rings, uint64_t ring_count, const uint64_t* offsets,
                        uint64_t points, const int32_t* unit, Point* xy, cudaStream_t stream,
                        uint64_t* launches);

}  // namespace cugeo_geometry_cuda::region_union::detail
