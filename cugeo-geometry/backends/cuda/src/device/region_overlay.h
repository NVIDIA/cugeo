// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "../geometry/geometry_column.h"
#include "region_union.h"
#include "segments/readback.h"
#include "segments/ring_clip.cuh"
#include "segments/ring_facts.cuh"

#include <cuda_runtime.h>
#include <stdint.h>

#include <optional>
#include <vector>

namespace cugeo_geometry_cuda::overlay {

using geometry::GeometryColumn;

enum Operation : uint32_t {
    kIntersection = 1,
    kDifference = 2,
    kUnion = 3,
    kSymDifference = 4,
};

// Engine weights of the left and right operands' rings (times the ring's
// orientation sign): a point's depth is 1 * (in left) + 4 * (in right), so
// valid polygons give only depths 0, 1, 4 and 5.
constexpr int8_t kLeftWeight = 1;
constexpr int8_t kRightWeight = 4;
constexpr uint32_t kValidDepths = (1u << 0) | (1u << 1) | (1u << 4) | (1u << 5);
region_union::Rule rule_of(uint32_t operation);
// The engine's output order for every operation: the reference overlay's
// (region_union::OrderingPolicy::kReferenceOrder). The curves are built in the
// order that policy requires: left operand, then right; each polygon's
// shell, then its holes.
constexpr region_union::OrderingPolicy kOrdering = region_union::OrderingPolicy::kReferenceOrder;

// What an output row is made of.
enum Kind : uint8_t {
    kNullRow = 0,
    kCopy = 1,       // one source row, verbatim (an EMPTY one included)
    kConcat = 2,     // the left row's parts, then the right row's, ringless ones dropped
    kOverlay = 3,    // the engine's row (EMPTY Polygon when it has no curves)
};
// Sources a plan reads: the operands and the engine output.
enum Source : uint8_t { kLeft = 0, kRight = 1, kEngine = 2 };

struct Plan {
    uint64_t row[2];
    uint8_t kind;
    uint8_t source[2];
    uint8_t reserved[5];
};

// Why a row cannot be overlaid (lowest row first).
enum Refusal : uint32_t {
    kNoRefusal = 0,
    kDimension = 2,   // a nonempty operand with Z or M
    kRowRange = 3,    // a row id outside its operand
    kFamily = 8,      // | the WKB family code (1-7) of a nonempty operand that
                      // is not a Polygon or MultiPolygon
};

struct Control {
    uint64_t refusal;  // row << 4 | Refusal, UINT64_MAX when none
    uint64_t overlay_rows;
};

struct Operands {
    GeometryColumn left, right;
    const uint64_t* left_rows;   // null: row i
    const uint64_t* right_rows;  // null: row i
    uint64_t rows;
};

// The ring facts (segments::RingFacts, boxes from +-inf) of every ring of
// the operand rows that output rows reference: the left operand's in
// columns.facts[0], the right's in [1] (one set, `shared`, when both
// operands are the same column), the most stored points of such a ring, and
// per operand row whether an output row references it (referenced[0] the
// left operand's, [1] the right's; one array when shared).
struct OperandFacts {
    segments::ColumnPair columns{};
    bool shared = false;
    uint64_t longest = 0;
    uint8_t* referenced[2] = {nullptr, nullptr};
};
// Its one host read uses words [0, kFactsWords) of `read` (its own
// Readback when null); a caller's words above them are fetched with it.
constexpr int kFactsWords = 3;
int operand_facts(const Operands& operands, OperandFacts& facts,
                  region_union::Workspace& workspace, uint64_t* launches,
                  segments::Readback* read = nullptr);
void release(OperandFacts& facts, region_union::Workspace& workspace);
// Releases only facts.referenced (stream ordered), which row_boxes alone reads.
void release_referenced(OperandFacts& facts, region_union::Workspace& workspace);

// Pass one: boxes of the referenced left and right rows from their ring
// facts (4 doubles each; an EMPTY or NULL row gets an inverted box, and a
// row no output row references is not written).
int row_boxes(const Operands& operands, const OperandFacts& facts, double* left_boxes,
              double* right_boxes, cudaStream_t stream, uint64_t* launches);

// Pass two: plans[i] for every output row, ring_counts[i] = the rings of
// an overlay row's two operand rows, among which build_curves selects its
// curves (rows + 1 entries, last 0), control (zeroed refusal UINT64_MAX by
// the caller) collects refusals and overlay rows.
int plan_rows(const Operands& operands, uint32_t operation, const double* left_boxes,
              const double* right_boxes, Plan* plans, uint64_t* ring_counts, Control* control,
              cudaStream_t stream, uint64_t* launches);

// Pass two of an area run (intersection_areas), in place of plan_rows:
// ring_counts[i] = the rings of output row i's operand rows when its
// intersection may have area: both operands NONEMPTY Polygon or MultiPolygon (Z and M
// allowed: an area is XY's) whose boxes overlap with positive width and
// height. Every other row has no curves, so its area is +0: an EMPTY or
// NULL operand (or CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW), a lower-dimensional operand, or
// boxes that meet in a segment or a point, where the intersection lies in
// a set of zero area. A row id outside its operand is refused (kRowRange);
// control as in plan_rows.
int plan_area_rows(const Operands& operands, const double* left_boxes, const double* right_boxes,
                   uint64_t* ring_counts, Control* control, cudaStream_t stream,
                   uint64_t* launches);

// Pass three, after ring_counts became row_rings (scanned): clips[4 i..] =
// the clip box C of each intersection or difference row with rings
// (contracts/geometry-overlay.md, "Clip box"): R = env(a) and env(b)
// intersected (intersection) or env(a) (difference), T = R grown by
// margin(R), W = T and every operand segment meeting T, C = W grown by
// margin(W); the whole plane for a row with a ring clipper crossing that
// is not certified (each ring kept whole); an empty box when R is empty
// and for rows without rings. Union and symmetric difference rows are not
// clipped (pass clips = null to build_curves). Three kernel launches after
// a memset of clips, no host read;
// `slices` warps share a row (0: chosen from the rows, the operands' chunk
// groups and the device's SM count); C does not depend on it.
int clip_boxes(const Operands& operands, const OperandFacts& facts, uint32_t operation,
               const double* left_boxes, const double* right_boxes, const uint64_t* row_rings,
               double* clips, cudaStream_t stream, uint64_t* launches, uint64_t slices = 0);

// The engine curves (region_overlay_curves.cu) of the rows with rings in
// row_rings (rings = row_rings[rows], known to the caller; with none, no
// kernel runs and nothing is read back): curves [row_curves[i],
// row_curves[i + 1]) of output row i are the rings of its left then right
// operand row, in stored order, that have stored points and are not
// disjoint from the row's clip box (with clips), so the curves of a row
// against a large operand row hold only that row's rings near it. Curve
// c's points [curve_points[c], curve_points[c + 1]) of xy (curves + 1
// offsets) are the ring's clip (segments/ring_clip.cuh) when the clip box
// does not cover it, else its points without consecutive repeats (none
// when fewer than two); weights[c] its signed operand weight (0 without
// points). Allocated from the workspace. A ring of at most stream_points
// stored points is clipped in one thread (segments::clip_ring), a longer
// one with the batch's other long rings a warp per piece
// (segments::clip_count, clip_write); the bytes are the same (tests vary
// it).
struct Curves {
    uint64_t* row_curves = nullptr;  // rows + 1
    uint64_t* curve_points = nullptr;
    int8_t* weights = nullptr;
    double* xy = nullptr;
    uint64_t curves = 0, points = 0;
};
// Its read of the batch's size (clipped rings and their segments) uses
// words 0 and 1 of `read` (its own Readback when null).
int build_curves(const Operands& operands, const OperandFacts& facts, const double* clips,
                 const uint64_t* row_rings, uint64_t rings, Curves& out,
                 region_union::Workspace& workspace, uint64_t* launches,
                 uint64_t stream_points = segments::kStreamPoints,
                 segments::Readback* read = nullptr);

// The lines and points of the reference overlay's result beside (or
// instead of) its polygons, from the engine's probed edges
// (region_overlay_lower.cu). A merged noded edge (its lowest coincident
// copy) is labelled per operand: not part of the operand, its boundary
// (the operand's depth bit differs across it) or a collapse (copies of the
// operand whose sides cancel), located by its true depths. It is a result
// line when it bounds no result area and the operation's rule keeps its
// labels (classify_kernel); one whose left operand's line location is
// interior is kept only where the row has no result polygon (in_area). A
// result point (intersection only) is a node both operands' boundaries
// reach where no result-area or result-line edge ends. Lines keep the
// merged edge's points in its direction, in the engine's edge order (the
// reference's); points are in (x, y) order. Coordinates are the engine's
// after its grid's unscaling.
enum LowerKind : uint8_t { kLine = 0, kPoint = 1 };
struct LowerPart {
    uint64_t row;    // output row
    uint64_t first;  // its first point in the pool (xy pairs)
    uint32_t points;
    uint32_t batch;  // the observation it came from
    uint8_t kind;    // LowerKind
    uint8_t in_area;
    uint8_t reserved[6];
};
// Rows' parts after collect: parts[row_parts[r], row_parts[r + 1]) are row
// r's, its lines before its points. count == 0 leaves the pointers null.
struct LowerColumn {
    const LowerPart* parts = nullptr;
    const uint64_t* row_parts = nullptr;  // rows + 1
    const double* xy = nullptr;
    uint64_t count = 0;
};
// The engine's observer for the lower parts of every row. An observation
// (a row range or a renode) classifies its edges when probed and writes its
// parts once the engine has read their counts (EdgeObserver::counted); its
// parts stay in workspace memory until the caller's call ends. A row
// observed again keeps only its latest observation. Constructed with
// `marks` (rows words, device), it writes no parts and only marks each row
// for contacts().
class LowerParts final : public region_union::EdgeObserver {
  public:
    LowerParts(uint32_t operation, uint64_t rows, region_union::Workspace& workspace,
               uint32_t* marks = nullptr);
    int probed(const region_union::ProbedEdges& edges, uint64_t* counts,
               region_union::Workspace& workspace) override;
    int counted(const uint64_t* counts, region_union::Workspace& workspace) override;
    // The kept parts once the engine ran: row_polygons (rows + 1 offsets,
    // the engine's row_parts) decides the in_area lines. Reads the kept
    // count back when any part was observed. Returns a cudaError_t.
    int collect(const uint64_t* row_polygons, LowerColumn& out);
    // With marks: contacts[r] = 1 where row r keeps a lower part, else 0
    // (rows bytes), as collect() keeps them. Reads nothing back. Returns a
    // cudaError_t.
    int contacts(const uint64_t* row_polygons, uint8_t* contacts);

  private:
    struct Batch {
        LowerPart* parts;
        double* xy;
        uint64_t count, points;
    };
    // An observation's classified edges, until its counts are read.
    struct Pending {
        region_union::ProbedEdges edges;
        uint8_t* flags;
        uint64_t* lines;
        void* nodes;
        uint32_t batch;
    };
    uint32_t operation_;
    uint64_t rows_;
    region_union::Workspace& workspace_;
    uint32_t* marks_;
    uint32_t* owner_ = nullptr;  // per row, its latest observation
    std::vector<Batch> batches_;
    std::optional<Pending> pending_;
    uint64_t parts_ = 0, points_ = 0;
};

// ST_Area(ST_Intersection(left, right)) of every output row, without its
// geometry (region_overlay_areas.cu): the area plan, the clipped curves and
// the engine under the intersection rule and the overlay's ordering, with
// an area sink, so each area has the bits CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA gives
// the row cugeo_geometry_cuda_geometry_overlay_device writes (lines and points of a
// touching intersection add nothing). Failing rows are dropped
// (OnFailure::kDropRows): their area is +0 and the outcome names the
// lowest of them.
// A row over the engine's index width (region_union::Result::
// exceeds_points) stops the run there: exceeding_row names it, and
// failed_row is then the lowest failing row before it (the rows after it
// are not run and their areas are not written).
struct AreaOutcome {
    uint64_t refusal = UINT64_MAX;     // row << 4 | Refusal (kRowRange), else none
    uint64_t failed_row = UINT64_MAX;  // the lowest row the engine failed
    uint32_t failure = 0;              // its region_union::Failure
    bool exceeds_points = false;       // one row over the engine's index width
    uint64_t exceeding_row = UINT64_MAX;
    uint64_t overlay_rows = 0;         // rows with curves
    region_union::DepthStats depth{};
    uint64_t ranges = 0;
};
// `areas` holds operands.rows doubles (device). The call's host reads use
// words [0, kFactsWords) of `read` (its own Readback when null), so a
// caller's words above them are fetched with its first read and every
// later one (a call of no rows reads nothing). max_points is the engine's
// (region_union::Options; tests lower it). Returns a cudaError_t.
int intersection_areas(const Operands& operands, double* areas, region_union::Workspace& workspace,
                       AreaOutcome& outcome, segments::Readback* read = nullptr,
                       uint64_t max_points = region_union::Options{}.max_points);

// The assembled column: per-row structure counts (rows + 1, scanned in
// place by the caller) and then the rows.
struct Counts {
    uint64_t parts, rings, vertices;
};
// ringless=false promises neither operand contains a ringless part.
struct Sources {
    GeometryColumn zone[3];  // indexed by Source
    bool ringless = false;
};
// masks[0] |= each output row's CUGEO_GEOMETRY_CUDA_FAMILY_* bit, masks[1] |= its axes
// bit (a NULL row counts as an XY Polygon); masks[2] and masks[3] the same
// over the rows that are not NULL, and masks[4] the axes bits of those that
// are Points. *empty_parts (zeroed by the
// caller) gains each kCopy row's ringless parts, which are the output's
// only ones.
int count_rows(const Sources& sources, const Plan* plans, uint64_t rows, Counts* counts,
               uint32_t* masks, uint64_t* empty_parts, cudaStream_t stream, uint64_t* launches);
// Scans counts in place (the totals stay on the device at counts[items - 1]).
int scan_counts(Counts* counts, uint64_t items, region_union::Workspace& workspace);
struct Columns {
    uint8_t* states;
    uint8_t* families;
    uint8_t* dimensions;
    uint64_t* row_parts;
    uint64_t* part_rings;
    uint64_t* ring_coordinates;
    double* coordinates;
};
int fill_rows(const Sources& sources, const Plan* plans, uint64_t rows, const Counts* bases,
              const Columns& out, cudaStream_t stream, uint64_t* launches);

// offsets has rows+2 entries (payload total, then claim total); claims has
// rows+1 entries and part_offsets has lower.count+1. Retained NaN-XY Point
// vertices are NONEMPTY; their sorted payload offsets belong in nan_points.
int wkb_offsets(const GeometryColumn& column, const LowerColumn& lower, uint64_t* offsets,
                uint64_t* claims, uint64_t* part_offsets, region_union::Workspace& workspace);
int wkb_write(const GeometryColumn& column, const LowerColumn& lower, const uint64_t* offsets,
              const uint64_t* claims, const uint64_t* part_offsets, uint8_t* payload,
              uint8_t* states, uint8_t* families, uint8_t* dimensions, uint64_t* nan_points,
              cudaStream_t stream, uint64_t* launches);

}  // namespace cugeo_geometry_cuda::overlay
