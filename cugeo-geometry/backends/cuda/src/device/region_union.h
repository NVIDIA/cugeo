// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Curves have interior on their right; output selects weighted winding depth
// in the rule's interval. Weight +1 and depth >=1 give union; depth 2 of two
// polygons gives intersection; weight -1 subtracts.

#include "segments/workspace.h"

#include <cuda_runtime.h>
#include <stdint.h>

namespace cugeo_geometry_cuda::geometry::planar { struct NodingPrecision; }

namespace cugeo_geometry_cuda::region_union {

struct Curves {
    const double* xy;               // 2 doubles per point
    const uint64_t* curve_points;   // curves + 1 offsets into the points
    const uint64_t* row_curves;     // rows + 1 offsets into the curves
    const int8_t* weights;          // per curve; null: every curve +1
    const uint8_t* states;          // per row; null: every row nonempty.
                                    // A NULL (0) row stays NULL.
    uint64_t rows, curves, points;
};

// Device memory and the host reads the engine needs (segments/workspace.h).
using segments::Workspace;

struct Totals {
    uint64_t parts, rings, vertices;
};

// The output column (cugeo_geometry_cuda_rt_zones layout: 4 doubles per vertex, Polygon 3 /
// MultiPolygon 6, XY), sized by the engine through the sink. Each part
// holds its shell ring first, so no part is ringless.
struct Output {
    uint8_t* states;
    uint8_t* families;
    uint8_t* dimensions;
    uint64_t* row_parts;         // rows + 1
    uint64_t* part_rings;        // parts + 1
    uint64_t* ring_coordinates;  // rings + 1
    double* coordinates;         // 4 per vertex
};

class OutputSink {
  public:
    virtual ~OutputSink() = default;
    virtual Output allocate(const Totals& totals) = 0;
    // Device memory for every row's RowStatus (`rows` entries, valid during
    // the call), or null when the caller does not read them.
    virtual uint32_t* row_status(uint64_t rows) {
        (void)rows;
        return nullptr;
    }
    // Device memory for every row's area (`rows` doubles, valid during the
    // call), or null to write the output column. When it is not null the
    // engine writes, in place of the column, ST_Area of each row's output
    // as the column would hold it, the bits CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA
    // gives the column (each ring's area and the row fold of
    // geometry/ring_area.cuh: shell minus holes in hole order per part,
    // parts added in part order); +0 for an EMPTY, NULL or failed row (its
    // RowStatus tells them apart). It then
    // never calls allocate and no output coordinates are materialised;
    // Result::totals still counts the parts, rings and vertices the column
    // would hold.
    virtual double* row_areas(uint64_t rows) {
        (void)rows;
        return nullptr;
    }
};

// Which weighted winding depths are inside the result: low <= depth <= high,
// or with `odd` the odd depths (the even-odd fill of the curves, whatever
// their directions, of curves of weight +-1 whose ends meet in pairs).
// valid_depths, when nonzero, has bit d set for each depth d in [0, 32) the
// operands can produce; an edge with any other depth on either side fails
// its row with kInvalidOperand (operand rings that overlap each other).
struct Rule {
    int32_t low = 1;
    int32_t high = INT32_MAX;
    uint32_t valid_depths = 0;
    bool odd = false;
};

enum class RingRole : uint8_t { kShell = 0, kHole = 1 };

// In each row, curves before middle[row] belong to operand a and the rest
// to b. Both ranges may be empty. role has one entry per curve; its meaning
// comes from polygon membership, independently of winding orientation.
// Each operand stores consecutive polygons, each shell before its holes.
// Offsets and roles are device memory, valid until run returns.
struct OperandLayout {
    const uint64_t* middle = nullptr;
    const RingRole* role = nullptr;
};

enum class Composition : uint8_t { kWeighted = 0, kOperandSides = 1 };

// Weighted selection reads rule and ignores operands. Operand-side union
// reads operands and ignores rule: each boundary carries the independent
// interior/exterior sides of two operands. This is an SDK-private interface.
struct Selection {
    Rule rule{};
    OperandLayout operands{};
    Composition composition = Composition::kWeighted;
};

// Borrowed device spans, valid only during the observer call. Row r owns
// [row_edges[r], row_edges[r+1]); edge k owns xy points
// [edge_points[k], edge_points[k+1]) with two doubles per point.
// direction is -1/0/1; only one coincident copy may bound the result.
// depths[2k:2k+2] holds int8-saturated left/right depths, or exterior/interior
// bits under operand-side selection. representative selects the lowest
// coincident edge; edges shorter than two points have no representative.
// run_curve indexes weights (+1 when null). row_ids maps r to
// first_row+row_ids[r], or first_row+r when null. Rows are observed in order;
// renoding may observe the same row again.
struct ProbedEdges {
    const double* xy;
    const uint64_t* edge_points;
    const uint64_t* row_edges;
    const int8_t* direction;
    const int8_t* depths;
    uint64_t rows, edges;
    uint64_t first_row = 0;
    const uint64_t* row_ids = nullptr;  // device, `rows` entries
    const uint64_t* representative = nullptr;  // null under operand-side selection
    const uint64_t* run_curve = nullptr;
    const int8_t* weights = nullptr;
    const int32_t* unit = nullptr;  // per row r, under the snap-rounding noder
};
// Under the snap-rounding noder, xy is in each row's grid units: a point's
// coordinates are xy times 2^unit[r] (xy itself where unit[r] is
// geometry::grid::kNoFrame), and its equalities are the row's.

// probed() is called once the edges are probed and before rings are linked
// (once per row range); it may queue writes of up to kObservedCounts device
// words at `counts` (zero on entry). The engine reads them with its next
// batch of counts, while the edges are still valid, and passes them to
// counted(); a run that ends before that read (a CUDA error) does not call
// it. Both return a cudaError_t (nonzero aborts the run). A run that
// fails under OnFailure::kStop has no output, and what it observed is not
// part of it (a column run in ranges may have observed the ranges that
// passed; a whole column that fails its depth check observed nothing). A
// row observed again (ProbedEdges::row_ids) replaces what was observed of
// it before: the later observation is the row's.
constexpr int kObservedCounts = 3;
class EdgeObserver {
  public:
    virtual ~EdgeObserver() = default;
    virtual int probed(const ProbedEdges& edges, uint64_t* counts, Workspace& workspace) = 0;
    virtual int counted(const uint64_t* counts, Workspace& workspace) = 0;
};

// Why a row has no result. Options::renode retries failed geometry rows
// with the composition's snapping schedule before on_failure applies.
enum Failure : uint32_t {
    kNone = 0,
    kNodingMismatch = 1,     // noded edges meet off their shared ends
    kUnlinkedNode = 2,       // result edges at a node do not alternate
    kSeveralShells = 3,      // a maximal ring holds more than one shell
    kUnassignedHole = 4,     // no shell contains a hole
    kCollapsedRing = 5,      // a ring of fewer than 4 points
    kNumericRange = 6,       // nonfinite coordinate, invalid tolerance or predicate overflow
    kInvalidOperand = 7,     // weighted invalid depth; paired boundary or endpoint conflict
    kAreaMismatch = 8,       // a paired result fails its operand-area check
};

// A row's status (RowStatus): kRowOk, or why the row has no result,
// (stage << 8) | Failure, where stage is the failure check that found it
// (Result::failed_stage numbering) and Failure the least found there. A
// row's status depends on that row alone. A run that stops at a check
// (OnFailure::kStop) leaves kRowOk on the rows that passed the checks made.
constexpr uint32_t kRowOk = 0xffffffffu;

// Weighted-mode depth work: edges whose depth followed from the previous
// edge of their curve, edges that cast a ray through their row's segment
// tree (chain seeds and edges that touch another edge improperly), and rows
// whose every edge cast a ray over the row's segment blocks (an open curve
// or a point outside the exact predicates' safe range).
struct DepthStats {
    uint64_t propagated = 0, rays = 0, improper = 0, block_rows = 0;
};

struct Result {
    int cuda_status = 0;            // a cudaError_t; nonzero aborts
    // The lowest failure, for callers that refuse the call (the C ABI): the
    // lowest row failing the first failure check any row fails, and that
    // row's least failure there. Each row's own is its RowStatus.
    uint64_t failed_row = UINT64_MAX;
    uint32_t failure = kNone;
    // That check (1 after the depths, then 2-6 after each linking, ring and
    // hole stage, 7 for paired operand areas; 0: none). Every check covers all rows and a
    // row's failures depend on that row alone, so over row ranges run apart
    // the column's failure is the least (failed_stage, failed_row, failure).
    uint32_t failed_stage = 0;
    // One row's curve points or noded edge points exceed Options::max_points
    // (a resource limit of the segment index, not a failure of the row): the
    // run stopped there without output. A column over it whose rows each fit
    // runs a range of whole rows at a time instead, with the same bytes.
    // exceeding_row is that row; the rows before it were run (their
    // statuses and the failure above are theirs), the rows after it were
    // not.
    bool exceeds_points = false;
    uint64_t exceeding_row = UINT64_MAX;
    // The row ranges run: 1 for the whole column at once; a range whose
    // noded edges exceed max_points is run again as its first half and
    // counted again.
    uint64_t ranges = 0;
    // Rows that failed a check under Options::noder and ran again by
    // Options::renode. Weighted failures/statuses belong to the second run;
    // paired retries clear recovered rows and retain the original failure
    // and status of each row whose complete snapping schedule is exhausted.
    uint64_t renoded = 0;
    uint32_t family_mask = 0;       // CUGEO_GEOMETRY_CUDA_FAMILY_* bits of the output rows
    uint32_t present_family_mask = 0;  // and of those whose input is not NULL
    Totals totals{};
    DepthStats depth{};
};

// How depths are found. Every strategy gives the same output bits (the
// region union test compares them): propagation along certified edges (the
// default), a ray per edge through the row's segment tree, or a ray per edge
// over the row's segment blocks (the engine's first algorithm, quadratic in
// a row's edges).
enum class DepthStrategy : uint8_t { kPropagate = 0, kTreeRays = 1, kBlockRays = 2 };

// How the noder finds the segment pairs to intersect, with the same nodes
// either way: the row's segment tree (the default) or pairs of overlapping
// 32-segment blocks (the engine's first algorithm, quadratic in a row's
// overlapping blocks).
enum class NodingStrategy : uint8_t { kTree = 0, kBlocks = 1 };

// The order of a row's output, decided only by assembly; the polygons,
// their rings as cyclic vertex sequences and their holes are the same under
// every policy.
// - kEdgeOrder: a ring starts at the first point of its least noded edge
//   (in the row's run order), polygons come in the order of their shells
//   and each shell's holes in ring order (the order of each ring's least
//   edge), whichever maximal ring holds them.
// - kReferenceOrder: the reference overlay's order: rings are assembled over
//   the edges in the order each edge is first inserted. Runs are in that order
//   when the curves are in the order the reference adds the rings
//   and a coincident edge reports through its first copy (as the depths
//   do). The maximal rings come in the order of their least edge, which
//   starts each; each minimal ring starts at its first edge met walking its
//   maximal ring from there, and its points start at that edge's second
//   point. Polygons come in maximal ring order; a shell's holes are its
//   maximal ring's holes in walk order, then the free holes placed in it in
//   the order of their maximal rings and walks.
enum class OrderingPolicy : uint8_t { kEdgeOrder = 0, kReferenceOrder = 1 };

// The noder of a run (region_union_noder.cuh): the floating-point noder,
// binary snap rounding, world-unit tolerance noding, or decimal snap
// rounding. Precision inputs are borrowed per supplied row from Options.
enum class Noder : uint8_t {
    kFloating = 0,
    kSnapRounding = 1,
    kTolerance = 2,
    kDecimal = 3
};

// What a row that fails a check under Options::noder does before
// Options::on_failure applies: nothing, or retry failed rows alone. Weighted
// composition retries with binary snap rounding and applies on_failure to
// that attempt; rows that passed retain their bytes and statuses.
// Operand-side retries use five original-pair tolerance rounds, each with
// strict self-overlay and recomposition after a failed pair attempt. They
// keep an unrecovered row's original failure and choose the result failure
// by the original (stage, row, reason), after a final decimal attempt.
enum class Renode : uint8_t { kNone = 0, kSnapRounding = 1 };

// What a failing row does to the run (its RowStatus records it either way):
// kStop ends the run at the first failure check a row fails, without output
// (the C ABI then refuses the call naming the lowest row); kDropRows drops
// the failing rows from the remaining stages, writes them as NULL rows and
// completes the others, whose output is the same as without those rows.
// Result names the lowest failure in both.
enum class OnFailure : uint8_t { kStop = 0, kDropRows = 1 };

struct Options {
    DepthStrategy depth = DepthStrategy::kPropagate;
    NodingStrategy noding = NodingStrategy::kTree;
    // Runs per chunk of whole rows whose edge ends are sorted together
    // (memory: about 160 bytes per run of a chunk; 0: a row at a time); tests
    // lower it.
    uint64_t sector_chunk_runs = uint64_t(1) << 21;
    // Candidate segment pairs a tree pass (noding, certification) holds and
    // tests at once (memory: 17 bytes per pair); tests lower it.
    uint64_t chunk_pairs = uint64_t(1) << 24;
    // Curve points, and noded edge points, a run indexes at once (the
    // segment index's positions are 31-bit), and so the most a range of rows
    // holds: a column over it runs ranges of whole rows in row order, sized
    // from the curve points and halved while a range's noded edges exceed
    // it; only a row over it alone stops the run (Result::exceeds_points).
    // Tests lower it.
    uint64_t max_points = (uint64_t(1) << 31) - 1;
    OnFailure on_failure = OnFailure::kStop;
    Noder noder = Noder::kFloating;
    Renode renode = Renode::kNone;
    OrderingPolicy ordering = OrderingPolicy::kEdgeOrder;
    // Noded edge points up to which a row casts a ray per edge over its
    // blocks whatever `depth` says: such a row's rays visit a few blocks,
    // less work than its share of the sector, segment tree and
    // certification passes, which a column of only such rows then skips
    // with their host reads. The bits are the same either way; 0 leaves
    // every row to `depth` (tests set it).
    uint64_t ray_row_points = 256;
    // Warps a ray over a row's segment tree takes (1, 2, 4 or 8); 0 chooses
    // from the rays' number and the device's SM count. The bits are the
    // same either way (tests set it).
    uint32_t ray_warps = 0;
    // Curve points up to which a run nodes by blocks whatever `noding`
    // says: its rows then hold few blocks each, and the run builds no
    // segment tree. The bits are the same either way; 0 leaves every run to
    // `noding` (tests set it).
    uint64_t block_noding_points = 1024;
    // Operand-side area acceptance before allocation or publication. The paired
    // retry driver disables this for strict self-overlay and final decimal
    // attempts; weighted selection ignores it.
    bool paired_area_check = true;
    // Operand-side strict mode drops collapse lines; weighted selection ignores it.
    bool strict = false;
    // Launch caps retain grid-stride work. Nonzero, at most 65536 blocks.
    uint32_t tolerance_grid_blocks = 65536;
    uint32_t decimal_grid_blocks = 65536;
    // Zero selects a whole index when it fits, otherwise segment partitions.
    // A nonzero cap forces partitions of at most half the index point limit.
    uint64_t decimal_index_segments = 0;
    // World-unit tolerances, one per supplied row, borrowed through the last
    // queued use. Required by kTolerance for nonempty rows; EMPTY reads none.
    const double* tolerance = nullptr;
    // Normalized SafeScale per supplied row, borrowed through the last queued
    // use. kDecimal reads it only for nonempty rows; zero denotes zero magnitude.
    const double* decimal_scale = nullptr;
    // Snap-rounding grid unit per supplied row (geometry::grid::frame_unit:
    // units of 2^unit), borrowed through the last queued use; null: each
    // row's own, from its largest |ordinate|. kSnapRounding reads it; a unit
    // is at least the row's own, so rows given one unit share one grid.
    const int32_t* snap_unit = nullptr;
    // Original-pair precision, derived once before ranges and retries. The
    // paired driver owns this device array and its row association. Weighted
    // selection ignores it; callers normally leave it null.
    const geometry::planar::NodingPrecision* paired_precision = nullptr;
};

// Under Renode::kNone a column any of whose rows fails (OnFailure::kDropRows)
// is written to `failed_sink`, when not null, in place of `sink`, which is
// then not allocated; statuses and areas still go to `sink`. A caller that
// runs the failing rows again so writes a clean column once.
Result run(const Curves& curves, const Selection& selection, Workspace& workspace, OutputSink& sink,
           EdgeObserver* observer = nullptr, const Options& options = {},
           OutputSink* failed_sink = nullptr);

// Counts of the rows, parts, rings and vertices of an output column before
// a piece of it.
struct Bases {
    uint64_t rows, parts, rings, vertices;
};
// Appends an output piece (`rows` rows, `totals`) to `out` at `at`: per-row
// bytes and coordinates copied, offsets shifted by the bases (rows + 1,
// parts + 1 and rings + 1 entries; a piece's last entry is the next piece's
// first, the same value). Returns a cudaError_t.
int append_output(const Output& piece, uint64_t rows, const Totals& totals, const Bases& at,
                  const Output& out, cudaStream_t stream, uint64_t* primitive_calls);

}  // namespace cugeo_geometry_cuda::region_union
