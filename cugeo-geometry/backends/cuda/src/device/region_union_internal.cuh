// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "region_union.h"
#include "segments/primitives.cuh"
#include "segments/ring_facts.cuh"
#include "workspace_scope.h"

#include "../geometry/planar_numerics.cuh"

#include <cuda_runtime.h>
#include <stdint.h>

namespace cugeo_geometry_cuda::region_union::detail {

using geometry::planar::Point;
using segments::exclusive_sum;
using segments::grid;
using segments::kThreads;
using segments::last_at_most;

constexpr uint64_t kNone64 = UINT64_MAX;
// The segment index's limits on one run: 31-bit positions and 32-bit rows.
constexpr uint64_t kIndexPoints = (uint64_t(1) << 31) - 1;
constexpr uint64_t kIndexRows = (uint64_t(1) << 32) - 1;

// Polylines grouped by row. A point v starts a segment when its row is
// present and v + 1 is in its line. NULL coordinate payloads are not read.
struct Lines {
    const Point* xy;
    const uint64_t* line_points;  // lines + 1
    const uint64_t* row_lines;    // rows + 1
    const uint64_t* line_of;      // per point
    uint64_t rows, lines, points;
    const uint8_t* states = nullptr;  // borrowed per row; null means present
#ifdef __CUDACC__
    __device__ bool present(uint64_t row) const { return !states || states[row] != 0; }
    __device__ bool segment(uint64_t v) const {
        const uint64_t line = line_of[v];
        return v + 1 < line_points[line + 1] && (!states || present(row_of(line)));
    }
    __device__ uint64_t row_point_begin(uint64_t row) const {
        return line_points[row_lines[row]];
    }
    // The row holding line k.
    __device__ uint64_t row_of(uint64_t k) const { return last_at_most(row_lines, rows, k); }
#endif
};

// Up to 32 consecutive points of one row and the box of the segments they
// start; row_end is one past the row's last block.
struct Block {
    uint64_t first, count, row_end;
    double min_x, min_y, max_x, max_y;
};

// A node: a point on the segment starting at `vertex` (normalized
// to the next vertex when it equals it), interior when it is not that
// vertex; octant of the segment for interior nodes.
struct Node {
    uint64_t vertex;
    double x, y;
    uint32_t interior, octant;
};

// Equal nodes share a vertex and a position (a NaN position equals none).
__device__ __forceinline__ bool operator==(const Node& a, const Node& b) {
    return a.vertex == b.vertex && a.x == b.x && a.y == b.y;
}

// next_x/next_y give the incident edge's direction for angular ordering.
struct End {
    uint64_t row;
    double x, y, next_x, next_y;
    uint64_t edge;  // result edge index
    uint32_t in;
    uint32_t reserved;
};

// Holes are counterclockwise; leader/max_label identify minimal/maximal rings.
struct Ring {
    uint64_t row, leader, max_label, begin, count;
    double min_x, min_y, max_x, max_y;
    uint32_t hole, reserved;
};

// Where the passes before a failure check record the rows that fail: the
// check's least (row << 4 | failure) in *word, which gives Result its
// lowest failure, and each failing row's least (stage << 8 | failure) in
// row_status (RowStatus, kRowOk until the row fails); stage is the check's
// number (Result::failed_stage).
struct Failures {
    uint64_t* word;
    uint32_t* row_status;
    uint32_t stage;
};

#ifdef __CUDACC__
__device__ __forceinline__ void fail(const Failures& failure, uint64_t row, uint32_t reason) {
    atomicMin(reinterpret_cast<unsigned long long*>(failure.word),
              static_cast<unsigned long long>((row << 4) | reason));
    atomicMin(failure.row_status + row, (failure.stage << 8) | reason);
}

// What an edge observer reads of each probed edge (ProbedEdges): its depths
// and its lowest coincident copy, each kept when not null.
struct Observed {
    int8_t* depths = nullptr;
    uint64_t* representative = nullptr;
};

__device__ __forceinline__ bool inside(const Rule& rule, long long depth) {
    if (rule.odd) return (depth & 1) != 0;
    return depth >= rule.low && depth <= rule.high;
}
__device__ __forceinline__ bool valid_depth(const Rule& rule, long long depth) {
    return rule.valid_depths == 0 ||
           (depth >= 0 && depth < 32 && ((rule.valid_depths >> depth) & 1u));
}
__device__ __forceinline__ int8_t saturated(long long depth) {
    return int8_t(depth < -128 ? -128 : (depth > 127 ? 127 : depth));
}
__device__ __forceinline__ void settle(const Rule& rule, uint64_t row, uint64_t k,
                                       uint64_t representative, long long left, long long right,
                                       uint32_t error, int8_t* direction,
                                       const Observed& observed, const Failures& failure) {
    if (error == kNone && !(valid_depth(rule, left) && valid_depth(rule, right)))
        error = kInvalidOperand;
    if (error != kNone) fail(failure, row, error);
    int8_t d = 0;
    if (representative == k) {
        if (inside(rule, right) && !inside(rule, left)) d = 1;
        else if (inside(rule, left) && !inside(rule, right)) d = -1;
    }
    direction[k] = d;
    if (observed.depths) {
        observed.depths[2 * k] = saturated(left);
        observed.depths[2 * k + 1] = saturated(right);
    }
    if (observed.representative) observed.representative[k] = representative;
}
#endif


// line_of[v] for every point.
int assign_lines(const uint64_t* line_points, uint64_t lines, uint64_t points, uint64_t* line_of,
                 cudaStream_t stream, uint64_t* launches);
// counts[row] = blocks of the row (rows + 1 entries, last 0).
int count_blocks(const Lines& lines, uint64_t* counts, cudaStream_t stream, uint64_t* launches);
// Blocks and their boxes from the scanned counts.
int build_blocks(const Lines& lines, const uint64_t* row_blocks, uint64_t blocks, Block* out,
                 cudaStream_t stream, uint64_t* launches);
// Both: the blocks of every row of `lines`, allocated in `scope`.
struct RowBlocks {
    uint64_t* row_blocks = nullptr;  // rows + 1: each row's first block
    Block* blocks = nullptr;
    uint64_t count = 0;
};
int row_blocks(const Lines& lines, Scope& scope, RowBlocks& out);
// row_blocks in two steps, for a caller that reads the blocks' total with
// other words: out.row_blocks (rows + 1, allocated by the caller) counted
// and scanned, the total left at out.row_blocks[rows] on the device; then,
// with out.count set to it, the blocks allocated in `scope` and built.
int count_row_blocks(const Lines& lines, RowBlocks& out, Workspace& workspace);
int build_row_blocks(const Lines& lines, Scope& scope, RowBlocks& out);

// How the noder computes a proper crossing's point (planar::Crossing) and,
// when `proper` is not null, proper[c] = 1 for every curve c with a segment
// that crosses another segment of its row properly
// (planar::Intersection::proper); the caller zeroes it.
struct Crossings {
    geometry::planar::Crossing mode = geometry::planar::Crossing::kDoubleDouble;
    uint8_t* proper = nullptr;
};

// Noding: per (block, lane) node counts (32 * blocks + 1), then nodes at
// the scanned offsets; endpoint nodes (2 per line, sentinel vertex for a
// line of fewer than 2 points). The count pass marks crossings.proper.
int count_intersections(const Lines& curves, const Block* blocks, uint64_t block_count,
                        Crossings crossings, uint64_t* lane_counts, cudaStream_t stream,
                        uint64_t* launches);
int write_intersections(const Lines& curves, const Block* blocks, uint64_t block_count,
                        geometry::planar::Crossing mode, const uint64_t* lane_offsets, Node* nodes,
                        cudaStream_t stream, uint64_t* launches);
int write_endpoints(const Lines& curves, Node* nodes, cudaStream_t stream, uint64_t* launches);
// Node order: by vertex, then along the segment (an endpoint node first).
int sort_nodes(Node* nodes, uint64_t count, Workspace& workspace);
// Collapsed vertices (a vertex between two equal points, or between two
// equal nodes one vertex apart) of the sorted,
// unique nodes: counted into *counter, or written at atomic positions of
// out when out is not null. With device_count the nodes' number is
// *device_count and `count` only a bound of it (the launch's size).
int collapsed_nodes(const Lines& curves, const Node* nodes, uint64_t count,
                    const uint64_t* device_count, uint64_t* counter, Node* out,
                    cudaStream_t stream, uint64_t* launches);
// Noded edges: run k spans nodes k and k + 1 of one line; counts[k] its
// points after repeated-point removal (0: no run), count + 1 entries. With
// device_count the nodes' number is *device_count and `count` only a bound
// of it: entries past the nodes' own are 0, so a scan's total is the same.
// A run of more than kSerialRunPoints points before the removal is counted
// and written by a warp per 32-point chunk, a shorter one by one thread;
// both give the same bits, so the value only sets where the warps become
// the faster of the two.
constexpr uint64_t kSerialRunPoints = 64;
int count_runs(const Lines& curves, const Node* nodes, uint64_t count,
               const uint64_t* device_count, uint64_t* counts, Workspace& workspace);
int write_runs(const Lines& curves, const Node* nodes, uint64_t count, const uint64_t* offsets,
               Point* points, uint64_t* run_curve, Workspace& workspace);
// row_runs[row] = the row's first run slot (rows + 1).
int row_runs(const Lines& curves, const Node* nodes, uint64_t count, uint64_t* row_runs,
             cudaStream_t stream, uint64_t* launches);

// Depth: direction[k] = 1 (forward), -1 (reversed) or 0 for every run.
// row_ok[row] = 1 when the row's depths may propagate along its runs: every
// curve of the row closed and every run point 0 or finite of magnitude in
// [2^-300, 2^300] (region_union_certify.cu).
int guard_rows(const Lines& curves, const Lines& runs, uint8_t* row_ok, cudaStream_t stream,
               uint64_t* launches);
// row_ok[row] = 0 for every row of at most `points` run points (none when
// `points` is 0): its edges cast block rays (region_union_depth.cu), a few
// blocks each, which cost less than the sector, segment tree and
// certification passes and their host reads.
int ray_rows(const Lines& runs, uint64_t points, uint8_t* row_ok, cudaStream_t stream,
             uint64_t* launches);
// *total = the number of flags equal to `value` (written on the device).
int count_equal(const uint8_t* flags, uint64_t count, uint8_t value, uint64_t* total,
                cudaStream_t stream, uint64_t* launches);
// The block probe (a ray per run) of every run of a row that is not ok, and
// direction 0 for every run of fewer than 2 points; what is observed of every
// run probed (depths 0 and 0 and no representative for a run of fewer than
// 2 points).
int probe_runs(const Lines& runs, const Block* blocks, const uint64_t* row_blocks,
               const uint64_t* run_curve, const int8_t* weights, const Rule& rule,
               const uint8_t* row_ok, int8_t* direction, const Observed& observed,
               Failures failure, cudaStream_t stream, uint64_t* launches);

// direction[k] = 0 for every run of a row whose status is not kRowOk
// (OnFailure::kDropRows), so the row has no result edge.
int drop_rows(const Lines& runs, const uint32_t* row_status, int8_t* direction,
              cudaStream_t stream, uint64_t* launches);

// Rings. Result edges are the runs with a direction, in run order (so in
// row order); every one has an OUT end at its first point and an IN end at
// its last.
int write_ends(const Lines& runs, const uint64_t* edges, uint64_t edge_count,
               const int8_t* direction, End* ends, cudaStream_t stream, uint64_t* launches);
// Row, node, then direction (counterclockwise from +x).
int sort_ends(End* ends, uint64_t count, Workspace& workspace);
// Maximal rings: next[IN edge] = the next OUT counterclockwise at its node.
int link_maximal(const End* ends, uint64_t count, uint64_t* next, Failures failure,
                 cudaStream_t stream, uint64_t* launches);
// Minimal rings: next[IN edge] = the next OUT clockwise at its node of the
// same maximal ring.
int link_minimal(const End* ends, uint64_t count, const uint64_t* max_label, uint64_t* next,
                 Failures failure, cudaStream_t stream, uint64_t* launches);
// label[e] = the least edge on e's cycle of `next` (pointer jumping).
int cycle_labels(const uint64_t* next, uint64_t count, uint64_t* label, Workspace& workspace);
// The ordering policy's ring starts (region_union_order.cu): one edge of
// every minimal ring, in edge order, into starts (*ring_count written on the
// device), from the maximal links, the cycle labels and `position` scratch
// (count entries) that order_ring_starts reads. Safe on rows whose links
// failed a check: their starts are not used.
int select_ring_starts(OrderingPolicy ordering, const uint64_t* next_max,
                       const uint64_t* max_label, const uint64_t* min_label, uint64_t count,
                       uint64_t* position, uint64_t* starts, uint64_t* ring_count,
                       Workspace& workspace);
// Puts the ring_count starts in the policy's ring order (row order first).
int order_ring_starts(OrderingPolicy ordering, uint64_t* starts, uint64_t ring_count,
                      const uint64_t* max_label, const uint64_t* position, uint64_t count,
                      Workspace& workspace);
// Whether the policy starts a ring's points at its start edge's second
// point (else at its first).
inline bool starts_at_second_point(OrderingPolicy ordering) {
    return ordering == OrderingPolicy::kReferenceOrder;
}
// Rings of more points than this take their box and orientation from
// segments::ring_chunk_facts (a warp per 32-point chunk, then a warp per
// ring), shorter ones from one thread each; both give the same bits, so the
// value only sets where the warp passes become the faster of the two.
constexpr uint64_t kSerialRingPoints = 128;
// One thread per ring walks its cycle from its start edge: edge_offset[e] =
// e's first point in the ring, ring_points[r] = the ring's points (closed),
// chunked[r] = whether they are more than kSerialRingPoints, and
// *chunk_total (zeroed by the caller) += the chunked rings' 32-point chunks,
// the total segments::ring_chunks counts for them; ring_of[min_label[start]]
// = r.
int walk_rings(const Lines& runs, const uint64_t* edges, const uint64_t* starts,
               uint64_t ring_count, const uint64_t* next, const uint64_t* min_label,
               uint64_t* edge_offset, uint64_t* ring_points, uint8_t* chunked,
               uint64_t* chunk_total, uint64_t* ring_of, uint64_t edge_count, Failures failure,
               cudaStream_t stream, uint64_t* launches);
// Every edge's points at its ring offset (directed, without its last, or
// without its first when the ring starts at its start edge's second point),
// and each ring's closing point. An edge that writes more than
// kSerialEdgePoints points is copied by a warp per 32-point chunk, a
// shorter one by one thread. Every edge must be a distinct run of `runs`:
// the chunk list is sized for at most runs.points / (kSerialEdgePoints + 1)
// long edges, and an edge listed twice can write past it.
constexpr uint64_t kSerialEdgePoints = 64;
int write_ring_points(const Lines& runs, const uint64_t* edges, uint64_t edge_count,
                      const int8_t* direction, const uint64_t* min_label,
                      const uint64_t* ring_of, const uint64_t* starts, bool second_point,
                      const uint64_t* ring_offsets, const uint64_t* edge_offset, Point* points,
                      Workspace& workspace);
// Ring records: row, labels, ccw, box; `chunked` and `chunks` as
// walk_rings leaves them.
int classify_rings(const Lines& runs, const uint64_t* edges, const uint64_t* leaders,
                   uint64_t ring_count, const uint64_t* max_label, const uint64_t* ring_offsets,
                   const Point* points, const uint8_t* chunked, uint64_t chunks, Ring* rings,
                   Failures failure, Workspace& workspace);

// Polygons. Shells are the rings that are not holes, in ring order (so in
// row order); row_shells[row] = the row's first shell (rows + 1), from the
// shells' count on the device.
int row_shell_offsets(const Ring* rings, const uint64_t* shells, const uint64_t* shell_count,
                      uint64_t rows, uint64_t* row_shells, cudaStream_t stream,
                      uint64_t* launches);
// *family_mask |= the CUGEO_GEOMETRY_CUDA_FAMILY_* bit of every row's output family (a
// MultiPolygon when its shells and lines number more than one, else a
// Polygon; NULL rows included), and *present_mask that of every row whose
// input state is not NULL (states null: every row), before the rows are
// written. row_lines (null: none) counts each row's operand-side union lines
// (count_result_lines).
int row_families(const uint64_t* row_shells, const uint32_t* row_lines, const uint8_t* states,
                 uint64_t rows, uint32_t* family_mask, uint32_t* present_mask,
                 cudaStream_t stream, uint64_t* launches);
// label_shells[label] (zeroed by the caller) = the shells of each maximal
// ring, label_shell[label] = one of them; with them a caller selects the
// free holes (holes whose maximal ring has no shell) before it reads the
// shells' count. Fails no row.
int label_rings(const Ring* rings, uint64_t ring_count, uint32_t* label_shells,
                uint64_t* label_shell, cudaStream_t stream, uint64_t* launches);
// A ring's sort key is 4 * its shell + its kind: the shell, a hole its
// maximal ring holds, or a free hole, which the policy puts after the
// shell's own holes (kReferenceOrder) or among them in ring order (kEdgeOrder).
constexpr uint64_t kShellKey = 0, kOwnHoleKey = 1;
inline uint64_t free_hole_key(OrderingPolicy ordering) {
    return ordering == OrderingPolicy::kReferenceOrder ? 2 : kOwnHoleKey;
}
// Polygon assembly: the one shell of each maximal ring (by its label) gets
// that ring's holes (a maximal ring with several shells fails its row);
// key[r] = 4 * owning shell + kind, and 4 * r + the free key for a free
// hole until place_free_holes places it in the smallest containing shell of its
// row.
int hole_keys(const Ring* rings, uint64_t ring_count, const uint32_t* label_shells,
              const uint64_t* label_shell, OrderingPolicy ordering, uint64_t* key,
              Failures failure, cudaStream_t stream, uint64_t* launches);
// Placement of the free holes (ring indices, ascending) by a
// per-row box tree of the shells: key[hole] = 4 * its shell + free_key, or
// a kUnassignedHole failure and key[hole] = 4 * hole + free_key
// (region_union_holes.cu). Candidate pairs go in chunks of at most
// chunk_pairs.
int place_free_holes(const Ring* rings, const Point* points, uint64_t point_count,
                     const uint64_t* shells, uint64_t shell_count, const uint64_t* row_shells,
                     uint64_t rows, const uint64_t* holes, uint64_t hole_count,
                     uint64_t chunk_pairs, uint64_t free_key, uint64_t* key, Failures failure,
                     Workspace& ws);
// Rings ordered by key (stable): every shell followed by its holes.
int sort_rings(uint64_t* key, uint64_t* order, uint64_t count, Workspace& workspace);
// sizes[i] = points of ring order[i] (count + 1 entries, last 0).
int ring_sizes(const Ring* rings, const uint64_t* order, uint64_t count, uint64_t* sizes,
               cudaStream_t stream, uint64_t* launches);
// The output column from the ordered rings and their scanned offsets; a
// row NULL in `states` or whose status is not kRowOk is NULL. Families as
// row_families gives them.
int write_polygons(const Ring* rings, const Point* points, const uint64_t* order,
                   uint64_t ring_count, const uint64_t* offsets, const uint64_t* shells,
                   uint64_t shell_count, const uint64_t* row_shells, const uint32_t* row_lines,
                   uint64_t rows, const uint8_t* states, const uint32_t* row_status,
                   const Output& out, uint64_t* part_of_ring, cudaStream_t stream,
                   uint64_t* launches);
// Restore each ring point to world XY through CoordinateFrame's normalized
// decimal conversion. Offsets hold count + 1 entries and end at points.
// Operates in place on the Workspace stream; zero points read no payload.
int unscale_decimal_ring_points(const Ring* rings, uint64_t count, const uint64_t* offsets,
                                uint64_t points, const double* scales, Point* xy, Workspace& ws);
// part_of_ring[shells[p]] = p: each shell ring's part.
int part_of_rings(const uint64_t* shells, uint64_t shell_count, uint64_t* part_of_ring,
                  cudaStream_t stream, uint64_t* launches);
// In place of write_polygons (OutputSink::row_areas): areas[row] = ST_Area
// of the row write_polygons would write, +0 for a NULL or failed row
// (region_union_areas.cu).
int write_areas(const Ring* rings, const Point* points, const uint64_t* order,
                uint64_t ring_count, const uint64_t* shells, uint64_t shell_count,
                const uint64_t* row_shells, uint64_t rows, const uint8_t* states,
                const uint32_t* row_status, double* areas, Workspace& ws);
// Original attempt operands' areas (a then b for each row), each
// polygon's shell minus its holes as geometry/ring_area.cuh folds them; a
// NULL row's are 0 (region_union_areas.cu).
int operand_areas(const Curves& curves, const OperandLayout& operands, double* areas,
                   Workspace& ws);
// Floating pair consistency; an inconsistent row fails this stage and its
// area is cleared. NULL and already failed rows do not inspect operands.
int check_operand_areas(uint64_t rows, const uint8_t* states, const uint32_t* row_status,
                         const double* operands, double* areas, Failures failure, Workspace& ws);
// kStop: statuses found by checks after `stage` (which ran before the run
// read the failure of `stage`) back to kRowOk, so the run's statuses are
// those of the checks up to the one it stopped at.
int stop_statuses(uint32_t* status, uint64_t rows, uint32_t stage, cudaStream_t stream,
                  uint64_t* launches);

}  // namespace cugeo_geometry_cuda::region_union::detail
