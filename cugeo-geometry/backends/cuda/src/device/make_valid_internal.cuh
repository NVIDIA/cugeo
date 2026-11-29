// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "make_valid.h"
#include "region_union_index.cuh"
#include "region_union_internal.cuh"
#include "segments/primitives.cuh"
#include "workspace_scope.h"

#include <cuda_runtime.h>
#include <stdint.h>

namespace cugeo_geometry_cuda::make_valid::detail {

using geometry::planar::Point;
using region_union::Scope;
using region_union::detail::End;
using region_union::detail::Failures;
using region_union::detail::kNone64;
using region_union::detail::Lines;
using region_union::detail::Ring;
using segments::exclusive_sum;
using segments::grid;
using segments::kThreads;

// CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW.
constexpr uint64_t kNullRowId = UINT64_MAX;

enum RowKind : uint8_t { kNullRow = 0, kEmptyRow = 1, kSubjectRow = 2 };

// An output row: its kind, its column row (EMPTY and subject rows) and slot,
// the column's family and dimensions there, and its subject (kSubjectRow).
struct RowPlan {
    uint64_t source, slot, subject;
    uint8_t kind, family, dimension, reserved[5];
};

// Why a subject is not its own result, as bits.
enum Invalid : uint8_t {
    kTooFewPoints = 1,  // a ring of fewer than 4 points without repeats
    kCrossing = 2,      // two segments cross properly
    kCopies = 4,        // coincident noded edges (an overlap or a spike)
    kSelfTouch = 8,     // a ring passes a node twice
    kRingsCross = 16,   // two rings cross at a node
    kNesting = 32,      // a hole outside its shell, nested holes or shells
    kInterior = 64,     // a polygon's interior is not connected
};

// The subjects' rings in row order: every ring of every polygon. A curve is
// a ring of 2 or more points without repeats; a ring of one such point is
// collapsed.
struct SubjectRings {
    uint64_t count = 0;
    uint64_t* subject = nullptr;      // per ring
    uint64_t* column_ring = nullptr;  // per ring
    uint64_t* polygon = nullptr;      // per ring: polygon id, unique over the subjects
    uint8_t* shell = nullptr;         // per ring: the first ring of its polygon
    uint64_t* points = nullptr;       // per ring: points without repeats; count + 1 for a scan
    uint8_t* ccw = nullptr;           // per ring: counterclockwise (4+ points), else 0
    uint64_t* curve_of = nullptr;     // per ring: its curve, or kNone64
};

// Per subject (S entries; rings, polygons and curves are offsets, S + 1).
struct Subjects {
    uint64_t count = 0, polygons = 0;
    uint64_t* row = nullptr;
    uint64_t* rings = nullptr;
    uint64_t* polygon_base = nullptr;
    Point* first = nullptr;            // the first ring's first point
    uint8_t* first_collapsed = nullptr;
    uint32_t* invalid = nullptr;
    uint8_t* cut_point = nullptr;      // the first coordinate is a cut edge point (on no edge)
};

// Noded edges of the subjects without coincident copies: edge e is run
// edge_run[e] of the noding (runs ascending, so by subject), its points the
// run's, forward. `lines` holds them; `directed` holds 2 e (forward) and
// 2 e + 1 (reversed) for every edge. edge_curve[e] is its run's curve.
struct Edges {
    uint64_t count = 0;
    uint64_t* edge_run = nullptr;
    uint64_t* edge_curve = nullptr;
    Lines lines{};
    Lines directed{};
};

// Words of the run's failure block: the lowest (row << 4 | Refusal).
inline Failures failures_of(uint64_t* word, uint32_t* row_status) {
    return {word, row_status, 1};
}

#ifdef __CUDACC__
__device__ __forceinline__ void refuse(uint64_t* word, uint64_t row, uint32_t refusal) {
    atomicMin(reinterpret_cast<unsigned long long*>(word),
              static_cast<unsigned long long>((row << 4) | refusal));
}
#endif


// The refusals of admit (make_valid.h) into *refusal.
int admit_rows(const Request& request, const Facts& input, uint64_t* refusal,
               cudaStream_t stream, uint64_t* launches);
// plans[i] for every output row of an admitted request; ring_counts[i] =
// rings of a subject row (count + 1 entries, last 0).
int plan_rows(const Request& request, RowPlan* plans, uint64_t* ring_counts,
              cudaStream_t stream, uint64_t* launches);
// The subject rows (kSubjectRow), ascending, and their count.
int plan_subjects(const RowPlan* plans, uint64_t count, uint64_t* subject_row,
                  uint64_t& subjects, Workspace& ws);
// Subject j's first ring from the scanned ring counts of the `rows` output
// rows (count + 1 entries), and plans[subject_row[j]].subject = j.
int number_subjects(RowPlan* plans, const uint64_t* ring_offsets, uint64_t rows, uint64_t count,
                    const uint64_t* subject_row, uint64_t* subject_rings, cudaStream_t stream,
                    uint64_t* launches);
// Per subject: its polygons (count + 1 entries, last 0).
int count_polygons(const Request& request, const RowPlan* plans, const Subjects& subjects,
                   uint64_t* polygon_counts, cudaStream_t stream, uint64_t* launches);
// Every ring's subject, column ring, polygon and shell flag; its points
// without repeats, ccw, and the subject's facts (first coordinate, a ring
// of fewer than 4 points); refusals (kRing, kCoordinate) into *refusal.
int describe_rings(const Request& request, const RowPlan* plans, const Subjects& subjects,
                   const SubjectRings& rings, uint64_t* refusal, cudaStream_t stream,
                   uint64_t* launches);
// The curves, in `keep`: every ring of 2 or more points without repeats,
// with its points, curve_of and ccw (4+ points); curve_ring[c] the ring
// of curve c, row_lines (S + 1) the subjects' first curves.
int write_curves(const Request& request, const SubjectRings& rings, const Subjects& subjects,
                 Scope& keep, Lines& curves, uint64_t*& curve_ring, Workspace& ws);


// Coincident copies among the noded runs: copy_of[k] = the lowest run equal
// to run k forward or reversed (k itself when none, kNone64 for no run); a
// subject with a copy is invalid (kCopies), and copies that are not equal
// point for point refuse their row (kNoding).
int find_copies(const Lines& runs, const uint64_t* run_curve, const Subjects& subjects,
                uint64_t* copy_of, uint64_t* refusal, Workspace& ws);
// The edges (runs that are their own copy) as Edges, allocated in `keep`.
int build_edges(const Lines& runs, const uint64_t* run_curve, const uint64_t* copy_of,
                uint64_t subjects, Scope& keep, Edges& out, Workspace& ws);
// Refuses (kCoordinate, kNoding) every subject whose edges leave the exact
// predicates' range or touch other than at shared ends.
int certify_edges(const Lines& curves, const Edges& edges, const Subjects& subjects,
                  uint64_t chunk_pairs, uint64_t* refusal, Workspace& ws);
// cut_point[j] for every subject whose first ring is collapsed and whose
// first coordinate lies on no edge.
int find_cut_points(const Edges& edges, const Subjects& subjects, cudaStream_t stream,
                    uint64_t* launches);


// The arrangement of every edge of the subjects: OUT ends at each node in
// direction order (`star`, one per directed edge) and the minimal rings
// (`rings`, ring_of_label[min_label[d]] the ring of directed edge d).
struct Arrangement {
    uint64_t directed = 0;
    End* star = nullptr;
    uint64_t* star_at = nullptr;     // per directed edge: its index in star
    uint64_t* min_label = nullptr;   // per directed edge
    uint64_t* ring_of_label = nullptr;
    uint64_t ring_count = 0;
    Ring* rings = nullptr;
};
// kCrossing for the subject of every curve with proper[curve] (the noder's
// proper crossings).
int mark_crossings(const Lines& curves, const uint8_t* proper, uint32_t* invalid,
                   cudaStream_t stream, uint64_t* launches);
// Invalid bits of the subjects from the noded arrangement: rings that pass
// a node twice or cross there, rings outside, inside or around each other
// as a valid polygon forbids, and polygons whose interior has several faces.
int check_validity(const Request& request, const SubjectRings& rings, const Lines& curves,
                   const uint64_t* curve_ring, const Edges& edges, const Arrangement& arrangement,
                   const Subjects& subjects, Workspace& ws);


// The directed edges a round links (positions; 2 i and 2 i + 1 the two
// directions of one edge) and what the round leaves.
struct RoundRings {
    uint64_t count = 0;            // positions
    const uint64_t* edges = nullptr;  // per position: its directed edge
    uint64_t* max_label = nullptr;
    uint64_t* min_label = nullptr;
    uint64_t* ring_of_label = nullptr;
    uint64_t ring_count = 0;
    Ring* rings = nullptr;
    Point* points = nullptr;
    uint64_t ring_points = 0;
};
// Links `positions` directed edges (pairs) into maximal and minimal edge
// rings with their points, ccw and boxes, allocated in `keep`; failures
// (a node whose ends do not alternate) into `failure`.
int link_rings(const Edges& edges, const uint64_t* positions, uint64_t count, const int8_t* forward,
               Failures failure, Scope& keep, RoundRings& out, Workspace& ws, End** star = nullptr);
// star_at[star[i].edge] = i.
int star_positions(const End* star, uint64_t count, uint64_t* star_at, cudaStream_t stream,
                   uint64_t* launches);
// bridge[i] = 1 for every pair i whose two directions share a maximal ring
// (a dangle or a cut edge: the repair deletes both).
int mark_bridges(const RoundRings& round, uint8_t* bridge, cudaStream_t stream,
                 uint64_t* launches);
// One area build over the round's rings: holes placed in shells, faces whose
// shell is a placed hole of a larger face nested in it, faces with an even
// number of ancestors kept; removed[edge] = round for every edge of the
// round between a kept and a dropped face; faces[subject] = 1 when the
// subject has a face.
int build_area(const Edges& edges, const RoundRings& round, uint32_t round_number,
               uint64_t subjects, uint64_t chunk_pairs, uint32_t* removed, uint8_t* faces,
               Workspace& ws);


// repair_of[j] is kNone64 without a repair; null[r] marks a mixed-dimension
// difference. subject[r] maps repaired rows to input subjects.
struct Repairs {
    uint64_t count = 0;
    uint64_t* subject = nullptr;
    uint64_t* repair_of = nullptr;
    uint8_t* null = nullptr;
};
// The removed edges of every repair as open curves of one row per repair
// (a NULL row for a null repair), allocated in `keep`.
int area_curves(const Edges& edges, const uint32_t* removed, const Repairs& repairs, Scope& keep,
                region_union::Curves& out, Workspace& ws);
// The edges never removed, per repair (line_rows, count + 1), allocated in
// `keep`.
int remaining_lines(const Edges& edges, const uint32_t* removed, const Repairs& repairs,
                    Scope& keep, uint64_t*& line_edges, uint64_t*& line_rows, Workspace& ws);
// The collapsed points of every repair: the distinct points of its rings of
// one point, less every vertex of its edges and its first coordinate when it
// is a cut edge point, ascending by x then y (point_rows, count + 1),
// allocated in `keep`.
int collapse_points(const Request& request, const SubjectRings& rings, const Subjects& subjects,
                    const Edges& edges, const Repairs& repairs, Scope& keep, Point*& points,
                    uint64_t*& point_rows, Workspace& ws);


// What the output rows are written from.
struct WkbSources {
    uint64_t count = 0;
    const RowPlan* plans = nullptr;
    geometry::GeometryColumn column{};
    const uint32_t* invalid = nullptr;           // per subject
    const uint64_t* repair_of = nullptr;         // per subject
    const uint64_t* repaired_subject = nullptr;  // per repair
    const uint8_t* null_repair = nullptr;        // per repair
    const uint8_t* cut_point = nullptr;          // per subject
    const Point* first = nullptr;                // per subject
    region_union::Output area{};                 // a row per repair
    const uint64_t* line_rows = nullptr;         // repairs + 1
    const uint64_t* line_edges = nullptr;
    Lines edges{};
    const uint64_t* point_rows = nullptr;        // repairs + 1
    const Point* points = nullptr;
};
// sizes[i] = output row i's bytes (count + 1 entries, last 0) and
// *family_mask |= the CUGEO_GEOMETRY_CUDA_FAMILY_* bit of every non-NULL row's family.
int wkb_sizes(const WkbSources& sources, uint64_t* sizes, uint32_t* family_mask,
              cudaStream_t stream, uint64_t* launches);
// The rows at offsets (the scanned sizes).
int wkb_write(const WkbSources& sources, const uint64_t* offsets, const WkbOutput& out,
              cudaStream_t stream, uint64_t* launches);

}  // namespace cugeo_geometry_cuda::make_valid::detail
