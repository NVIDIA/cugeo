// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Index selection: the only code that chooses which index answers a spatial
// query (README.md). A provider gathers the inputs, supplies the steps a row
// may ask for, and runs what the entry point returns; it chooses nothing of
// its own. Host only: no step runs unless its row reads it, so a row that
// needs no step adds no device work.
//
// Region-pair candidate strategy (select_candidate_strategy), first matching
// row. q is the cursor's left rows, NULL and EMPTY ones included, since a
// count of present rows would add a device reduction and read before
// selection; n is the right index's rows and α = packed_str_build_alpha.
// Refusal classes as contracts/status-classes.toml defines them.
//
//   Row  When                                     Runs        Decline              Refusal class
//   1    forced binary_bvh                        BINARY_BVH  NONE                 -
//   2    forced quadtree, right rows not all      BINARY_BVH  NONE                 missing capability
//        Points
//   3    forced overlay, its build does not fit   BINARY_BVH  CAPACITY             resource limit
//   4    forced overlay, its build refused        BINARY_BVH  CONSTRUCTION_FAILED  missing capability
//   5    forced overlay, ST_DWithin, a right box  BINARY_BVH  NONFINITE            missing capability
//        at the binary32 clamp
//   6    forced overlay                           that one    NONE                 -
//   7    neither the right index holds packed     BINARY_BVH  NONE                 -
//        STR nor ST_DWithin with q·α ≥ n
//   8    no present right row                     BINARY_BVH  EMPTY                missing capability
//   9    ST_DWithin, a present right box at the   BINARY_BVH  NONFINITE            missing capability
//        clamp or a radius not below FLT_MAX
//   10   right bounds without width or height     BINARY_BVH  DEGENERATE_EXTENT    missing capability
//   11   the right index holds packed STR         PACKED_STR  NONE                 -
//   12   packed STR's footprint not admitted      BINARY_BVH  CAPACITY             resource limit
//   13   packed STR's build does not fit          BINARY_BVH  CAPACITY             resource limit
//   14   packed STR's build refused               BINARY_BVH  CONSTRUCTION_FAILED  missing capability
//   15   otherwise: packed STR, built             PACKED_STR  NONE                 -
//
// "Forced" is CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE, a test control; a forced build
// is not admitted first. Rows 8 to 10 read the right facts and guard only
// packed STR: the BVH serves every case they decline. Admission: retained
// bytes at most room / 2, so a new overlay leaves at least as much to later
// queries, and build peak and cursor bytes at most room. The quadtree runs
// only when forced. A workspace or refinement batch the context refuses after
// this choice, or a batch cursor requirement query for the workspace whose
// sizes overflow or whose count is past a primitive's limits, runs the BVH
// with CAPACITY (region_pair_cursor.cpp).
//
// Point ST_DWithin Morton-range overlay of a prepared index
// (select_point_dwithin_range), first matching row. The fallback is
// cugeo_geometry_cuda_point_region_fallback's; "recorded" leaves the index's last one.
//
//   When                                         Runs              Fallback                       Refusal class
//   the index holds the overlay                  MORTON_RANGE      NONE                           -
//   no proximity flags, a radius not below       dynamic walk      recorded                       missing capability
//   FLT_MAX, fewer than minimum_index_rows
//   rows, or a completed proof found none
//   its build does not fit                       dynamic walk      DWITHIN_MORTON_RANGE_DECLINED  resource limit (retryable)
//   its build's proof finds no overlay           dynamic walk      DWITHIN_MORTON_RANGE_DECLINED  missing capability (recorded)
//   otherwise: built                             MORTON_RANGE      NONE                           -

#include "candidate_index.h"

#include <algorithm>
#include <cstdint>
#include <functional>

namespace cugeo_geometry_cuda::index {

inline constexpr std::uint64_t packed_str_build_alpha = 4;

// q·α ≥ n, without overflow.
constexpr bool probes_repay_build(std::uint64_t probes, std::uint64_t rows) noexcept {
    return probes >= rows / packed_str_build_alpha + (rows % packed_str_build_alpha != 0);
}

struct CandidateSelectionInputs {
    // Unpruned forces nothing.
    CandidateIndexKind forced = CandidateIndexKind::Unpruned;
    CandidateOperationShape operation = CandidateOperationShape::EnvelopeOverlap;
    CandidateFamilyShape family = CandidateFamilyShape::GeneralBounds;  // right rows
    std::uint64_t probe_rows = 0;                                      // q
    std::uint64_t indexed_rows = 0;                                    // n
    bool finite_radius = true;  // the ST_DWithin radius is below FLT_MAX
    bool packed_str_held = false;
};

// The right index's present rows, as its preparation reduced them.
struct CandidateRightFacts {
    std::uint64_t present_rows = 0;
    bool clamped = false;     // a present box reaches the binary32 clamp
    bool degenerate = false;  // their bounds have no width or no height
};

// Packed STR's bytes for this cursor as the context would commit them, and
// the room they are admitted against. Not buildable: no build plan or batch
// cursor fits the sizes.
struct CandidateFootprint {
    bool buildable = false;
    std::uint64_t retained_bytes = 0;
    std::uint64_t build_peak_bytes = 0;
    std::uint64_t cursor_bytes = 0;
    std::uint64_t room = 0;
};

// The least room that admits `f`'s bytes (row 12): twice its retained bytes,
// its build peak or its cursor bytes, whichever is largest. UINT64_MAX when
// twice the retained bytes overflows, which no room admits.
constexpr std::uint64_t packed_str_admitting_room(const CandidateFootprint& f) noexcept {
    const auto retained = f.retained_bytes > UINT64_MAX / 2 ? UINT64_MAX : 2 * f.retained_bytes;
    return std::max(retained, std::max(f.build_peak_bytes, f.cursor_bytes));
}

// Row 12's admission: buildable, and the room at least the least room that
// admits the bytes.
constexpr bool packed_str_admitted(const CandidateFootprint& f) noexcept {
    return f.buildable && f.retained_bytes <= UINT64_MAX / 2 &&
           f.room >= packed_str_admitting_room(f);
}

// An overlay the index holds, or built by the step: failure None, Capacity
// or ConstructionFailed, and whether one of its boxes reaches the clamp.
struct CandidateBuild {
    CandidateDeclineReason failure = CandidateDeclineReason::None;
    bool clamped = false;
};

// Each step runs only when a row reads it, at most once per call; build is
// asked for the forced overlay or packed STR. Exceptions propagate.
struct CandidateSelectionSteps {
    std::function<CandidateRightFacts()> right_facts;
    std::function<CandidateFootprint()> packed_str_footprint;
    std::function<CandidateBuild(CandidateIndexKind)> build;
};

struct CandidateStrategyDecision {
    CandidateIndexKind selected = CandidateIndexKind::BinaryBvh;
    CandidateDeclineReason decline = CandidateDeclineReason::None;
};

CandidateStrategyDecision select_candidate_strategy(const CandidateSelectionInputs&,
                                                    const CandidateSelectionSteps&);

struct PointRangeInputs {
    std::uint64_t indexed_rows = 0;
    bool held = false;             // the index holds the overlay
    bool proximity_flags = false;  // the index holds its proximity flags
    bool finite_radius = false;    // the radius is below FLT_MAX
    bool proved_none = false;      // a completed proof found no overlay
};

enum class PointRangeBuild : std::uint32_t {
    Built = 0,
    Capacity = 1,   // its size query, admission or allocation does not fit
    ProvedNone = 2, // its proof finds no overlay
};

struct PointRangeDecision {
    bool morton_range = false;  // false: the dynamic BVH walk
    bool declined = false;      // record DWITHIN_MORTON_RANGE_DECLINED
    bool proved_none = false;   // record that a completed proof found none
};

// build runs only on the last row.
PointRangeDecision select_point_dwithin_range(const PointRangeInputs&,
                                              const std::function<PointRangeBuild()>& build);

}  // namespace cugeo_geometry_cuda::index
