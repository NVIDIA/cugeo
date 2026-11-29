// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Every row of both rule tables of the selection entry point
// (src/index/selection.h), on the host: the strategy or overlay each row
// returns, its decline, and which steps it asked for, so a row that needs no
// step runs none. The cold ST_DWithin rule is checked at q·α = n − 1 and
// q·α = n, and at the largest counts, where q·α overflows 64 bits.

#include "../../src/geometry/proximity_morton.h"
#include "../../src/index/selection.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using namespace cugeo_geometry_cuda::index;
using Decline = CandidateDeclineReason;
using Kind = CandidateIndexKind;
std::uint64_t checks = 0;

void expect(bool value, const std::string& message) {
    ++checks;
    if (!value) throw std::runtime_error(message);
}

constexpr std::uint64_t kAlpha = packed_str_build_alpha;
constexpr std::uint64_t kRows = 1 << 20;

// Steps that record what the entry point asked for and answer as told.
struct Fake {
    CandidateRightFacts right{kRows, false, false};
    CandidateFootprint footprint{true, 100, 200, 50, 400};
    CandidateBuild build{};
    int facts_calls = 0, footprint_calls = 0;
    std::string built;  // the kinds asked to build, in order

    CandidateSelectionSteps steps() {
        return {[this] {
                    ++facts_calls;
                    return right;
                },
                [this] {
                    ++footprint_calls;
                    return footprint;
                },
                [this](Kind kind) {
                    built += kind == Kind::PackedStr  ? "S"
                             : kind == Kind::Quadtree ? "Q"
                                                      : "?";
                    return build;
                }};
    }
};

CandidateSelectionInputs dwithin(std::uint64_t q, std::uint64_t n = kRows) {
    CandidateSelectionInputs in;
    in.operation = CandidateOperationShape::ExpandedEnvelope;
    in.probe_rows = q;
    in.indexed_rows = n;
    return in;
}

CandidateSelectionInputs overlap(std::uint64_t q, std::uint64_t n = kRows) {
    auto in = dwithin(q, n);
    in.operation = CandidateOperationShape::EnvelopeOverlap;
    return in;
}

void ran(const CandidateStrategyDecision& d, Kind kind, Decline decline, const std::string& row) {
    expect(d.selected == kind && d.decline == decline,
           row + ": ran " + std::to_string(unsigned(d.selected)) + " with decline " +
               std::to_string(unsigned(d.decline)));
}

// Rows 1 to 6: a forced strategy runs past q, n and admission; the quadtree
// only over Points; a forced build's failure or a clamped right box under
// ST_DWithin runs the BVH.
void forced() {
    for (const auto& base : {dwithin(1), overlap(kRows)}) {
        const bool st_dwithin = base.operation == CandidateOperationShape::ExpandedEnvelope;
        auto in = base;
        in.forced = Kind::BinaryBvh;
        in.packed_str_held = true;
        Fake f;
        ran(select_candidate_strategy(in, f.steps()), Kind::BinaryBvh, Decline::None, "row 1");
        expect(f.built.empty() && !f.facts_calls && !f.footprint_calls, "row 1 asked for a step");

        in = base;
        in.forced = Kind::Quadtree;
        f = {};
        ran(select_candidate_strategy(in, f.steps()), Kind::BinaryBvh, Decline::None, "row 2");
        expect(f.built.empty(), "row 2 built a quadtree over rows that are not all Points");

        for (const auto kind : {Kind::PackedStr, Kind::Quadtree}) {
            in = base;
            in.forced = kind;
            in.family = CandidateFamilyShape::Point;
            for (const auto failure : {Decline::Capacity, Decline::ConstructionFailed}) {
                f = {};
                f.build.failure = failure;
                ran(select_candidate_strategy(in, f.steps()), Kind::BinaryBvh, failure,
                    "rows 3 and 4");
            }
            f = {};
            f.build.clamped = true;
            ran(select_candidate_strategy(in, f.steps()), st_dwithin ? Kind::BinaryBvh : kind,
                st_dwithin ? Decline::Nonfinite : Decline::None, "row 5");
            f = {};
            f.footprint.buildable = false;
            f.right.present_rows = 0;
            in.finite_radius = false;
            ran(select_candidate_strategy(in, f.steps()), kind, Decline::None, "row 6");
            expect(f.built == (kind == Kind::PackedStr ? "S" : "Q") && !f.facts_calls &&
                       !f.footprint_calls,
                   "row 6 read the guards or admission, or did not build once");
        }
    }
}

// Row 7 and row 15 cold: without a held overlay an overlap cursor runs the
// BVH, and an ST_DWithin cursor runs it while q·α < n, reading nothing; from
// q·α = n packed STR is guarded, admitted and built. The quadtree never runs
// unforced, over Points or not.
void cold() {
    for (const auto family : {CandidateFamilyShape::Point, CandidateFamilyShape::GeneralBounds}) {
        const auto check = [family](CandidateSelectionInputs in, bool packed, const char* row) {
            in.family = family;
            Fake f;
            const auto d = select_candidate_strategy(in, f.steps());
            ran(d, packed ? Kind::PackedStr : Kind::BinaryBvh, Decline::None, row);
            expect(packed ? f.built == "S" && f.facts_calls == 1 && f.footprint_calls == 1
                          : f.built.empty() && !f.facts_calls && !f.footprint_calls,
                   std::string(row) + ": the steps it asked for");
        };
        const std::uint64_t m = 1000;
        check(dwithin(m - 1, m * kAlpha), false, "q·α = n − α");
        check(dwithin(m, m * kAlpha), true, "q·α = n");
        check(dwithin(m, m * kAlpha + 1), false, "q·α = n − 1");
        check(dwithin(m + 1, m * kAlpha + 1), true, "q·α = n + α − 1");
        check(dwithin(0, 1), false, "q = 0, n = 1");
        check(dwithin(1, 1), true, "q = 1, n = 1");
        check(dwithin(1, kAlpha), true, "q = 1, n = α");
        check(dwithin(1, kAlpha + 1), false, "q = 1, n = α + 1");
        constexpr auto top = UINT64_MAX;  // 4·k + 3: the rule needs k + 1 probes
        check(dwithin(top / kAlpha, top), false, "q·α below the largest n");
        check(dwithin(top / kAlpha + 1, top), true, "q·α past 64 bits");
        check(dwithin(top, top), true, "the largest q and n");
        check(overlap(m * kAlpha * 64, m * kAlpha), false, "a cold overlap cursor");
        check(overlap(top, 1), false, "a cold overlap cursor of the largest q");
    }
}

// Rows 8 to 11: a held packed STR overlay runs for every operation, warm,
// after the guards; the guards decline in their order and only for packed STR.
void held_and_guards() {
    for (const auto& base : {overlap(1), dwithin(1)}) {
        const bool st_dwithin = base.operation == CandidateOperationShape::ExpandedEnvelope;
        auto in = base;
        in.packed_str_held = true;
        Fake f;
        ran(select_candidate_strategy(in, f.steps()), Kind::PackedStr, Decline::None, "row 11");
        expect(f.built.empty() && f.facts_calls == 1 && !f.footprint_calls,
               "row 11 built, or did not read the guards once, or read admission");

        f = {};
        f.right = {0, true, true};
        ran(select_candidate_strategy(in, f.steps()), Kind::BinaryBvh, Decline::Empty, "row 8");
        f.right = {1, true, true};
        ran(select_candidate_strategy(in, f.steps()), Kind::BinaryBvh,
            st_dwithin ? Decline::Nonfinite : Decline::DegenerateExtent, "row 9 before row 10");
        f.right = {1, false, false};
        in.finite_radius = false;
        ran(select_candidate_strategy(in, f.steps()), st_dwithin ? Kind::BinaryBvh : Kind::PackedStr,
            st_dwithin ? Decline::Nonfinite : Decline::None, "row 9: the radius");
        in.finite_radius = true;
        f.right = {1, false, true};
        ran(select_candidate_strategy(in, f.steps()), Kind::BinaryBvh, Decline::DegenerateExtent,
            "row 10");

        in.family = CandidateFamilyShape::Point;
        f = {};
        ran(select_candidate_strategy(in, f.steps()), Kind::PackedStr, Decline::None,
            "row 11 over Points");
    }
    auto in = dwithin(kRows);
    Fake f;
    f.right = {0, false, false};
    ran(select_candidate_strategy(in, f.steps()), Kind::BinaryBvh, Decline::Empty, "row 8, cold");
    expect(f.built.empty() && !f.footprint_calls, "a cold guard read admission or built");
}

// Rows 12 to 15: admission at its bounds, then the build's failures.
void admission_and_build() {
    const auto run = [](CandidateFootprint footprint, CandidateBuild build = {}) {
        Fake f;
        f.footprint = footprint;
        f.build = build;
        const auto out = select_candidate_strategy(dwithin(kRows), f.steps());
        expect(f.built == (out.decline == Decline::Capacity && build.failure == Decline::None
                               ? ""
                               : "S"),
               "admission built a declined overlay, or the build ran on a refused footprint");
        return out;
    };
    ran(run({true, 200, 400, 400, 400}), Kind::PackedStr, Decline::None, "row 15 at the bounds");
    ran(run({true, 201, 400, 400, 400}), Kind::BinaryBvh, Decline::Capacity,
        "row 12: retained above room / 2");
    ran(run({true, 200, 401, 400, 400}), Kind::BinaryBvh, Decline::Capacity,
        "row 12: build peak above room");
    ran(run({true, 200, 400, 401, 400}), Kind::BinaryBvh, Decline::Capacity,
        "row 12: cursor bytes above room");
    ran(run({false, 0, 0, 0, 400}), Kind::BinaryBvh, Decline::Capacity, "row 12: no build plan");
    ran(run({true, 0, 0, 0, 1}), Kind::PackedStr, Decline::None, "row 15 at room 1");
    ran(run({true, 1, 0, 0, 1}), Kind::BinaryBvh, Decline::Capacity, "row 12 at room 1");
    for (const CandidateFootprint bytes :
         {CandidateFootprint{true, 200, 1, 1, 0}, CandidateFootprint{true, 1, 401, 1, 0},
          CandidateFootprint{true, 1, 1, 401, 0}, CandidateFootprint{true, 0, 0, 0, 0}}) {
        auto at = bytes;
        at.room = packed_str_admitting_room(bytes);
        ran(run(at), Kind::PackedStr, Decline::None, "row 15 at the least admitting room");
        if (!at.room) continue;
        --at.room;
        ran(run(at), Kind::BinaryBvh, Decline::Capacity, "row 12 below the least admitting room");
    }
    expect(packed_str_admitting_room({true, UINT64_MAX / 2 + 1, 0, 0, 0}) == UINT64_MAX &&
               !packed_str_admitted({true, UINT64_MAX / 2 + 1, 0, 0, UINT64_MAX}),
           "twice the retained bytes overflowing is admitted at no room");
    ran(run({true, 1, 1, 1, 400}, {Decline::Capacity, false}), Kind::BinaryBvh, Decline::Capacity,
        "row 13");
    ran(run({true, 1, 1, 1, 400}, {Decline::ConstructionFailed, false}), Kind::BinaryBvh,
        Decline::ConstructionFailed, "row 14");
    ran(run({true, 1, 1, 1, 400}, {Decline::None, true}), Kind::PackedStr, Decline::None,
        "row 15 reads no clamp of its own build");
}

// The point ST_DWithin Morton-range table: a held overlay runs; an
// ineligible index walks with its recorded fallback and builds nothing; a
// build that does not fit declines retryably, one whose proof finds no
// overlay declines and records it.
void point_range() {
    int builds = 0;
    const auto run = [&builds](const PointRangeInputs& in, PointRangeBuild outcome) {
        return select_point_dwithin_range(in, [&builds, outcome] {
            ++builds;
            return outcome;
        });
    };
    const auto same = [](const PointRangeDecision& d, PointRangeDecision want) {
        return d.morton_range == want.morton_range && d.declined == want.declined &&
               d.proved_none == want.proved_none;
    };
    const PointRangeInputs eligible{cugeo_geometry_cuda::proximity_morton::minimum_index_rows, false, true, true, false};
    expect(same(run({0, true, false, false, true}, PointRangeBuild::Capacity), {true, false, false}) &&
               !builds,
           "a held overlay did not run without a build");
    auto no_flags = eligible, infinite = eligible, small = eligible, proved = eligible;
    no_flags.proximity_flags = false;
    infinite.finite_radius = false;
    --small.indexed_rows;
    proved.proved_none = true;
    for (const auto& in : {no_flags, infinite, small, proved})
        expect(same(run(in, PointRangeBuild::Built), {}) && !builds,
               "an ineligible index built or changed its fallback");
    expect(same(run(eligible, PointRangeBuild::Built), {true, false, false}) && builds == 1,
           "an eligible index did not build once");
    expect(same(run(eligible, PointRangeBuild::Capacity), {false, true, false}),
           "a build that does not fit");
    expect(same(run(eligible, PointRangeBuild::ProvedNone), {false, true, true}),
           "a proof that finds no overlay");
}

}  // namespace

int main() {
    try {
        static_assert(packed_str_build_alpha == 4);
        forced();
        cold();
        held_and_guards();
        admission_and_build();
        point_range();
        std::cout << "index selection: " << checks << " checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
