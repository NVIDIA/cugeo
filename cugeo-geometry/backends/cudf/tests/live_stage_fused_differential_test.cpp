// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "live_stage_executor_support.hpp"
#include "live_stage_fused_programs.hpp"
#include "api_boundary.hpp"
#include "stage_plan/stage_numeric_keys.hpp"
#include "stage_plan/stage_runtime.hpp"

#include "cugeo/geometry/cudf/api.h"
#include "cugeo/geometry/cudf/native_authority.h"

#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <rmm/device_buffer.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <unistd.h>

namespace {

// One differential case: fused (a FILTER under the region point count) and
// generic, resident and (optionally) streamed; oracle, byte identity and the
// path taken.
struct FusedCase final {
  std::string name;
  char const* oracle_case{};
  std::function<void(StageProgramBuilder&, bool)> build;
  bool zone{};
  bool streamable{true};
  bool fast{true};  // the fused stage takes its fast path
  CompareOptions options{};
  // Streamed: frames may take either path (at least one generic frame).
  bool mixed_streamed{};
  // The region point count's frame this 1-based number declines (injected):
  // the AGGREGATE folds that frame's rows beside the other frames' counts.
  std::uint64_t declined_frame{};
};

struct DifferentialRow final {
  std::string name;
  std::size_t runs{};
  std::size_t fast_frames{};
  std::size_t generic_frames{};
};
std::vector<DifferentialRow> g_differential;

void differential(Executor& ex, Tables& t, FusedCase const& c) {
  stage::StageRuntimeTestHooks hooks;
  stage::set_stage_runtime_test_hooks(&hooks);
  auto const& expected = find_case(c.oracle_case);
  auto const inputs = c.zone ? both(t) : trip_only(t);
  DifferentialRow row{c.name};
  for (bool const streamed : {false, true}) {
    if (streamed && !c.streamable) continue;
    auto* chunks = streamed ? &t.chunks : nullptr;
    auto const suffix = std::string(streamed ? "_streamed" : "");
    hooks.fused_fast_frames = 0;
    hooks.fused_generic_frames = 0;
    hooks.fused_generic_nonempty_frames = 0;
    hooks.region_point_count_frames = 0;
    hooks.region_point_count_declines = 0;
    auto const generic = execute(ex, [&](auto& b) { c.build(b, false); }, inputs, chunks);
    CHECK(hooks.fused_fast_frames == 0 && hooks.fused_generic_frames == 0 &&
              hooks.region_point_count_frames == 0 && hooks.region_point_count_declines == 0,
          "[%s] generic program ran a fused stage or strategy", c.name.c_str());
    // contracts/carried-geometry.md, "Topology predicates against a constant
    // region": per-row Points against the constant, prefiltered frames
    // included, pair no row with it.
    ++g_checks;
    CHECK(generic.status != CUGEO_GEOMETRY_CUDF_SUCCESS || hooks.pair_predicates.calls == 0,
          "[%s%s] generic program paired %llu rows with the constant in %llu calls",
          c.name.c_str(), suffix.c_str(),
          static_cast<unsigned long long>(hooks.pair_predicates.pairs),
          static_cast<unsigned long long>(hooks.pair_predicates.calls));
    hooks.region_point_count_attempts = 0;
    hooks.region_point_count_decline_first = c.declined_frame;
    hooks.region_point_count_decline_count = c.declined_frame == 0 ? 0 : 1;
    hooks.aggregate_partial_merges = 0;
    auto const fused = execute(ex, [&](auto& b) { c.build(b, true); }, inputs, chunks);
    hooks.region_point_count_decline_count = 0;
    // A counted frame adds to the AGGREGATE's host total: one partial group
    // enters its state at the finish, however many frames were counted.
    ++g_checks;
    CHECK(hooks.region_point_count_frames == 0 || hooks.aggregate_partial_merges <= 1,
          "[%s%s] %llu partial merges for %llu counted frames", c.name.c_str(), suffix.c_str(),
          static_cast<unsigned long long>(hooks.aggregate_partial_merges),
          static_cast<unsigned long long>(hooks.region_point_count_frames));
    // A region point count's frames: those it counted are fast, those it
    // declined generic.
    hooks.fused_fast_frames += std::exchange(hooks.region_point_count_frames, 0);
    hooks.fused_generic_nonempty_frames += hooks.region_point_count_declines;
    hooks.fused_generic_frames += std::exchange(hooks.region_point_count_declines, 0);
    auto const frames = streamed ? t.chunks.tables.size() : std::size_t{1};
    auto const consumed = hooks.fused_fast_frames + hooks.fused_generic_frames;
    ++g_checks;
    // A raising frame ends the execution: frames up to it were consumed.
    CHECK(fused.status == CUGEO_GEOMETRY_CUDF_SUCCESS ? consumed == frames
                                        : consumed >= 1 && consumed <= frames,
          "[%s%s] fused frames %llu+%llu, want %zu (status %d %s)", c.name.c_str(),
          suffix.c_str(), static_cast<unsigned long long>(hooks.fused_fast_frames),
          static_cast<unsigned long long>(hooks.fused_generic_frames), frames, fused.status,
          fused.message.c_str());
    // Empty input demands no geometry; deferred operands need not have a fast-path layout.
    CHECK(c.declined_frame != 0 && c.declined_frame <= frames ? hooks.fused_generic_frames == 1
          : streamed && c.mixed_streamed ? hooks.fused_generic_frames >= 1
          : c.fast                     ? hooks.fused_generic_nonempty_frames == 0
                                       : hooks.fused_fast_frames == 0,
          "[%s%s] fused path: %llu fast, %llu generic frames (%llu non-empty)", c.name.c_str(), suffix.c_str(),
          static_cast<unsigned long long>(hooks.fused_fast_frames),
          static_cast<unsigned long long>(hooks.fused_generic_frames),
          static_cast<unsigned long long>(hooks.fused_generic_nonempty_frames));
    row.runs += 2;
    row.fast_frames += hooks.fused_fast_frames;
    row.generic_frames += hooks.fused_generic_frames;
    compare_or_status("generic_" + c.name + suffix, generic, expected, c.options);
    compare_or_status("fused_" + c.name + suffix, fused, expected, c.options);
    if (generic.status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
      expect_same("fused_vs_generic_" + c.name + suffix, fused, generic, expected.ordered);
    } else {
      expect_status(generic.status, fused, "fused_vs_generic_" + c.name + suffix);
      ++g_checks;
      CHECK(fused.message == generic.message, "[%s%s] fused message \"%s\", generic \"%s\"",
            c.name.c_str(), suffix.c_str(), fused.message.c_str(), generic.message.c_str());
    }
  }
  g_differential.push_back(row);
  stage::set_stage_runtime_test_hooks(nullptr);
}

std::vector<FusedCase> fused_cases() {
  std::vector<FusedCase> cases;
  for (std::string const zone : {"Z1", "Z2", "hole", "none", "literal"}) {
    for (std::string const predicate :
         {"intersects", "contains", "within", "covers", "covered_by"}) {
      for (bool const left : {false, true}) {
        auto const name = "count_" + zone + "_" + predicate + (left ? "_rp" : "");
        CountParams const p{zone, predicate, left};
        cases.push_back({name, find_case(name).name,
                         [p](StageProgramBuilder& b, bool fused) {
                           build_region_count(b, p, fused);
                         },
                         zone != "literal"});
      }
    }
  }
  // One streamed frame the strategy declines: DEFAULT's rows and the
  // other frames' counts fold into one AGGREGATE state.
  cases.push_back({"count_Z1_intersects_declined_frame", "count_Z1_intersects",
                   [](StageProgramBuilder& b, bool fused) {
                     build_region_count(b, {"Z1", "intersects"}, fused);
                   },
                   true, true, true, {}, false, 2});
  // COUNT(non-null id) and the zone through LIMIT 1 (a CROSS JOIN form).
  cases.push_back({"count_Z1_within_count_id", "count_Z1_within",
                   [](StageProgramBuilder& b, bool fused) {
                     build_region_count(b, {"Z1", "within", false, true}, fused);
                   },
                   true});
  cases.push_back({"count_Z2_covers_rp_zone_row", "count_Z2_covers_rp",
                   [](StageProgramBuilder& b, bool fused) {
                     build_region_count(b, {"Z2", "covers", true, false, true}, fused);
                   },
                   true});
  cases.push_back({"count_none_intersects_zone_row", "count_none_intersects",
                   [](StageProgramBuilder& b, bool fused) {
                     build_region_count(b, {"none", "intersects", false, false, true}, fused);
                   },
                   true});
  // COUNT(field) over a NULL constant, and over a pre-filtered relation
  // (its rows are not the Point rows: the Points are gathered by position).
  // Streamed, the id < 1030 filter keeps every row of the first chunks and
  // none of the last.
  cases.push_back({"count_none_intersects_count_id", "count_none_intersects",
                   [](StageProgramBuilder& b, bool fused) {
                     build_region_count(b, {"none", "intersects", false, true}, fused);
                   },
                   true});
  cases.push_back({"count_prefiltered_count_id", "count_prefiltered_id",
                   [](StageProgramBuilder& b, bool fused) {
                     build_region_count(b, {"Z1", "intersects", false, true, false, true},
                                        fused);
                   },
                   true});
  cases.push_back({"count_prefiltered_rows", "count_prefiltered_id",
                   [](StageProgramBuilder& b, bool fused) {
                     build_region_count(b, {"Z1", "intersects", false, false, false, true},
                                        fused);
                   },
                   true});

  return cases;
}

// FILTER[one spatial predicate against a constant] -> AGGREGATE: the generic
// stages against the oracle, resident and streamed.
void filtered_aggregates(Executor& ex, Tables& t) {
  struct Case final {
    char const* oracle_case;
    FilteredAggregate shape;
    bool zone;
    CompareOptions options{};
  };
  CompareOptions q3_options;
  q3_options.approximate = {4};  // SUM(tip) Float64 (D7)
  // MAX(tip) of the NULL-vendor group is PostgreSQL's -0 (its only tip);
  // the reducer's Float64 total-order keys identify -0 with +0 and return +0.
  CompareOptions vendor_options;
  vendor_options.signless_zero = {4};
  CompareOptions keyless_options;
  keyless_options.approximate = {4};  // AVG(tip) Float64
  std::vector<Case> const cases{
      {"q3_generic", FilteredAggregate::kQ3Month, false, q3_options},
      {"sel_zone_vendor", FilteredAggregate::kZoneVendor, true, vendor_options},
      {"sel_point_keyless", FilteredAggregate::kPointKeyless, false, keyless_options},
      {"sel_covers_hole_rp", FilteredAggregate::kCoversHole, true},
      {"sel_within_z1_month", FilteredAggregate::kWithinZ1Month, true},
      {"sel_empty_grouped", FilteredAggregate::kEmptyGrouped, false},
      {"sel_empty_keyless", FilteredAggregate::kEmptyKeyless, false},
      // DWithin against a region constant.
      {"sel_dwithin_hole_rp", FilteredAggregate::kDWithinHoleRp, true},
      {"sel_dwithin_z2_zero", FilteredAggregate::kDWithinZ2Zero, true},
      {"sel_dwithin_none", FilteredAggregate::kDWithinNone, true},
      {"sel_dwithin_negative", FilteredAggregate::kDWithinNegative, true},
  };
  for (auto const& c : cases) {
    auto const& expected = find_case(c.oracle_case);
    auto const inputs = c.zone ? both(t) : trip_only(t);
    for (bool const streamed : {false, true}) {
      auto const result =
          execute(ex, [&](auto& b) { build_filtered_aggregate(b, c.shape); }, inputs,
                  streamed ? &t.chunks : nullptr);
      compare_or_status(std::string("filtered_aggregate_") + c.oracle_case +
                            (streamed ? "_streamed" : ""),
                        result, expected, c.options);
    }
  }
}


// FILTER[ST_DWithin] -> PROJECT[.., ST_Distance of the same operands, ..] ->
// TOP_K without and with the VALUE term that hands the DWithin scan's
// distance to the ST_Distance (POINT_METRIC_SCAN), resident and
// (optionally) streamed. Both match the oracle and each other byte for byte,
// or raise the same error. Without the term no frame publishes; with it,
// each ST_Distance a published distance serves is one the run without the
// term measures (the consumer recomputes when the handover is dropped), and
// `reuses` says whether any frame publishes one.
struct HandoverCase final {
  std::string name;
  char const* oracle_case{};
  MetricParams params;
  bool streamable{true};
  bool reuses{true};
};

std::vector<HandoverCase> handover_cases() {
  std::vector<HandoverCase> cases{
      {"metric_asc", "q1_generic", {3.0, 5}},
      {"metric_desc_nulls_first", "q1_generic_desc", {3.0, 4, true, true}},
      // LIMIT 0 never pulls its input: no FILTER frame runs.
      {"metric_limit0", "q1_generic_limit0", {3.0, 0}, true, false},
      {"metric_swapped", "q1_generic", {3.0, 5, false, false, true}},
      {"metric_coords", "metric_coords", {4.0, 7, true, false, false, true}},
      {"metric_all", "metric_all", {3.0, 100}},
      // No trip lies at POINT (5 5): the FILTER keeps no row to read one.
      {"metric_zero_radius", "metric_zero_radius", {0.0, 5}, true, false},
      // A FILTER before the DWithin: in their fused segment both conditions
      // are evaluated over the producer's rows, so the scan runs and
      // publishes; or there are none.
      {"metric_prefiltered", "metric_prefiltered", {3.0, 5, false, false, false, false, 1}},
      {"metric_prefiltered_empty", "metric_prefiltered_empty",
       {3.0, 5, false, false, false, false, 2}, true, false},
      // A zero-or-one trip Point as the constant (resident only: its Read is
      // the streamed input's). No such row: a NULL constant, no scan.
      {"metric_trip_constant", "metric_trip_constant",
       {2.0, 6, false, false, false, false, 0, true, 1010}, false},
      {"metric_missing_constant", "metric_missing_constant",
       {2.0, 6, false, false, false, false, 0, true, std::nullopt}, false, false},
  };
  // A Project item no TopK key reads that raises on one row (trip 1022,
  // far_ts): not a winner (it raises only on a winner: cuGeo returns the
  // winners, where PostgreSQL evaluates the item on every row and raises), a
  // winner, and outside the radius (no row raises).
  MetricParams far{3.0, 5};
  far.far = true;
  cases.push_back({"metric_raise_nonwinner", "metric_raise_nonwinner", far});
  far.k = 11;
  cases.push_back({"metric_raise_winner", "metric_raise_winner", far});
  far.k = 5;
  far.radius = 2.5;
  cases.push_back({"metric_raise_outside", "metric_raise_outside", far});
  far.radius = 3.0;
  far.coordinates = true;  // raising item after the coordinates and a second key
  far.descending = true;
  cases.push_back({"metric_raise_winner_coords", "metric_raise_winner_coords", far});
  // ST_Distance(pickup, P) / tip, which PostgreSQL also evaluates on the
  // winners only: its zero tips are no winner under LIMIT 5, and trip 1020
  // is under LIMIT 12. Both ST_Distance calls read the published distance.
  MetricParams per_tip{3.5, 5};
  per_tip.distance_per_tip = true;
  cases.push_back({"metric_postponed_enough", "metric_postponed_enough", per_tip});
  per_tip.k = 12;
  cases.push_back({"metric_postponed_few", "metric_postponed_few", per_tip});
  return cases;
}

void handover(Executor& ex, Tables& t, HandoverCase const& c) {
  stage::StageRuntimeTestHooks hooks;
  stage::set_stage_runtime_test_hooks(&hooks);
  auto const& expected = find_case(c.oracle_case);
  for (bool const streamed : {false, true}) {
    if (streamed && !c.streamable) continue;
    auto* chunks = streamed ? &t.chunks : nullptr;
    auto const label = c.name + (streamed ? "_streamed" : "");
    auto const run = [&](bool term) {
      hooks.point_metric = {};
      auto observed =
          execute(ex, [&](auto& b) { build_metric(b, c.params, term); }, trip_only(t), chunks);
      return std::pair{std::move(observed), hooks.point_metric};
    };
    auto const [generic, evaluated] = run(false);
    auto const [reused, read] = run(true);
    compare_or_status("generic_" + label, generic, expected);
    compare_or_status("handover_" + label, reused, expected);
    if (generic.status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      expect_status(generic.status, reused, "handover_vs_generic_" + label);
      ++g_checks;
      CHECK(reused.message == generic.message, "[%s] handover message \"%s\", generic \"%s\"",
            label.c_str(), reused.message.c_str(), generic.message.c_str());
      continue;
    }
    expect_same("handover_vs_generic_" + label, reused, generic, expected.ordered);
    g_checks += 3;
    CHECK(evaluated.published == 0 && evaluated.reused == 0,
          "[%s] without the term: %llu frames published, %llu distances read", label.c_str(),
          static_cast<unsigned long long>(evaluated.published),
          static_cast<unsigned long long>(evaluated.reused));
    CHECK(c.reuses ? read.published != 0 && read.reused != 0 : read.reused == 0,
          "[%s] with the term: %llu frames published, %llu distances read", label.c_str(),
          static_cast<unsigned long long>(read.published),
          static_cast<unsigned long long>(read.reused));
    CHECK(read.measured + read.reused == evaluated.measured,
          "[%s] %llu measured + %llu read with the term, %llu measured without", label.c_str(),
          static_cast<unsigned long long>(read.measured),
          static_cast<unsigned long long>(read.reused),
          static_cast<unsigned long long>(evaluated.measured));
    std::fprintf(stderr, "[handover] %-40s published %llu read %llu measured %llu/%llu\n",
                 label.c_str(), static_cast<unsigned long long>(read.published),
                 static_cast<unsigned long long>(read.reused),
                 static_cast<unsigned long long>(read.measured),
                 static_cast<unsigned long long>(evaluated.measured));
  }
  stage::set_stage_runtime_test_hooks(nullptr);
}

void fused_differential(Executor& ex, Tables& t) {
  for (auto const& c : fused_cases()) differential(ex, t, c);
  std::size_t runs{};
  for (auto const& row : g_differential) {
    runs += row.runs;
    std::fprintf(stderr,
                 "[differential] %-40s runs %zu fast frames %zu generic frames %zu\n",
                 row.name.c_str(), row.runs, row.fast_frames, row.generic_frames);
  }
  std::fprintf(stderr, "[differential] %zu cases, %zu runs: fused == generic == oracle\n",
               g_differential.size(), runs);
}

}

int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  Tables tables = import_tables(context);
  {
    Executor executor{context};
    sections("fused_differential", [&] { fused_differential(executor, tables); });
    sections("filtered_aggregates", [&] { filtered_aggregates(executor, tables); });
    sections("distance_handover", [&] {
      for (auto const& c : handover_cases()) handover(executor, tables, c);
    });
  }
  sections.finish();
  release_tables(tables);
  std::cout << "L3c fused vs generic stages: " << g_checks << " checks: PASS\n";
  return 0;
}
