// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "live_stage_join_support.hpp"
#include "live_stage_knn_support.hpp"
#include "stage_plan/stage_runtime.hpp"
#include "cugeo/geometry/cudf/native_authority.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace {

// PROJECT (id, [target id,] distance) -> SORT (id[, target id], distance).
void id_distance_result(StageProgramBuilder& b, std::uint64_t pairs, bool with_target) {
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const d = knn_distance(b, pairs);
  std::vector<std::uint64_t> items{b.field_in(pairs, trip::kId)};
  std::vector<sb::FieldSpec> outputs{{kOutId, "id", sb::int64(false)}};
  if (with_target) {
    items.push_back(b.field_in(pairs, kTargetId));
    outputs.push_back({kOutTarget, "zone_id", sb::int64(false)});
  }
  items.push_back(d);
  outputs.push_back({kOutDistance, "d", b.occurrence_type(d)});
  auto const projected = b.project(pairs, items, outputs);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  std::vector<sb::KeySpec> keys{{b.field_in(projected, kOutId), false, false}};
  if (with_target) keys.push_back({b.field_in(projected, kOutTarget), false, false});
  keys.push_back({b.field_in(projected, kOutDistance), false, false});
  b.result(b.sort(projected, keys));
}

// Read kn_gap, not the oracle's trip rows, as the `trip` input.
bool g_gap_trips = false;

// Target tables supplied in row-range partitions: each table's 0-row
// descriptor table and its partitions. While g_partitions is set, the first
// of these tables a program reads arrives in its partitions (zone, last,
// only where it is the KNN target: no other of them is read).
struct TargetPartitions final {
  struct Table final {
    char const* id{};
    cugeo_geometry_cudf_table* empty{};
    Chunks parts;
  };
  char const* layout{};
  std::vector<Table> tables;
  // The oracle cases whose partitioned run was refused (CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE).
  std::vector<std::string> refused;
  // The partitions of the table the last run read.
  std::size_t read{};
};
TargetPartitions* g_partitions = nullptr;

void knn_progress(char const* phase) {
  std::fprintf(stderr, "KNN_PROGRESS %s\n", phase);
  std::fflush(stderr);
}

Observed run_knn(Executor& ex, KnnTables& t, bool streamed, std::uint64_t capacity,
                 Program const& build, stage::StageFaults faults = {}) {
  stage::StageRuntimeTestHooks hooks;
  hooks.knn_join_page_capacity = capacity;
  hooks.knn_join_count_page_nulls = true;
  hooks.faults = faults;
  stage::set_stage_runtime_test_hooks(&hooks);
  StageProgramBuilder b;
  build(b);
  std::vector<Input> inputs{{sb::kZone, t.base.zone},
                            {sb::kTrip, g_gap_trips ? t.gap : t.base.trip},
                            {kTies, t.ties},
                            {kGeneral, t.general},
                            {kRanked, t.ranked},
                            {kRankedWide, t.ranked_wide},
                            {kPoints, t.points}};
  auto const& read = b.read_inputs();
  std::erase_if(inputs, [&](Input const& input) { return !read.contains(input.id); });
  Chunks* parts = nullptr;
  if (g_partitions != nullptr) {
    for (auto& table : g_partitions->tables) {
      auto const input = std::ranges::find_if(
          inputs, [&](Input const& input) { return std::strcmp(input.id, table.id) == 0; });
      if (input == inputs.end()) continue;
      input->table = table.empty;
      parts = &table.parts;
      g_partitions->read = table.parts.tables.size();
      break;
    }
    CHECK(parts != nullptr, "the program reads a partitioned target table");
  }
  std::fprintf(stderr, "KNN_PROGRESS execution begin streamed=%d capacity=%llu target=%s\n",
               streamed, static_cast<unsigned long long>(capacity),
               g_partitions != nullptr ? g_partitions->layout : "whole");
  std::fflush(stderr);
  auto run = ex.run(b, inputs, streamed ? (g_gap_trips ? &t.gap_chunks : &t.base.chunks) : nullptr,
                    parts);
  std::fprintf(stderr,
               "KNN_PROGRESS execution end streamed=%d capacity=%llu target=%s status=%d\n",
               streamed, static_cast<unsigned long long>(capacity),
               g_partitions != nullptr ? g_partitions->layout : "whole", run.status);
  std::fflush(stderr);
  stage::set_stage_runtime_test_hooks(nullptr);
  // Each page's distance null count is the count of its invalid bits, as
  // every libcudf consumer of the page assumes; materializing the result
  // recomputes it, so only the pages show a wrong one.
  auto const& knn = hooks.knn_join;
  ++g_checks;
  CHECK(knn.null_counted_pages == knn.pages && knn.null_count_mismatches == 0,
        "[capacity %llu%s] %llu of %llu pages report a distance null count other than their "
        "invalid bits (%llu counted)",
        static_cast<unsigned long long>(capacity), streamed ? ", streamed" : "",
        static_cast<unsigned long long>(knn.null_count_mismatches),
        static_cast<unsigned long long>(knn.pages),
        static_cast<unsigned long long>(knn.null_counted_pages));
  return {std::move(run), hooks};
}

std::string label_of(char const* name, bool streamed, std::uint64_t capacity) {
  return std::string{name} + (streamed ? " streamed" : " resident") + " capacity " +
         std::to_string(capacity);
}

// `build` equals oracle case `name` (compare_knn), resident and streamed, at
// page capacities 0, 1 and 3 (or `capacities`), with one target index per
// execution (none when a side is empty) and one join run per query chunk.
// Under g_partitions: `build` with its target table in partitions equals
// oracle case `name` and, row for row, the run over the whole target table,
// with one partition search per query frame and partition (or one for a
// stream of none; none for a frame with no row after the first run) and
// pages within the capacity. A refused run is recorded
// in g_partitions->refused.
void expect_partitioned(Executor& ex, KnnTables& t, char const* name, Program const& build,
                        bool streamed, std::uint64_t capacity) {
  auto const check = label_of(name, streamed, capacity) + " target " + g_partitions->layout;
  auto const observed = run_knn(ex, t, streamed, capacity, build);
  if (observed.run.status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE) {
    g_partitions->refused.emplace_back(name);
    return;
  }
  compare_knn(check, observed.run, find_case(name));
  auto* const partitions = std::exchange(g_partitions, nullptr);
  auto const whole = run_knn(ex, t, streamed, capacity, build);
  g_partitions = partitions;
  expect_same(check + " vs the whole target", observed.run, whole.run, true);
  auto const& knn = observed.hooks.knn_join;
  auto const parts = static_cast<std::uint64_t>(std::max<std::size_t>(partitions->read, 1));
  ++g_checks;
  CHECK(knn.runs >= 1 && knn.empty_query_runs < knn.runs &&
            knn.target_partitions == (knn.runs - knn.empty_query_runs) * parts,
        "[%s] %llu runs (%llu with no query row), %llu partition searches over %llu partitions",
        check.c_str(), static_cast<unsigned long long>(knn.runs),
        static_cast<unsigned long long>(knn.empty_query_runs),
        static_cast<unsigned long long>(knn.target_partitions),
        static_cast<unsigned long long>(parts));
  if (capacity != 0) {
    CHECK(knn.max_page_pairs <= capacity, "[%s] a page of %llu pairs", check.c_str(),
          static_cast<unsigned long long>(knn.max_page_pairs));
  }
}

// When set, expect_knn runs only the streamed (true) or the resident (false)
// executions.
std::optional<bool> g_streamed;

void expect_knn(Executor& ex, KnnTables& t, char const* name, Program const& build,
                bool resident_only = false,
                std::function<void(Observed const&, bool, std::uint64_t)> const& also = {},
                std::uint64_t index_preparations = 1,
                std::vector<std::uint64_t> const& capacities = {0, 1, 3}) {
  for (auto const streamed : {false, true}) {
    if (streamed && resident_only) continue;
    if (g_streamed && streamed != *g_streamed) continue;
    for (auto const capacity : capacities) {
      // Every page capacity runs the same query path.
      if (capacity != capacities.front() && router_coverage::paths_only()) break;
      if (g_partitions != nullptr) {
        expect_partitioned(ex, t, name, build, streamed, capacity);
        continue;
      }
      auto const observed = run_knn(ex, t, streamed, capacity, build);
      auto const check = label_of(name, streamed, capacity);
      compare_knn(check, observed.run, find_case(name));
      auto const& knn = observed.hooks.knn_join;
      ++g_checks;
      CHECK(knn.index_preparations == index_preparations, "[%s] %llu target index preparations",
            check.c_str(), static_cast<unsigned long long>(knn.index_preparations));
      CHECK(knn.target_partitions == 0 && knn.candidate_merges == 0,
            "[%s] a resident target ran %llu partition searches", check.c_str(),
            static_cast<unsigned long long>(knn.target_partitions));
      CHECK(knn.runs >= 1 && knn.pages >= knn.runs, "[%s] %llu runs, %llu pages", check.c_str(),
            static_cast<unsigned long long>(knn.runs),
            static_cast<unsigned long long>(knn.pages));
      if (capacity != 0) {
        CHECK(knn.max_page_pairs <= capacity, "[%s] a page of %llu pairs", check.c_str(),
              static_cast<unsigned long long>(knn.max_page_pairs));
        CHECK(knn.pages * capacity >= knn.pairs, "[%s] %llu pages for %llu pairs",
              check.c_str(), static_cast<unsigned long long>(knn.pages),
              static_cast<unsigned long long>(knn.pairs));
      }
      if (also) also(observed, streamed, capacity);
    }
  }
}


void all_minimum(Executor& ex, KnnTables& t) {
  auto const& source = find_case("knn_ties_all");
  std::map<std::int64_t, double> minima;
  for (std::size_t row = 0; row < source.rows; ++row) {
    auto const q = std::strtoll(source.cells[3 * row], nullptr, 10);
    auto const d = parse_double(source.cells[3 * row + 2]);
    auto [at, inserted] = minima.emplace(q, d);
    if (!inserted) at->second = std::min(at->second, d);
  }
  for (auto const cutoff : {std::optional<double>{}, std::optional<double>{2.5}}) {
    std::vector<char const*> cells;
    for (std::size_t row = 0; row < source.rows; ++row) {
      auto const q = std::strtoll(source.cells[3 * row], nullptr, 10);
      auto const d = parse_double(source.cells[3 * row + 2]);
      if (d == minima.at(q) && (!cutoff || d <= *cutoff)) {
        cells.insert(cells.end(), source.cells + 3 * row, source.cells + 3 * row + 3);
      }
    }
    auto expected = source;
    expected.rows = cells.size() / 3;
    expected.cells = cells.data();
    CHECK(expected.rows != 0, "all-minimum reference selected no rows");
    for (auto const streamed : {false, true}) {
      for (std::uint64_t capacity : {1, 3}) {
        auto const observed = run_knn(ex, t, streamed, capacity, [&](StageProgramBuilder& b) {
          auto const query = trips(b);
          auto const target = targets(b, kTies);
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
          auto const pairs = b.knn_join(query, target, pickup_of(b, query), target_of(b, target),
              0, CUGEO_GEOMETRY_CUDF_NULL_KNN_SKIPS_NULL_EMPTY, CUGEO_GEOMETRY_CUDF_KNN_ALL_MINIMUM, cutoff);
          id_distance_result(b, pairs, true);
        });
        compare_knn("all-minimum", observed.run, expected);
        CHECK(observed.hooks.knn_join.pages > 1 && observed.hooks.knn_join.max_page_pairs <= capacity,
              "all-minimum did not cross bounded pages");
      }
    }
  }
}

void ties(Executor& ex, KnnTables& t) {
  struct Case final {
    char const* name;
    std::uint64_t k;
    bool with_target;
  };
  for (auto const c : {Case{"knn_ties_k1", 1, false}, Case{"knn_ties_k2", 2, false},
                       Case{"knn_ties_k3", 3, false}, Case{"knn_ties_all", 10, true}}) {
    auto const build = [&](StageProgramBuilder& b) {
      auto const query = trips(b);
      id_distance_result(b, knn(b, query, targets(b, kTies), c.k), c.with_target);
    };
    auto const rows = find_case(c.name).rows;
    expect_knn(ex, t, c.name, build, false,
               [&](Observed const& observed, bool streamed, std::uint64_t) {
                 auto const& knn = observed.hooks.knn_join;
                 // Every pair is emitted once: min(k, eligible) per query row.
                 CHECK(knn.pairs == rows && knn.cursor_pairs == rows,
                       "[%s] %llu pairs (%llu from the cursor), oracle %zu", c.name,
                       static_cast<unsigned long long>(knn.pairs),
                       static_cast<unsigned long long>(knn.cursor_pairs), rows);
                 CHECK(knn.runs == (streamed ? t.base.chunks.tables.size() : 1),
                       "[%s] %llu runs", c.name, static_cast<unsigned long long>(knn.runs));
                 // Contract (contracts/knn-join.md, Admission): polygonal
                 // targets take a BVH search.
                 CHECK(knn.strategies[CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH] != 0 &&
                           knn.strategies[CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_MORTON_LEAVES] == 0,
                       "[%s] %llu BVH and %llu filter-then-refine cursors", c.name,
                       static_cast<unsigned long long>(
                           knn.strategies[CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH]),
                       static_cast<unsigned long long>(
                           knn.strategies[CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_MORTON_LEAVES]));
               });
  }
}

TargetPartitions import_target_partitions(
    Context const& context, char const* layout,
    std::function<std::vector<std::size_t>(std::size_t)> const& bounds);
void release_partitions(TargetPartitions& partitions);

// A computed target operand (ST_Centroid of the boundary) is evaluated once
// per execution: a query streamed in chunks runs the join once per chunk
// against the one evaluated target, with the rows of the resident run. Over
// the target in uneven partitions (one empty), each partition with rows
// evaluates its own target, with the rows of the resident run.
void computed_target(Executor& ex, KnnTables& t, Context const& context) {
  auto const build = [](StageProgramBuilder& b) {
    auto const query = trips(b);
    auto const target = targets(b, kGeneral);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const q = sb::geom_from_wkb(b, b.field_in(query, trip::kPickupWkb), sb::kPointFamily);
    auto const boundary = target_of(b, target);
    auto const centroid =
        b.call("spatial:centroid", "planar_geometry", {boundary},
               sb::geometry(sb::kPointFamily, b.occurrence_type(boundary).nullable));
    auto const pairs = b.knn_join(query, target, q, centroid, 2, CUGEO_GEOMETRY_CUDF_NULL_KNN_SKIPS_NULL_EMPTY);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const projected =
        b.project(pairs, {b.field_in(pairs, trip::kId), b.field_in(pairs, kTargetId)},
                  {{kOutId, "id", sb::int64(false)}, {kOutTarget, "zone_id", sb::int64(false)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.sort(projected, {{b.field_in(projected, kOutId), false, false},
                                {b.field_in(projected, kOutTarget), false, false}}));
  };
  auto const chunks = static_cast<std::uint64_t>(t.base.chunks.tables.size());
  CHECK(chunks > 1, "computed_target: %llu query chunks", static_cast<unsigned long long>(chunks));
  auto const resident = run_knn(ex, t, false, 0, build);
  auto const streamed = run_knn(ex, t, true, 0, build);
  expect_same("computed_target streamed vs resident", streamed.run, resident.run, true);
  for (auto const* observed : {&resident, &streamed}) {
    auto const& knn = observed->hooks.knn_join;
    auto const runs = observed == &streamed ? chunks : 1;
    ++g_checks;
    CHECK(knn.runs == runs && knn.target_evaluations == 1 && knn.index_preparations == 1,
          "computed_target: %llu runs (want %llu), %llu target evaluations, %llu index "
          "preparations",
          static_cast<unsigned long long>(knn.runs), static_cast<unsigned long long>(runs),
          static_cast<unsigned long long>(knn.target_evaluations),
          static_cast<unsigned long long>(knn.index_preparations));
  }
  auto const bounds = [](std::size_t rows) {
    return std::vector<std::size_t>{0, 1, 1, std::min<std::size_t>(4, rows), rows};
  };
  auto partitions = import_target_partitions(context, "uneven", bounds);
  g_partitions = &partitions;
  auto const partitioned = run_knn(ex, t, false, 0, build);
  g_partitions = nullptr;
  expect_same("computed_target partitioned vs resident", partitioned.run, resident.run, true);
  auto const cuts = bounds(oracle::kZoneKnnGeneralRows);
  std::uint64_t filled = 0;
  for (std::size_t p = 1; p < cuts.size(); ++p) filled += cuts[p] > cuts[p - 1] ? 1 : 0;
  auto const& knn = partitioned.hooks.knn_join;
  ++g_checks;
  CHECK(knn.target_partitions == cuts.size() - 1 && knn.target_evaluations == filled,
        "computed_target partitioned: %llu partition searches, %llu target evaluations (want "
        "%llu)",
        static_cast<unsigned long long>(knn.target_partitions),
        static_cast<unsigned long long>(knn.target_evaluations),
        static_cast<unsigned long long>(filled));
  release_partitions(partitions);
}

// KNN_JOIN -> PROJECT (id, distance) -> AGGREGATE AVG by id -> TOP_K.
void q12_shape(StageProgramBuilder& b, std::uint64_t k, char const* table) {
  auto const pairs = knn(b, trips(b), targets(b, table), k);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const d = knn_distance(b, pairs);
  auto const projected =
      b.project(pairs, {b.field_in(pairs, trip::kId), d},
                {{kOutId, "id", sb::int64(false)}, {kOutDistance, "d", b.occurrence_type(d)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
  auto const grouped = b.aggregate(
      projected, {b.field_in(projected, kOutId)},
      {{sb::AggKind::AVG, b.field_in(projected, kOutDistance), sb::float64(true)}},
      {{kOutId, "id", sb::int64(false)}, {kOutAverage, "avg", sb::float64(true)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
  b.result(b.top_k(grouped,
                   {{b.field_in(grouped, kOutAverage), true, true},
                    {b.field_in(grouped, kOutId), false, false}},
                   5));
}

void consumers(Executor& ex, KnnTables& t) {
  expect_knn(ex, t, "knn_ties_q12", [](StageProgramBuilder& b) { q12_shape(b, 3, kTies); });
  // ST_Distance in a FILTER over the pairs, then again in the PROJECT.
  expect_knn(ex, t, "knn_ties_near",
             [](StageProgramBuilder& b) {
               auto const pairs = knn(b, trips(b), targets(b, kTies), 3);
               b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
               auto const near = b.filter(
                   pairs, sb::compare(b, "core:less_equal", "float64",
                                      {knn_distance(b, pairs), radius(b, 2.5)}));
               id_distance_result(b, near, false);
             });
  // GROUP BY the target key: COUNT(*), AVG(distance).
  expect_knn(ex, t, "knn_general_by_target",
             [](StageProgramBuilder& b) {
               auto const pairs = knn(b, trips(b), targets(b, kGeneral), 2);
               b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
               auto const grouped = b.aggregate(
                   pairs, {b.field_in(pairs, kTargetId)},
                   {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)},
                    {sb::AggKind::AVG, knn_distance(b, pairs), sb::float64(true)}},
                   {{kOutTarget, "zone_id", sb::int64(false)},
                    {kOutN, "n", sb::int64(false)},
                    {kOutAverage, "avg", sb::float64(true)}});
               b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
               b.result(b.sort(grouped, {{b.field_in(grouped, kOutTarget), false, false}}));
             });
  // 1-NN over a filtered query side (a compacted query domain) and a
  // filtered target side (a selected target index).
  expect_knn(
      ex, t, "knn_general_1nn_filtered",
      [](StageProgramBuilder& b) {
        auto query = trips(b);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        query = b.filter(query, sb::compare(b, "core:less_equal", "int32",
                                            {b.literal(sb::int32(false), true, 3),
                                             b.field_in(query, trip::kPassengers)}));
        auto target = targets(b, kGeneral);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        target = b.filter(target, sb::not_(b, sb::compare(b, "core:equal", "int64",
                                                          {b.field_in(target, kTargetId),
                                                           b.literal(sb::int64(false), true,
                                                                     sb::signed_bits(4))})));
        auto const pairs = knn(b, query, target, 1);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const d = knn_distance(b, pairs);
        auto const projected = b.project(
            pairs, {b.field_in(pairs, trip::kId), b.field_in(pairs, kTargetId), d},
            {{kOutId, "id", sb::int64(false)},
             {kOutTarget, "zone_id", sb::int64(false)},
             {kOutDistance, "d", b.occurrence_type(d)}});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        b.result(b.sort(projected, {{b.field_in(projected, kOutId), false, false}}));
      }, false, [](Observed const& observed, bool, std::uint64_t) {
        CHECK(observed.hooks.knn_join.compacted_query_runs >= 1, "filtered query not compacted");
      });
  // A FILTER reading both sides of the pairs (zone_id < passengers).
  expect_knn(ex, t, "knn_general_cross_filter",
             [](StageProgramBuilder& b) {
               auto const pairs = knn(b, trips(b), targets(b, kGeneral), 3);
               b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
               auto const kept = b.filter(
                   pairs, sb::compare(b, "core:less_than", "int64",
                                      {b.field_in(pairs, kTargetId),
                                       sb::to_int64(b, b.field_in(pairs, trip::kPassengers))}));
               b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
               b.result(b.aggregate(kept, {b.field_in(kept, kTargetId)},
                                    {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                                    {{kOutTarget, "zone_id", sb::int64(false)},
                                     {kOutN, "n", sb::int64(false)}}));
             });
}

// The query side is a SPATIAL_JOIN's pairs (a trip once per pickup zone):
// KNN of each pair's dropoff.
void pairs_query(Executor& ex, KnnTables& t) {
  expect_knn(ex, t, "knn_general_pairs_query", [](StageProgramBuilder& b) {
    auto const joined = within_join(b, trips(b, true), all_zones(b));
    auto const pairs = knn(b, joined, targets(b, kGeneral), 1, trip::kDropoffWkb);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    auto const grouped = b.aggregate(
        pairs, {b.field_in(pairs, zone::kZoneId), b.field_in(pairs, kTargetId)},
        {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
        {{kOutPickupZone, "pickup_zone", sb::int64(false)},
         {kOutTarget, "zone_id", sb::int64(false)},
         {kOutN, "n", sb::int64(false)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.sort(grouped, {{b.field_in(grouped, kOutPickupZone), false, false},
                              {b.field_in(grouped, kOutTarget), false, false}}));
  });
}

// The target side repeats zone_g rows, once per trip whose dropoff lies
// within 0.5 of it: SORT over a SPATIAL_JOIN's pairs (a breaker, so the
// target side is resident). The trip table is read twice, so only resident.
void build_repeated(StageProgramBuilder& b) {
  auto const zones = targets(b, kGeneral);
  auto const others =
      b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kDropoffWkb}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  auto const near = b.join(zones, others,
                           sb::dwithin(b, dropoff_of(b, others), target_of(b, zones),
                                       radius(b, 0.5)),
                           CUGEO_GEOMETRY_CUDF_JOIN_INNER);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const projected =
      b.project(near, {b.field_in(near, kTargetId), b.field_in(near, kTargetWkb)},
                {{kRepeatedId, "zone_id", sb::int64(false)},
                 {kRepeatedWkb, "boundary_wkb", sb::binary(true)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const sorted = b.sort(projected, {{b.field_in(projected, kRepeatedId), false, false}});
  auto const query = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kPickupWkb}));
  auto const pairs = knn(b, query, sorted, 4, trip::kPickupWkb, kRepeatedWkb);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const d = knn_distance(b, pairs, kRepeatedWkb);
  auto const out =
      b.project(pairs, {b.field_in(pairs, trip::kId), d},
                {{kOutId, "id", sb::int64(false)}, {kOutDistance, "d", b.occurrence_type(d)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  b.result(b.sort(out, {{b.field_in(out, kOutId), false, false},
                        {b.field_in(out, kOutDistance), false, false}}));
}

void repeated_targets(Executor& ex, KnnTables& t) {
  auto const rows = find_case("knn_repeated_targets").rows;
  expect_knn(ex, t, "knn_repeated_targets", build_repeated, true,
             [&](Observed const& observed, bool, std::uint64_t) {
               auto const& knn = observed.hooks.knn_join;
               // The cursor returns distinct geometry rows; the expansion
               // keeps k frame rows per query.
               CHECK(knn.pairs == rows && knn.cursor_pairs <= rows,
                     "repeated targets: %llu pairs (%llu from the cursor), oracle %zu",
                     static_cast<unsigned long long>(knn.pairs),
                     static_cast<unsigned long long>(knn.cursor_pairs), rows);
             });
}

// PROJECT (id, target key, distance) of the pairs, in emission order.
std::uint64_t id_target_distance(StageProgramBuilder& b, std::uint64_t pairs,
                                 std::uint32_t target_id = kTargetId,
                                 std::uint32_t target_wkb = kTargetWkb) {
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const d = knn_distance(b, pairs, target_wkb);
  return b.project(pairs, {b.field_in(pairs, trip::kId), b.field_in(pairs, target_id), d},
                   {{kOutId, "id", sb::int64(false)},
                    {kOutTarget, "zone_id", sb::int64(false)},
                    {kOutDistance, "d", b.occurrence_type(d)}});
}

// k far above the target count, and zero-or-one (LIMIT 1, LIMIT 0) sides. An
// empty side pairs nothing and prepares no target index. None has a SORT after
// the join: the oracle's order is the emission order.
void large_k_and_limits(Executor& ex, KnnTables& t) {
  // The cursor asks for min(k, targets), so k = INT32_MAX runs.
  expect_knn(ex, t, "knn_general_k_max", [](StageProgramBuilder& b) {
    b.result(id_target_distance(b, knn(b, trips(b), targets(b, kGeneral), 2147483647)));
  });
  struct Side {
    char const* query;
    char const* target;
    std::uint64_t count;
  };
  for (auto const& side : {Side{"knn_general_limit1_query", "knn_general_limit1_target", 1},
                           Side{"knn_general_limit0_query", "knn_general_limit0_target", 0}}) {
    auto const count = side.count;
    expect_knn(ex, t, side.query, [count](StageProgramBuilder& b) {
      auto query = trips(b);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      query = b.limit(query, count);
      b.result(id_target_distance(b, knn(b, query, targets(b, kGeneral), 3)));
    }, false, {}, count);
    expect_knn(ex, t, side.target, [count](StageProgramBuilder& b) {
      auto target = targets(b, kGeneral);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      target = b.limit(target, count);
      b.result(id_target_distance(b, knn(b, trips(b), target, 3)));
    }, false, {}, count);
  }
}

// SORT (passengers DESC NULLS FIRST, id) of the trips -> KNN_JOIN k = 2: the
// query side is a breaker's output (oracle knn_general_order_sorted).
void build_sorted_query(StageProgramBuilder& b) {
  auto query = trips(b);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  query = b.sort(query, {{b.field_in(query, trip::kPassengers), true, true},
                         {b.field_in(query, trip::kId), false, false}});
  b.result(id_target_distance(b, knn(b, query, targets(b, kGeneral), 2)));
}

// Pairs come out in query frame-row order, then ascending distance, also when
// the query side is compacted (a reordered or repeated frame). Streamed, the
// SORT carries its rows' pickup Points past the chunks.
void order(Executor& ex, KnnTables& t) {
  expect_knn(
      ex, t, "knn_general_order_sorted", build_sorted_query,
      false, [](Observed const& observed, bool streamed, std::uint64_t) {
        CHECK(observed.hooks.knn_join.compacted_query_runs >= 1, "sorted query not compacted");
        // Streamed: every query row's Point is carried once, by the SORT.
        CHECK(streamed == (observed.hooks.carried_geometry_rows != 0),
              "sorted query: %llu carried Point rows",
              static_cast<unsigned long long>(observed.hooks.carried_geometry_rows));
      });
  // A trip's dropoff once per pickup zone, the pairs sorted by (zone, trip).
  expect_knn(ex, t, "knn_general_order_repeated", [](StageProgramBuilder& b) {
    auto const joined = within_join(b, trips(b, true), all_zones(b));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const sorted = b.sort(joined, {{b.field_in(joined, zone::kZoneId), false, false},
                                        {b.field_in(joined, trip::kId), false, false}});
    auto const pairs = knn(b, sorted, targets(b, kGeneral), 2, trip::kDropoffWkb);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const d = sb::distance(b, dropoff_of(b, pairs), target_of(b, pairs));
    b.result(b.project(pairs,
                       {b.field_in(pairs, zone::kZoneId), b.field_in(pairs, trip::kId),
                        b.field_in(pairs, kTargetId), d},
                       {{kOutPickupZone, "pickup_zone", sb::int64(false)},
                        {kOutId, "id", sb::int64(false)},
                        {kOutTarget, "zone_id", sb::int64(false)},
                        {kOutDistance, "d", b.occurrence_type(d)}}));
  });
}

// KNN_JOIN -> PROJECT (key, distance) -> AGGREGATE ORDERED AVG -> SORT: the
// ORDERED Float8 contract folds the pairs in their emitted order (per query
// row ascending distance, query rows in trip order), the fold of
// PostgreSQL's avg(d ORDER BY ...). Keyed by the query row (the Q12 shape) and
// by the target, whose groups span query rows, chunks and pages.
void ordered_average(Executor& ex, KnnTables& t) {
  struct Case final {
    char const* name;
    char const* table;
    bool by_target;
  };
  for (auto const c : {Case{"knn_ordered_avg_query", kGeneral, false},
                       Case{"knn_ordered_avg_query_ties", kTies, false},
                       Case{"knn_ordered_avg_target", kGeneral, true}}) {
    expect_knn(ex, t, c.name, [&](StageProgramBuilder& b) {
      auto const pairs = knn(b, trips(b), targets(b, c.table), 3);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const d = knn_distance(b, pairs);
      auto const key = c.by_target ? b.field_in(pairs, kTargetId) : b.field_in(pairs, trip::kId);
      auto const projected = b.project(
          pairs, {key, d},
          {{kOutId, "key", sb::int64(false)}, {kOutDistance, "d", b.occurrence_type(d)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
      auto const grouped = b.aggregate(
          projected, {b.field_in(projected, kOutId)},
          {{sb::AggKind::AVG_ORDERED, b.field_in(projected, kOutDistance), sb::float64(true)}},
          {{kOutTarget, "key", sb::int64(false)}, {kOutAverage, "avg", sb::float64(true)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      b.result(b.sort(grouped, {{b.field_in(grouped, kOutTarget), false, false}}));
    });
  }
}

// Tied targets with distinct weights (zone_d's `w`) and every eligible
// target per query row: the fold order of tied targets decides the bits
// (the generator checks that the reversed tie order changes them). Ties
// break by target geometry row, so a sorted or top-k target frame (both
// reversing the rows) folds in the same order as the Read. `read_only`: the
// Read shape alone, the one a partitioned target takes.
void ordered_tie_order(Executor& ex, KnnTables& t, bool read_only = false) {
  enum class Target : std::uint8_t { kRead, kSorted, kTopK };
  for (auto const shape : {Target::kRead, Target::kSorted, Target::kTopK}) {
    if (read_only && shape != Target::kRead) continue;
    expect_knn(ex, t, "knn_ordered_avg_tie_weights", [&](StageProgramBuilder& b) {
      auto target = targets(b, kTies, true);
      if (shape == Target::kSorted) {
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        target = b.sort(target, {{b.field_in(target, kTargetId), true, false}});
      } else if (shape == Target::kTopK) {
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
        target = b.top_k(target, {{b.field_in(target, kTargetId), true, false}},
                         oracle::kZoneKnnTiesRows);
      }
      auto const pairs = knn(b, trips(b), target, 10);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const projected =
          b.project(pairs, {b.field_in(pairs, trip::kId), b.field_in(pairs, kTargetW)},
                    {{kOutId, "id", sb::int64(false)}, {kOutWeight, "w", sb::float64(true)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
      auto const grouped = b.aggregate(
          projected, {b.field_in(projected, kOutId)},
          {{sb::AggKind::AVG_ORDERED, b.field_in(projected, kOutWeight), sb::float64(true)}},
          {{kOutKey, "id", sb::int64(false)}, {kOutAverage, "avg", sb::float64(true)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      b.result(b.sort(grouped, {{b.field_in(grouped, kOutKey), false, false}}));
    });
  }
}

// ORDERED over chained KNN: the downstream query side is the upstream
// KNN_JOIN's pairs (each trip's dropoff once per pickup neighbour, a paged
// query side). The fold order is the upstream pair order, then each pair's
// downstream pairs by distance; grouped by the upstream target, so a group
// folds across query rows, upstream pairs, pages and chunks.
void ordered_chained(Executor& ex, KnnTables& t) {
  for (auto const streamed : {false, true}) {
    for (auto const capacity : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{3}}) {
      // Every page capacity runs the same query path.
      if (capacity != 0 && router_coverage::paths_only()) break;
      auto const observed = run_knn(ex, t, streamed, capacity, [](StageProgramBuilder& b) {
        auto const upstream = knn(b, trips(b, true), targets(b, kGeneral), 2);
        auto const zones = targets(b, kGeneral);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const renamed =
            b.project(zones, {b.field_in(zones, kTargetId), b.field_in(zones, kTargetWkb)},
                      {{kRepeatedId, "zone_id", sb::int64(false)},
                       {kRepeatedWkb, "boundary_wkb", sb::binary(true)}});
        auto const pairs = knn(b, upstream, renamed, 2, trip::kDropoffWkb, kRepeatedWkb);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const d = sb::distance(b, dropoff_of(b, pairs), target_of(b, pairs, kRepeatedWkb));
        auto const projected =
            b.project(pairs, {b.field_in(pairs, kTargetId), d},
                      {{kOutId, "zone_id", sb::int64(false)},
                       {kOutDistance, "d", b.occurrence_type(d)}});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
        auto const grouped = b.aggregate(
            projected, {b.field_in(projected, kOutId)},
            {{sb::AggKind::AVG_ORDERED, b.field_in(projected, kOutDistance), sb::float64(true)}},
            {{kOutKey, "zone_id", sb::int64(false)}, {kOutAverage, "avg", sb::float64(true)}});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        b.result(b.sort(grouped, {{b.field_in(grouped, kOutKey), false, false}}));
      });
      auto const check = label_of("knn_ordered_avg_chained", streamed, capacity);
      compare_knn(check, observed.run, find_case("knn_ordered_avg_chained"));
      auto const& knn = observed.hooks.knn_join;
      ++g_checks;
      // Both KNN joins read every row of one target geometry: one index
      // (stage_region_index.hpp, IndexSharing::kShare).
      CHECK(knn.index_preparations == 1 && knn.runs >= 2, "[%s] %llu preparations, %llu runs",
            check.c_str(), static_cast<unsigned long long>(knn.index_preparations),
            static_cast<unsigned long long>(knn.runs));
    }
  }
}

// ORDERED over values that cancel, -1e16, 1 or 1e16 by the passengers (NULL:
// 1e16) plus the distance: a group's sum swings across 1e16 and keeps only
// part of each distance, so
// any other fold order changes its bits (the generator checks that it does
// for the vendor and target groups). Grouped by the vendor (NULL keys,
// groups recurring across pages and chunks), by the target and by the query
// row (new groups on each page).
void ordered_cancellation(Executor& ex, KnnTables& t) {
  enum class Key : std::uint8_t { kVendor, kTarget, kQuery };
  struct Case final {
    char const* name;
    Key key;
  };
  for (auto const c : {Case{"knn_ordered_avg_cancel_vendor", Key::kVendor},
                       Case{"knn_ordered_avg_cancel_target", Key::kTarget},
                       Case{"knn_ordered_avg_cancel_query", Key::kQuery}}) {
    expect_knn(ex, t, c.name, [&](StageProgramBuilder& b) {
      auto const query =
          b.read(sb::kTrip, sb::kTripRows,
                 sb::trip_fields({trip::kId, trip::kPickupWkb, trip::kVendor, trip::kPassengers}));
      auto const pairs = knn(b, query, targets(b, kGeneral), 3);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const literal = [&](double value) {
        return b.literal(sb::float64(false), true, sb::float_bits(value));
      };
      auto const below = [&](std::int64_t bound) {
        return sb::compare(b, "core:less_than", "int64",
                           {sb::to_int64(b, b.field_in(pairs, trip::kPassengers)),
                            b.literal(sb::int64(false), true, sb::signed_bits(bound))});
      };
      auto const searched = [&](std::uint64_t when, std::uint64_t then, std::uint64_t otherwise) {
        return b.call("core:case_when", "searched_float64", {when, then, otherwise},
                      sb::float64(false));
      };
      auto const swing =
          searched(below(3), literal(-1e16), searched(below(5), literal(1.0), literal(1e16)));
      auto const d = knn_distance(b, pairs);
      auto const value = b.call("core:add", "float64", {swing, d},
                                sb::float64(b.occurrence_type(d).nullable));
      auto const key = c.key == Key::kVendor   ? b.field_in(pairs, trip::kVendor)
                       : c.key == Key::kTarget ? b.field_in(pairs, kTargetId)
                                               : b.field_in(pairs, trip::kId);
      auto const key_type = c.key == Key::kVendor ? sb::text(true) : sb::int64(false);
      auto const projected =
          b.project(pairs, {key, value},
                    {{kOutId, "key", key_type}, {kOutWeight, "v", b.occurrence_type(value)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
      auto const grouped = b.aggregate(
          projected, {b.field_in(projected, kOutId)},
          {{sb::AggKind::AVG_ORDERED, b.field_in(projected, kOutWeight), sb::float64(true)}},
          {{kOutKey, "key", key_type}, {kOutAverage, "avg", sb::float64(true)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      b.result(b.sort(grouped, {{b.field_in(grouped, kOutKey), false, true}}));
    });
  }
}

// KNN_JOIN under CUGEO_GEOMETRY_CUDF_NULL_KNN_RANKS_NULL_EMPTY_LAST (PostgreSQL's LATERAL
// ORDER BY <-> LIMIT k) over zone_r's EMPTY and NULL targets, its two
// targets beyond FLT_MAX and the trips' NULL and EMPTY pickups: a NULL
// distance ranks last, and k = 10 needs the targets beyond FLT_MAX after
// the NULL and EMPTY ones (pages of one pair split a query's pairs across
// cursor batches). No SORT after the join, so the oracle's (id, distance)
// order is the emission order: each query's NULL-distance pairs follow its
// own and precede the next query's at every page capacity and streamed. The fill average
// folds coalesce(distance, 0.1) of every pair, grouped across query rows,
// under the ORDERED contract; its bits change if NULL-distance pairs move.
constexpr std::uint32_t kOutFill = 945;

std::uint64_t ranked_pairs(StageProgramBuilder& b, std::uint64_t k) {
  return knn(b, trips(b), targets(b, kRanked), k, trip::kPickupWkb, kTargetWkb,
             CUGEO_GEOMETRY_CUDF_NULL_KNN_RANKS_NULL_EMPTY_LAST);
}

// 11 is no multiple of any fill_k (3, 6 or 9), so page ends fall inside a
// query's pairs.
std::vector<std::uint64_t> const kRankedCapacities{0, 1, 3, 11};

// Every ranked batch reads its query rows back once, gaps included,
// and the values read are the batch's pair rows, however many empty queries
// lie between its pairs.
void expect_one_boundary_read(Observed const& observed, std::string const& name, bool,
                              std::uint64_t capacity) {
  auto const& knn = observed.hooks.knn_join;
  ++g_checks;
  CHECK(knn.ranked_batches >= 1 && knn.boundary_searches == knn.ranked_batches &&
            knn.boundary_readbacks == knn.ranked_batches &&
            knn.boundary_entries == knn.cursor_pairs,
        "[%s capacity %llu] %llu searches, %llu readbacks, %llu values for %llu ranked "
        "batches of %llu cursor pairs",
        name.c_str(), static_cast<unsigned long long>(capacity),
        static_cast<unsigned long long>(knn.boundary_searches),
        static_cast<unsigned long long>(knn.boundary_readbacks),
        static_cast<unsigned long long>(knn.boundary_entries),
        static_cast<unsigned long long>(knn.ranked_batches),
        static_cast<unsigned long long>(knn.cursor_pairs));
}

constexpr std::uint64_t kRankedKs[] = {3, 6, 10};

// `only_k`, when given, runs the one case of that k.
void ranked(Executor& ex, KnnTables& t, std::optional<std::uint64_t> only_k = std::nullopt) {
  for (auto const k : kRankedKs) {
    if (only_k && *only_k != k) continue;
    auto const name = "knn_ranked_ties_k" + std::to_string(k);
    auto const rows = find_case(name).rows;
    expect_knn(ex, t, name.c_str(), [k](StageProgramBuilder& b) {
      auto const pairs = ranked_pairs(b, k);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const d = knn_distance(b, pairs);
      b.result(b.project(pairs, {b.field_in(pairs, trip::kId), d},
                         {{kOutId, "id", sb::int64(false)},
                          {kOutDistance, "d", b.occurrence_type(d)}}));
    }, false, [&](Observed const& observed, bool streamed, std::uint64_t capacity) {
      expect_one_boundary_read(observed, name, streamed, capacity);
      auto const& knn = observed.hooks.knn_join;
      ++g_checks;
      CHECK(knn.pairs == rows && knn.cursor_pairs < rows,
            "[%s] %llu pairs (%llu from the cursor), oracle %zu", name.c_str(),
            static_cast<unsigned long long>(knn.pairs),
            static_cast<unsigned long long>(knn.cursor_pairs), rows);
    }, 1, kRankedCapacities);
  }
}

// AVG_ORDERED over ranked pairs grouped by query.
void ranked_avg_query(Executor& ex, KnnTables& t) {
  expect_knn(ex, t, "knn_ranked_avg_query", [](StageProgramBuilder& b) {
    auto const pairs = ranked_pairs(b, 6);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const d = knn_distance(b, pairs);
    auto const projected = b.project(
        pairs, {b.field_in(pairs, trip::kId), d},
        {{kOutId, "id", sb::int64(false)}, {kOutDistance, "d", b.occurrence_type(d)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    auto const grouped = b.aggregate(
        projected, {b.field_in(projected, kOutId)},
        {{sb::AggKind::AVG_ORDERED, b.field_in(projected, kOutDistance), sb::float64(true)}},
        {{kOutTarget, "id", sb::int64(false)}, {kOutAverage, "avg", sb::float64(true)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.sort(grouped, {{b.field_in(grouped, kOutTarget), false, false}}));
  }, false, [](Observed const& observed, bool streamed, std::uint64_t capacity) {
    expect_one_boundary_read(observed, "knn_ranked_avg_query", streamed, capacity);
  }, 1, kRankedCapacities);
}

// AVG_ORDERED of the distances, NULL ones filled, grouped by passengers.
void ranked_avg_fill(Executor& ex, KnnTables& t) {
  expect_knn(ex, t, "knn_ranked_avg_fill", [](StageProgramBuilder& b) {
    auto const pairs = ranked_pairs(b, 6);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const d = knn_distance(b, pairs);
    auto const fill = b.call(
        "core:case_when", "searched_float64",
        {sb::is_null(b, d), b.literal(sb::float64(false), true, sb::float_bits(0.1)), d},
        sb::float64(true));
    auto const passengers = b.field_in(pairs, trip::kPassengers);
    auto const projected =
        b.project(pairs, {passengers, fill},
                  {{kOutPassengers, "passengers", b.occurrence_type(passengers)},
                   {kOutFill, "fill", b.occurrence_type(fill)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    auto const grouped = b.aggregate(
        projected, {b.field_in(projected, kOutPassengers)},
        {{sb::AggKind::AVG_ORDERED, b.field_in(projected, kOutFill), sb::float64(true)}},
        {{kOutTarget, "passengers", b.occurrence_type(passengers)},
         {kOutAverage, "avg", sb::float64(true)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.sort(grouped, {{b.field_in(grouped, kOutTarget), false, true}}));
  }, false, [](Observed const& observed, bool streamed, std::uint64_t capacity) {
    expect_one_boundary_read(observed, "knn_ranked_avg_fill", streamed, capacity);
  }, 1, kRankedCapacities);
}

// Whether a zone_r boundary (hex WKB Polygon or MultiPolygon) is NULL or EMPTY:
// no rings or parts.
bool ranked_target_absent(char const* wkb) {
  if (wkb == nullptr) return true;
  std::string const hex{wkb};
  auto const word = [&](std::size_t at) {
    std::uint32_t value{};
    for (std::size_t i = 0; i < 4; ++i) {
      value |= static_cast<std::uint32_t>(std::stoul(hex.substr(2 * (at + i), 2), nullptr, 16))
               << (8 * i);
    }
    return value;
  };
  CHECK(hex.size() >= 18 && hex.compare(0, 2, "01") == 0 && (word(1) == 3 || word(1) == 6),
        "zone_r boundary %s is a little-endian Polygon or MultiPolygon", wkb);
  return word(5) == 0;
}

// zone_rw: 19 copies of zone_r's target beyond FLT_MAX ("beyond", ids
// 101-119), zone_r's rows, then 19 copies of its "edge" target (ids
// 201-219): 45 present targets, among which a present query's 5 eligible
// ones lie in the middle. 47 rows fit the real_capacity context.
struct TargetRows final {
  std::vector<std::int64_t> ids;
  std::vector<char const*> names;
  std::vector<char const*> wkb;
  std::vector<std::optional<double>> w;
};
TargetRows ranked_wide_rows() {
  TargetRows rows;
  auto const add = [&](std::int64_t id, std::size_t from) {
    rows.ids.push_back(id);
    rows.names.push_back(oracle::kZoneKnnRankedName[from]);
    rows.wkb.push_back(oracle::kZoneKnnRankedBoundaryWkb[from]);
    rows.w.push_back(oracle::kZoneKnnRankedW[from]);
  };
  for (std::int64_t i = 0; i < 19; ++i) add(101 + i, 7);
  for (std::size_t row = 0; row < oracle::kZoneKnnRankedRows; ++row) {
    add(oracle::kZoneKnnRankedId[row], row);
  }
  for (std::int64_t i = 0; i < 19; ++i) add(201 + i, 8);
  return rows;
}

// Which targets fill each query's NULL-distance places (the stage contract's
// RANKS_NULL_EMPTY_LAST rule; PostgreSQL leaves them unspecified, so the
// oracle cases compare only (query, distance)). Every query takes
// min(k, target rows) pairs: its eligible ones (compared with the oracle by
// knn_ranked_ties_k10 and knn_ranked_gap_*), then the NULL or EMPTY targets,
// then the present targets it has no eligible pair with, each in ascending
// frame position. The model reads the target rows and the emission order (no
// SORT after the join), over trip and kn_gap, resident and streamed, at every
// ranked page capacity. At capacity 1 every cursor batch holds one pair, so a
// present query's 5 eligible pairs span 5 batches before it closes.
// - zone_r, k = 10: a present query's last two places are the targets beyond
//   FLT_MAX, after the frame's other present rows; a NULL or EMPTY query takes
//   the NULL or EMPTY targets, then the first present ones.
// - zone_rw, k = 40: a present query's 33 present NULL-distance places skip
//   its 5 eligible targets in the middle of the frame's present rows.
void ranked_fill_targets(Executor& ex, KnnTables& t, char const* table, TargetRows const& targets,
                         std::uint64_t k) {
  std::vector<std::int64_t> absent;
  std::vector<std::int64_t> present;
  for (std::size_t row = 0; row < targets.ids.size(); ++row) {
    (ranked_target_absent(targets.wkb[row]) ? absent : present).push_back(targets.ids[row]);
  }
  auto const fill_k = std::min<std::size_t>(k, targets.ids.size());
  auto const build = [&](StageProgramBuilder& b) {
    auto const pairs = knn(b, trips(b), ::targets(b, table), k, trip::kPickupWkb, kTargetWkb,
                           CUGEO_GEOMETRY_CUDF_NULL_KNN_RANKS_NULL_EMPTY_LAST);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const d = knn_distance(b, pairs);
    b.result(b.project(pairs, {b.field_in(pairs, trip::kId), b.field_in(pairs, kTargetId), d},
                       {{kOutId, "id", sb::int64(false)},
                        {kOutTarget, "zone_id", sb::int64(false)},
                        {kOutDistance, "d", b.occurrence_type(d)}}));
  };
  for (auto const gap : {false, true}) {
    g_gap_trips = gap;
    auto const queries = gap ? oracle::kKnGapRows : oracle::kTripRows;
    for (auto const streamed : {false, true}) {
      for (auto const capacity : kRankedCapacities) {
        auto const observed = run_knn(ex, t, streamed, capacity, build);
        auto const check = label_of(
            (std::string{"knn_ranked_fill_targets "} + table + (gap ? " kn_gap" : "")).c_str(),
            streamed, capacity);
        if (g_partitions != nullptr && observed.run.status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE) {
          g_partitions->refused.push_back(std::string{"knn_ranked_fill_targets_"} + table);
          continue;
        }
        ++g_checks;
        CHECK(observed.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && observed.run.result.has_value() &&
                  observed.run.result->rows == queries * fill_k,
              "[%s] status %d (%s), %llu rows for %zu queries", check.c_str(),
              observed.run.status, observed.run.message.c_str(),
              observed.run.result
                  ? static_cast<unsigned long long>(observed.run.result->rows)
                  : 0ULL,
              queries);
        auto const& result = *observed.run.result;
        for (std::size_t query = 0; query < queries; ++query) {
          auto const first = query * fill_k;
          std::vector<std::int64_t> eligible;
          std::size_t row = first;
          auto const id = result.columns[0].integer(first);
          CHECK(query == 0 || result.columns[0].integer(first - 1) != id,
                "[%s] query %zu shares id %lld with the previous query", check.c_str(), query,
                static_cast<long long>(id));
          for (; row < first + fill_k && result.columns[2].valid(row); ++row) {
            CHECK(result.columns[0].integer(row) == id, "[%s] query %zu row %zu", check.c_str(),
                  query, row);
            eligible.push_back(result.columns[1].integer(row));
          }
          std::vector<std::int64_t> expected = absent;
          for (auto const target : present) {
            if (std::find(eligible.begin(), eligible.end(), target) == eligible.end()) {
              expected.push_back(target);
            }
          }
          expected.resize(fill_k - eligible.size());
          for (std::size_t place = 0; place < expected.size(); ++place, ++row) {
            CHECK(result.columns[0].integer(row) == id && !result.columns[2].valid(row) &&
                      result.columns[1].integer(row) == expected[place],
                  "[%s] query %zu NULL-distance place %zu: id %lld zone %lld, want zone %lld",
                  check.c_str(), query, place,
                  static_cast<long long>(result.columns[0].integer(row)),
                  static_cast<long long>(result.columns[1].integer(row)),
                  static_cast<long long>(expected[place]));
          }
        }
      }
    }
  }
  g_gap_trips = false;
}

void ranked_fill_targets(Executor& ex, KnnTables& t) {
  TargetRows const ranked{
      {std::begin(oracle::kZoneKnnRankedId), std::end(oracle::kZoneKnnRankedId)},
      {std::begin(oracle::kZoneKnnRankedName), std::end(oracle::kZoneKnnRankedName)},
      {std::begin(oracle::kZoneKnnRankedBoundaryWkb), std::end(oracle::kZoneKnnRankedBoundaryWkb)},
      {std::begin(oracle::kZoneKnnRankedW), std::end(oracle::kZoneKnnRankedW)}};
  ranked_fill_targets(ex, t, kRanked, ranked, 10);
  ranked_fill_targets(ex, t, kRankedWide, ranked_wide_rows(), 40);
}

// kn_gap has runs of 3 to 6 query rows without cursor pairs between rows that
// have them. At every page capacity, resident and streamed, the rows and bits
// equal the oracle's, each ranked batch reads its boundaries once, and the
// values read are its pair rows.
void ranked_gaps(Executor& ex, KnnTables& t) {
  g_gap_trips = true;
  for (auto const k : {std::uint64_t{3}, std::uint64_t{6}}) {
    auto const name = "knn_ranked_gap_k" + std::to_string(k);
    expect_knn(ex, t, name.c_str(), [k](StageProgramBuilder& b) {
      auto const pairs = ranked_pairs(b, k);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const d = knn_distance(b, pairs);
      b.result(b.project(pairs, {b.field_in(pairs, trip::kId), d},
                         {{kOutId, "id", sb::int64(false)},
                          {kOutDistance, "d", b.occurrence_type(d)}}));
    }, false, [&](Observed const& observed, bool streamed, std::uint64_t capacity) {
      expect_one_boundary_read(observed, name, streamed, capacity);
    }, 1, kRankedCapacities);
  }
  g_gap_trips = false;
}


constexpr std::uint32_t kGroupKey = 930;
constexpr std::uint32_t kGroupRows = 931;

// KNN pairs (trip pickup, k = 2 of `table`) EQUI_JOINed on the target key to
// their own GROUP BY target key, COUNT(*); then per target key COUNT(*) and
// SUM of the group's count, sorted by the key.
void build_self_group(StageProgramBuilder& b, char const* table) {
  auto const pairs = knn(b, trips(b), targets(b, table), 2);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
  auto const groups = b.aggregate(pairs, {b.field_in(pairs, kTargetId)},
                                  {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                                  {{kGroupKey, "key2", sb::int64(false)},
                                   {kGroupRows, "c", sb::int64(false)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  auto const chained = b.join(pairs, groups,
                              sb::compare(b, "core:equal", "int64",
                                          {b.field_in(pairs, kTargetId),
                                           b.field_in(groups, kGroupKey)}),
                              CUGEO_GEOMETRY_CUDF_JOIN_INNER);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
  auto const grouped = b.aggregate(
      chained, {b.field_in(chained, kTargetId)},
      {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)},
       {sb::AggKind::SUM, b.field_in(chained, kGroupRows), sb::decimal(38, 0, true)}},
      {{kOutKey, "zone_id", sb::int64(false)},
       {kOutN, "n", sb::int64(false)},
       {kOutSum, "sum", sb::decimal(38, 0, true)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  b.result(b.sort(grouped, {{b.field_in(grouped, kOutKey), false, false}}));
}

// A chained KNN_JOIN whose target side is its root SPATIAL_JOIN's own pairs:
// zone_g within 0.5 of a trip's dropoff (the root), each pair's dropoff
// against those pairs' zones (a SORT over the root's pairs, so repeated).
void build_self_targets(StageProgramBuilder& b) {
  auto const zones = targets(b, kGeneral);
  auto const others =
      b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kDropoffWkb}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  auto const near = b.join(zones, others,
                           sb::dwithin(b, dropoff_of(b, others), target_of(b, zones),
                                       radius(b, 0.5)),
                           CUGEO_GEOMETRY_CUDF_JOIN_INNER);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const projected =
      b.project(near, {b.field_in(near, kTargetId), b.field_in(near, kTargetWkb)},
                {{kRepeatedId, "zone_id", sb::int64(false)},
                 {kRepeatedWkb, "boundary_wkb", sb::binary(true)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const sorted = b.sort(projected, {{b.field_in(projected, kRepeatedId), false, false}});
  auto const pairs = knn(b, near, sorted, 2, trip::kDropoffWkb, kRepeatedWkb);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const d = sb::distance(b, dropoff_of(b, pairs), target_of(b, pairs, kRepeatedWkb));
  auto const out =
      b.project(pairs, {b.field_in(pairs, trip::kId), d},
                {{kOutId, "id", sb::int64(false)}, {kOutDistance, "d", b.occurrence_type(d)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  b.result(b.sort(out, {{b.field_in(out, kOutId), false, false},
                        {b.field_in(out, kOutDistance), false, false}}));
}

// The chained join waits for a whole pass of its root, so the root's page
// loop runs twice over one target index (and one hash table), and both
// passes must see the same pairs: over zone_d, whose k-th place ties, every
// pair still finds its own group (COUNT(*) is the KNN pair count). With the
// KNN root stream-driven that would be a second pass over the stream:
// refused before any device work.
void self_cycles(Executor& ex, KnnTables& t) {
  expect_knn(ex, t, "knn_self_group",
             [](StageProgramBuilder& b) { build_self_group(b, kGeneral); }, true,
             [](Observed const& observed, bool, std::uint64_t capacity) {
               auto const& h = observed.hooks;
               auto const check = label_of("knn_self_group", false, capacity);
               CHECK(h.knn_join.runs == 2 && h.equi_join_builds == 1,
                     "[%s] %llu KNN runs (2 passes), %llu hash builds", check.c_str(),
                     static_cast<unsigned long long>(h.knn_join.runs),
                     static_cast<unsigned long long>(h.equi_join_builds));
             });
  for (auto const capacity : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{3}}) {
    auto const tied = run_knn(ex, t, false, capacity,
                              [](StageProgramBuilder& b) { build_self_group(b, kTies); });
    auto const check = label_of("knn_self_group zone_d", false, capacity);
    ++g_checks;
    std::int64_t pairs = 0;
    if (tied.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
      for (std::uint64_t r = 0; r < tied.run.result->rows; ++r) {
        pairs += tied.run.result->columns[1].integer(r);
      }
    }
    CHECK(tied.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS &&
              pairs == static_cast<std::int64_t>(find_case("knn_ties_k2").rows),
          "[%s] status %d %s, %lld joined pairs, oracle %zu", check.c_str(), tied.run.status,
          tied.run.message.c_str(), static_cast<long long>(pairs),
          find_case("knn_ties_k2").rows);
  }
  expect_knn(ex, t, "knn_self_targets", build_self_targets, true,
             [](Observed const& observed, bool, std::uint64_t capacity) {
               auto const& h = observed.hooks;
               auto const check = label_of("knn_self_targets", false, capacity);
               CHECK(h.spatial_join_runs == 2 && h.spatial_join_index_preparations == 1,
                     "[%s] %llu root runs (2 passes), %llu index preparations", check.c_str(),
                     static_cast<unsigned long long>(h.spatial_join_runs),
                     static_cast<unsigned long long>(h.spatial_join_index_preparations));
             });
}

void self_cycle_refusals(Executor& ex, KnnTables& t) {
  for (auto const capacity : {std::uint64_t{0}, std::uint64_t{3}}) {
    auto const observed = run_knn(ex, t, true, capacity,
                                  [](StageProgramBuilder& b) { build_self_group(b, kGeneral); });
    auto const check = label_of("knn_self_group", true, capacity);
    ++g_checks;
    expect_refused(check.c_str(), observed.run, observed.hooks,
                   "EQUI_JOIN: the resident side depends on the join driving the other side, "
                   "which needs a second pass over the streamed input",
                   true);
    CHECK(observed.hooks.knn_join.runs == 0, "[%s] %llu KNN runs before the refusal",
          check.c_str(), static_cast<unsigned long long>(observed.hooks.knn_join.runs));
  }
}

// A non-unique query key (the vendor): the TOLERANCE contract, since
// PostgreSQL folds such a group in no fixed order (Sort + GroupAggregate).
void tolerance_by_vendor(Executor& ex, KnnTables& t) {
  expect_knn(ex, t, "knn_tolerance_avg_vendor", [](StageProgramBuilder& b) {
    auto const query = b.read(sb::kTrip, sb::kTripRows,
                              sb::trip_fields({trip::kId, trip::kPickupWkb, trip::kVendor}));
    auto const pairs = knn(b, query, targets(b, kGeneral), 3);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    auto const grouped =
        b.aggregate(pairs, {b.field_in(pairs, trip::kVendor)},
                    {{sb::AggKind::AVG, knn_distance(b, pairs), sb::float64(true)}},
                    {{kOutKey, "vendor", sb::text(true)}, {kOutAverage, "avg", sb::float64(true)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.sort(grouped, {{b.field_in(grouped, kOutKey), false, true}}));
  });
}

// `zone` targets: zone 5 is a shell with a hole around the lattice centre.
void holes(Executor& ex, KnnTables& t) {
  expect_knn(ex, t, "knn_hole_only", [](StageProgramBuilder& b) {
    auto zones = all_zones(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    zones = b.filter(zones, sb::compare(b, "core:equal", "int64",
                                        {b.field_in(zones, zone::kZoneId),
                                         b.literal(sb::int64(false), true, sb::signed_bits(5))}));
    auto const pairs = knn(b, trips(b), zones, 1, trip::kPickupWkb, zone::kBoundaryWkb);
    b.result(id_target_distance(b, pairs, zone::kZoneId, zone::kBoundaryWkb));
  });
  // Every zone (overlapping, so ties): (query, distance) only.
  expect_knn(ex, t, "knn_hole_zones_k2", [](StageProgramBuilder& b) {
    auto const pairs = knn(b, trips(b), all_zones(b), 2, trip::kPickupWkb, zone::kBoundaryWkb);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const d = knn_distance(b, pairs, zone::kBoundaryWkb);
    b.result(b.project(pairs, {b.field_in(pairs, trip::kId), d},
                       {{kOutId, "id", sb::int64(false)},
                        {kOutDistance, "d", b.occurrence_type(d)}}));
  });
}


void capacity_halving(Executor& ex, KnnTables& t) {
  auto const build = [](StageProgramBuilder& b) {
    id_distance_result(b, knn(b, trips(b), targets(b, kTies), 3), false);
  };
  auto const& expected = find_case("knn_ties_k3");
  for (auto const streamed : {false, true}) {
    stage::StageFaults clean_faults;
    clean_faults.pair_capacity_first = std::numeric_limits<std::uint64_t>::max();
    clean_faults.pair_capacity_count = 1;
    auto const clean = run_knn(ex, t, streamed, 16, build, clean_faults);
    compare_knn(label_of("halving clean", streamed, 16), clean.run, expected);
    auto const advances = clean.hooks.faults.pair_advances;
    CHECK(advances >= 3 && clean.hooks.knn_join.capacity_retries == 0,
          "halving: %llu advances, %llu retries", static_cast<unsigned long long>(advances),
          static_cast<unsigned long long>(clean.hooks.knn_join.capacity_retries));
    for (auto const& [first, count] : {std::pair<std::uint64_t, std::uint64_t>{1, 2}, {2, 3},
                                      {3, 1}, {advances, 2}}) {
      stage::StageFaults faults;
      faults.pair_capacity_first = first;
      faults.pair_capacity_count = count;
      auto const observed = run_knn(ex, t, streamed, 16, build, faults);
      auto const check = label_of("halving", streamed, 16) + " at advance " +
                         std::to_string(first) + " x" + std::to_string(count);
      compare_knn(check, observed.run, expected);
      CHECK(observed.hooks.knn_join.capacity_retries == count, "[%s] %llu retries",
            check.c_str(),
            static_cast<unsigned long long>(observed.hooks.knn_join.capacity_retries));
    }
  }
}

// Real SDK capacity failures: on a context whose row envelope (48 rows) is
// below the requested page, the SDK itself rejects the page and the
// consumer's halving loop must still drain every pair, equal to the oracle.
void real_capacity(Executor& ex, KnnTables& t) {
  std::uint64_t retries = 0;
  for (auto const& [name, k] : {std::pair<char const*, std::uint64_t>{"knn_ties_k3", 3},
                                {"knn_ties_k2", 2}}) {
    auto const build = [k = k](StageProgramBuilder& b) {
      id_distance_result(b, knn(b, trips(b), targets(b, kTies), k), false);
    };
    for (auto const streamed : {false, true}) {
      for (auto const capacity :
           {std::uint64_t{0}, std::uint64_t{7}, std::uint64_t{50}, std::uint64_t{1000}}) {
        auto const observed = run_knn(ex, t, streamed, capacity, build);
        auto const check = label_of(name, streamed, capacity) + " real capacity";
        compare_knn(check, observed.run, find_case(name));
        retries += observed.hooks.knn_join.capacity_retries;
        ++g_checks;
      }
    }
  }
  CHECK(retries > 0, "real capacity: the SDK rejected no page");
}

// A LIMIT over a KNN_JOIN whose query domain spans many point tiles: the
// cursor fills each page across tiles, so the join's first page must start
// at one tile's pairs, or the LIMIT's rows if more (not the budget page,
// which here covers the whole domain), and the satisfied LIMIT stops the run
// after it. Without a LIMIT the join takes the budget page at once and
// drains every pair. `context` admits the domain.
constexpr char const* kGrid = "grid";
constexpr char const* kGridRows = "grid_rows";
constexpr std::uint32_t kGridId = 940;
constexpr std::uint32_t kGridWkb = 941;
constexpr std::uint64_t kGridSide = 128;
constexpr std::uint64_t kGridPoints = kGridSide * kGridSide;

cugeo_geometry_cudf_table* import_grid(Context const& context) {
  std::vector<std::string> hex;
  auto const append = [](std::string& out, double value) {
    std::uint8_t bytes[sizeof(double)];
    std::memcpy(bytes, &value, sizeof(double));
    char digits[3];
    for (auto const byte : bytes) {
      std::snprintf(digits, sizeof(digits), "%02x", byte);
      out += digits;
    }
  };
  for (std::uint64_t row = 0; row < kGridPoints; ++row) {
    std::string wkb = "0101000000";
    append(wkb, static_cast<double>(row % kGridSide) * 0.25);
    append(wkb, static_cast<double>(row / kGridSide) * 0.25);
    hex.push_back(std::move(wkb));
  }
  std::vector<char const*> wkb;
  std::vector<std::optional<std::int64_t>> ids;
  for (std::uint64_t row = 0; row < kGridPoints; ++row) {
    wkb.push_back(hex[row].c_str());
    ids.emplace_back(static_cast<std::int64_t>(row));
  }
  TableImport table(context, kGridPoints);
  table.fixed<std::int64_t>(kGridId, "grid_id", sb::int64(false), ids);
  table.geometry(kGridWkb, "grid_wkb", true, decode_wkb(context, wkb, CUGEO_GEOMETRY_CUDA_POINT));
  return table.import(kGrid, kGridRows);
}

void limit_stops_early(Context const& context) {
  auto* grid = import_grid(context);
  auto* ties = import_ties(context);
  Executor ex{context};
  constexpr std::uint64_t k = 2;
  constexpr std::uint64_t tile_pairs = CUGEO_GEOMETRY_CUDF_NATIVE_POINT_TILE_LIMIT * k;
  for (auto const limit : {std::optional<std::uint64_t>{10},
                           std::optional<std::uint64_t>{tile_pairs + 1000},
                           std::optional<std::uint64_t>{}}) {
    stage::StageRuntimeTestHooks hooks;
    stage::set_stage_runtime_test_hooks(&hooks);
    StageProgramBuilder b;
    auto const query = b.read(kGrid, kGridRows, {{kGridId, "grid_id", sb::int64(false)},
                                                 {kGridWkb, "grid_wkb", sb::binary(true)}});
    auto pairs = knn(b, query, targets(b, kTies), k, kGridWkb);
    if (limit.has_value()) {
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      pairs = b.limit(pairs, *limit);
    }
    b.result(keyless_count(b, pairs));
    auto const run = ex.run(b, {{kGrid, grid}, {kTies, ties}});
    stage::set_stage_runtime_test_hooks(nullptr);
    auto const& knn_join = hooks.knn_join;
    auto const all = kGridPoints * k;
    auto const expected = limit.value_or(all);
    auto const label = limit.has_value() ? "LIMIT " + std::to_string(*limit) : std::string{"all"};
    ++g_checks;
    CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && run.result.has_value() && run.result->rows == 1 &&
              run.result->columns[0].integer(0) == static_cast<std::int64_t>(expected),
          "grid KNN count (%s): status %d %s", label.c_str(), run.status, run.message.c_str());
    // LIMIT: one page of max(one tile's pairs, the LIMIT) pairs, far below
    // the domain's. No LIMIT: one page of every pair.
    auto const first = limit.has_value() ? std::max(tile_pairs, *limit) : all;
    CHECK(knn_join.first_page_capacity == first && knn_join.pages == 1 &&
              knn_join.cursor_pairs == first && knn_join.capacity_retries == 0,
          "grid KNN (%s): first page %llu, %llu pages, %llu cursor pairs, %llu retries",
          label.c_str(), static_cast<unsigned long long>(knn_join.first_page_capacity),
          static_cast<unsigned long long>(knn_join.pages),
          static_cast<unsigned long long>(knn_join.cursor_pairs),
          static_cast<unsigned long long>(knn_join.capacity_retries));
  }
  cugeo_geometry_cudf_table_release(ties);
  cugeo_geometry_cudf_table_release(grid);
}

// knn_general_order_sorted with one trip row per chunk: the SORT merges one
// carried part per chunk (empty ones included). Equal to the oracle and bit
// for bit to the resident run, at every page capacity.
void order_single_rows(Executor& ex, KnnTables& t, Context const& context) {
  Chunks single;
  single.input_id = sb::kTrip;
  single.total_rows = oracle::kTripRows;
  std::vector<std::size_t> row_bounds(oracle::kTripRows + 1);
  std::iota(row_bounds.begin(), row_bounds.end(), std::size_t{0});
  append_chunks(single, row_bounds, [&](std::size_t first, std::size_t last) {
    return import_trip(context, first, last);
  });
  std::swap(t.base.chunks, single);
  auto const& expected = find_case("knn_general_order_sorted");
  auto const resident = run_knn(ex, t, false, 0, build_sorted_query);
  compare_knn("sorted query resident", resident.run, expected);
  for (auto const capacity : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{3}}) {
    auto const observed = run_knn(ex, t, true, capacity, build_sorted_query);
    auto const label = "sorted query one row per chunk capacity " + std::to_string(capacity);
    compare_knn(label, observed.run, expected);
    same_result(label + " bits", observed.run, resident.run);
    ++g_checks;
    CHECK(observed.hooks.chunks == oracle::kTripRows &&
              observed.hooks.carried_geometry_rows >= expected.rows / 2,
          "[%s] %llu chunks, %llu carried Point rows", label.c_str(),
          static_cast<unsigned long long>(observed.hooks.chunks),
          static_cast<unsigned long long>(observed.hooks.carried_geometry_rows));
  }
  std::swap(t.base.chunks, single);
  for (auto* chunk : single.tables) cugeo_geometry_cudf_table_release(chunk);
}

// `part` of kFaultParts: the shapes whose index is `part` modulo kFaultParts.
constexpr std::size_t kFaultParts = 2;
void fault_injection(Executor& ex, KnnTables& t, Context const& context, std::size_t part) {
  struct Shape final {
    char const* oracle;
    bool streamed;
    std::uint64_t capacity;
    Program build;
    // The target table in uneven partitions (one empty).
    bool partitioned = false;
  };
  auto const k2 = [](StageProgramBuilder& b) {
    id_distance_result(b, knn(b, trips(b), targets(b, kTies), 2), false);
  };
  auto const q12 = [](StageProgramBuilder& b) { q12_shape(b, 3, kTies); };
  // Paged (3 pairs per page) and at the budget-derived page.
  std::vector<Shape> const shapes{{"knn_ties_k2", false, 3, k2},
                                  {"knn_ties_k2", true, 3, k2},
                                  {"knn_ties_q12", true, 0, q12},
                                  {"knn_repeated_targets", false, 0, build_repeated},
                                  // The SORT's carried Points feed the join.
                                  {"knn_general_order_sorted", true, 3, build_sorted_query},
                                  {"knn_ties_k2", false, 3, k2, true}};
  auto partitions = import_target_partitions(context, "uneven", [](std::size_t rows) {
    return std::vector<std::size_t>{0, 1, 1, std::min<std::size_t>(4, rows), rows};
  });
  auto const baseline = context.spatial_owned_bytes();
  for (auto i = part; i < shapes.size(); i += kFaultParts) {
    auto const& shape = shapes[i];
    auto const name = std::string{"faults "} + shape.oracle + (shape.streamed ? " streamed" : "") +
                      (shape.partitioned ? " target partitions" : "");
    auto const& expected = find_case(shape.oracle);
    inject_every_spatial_call(
        name, 5,
        [&](std::uint64_t n) {
          stage::StageFaults faults;
          faults.fail_spatial_call = n;
          g_partitions = shape.partitioned ? &partitions : nullptr;
          auto observed = run_knn(ex, t, shape.streamed, shape.capacity, shape.build, faults);
          g_partitions = nullptr;
          if (shape.partitioned) {
            ++g_checks;
            CHECK(observed.run.status != CUGEO_GEOMETRY_CUDF_SUCCESS ||
                      observed.hooks.knn_join.target_partitions == partitions.read,
                  "[%s] %llu partition searches", name.c_str(),
                  static_cast<unsigned long long>(observed.hooks.knn_join.target_partitions));
          }
          return FaultRun{std::move(observed.run), observed.hooks.faults.spatial_calls};
        },
        [&](std::string const& check, Run const& run) {
          compare_knn(check, run, expected);
        },
        [&] { return static_cast<std::int64_t>(context.spatial_owned_bytes() - baseline); });
  }
  CHECK(context.spatial_owned_bytes() == baseline, "knn fault injection: final baseline");
  release_partitions(partitions);
}


// One (query id, target id, distance) row per expected row, in any order:
// ids exact, distances within a relative 1e-12 of the host model.
void expect_nearest(char const* label, Run const& run,
                    std::vector<std::tuple<std::int64_t, std::int64_t, double>> expected) {
  ++g_checks;
  CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && run.result.has_value(), "%s: status %d %s", label,
        run.status, run.message.c_str());
  if (run.status != CUGEO_GEOMETRY_CUDF_SUCCESS || !run.result.has_value()) return;
  auto const& r = *run.result;
  CHECK(r.rows == expected.size(), "%s: %zu rows, expected %zu", label, r.rows, expected.size());
  std::vector<std::tuple<std::int64_t, std::int64_t, double>> actual;
  for (std::size_t row = 0; row < r.rows; ++row)
    actual.emplace_back(r.columns[0].integer(row), r.columns[1].integer(row),
                        r.columns[2].fixed<double>(row));
  std::sort(actual.begin(), actual.end());
  std::sort(expected.begin(), expected.end());
  for (std::size_t i = 0; i < std::min(actual.size(), expected.size()); ++i) {
    auto const [id, target, d] = actual[i];
    auto const [want_id, want_target, want_d] = expected[i];
    CHECK(id == want_id && target == want_target &&
              std::fabs(d - want_d) <= 1e-12 * std::max(1.0, std::fabs(want_d)),
          "%s row %zu: (%lld, %lld, %.17g), expected (%lld, %lld, %.17g)", label, i,
          static_cast<long long>(id), static_cast<long long>(target), d,
          static_cast<long long>(want_id), static_cast<long long>(want_target), want_d);
  }
}

void refusals(Executor& ex, KnnTables& t) {
  constexpr auto kAny = sb::kPointFamily | sb::kRegionFamilies;
  // A query operand of regions (every zone) against zone_g: each nonempty
  // zone pairs with its nearest target by the exact region distance (host
  // model: axis-aligned rings), ties on the target row.
  {
    auto const observed = run_knn(ex, t, false, 0, [](StageProgramBuilder& b) {
      auto const query = all_zones(b);
      auto const target = targets(b, kGeneral);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
      auto const q = sb::geom_from_wkb(b, b.field_in(query, zone::kBoundaryWkb), kAny);
      auto const pairs = b.knn_join(query, target, q, target_of(b, target), 1);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const d = sb::distance(b, sb::geom_from_wkb(b, b.field_in(pairs, zone::kBoundaryWkb), kAny),
                                  target_of(b, pairs));
      b.result(b.project(pairs, {b.field_in(pairs, zone::kZoneId), b.field_in(pairs, kTargetId), d},
                         {{kOutId, "id", sb::int64(false)},
                          {kOutTarget, "zone_id", sb::int64(false)},
                          {kOutDistance, "d", b.occurrence_type(d)}}));
    });
    std::vector<std::tuple<std::int64_t, std::int64_t, double>> expected;
    for (std::size_t z = 0; z < oracle::kZoneRows; ++z) {
      auto const zone = parse_zone(oracle::kZoneBoundaryWkb[z]);
      std::optional<std::pair<double, std::int64_t>> best;
      for (std::size_t g = 0; g < oracle::kZoneKnnGeneralRows; ++g) {
        auto const d = region_distance(zone, parse_zone(oracle::kZoneKnnGeneralBoundaryWkb[g]));
        if (!best || d < best->first) best = {d, oracle::kZoneKnnGeneralId[g]};
      }
      expected.emplace_back(oracle::kZoneId[z], best->second, best->first);
    }
    expect_nearest("region query", observed.run, expected);
  }
  // Operands typed as any family execute over the families they observe
  // (a Point query, region targets): the control of the refusals.
  {
    auto const observed = run_knn(ex, t, false, 0, [](StageProgramBuilder& b) {
      auto const query = trips(b);
      auto const target = targets(b, kTies);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
      auto const q = sb::geom_from_wkb(b, b.field_in(query, trip::kPickupWkb), kAny);
      auto const g = sb::geom_from_wkb(b, b.field_in(target, kTargetWkb), kAny);
      b.result(keyless_count(b, b.knn_join(query, target, q, g, 1)));
    });
    ++g_checks;
    CHECK(observed.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && observed.run.result->rows == 1 &&
              observed.run.result->columns[0].integer(0) ==
                  static_cast<std::int64_t>(find_case("knn_ties_k1").rows),
          "any-typed operands: status %d %s", observed.run.status, observed.run.message.c_str());
  }
  // A target operand of Points (zone_d's schema over two pickup Points): a
  // Point column's index, each pickup paired with the nearer one.
  {
    auto const observed = run_knn(ex, t, false, 0, [](StageProgramBuilder& b) {
      auto const query = trips(b);
      auto const target = targets(b, kPoints);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
      auto const r = sb::geom_from_wkb(b, b.field_in(target, kTargetWkb), kAny);
      auto const pairs = b.knn_join(query, target, pickup_of(b, query), r, 1);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const d = sb::distance(b, pickup_of(b, pairs),
                                  sb::geom_from_wkb(b, b.field_in(pairs, kTargetWkb), kAny));
      b.result(b.project(pairs, {b.field_in(pairs, trip::kId), b.field_in(pairs, kTargetId), d},
                         {{kOutId, "id", sb::int64(false)},
                          {kOutTarget, "zone_id", sb::int64(false)},
                          {kOutDistance, "d", b.occurrence_type(d)}}));
    });
    auto const trips = host_trips();
    std::vector<std::pair<double, double>> points;
    for (auto const& trip : trips)
      if (points.size() < 2 && trip.pickup) points.push_back(*trip.pickup);
    std::vector<std::tuple<std::int64_t, std::int64_t, double>> expected;
    for (auto const& trip : trips) {
      if (!trip.pickup) continue;
      std::optional<std::pair<double, std::int64_t>> best;
      for (std::size_t i = 0; i < points.size(); ++i) {
        auto const d = std::hypot(trip.pickup->first - points[i].first,
                                  trip.pickup->second - points[i].second);
        if (!best || d < best->first) best = {d, static_cast<std::int64_t>(i + 1)};
      }
      expected.emplace_back(trip.id, best->second, best->first);
    }
    expect_nearest("Point targets", observed.run, expected);
    // Contract (contracts/knn-join.md, Admission): Point queries against
    // Point targets with a cursor k of at most 128 take filter-then-refine.
    auto const& strategies = observed.hooks.knn_join.strategies;
    ++g_checks;
    CHECK(strategies[CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_MORTON_LEAVES] != 0 &&
              strategies[CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH] == 0,
          "Point targets: %llu filter-then-refine and %llu BVH cursors",
          static_cast<unsigned long long>(strategies[CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_MORTON_LEAVES]),
          static_cast<unsigned long long>(strategies[CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH]));
  }
  // A streamed target side (zone_g in chunks): refused before any chunk.
  {
    Chunks chunks;
    chunks.input_id = kGeneral;
    chunks.total_rows = oracle::kZoneKnnGeneralRows;
    chunks.tables = {t.general_chunks[0], t.general_chunks[1]};
    chunks.firsts = {0, 2};
    std::swap(t.base.chunks, chunks);
    auto const observed = run_knn(ex, t, true, 0, [](StageProgramBuilder& b) {
      b.result(keyless_count(b, knn(b, trips(b), targets(b, kGeneral), 1)));
    });
    std::swap(t.base.chunks, chunks);
    expect_status(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, observed.run, "streamed target");
    expect_names("streamed target", observed.run, "the target side must be resident");
    CHECK(observed.hooks.chunks == 0 && observed.hooks.knn_join.runs == 0,
          "streamed target refused before device work");
  }
  // ST_Distance of operands that are not the KNN join's (the dropoff against
  // the region target): the any-family pair distance, one value per pair,
  // NULL only for a NULL or EMPTY dropoff.
  {
    auto const observed = run_knn(ex, t, false, 0, [](StageProgramBuilder& b) {
      auto const pairs = knn(b, trips(b, true), targets(b, kTies), 1);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const d = sb::distance(b, dropoff_of(b, pairs), target_of(b, pairs));
      b.result(b.project(pairs, {d}, {{kOutDistance, "d", b.occurrence_type(d)}}));
    });
    CHECK(observed.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && observed.run.result->rows > 0,
          "unbound distance: status %d %s", observed.run.status, observed.run.message.c_str());
    auto const& d = observed.run.result->columns[0];
    for (std::size_t row = 0; row < observed.run.result->rows; ++row)
      CHECK(!d.valid(row) || d.fixed<double>(row) >= 0.0, "unbound distance row %zu", row);
  }
  // ST_Distance over a SPATIAL_JOIN's Within pairs: a Point within its
  // region is at distance exactly 0.
  {
    auto const observed = run_knn(ex, t, false, 0, [](StageProgramBuilder& b) {
      auto const pairs = within_join(b, trips(b), all_zones(b));
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const d = sb::distance(b, pickup_of(b, pairs), boundary_of(b, pairs));
      b.result(b.project(pairs, {d}, {{kOutDistance, "d", b.occurrence_type(d)}}));
    });
    CHECK(observed.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && observed.run.result->rows > 0,
          "distance over spatial join: status %d %s", observed.run.status,
          observed.run.message.c_str());
    auto const& d = observed.run.result->columns[0];
    for (std::size_t row = 0; row < observed.run.result->rows; ++row)
      CHECK(d.valid(row) && d.fixed<double>(row) == 0.0, "within-pair distance row %zu", row);
  }
}


// zone_p: Points at trips 0 and 1.
TargetRows point_rows() {
  return {{1, 2},
          {"p1", "p2"},
          {oracle::kTripPickupWkb[0], oracle::kTripPickupWkb[1]},
          {std::nullopt, std::nullopt}};
}

// Rows [begin, end) of target table `id`.
cugeo_geometry_cudf_table* import_target_rows(Context const& context, char const* id, std::size_t begin,
                                std::size_t end) {
  std::string_view const name{id};
  if (name == sb::kZone) return import_zone_rows(context, begin, end);
  if (name == kTies) {
    return import_targets(context, kTies, kTiesRows, oracle::kZoneKnnTiesId,
                          oracle::kZoneKnnTiesName, oracle::kZoneKnnTiesBoundaryWkb,
                          oracle::kZoneKnnTiesW, begin, end);
  }
  if (name == kGeneral) return import_general(context, begin, end);
  if (name == kRanked) {
    return import_targets(context, kRanked, kRankedRows, oracle::kZoneKnnRankedId,
                          oracle::kZoneKnnRankedName, oracle::kZoneKnnRankedBoundaryWkb,
                          oracle::kZoneKnnRankedW, begin, end);
  }
  auto const wide = name == kRankedWide;
  auto const rows = wide ? ranked_wide_rows() : point_rows();
  auto const range = [&](auto const& values) {
    return std::vector(values.begin() + static_cast<std::ptrdiff_t>(begin),
                       values.begin() + static_cast<std::ptrdiff_t>(end));
  };
  return import_targets(context, wide ? kRankedWide : kPoints,
                        wide ? kRankedWideRows : kPointsRows, range(rows.ids), range(rows.names),
                        range(rows.wkb), range(rows.w));
}

// Every target table in partitions at `bounds(rows)` (row-range bounds of
// a table of `rows` rows, from 0 to rows).
TargetPartitions import_target_partitions(
    Context const& context, char const* layout,
    std::function<std::vector<std::size_t>(std::size_t)> const& bounds) {
  TargetPartitions partitions;
  partitions.layout = layout;
  for (auto const& [id, rows] :
       {std::pair{kTies, oracle::kZoneKnnTiesRows},
        std::pair{kGeneral, oracle::kZoneKnnGeneralRows},
        std::pair{kRanked, oracle::kZoneKnnRankedRows},
        std::pair{kRankedWide, ranked_wide_rows().ids.size()},
        std::pair{kPoints, point_rows().ids.size()}, std::pair{sb::kZone, oracle::kZoneRows}}) {
    auto& table = partitions.tables.emplace_back();
    table.id = id;
    table.empty = import_target_rows(context, id, 0, 0);
    table.parts.input_id = id;
    table.parts.total_rows = rows;
    append_chunks(table.parts, bounds(rows), [&](std::size_t first, std::size_t last) {
      return import_target_rows(context, id, first, last);
    });
  }
  return partitions;
}

void release_partitions(TargetPartitions& partitions) {
  for (auto& table : partitions.tables) {
    for (auto* part : table.parts.tables) cugeo_geometry_cudf_table_release(part);
    cugeo_geometry_cudf_table_release(table.empty);
  }
}

// The oracle cases over target tables read in row-range partitions (one row
// each; uneven, one partition empty), resident and with the query side
// streamed: each equals its oracle case and the run over the whole target,
// pair order and tied pairs included. With one row per partition, the
// partition of zone_r's and zone_rw's NULL row decodes in the Point layout
// and the others in the region layout; the retained target rows merge both
// ("Merged layouts" in contracts/carried-geometry.md). Refused
// (CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE), by case name: a LIMIT on the target side
// (knn_general_limit*_target), at admission: no LIMIT reads a partitioned
// input.
// `reduced` (the sanitizer runs and the merge tier): the uneven layout over
// the ties, tie order, ranked and ranked average cases only, and the streams
// of no partition and of no query row; `family`, when given, runs one of
// kTargetPartitionFamilies: 0 the ties and the streams, 1 tie order, 2 to 7
// the ranked case of each of kRankedKs resident and streamed, 8 and 9 the
// ranked average by query resident and streamed, 10 and 11 the one by fill
// resident and streamed.
constexpr int kTargetPartitionFamilies = 12;

void target_partitions(Executor& ex, KnnTables& t, Context const& context, bool reduced,
                       std::optional<int> family = std::nullopt) {
  CHECK(!family || (*family >= 0 && *family < kTargetPartitionFamilies),
        "target partition family %d does not exist", family.value_or(0));
  struct Layout final {
    char const* name;
    std::function<std::vector<std::size_t>(std::size_t)> bounds;
    // Sorted, each followed by a space.
    char const* refused;
  };
  std::vector<Layout> const layouts{
      {"one row per partition",
       [](std::size_t rows) {
         std::vector<std::size_t> bounds(rows + 1);
         std::iota(bounds.begin(), bounds.end(), std::size_t{0});
         return bounds;
       },
       "knn_general_limit0_target knn_general_limit1_target "},
      {"uneven partitions",
       [](std::size_t rows) {
         return std::vector<std::size_t>{0, 1, 1, std::min<std::size_t>(4, rows), rows};
       },
       "knn_general_limit0_target knn_general_limit1_target "}};
  // The uneven layout is last.
  for (auto i = reduced ? layouts.size() - 1 : 0; i < layouts.size(); ++i) {
    auto const& layout = layouts[i];
    auto partitions = import_target_partitions(context, layout.name, layout.bounds);
    g_partitions = &partitions;
    if (!family || *family == 0) ties(ex, t);
    if (!family || *family == 1) ordered_tie_order(ex, t, true);
    constexpr auto kRanked = static_cast<int>(std::size(kRankedKs));
    for (int streamed = 0; streamed < 2; ++streamed) {
      if (family) g_streamed = streamed != 0;
      for (int k = 0; k < kRanked; ++k) {
        if (!family || *family == 2 + 2 * k + streamed) ranked(ex, t, kRankedKs[k]);
      }
      if (!family || *family == 2 + 2 * kRanked + streamed) ranked_avg_query(ex, t);
      if (!family || *family == 4 + 2 * kRanked + streamed) ranked_avg_fill(ex, t);
      g_streamed.reset();
      if (!family) break;
    }
    if (!reduced) {
      consumers(ex, t);
      large_k_and_limits(ex, t);
      order(ex, t);
      holes(ex, t);
      ordered_average(ex, t);
      ranked_gaps(ex, t);
      ranked_fill_targets(ex, t);
    }
    g_partitions = nullptr;
    std::sort(partitions.refused.begin(), partitions.refused.end());
    partitions.refused.erase(std::unique(partitions.refused.begin(), partitions.refused.end()),
                             partitions.refused.end());
    std::string refused;
    for (auto const& name : partitions.refused) refused += name + " ";
    ++g_checks;
    CHECK(refused == (reduced ? "" : layout.refused), "[%s] refused: %s", layout.name, refused.c_str());
    release_partitions(partitions);
  }
  if (family && *family != 0) return;
  // A partition stream that holds no partition: the run over an empty target.
  TargetPartitions none;
  none.layout = "no partition";
  auto& ties_table = none.tables.emplace_back();
  ties_table.id = kTies;
  ties_table.empty = import_target_rows(context, kTies, 0, 0);
  ties_table.parts.input_id = kTies;
  auto const build = [](StageProgramBuilder& b) {
    id_distance_result(b, knn(b, trips(b), targets(b, kTies), 2), false);
  };
  for (auto const streamed : {false, true}) {
    g_partitions = &none;
    auto const observed = run_knn(ex, t, streamed, 0, build);
    g_partitions = nullptr;
    auto* const ties_whole = std::exchange(t.ties, ties_table.empty);
    auto const whole = run_knn(ex, t, streamed, 0, build);
    t.ties = ties_whole;
    auto const check = std::string{"no target partition"} + (streamed ? " streamed" : "");
    expect_same(check, observed.run, whole.run, true);
    ++g_checks;
    CHECK(observed.run.result->rows == 0 && observed.hooks.knn_join.target_partitions != 0,
          "[%s] %llu rows, %llu partition searches", check.c_str(),
          static_cast<unsigned long long>(observed.run.result->rows),
          static_cast<unsigned long long>(observed.hooks.knn_join.target_partitions));
  }
  release_partitions(none);
  // A streamed query side whose filter keeps no row: the first chunk's run
  // searches every partition, and each later chunk's run none.
  auto uneven = import_target_partitions(context, "uneven", [](std::size_t rows) {
    return std::vector<std::size_t>{0, 1, 1, std::min<std::size_t>(4, rows), rows};
  });
  auto const no_query = [](StageProgramBuilder& b) {
    auto query = trips(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    query = b.filter(query, sb::compare(b, "core:less_than", "int64",
                                        {b.field_in(query, trip::kId),
                                         b.literal(sb::int64(false), true, sb::signed_bits(0))}));
    id_distance_result(b, knn(b, query, targets(b, kTies), 2), false);
  };
  g_partitions = &uneven;
  auto const filtered = run_knn(ex, t, true, 0, no_query);
  g_partitions = nullptr;
  auto const whole = run_knn(ex, t, true, 0, no_query);
  expect_same("no query row streamed", filtered.run, whole.run, true);
  auto const& knn_runs = filtered.hooks.knn_join;
  ++g_checks;
  CHECK(filtered.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && filtered.run.result->rows == 0 &&
            knn_runs.runs >= 2 && knn_runs.empty_query_runs == knn_runs.runs - 1 &&
            knn_runs.target_partitions == uneven.read,
        "[no query row streamed] status %d, %llu runs (%llu with no query row), %llu "
        "partition searches over %zu partitions",
        filtered.run.status, static_cast<unsigned long long>(knn_runs.runs),
        static_cast<unsigned long long>(knn_runs.empty_query_runs),
        static_cast<unsigned long long>(knn_runs.target_partitions), uneven.read);
  release_partitions(uneven);
}

// kn_gap rows [begin, end): the trip columns the ranked KNN cases read.
cugeo_geometry_cudf_table* import_gap(Context const& context, std::size_t begin, std::size_t end) {
  TableImport table(context, end - begin);
  std::vector<std::optional<std::int32_t>> passengers;
  for (auto const& value : slice(oracle::kKnGapPassengers, begin, end)) {
    passengers.push_back(value ? std::optional<std::int32_t>{static_cast<std::int32_t>(*value)}
                               : std::nullopt);
  }
  table.fixed<std::int64_t>(trip::kId, "id", sb::int64(false),
                            slice(oracle::kKnGapId, begin, end));
  table.fixed<std::int32_t>(trip::kPassengers, "passengers", sb::int32(true), passengers);
  table.geometry(trip::kPickupWkb, "pickup_wkb", true,
                 decode_wkb(context, slice(oracle::kKnGapPickupWkb, begin, end), CUGEO_GEOMETRY_CUDA_POINT));
  return table.import(sb::kTrip, sb::kTripRows);
}

KnnTables import_tables(Context const& context) {
  KnnTables tables;
  tables.base.trip = import_trip(context, 0, oracle::kTripRows);
  tables.base.zone = import_zone(context);
  tables.ties = import_ties(context);
  tables.general = import_general(context);
  tables.ranked = import_ranked(context);
  auto const wide = ranked_wide_rows();
  tables.ranked_wide =
      import_targets(context, kRankedWide, kRankedWideRows, wide.ids, wide.names, wide.wkb, wide.w);
  tables.general_chunks = {import_general(context, 0, 2),
                           import_general(context, 2, oracle::kZoneKnnGeneralRows)};
  auto const points = point_rows();
  tables.points =
      import_targets(context, kPoints, kPointsRows, points.ids, points.names, points.wkb, points.w);
  std::vector<std::size_t> const bounds{0, 17, 17, 30, oracle::kTripRows};
  tables.base.chunks.input_id = sb::kTrip;
  tables.base.chunks.total_rows = oracle::kTripRows;
  append_chunks(tables.base.chunks, bounds, [&](std::size_t first, std::size_t last) {
    return import_trip(context, first, last);
  });
  tables.gap = import_gap(context, 0, oracle::kKnGapRows);
  std::vector<std::size_t> const gap_bounds{0, 10, 10, 26, oracle::kKnGapRows};
  tables.gap_chunks.input_id = sb::kTrip;
  tables.gap_chunks.total_rows = oracle::kKnGapRows;
  append_chunks(tables.gap_chunks, gap_bounds, [&](std::size_t first, std::size_t last) {
    return import_gap(context, first, last);
  });
  return tables;
}

}

// Sections run: all, or those named on the command line (e.g. a sanitizer
// run of "ties refusals").
int main(int argc, char** argv) {
  knn_progress("main begin");
  knn_progress("selector begin");
  Sections sections{argc, argv};
  knn_progress("selector end");
  knn_progress("cuda begin");
  cuda_check(cuInit(0));
  knn_progress("cuda end");
  knn_progress("context begin");
  Context context;
  knn_progress("context end");
  knn_progress("fixtures begin");
  auto tables = import_tables(context);
  knn_progress("fixtures end");
  {
    knn_progress("executor begin");
    Executor executor{context};
    knn_progress("executor end");
    sections("all_minimum", [&] { all_minimum(executor, tables); });
    sections("ties", [&] { ties(executor, tables); });
    sections("consumers", [&] { consumers(executor, tables); });
    sections("pairs_query", [&] { pairs_query(executor, tables); });
    sections("computed_target", [&] { computed_target(executor, tables, context); });
    sections("repeated_targets", [&] { repeated_targets(executor, tables); });
    sections("large_k_and_limits", [&] { large_k_and_limits(executor, tables); });
    sections("order", [&] { order(executor, tables); });
    sections("order_single_rows", [&] { order_single_rows(executor, tables, context); });
    sections("holes", [&] { holes(executor, tables); });
    sections("ordered_average", [&] { ordered_average(executor, tables); });
    sections("ordered_tie_order", [&] { ordered_tie_order(executor, tables); });
    sections("ordered_chained", [&] { ordered_chained(executor, tables); });
    sections("ordered_cancellation", [&] { ordered_cancellation(executor, tables); });
    sections("ranked", [&] { ranked(executor, tables); });
    sections("ranked_avg_query", [&] { ranked_avg_query(executor, tables); });
    sections("ranked_avg_fill", [&] { ranked_avg_fill(executor, tables); });
    sections("ranked_gaps", [&] { ranked_gaps(executor, tables); });
    sections("ranked_fill_targets", [&] { ranked_fill_targets(executor, tables); });
    sections("self_cycles", [&] {
      self_cycles(executor, tables);
      self_cycle_refusals(executor, tables);
    });
    sections("tolerance_by_vendor", [&] { tolerance_by_vendor(executor, tables); });
    sections("capacity_halving", [&] { capacity_halving(executor, tables); });
    for (std::size_t part = 0; part < kFaultParts; ++part) {
      auto const name = "fault_injection_" + std::to_string(part);
      sections(name.c_str(), [&] { fault_injection(executor, tables, context, part); });
    }
    sections("refusals", [&] { refusals(executor, tables); });
    sections("target_partitions", [&] { target_partitions(executor, tables, context, false); });
    sections.named_only("target_partitions_reduced", [&] {
      knn_progress("reduced begin");
      target_partitions(executor, tables, context, true);
      knn_progress("reduced end");
    });
    for (int family = 0; family < kTargetPartitionFamilies; ++family) {
      auto const name = "target_partitions_reduced_" + std::to_string(family);
      sections.named_only(name.c_str(),
                          [&] { target_partitions(executor, tables, context, true, family); });
    }
    knn_progress("executor teardown begin");
  }
  knn_progress("executor teardown end");
  knn_progress("fixtures teardown begin");
  release_tables(tables);
  knn_progress("fixtures teardown end");
  sections("real_capacity", [&] {
    ContextResources resources;
    resources.maximum_rows = 48;
    Context small{resources};
    auto small_tables = import_tables(small);
    {
      Executor executor{small};
      real_capacity(executor, small_tables);
    }
    release_tables(small_tables);
  });
  sections("limit_stops_early", [&] {
    ContextResources resources;
    // Rows for the grid, and an SDK output envelope for a page of every pair.
    resources.maximum_rows = 2 * kGridPoints;
    Context large{resources};
    limit_stops_early(large);
  });
  knn_progress("finish begin");
  sections.finish();
  knn_progress("finish end");
  std::printf("native KNN_JOIN (PostgreSQL oracle): %d checks PASS\n", g_checks);
  knn_progress("main body end");
  return 0;
}
