// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Axis-aligned rectangles allow host classification independent of the SDK.
#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "live_stage_join_support.hpp"
#include "live_stage_pair_support.hpp"
#include "stage_plan/stage_join_search.hpp"
#include "stage_plan/stage_plan.hpp"
#include "stage_plan/stage_runtime.hpp"
#include "status_classes.hpp"

#include <cugeo_geometry_cuda_test_support/interposer.hpp>

#include <cudf/column/column_view.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

void check_case(Executor& ex, Tables& t, JoinCase const& c, bool streamed,
                std::uint64_t page_capacity = 0) {
  auto const observed = run_case(ex, t, c, streamed, page_capacity);
  auto const& run = observed.run;
  CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "%s (streamed %d, capacity %llu): status %d %s", c.label,
        streamed, static_cast<unsigned long long>(page_capacity), run.status,
        run.message.c_str());
  auto const expected = expected_pairs(c);
  CHECK(!expected.empty(), "%s: a smoke case must produce pairs", c.label);
  auto const& hooks = observed.hooks;
  if (c.consumer == Consumer::kGroupedCount) {
    auto const want = grouped_counts(expected);
    auto const got = native_counts(run);
    CHECK(got == want, "%s (streamed %d, capacity %llu): counts %s expected %s", c.label,
          streamed, static_cast<unsigned long long>(page_capacity), describe(got).c_str(),
          describe(want).c_str());
  } else {
    auto const got = native_pairs(run);
    CHECK(got == expected, "%s (streamed %d, capacity %llu): %zu pairs, expected %zu",
          c.label, streamed, static_cast<unsigned long long>(page_capacity), got.size(),
          expected.size());
  }
  // The region index is prepared once per execution, however many chunks.
  CHECK(hooks.spatial_join_index_preparations == 1, "%s: %llu index preparations", c.label,
        static_cast<unsigned long long>(hooks.spatial_join_index_preparations));
  CHECK(hooks.spatial_join_pairs == expected.size(), "%s: %llu emitted pairs, expected %zu",
        c.label, static_cast<unsigned long long>(hooks.spatial_join_pairs), expected.size());
  CHECK(hooks.spatial_join_runs == (streamed ? t.chunks.tables.size() : 1),
        "%s: %llu join runs", c.label, static_cast<unsigned long long>(hooks.spatial_join_runs));
  if (page_capacity != 0) {
    // Every page is full but the last of each run: at least ceil(pairs/cap).
    auto const minimum = (expected.size() + page_capacity - 1) / page_capacity;
    CHECK(hooks.spatial_join_pages >= minimum, "%s: %llu pages for capacity %llu", c.label,
          static_cast<unsigned long long>(hooks.spatial_join_pages),
          static_cast<unsigned long long>(page_capacity));
    CHECK(hooks.spatial_join_first_page_capacity == page_capacity, "%s: page capacity hook",
          c.label);
  } else {
    // Derived from the relational budget, never zero.
    CHECK(hooks.spatial_join_first_page_capacity >= 1, "%s: derived page capacity", c.label);
  }
  if (!c.trip_ids.empty()) {
    CHECK(hooks.spatial_join_compacted_point_runs >= 1,
          "%s: a sparse Point side is compacted", c.label);
  }
  ++g_checks;
}

// The Q4 shape, every orientation, resident and streamed.
void orientations(Executor& ex, Tables& t) {
  std::vector<JoinCase> const cases{
      {"trip_join_zone_within", {"spatial:within", false, std::nullopt}, false},
      {"trip_join_zone_contains", {"spatial:contains", true, std::nullopt}, false},
      {"zone_join_trip_within", {"spatial:within", false, std::nullopt}, true},
      {"zone_join_trip_contains", {"spatial:contains", true, std::nullopt}, true},
      {"trip_join_zone_intersects", {"spatial:intersects", false, std::nullopt}, false},
      {"zone_join_trip_intersects_rp", {"spatial:intersects", true, std::nullopt}, true},
      {"trip_join_zone_covered_by", {"spatial:covered_by", false, std::nullopt}, false},
      {"zone_join_trip_covers", {"spatial:covers", true, std::nullopt}, true},
  };
  for (auto const& c : cases) {
    check_case(ex, t, c, false);
    check_case(ex, t, c, true);
  }
  // within(p, z) and contains(z, p) are the same join; so are the input orders.
  auto const a = native_counts(run_case(ex, t, cases[0], false).run);
  auto const b = native_counts(run_case(ex, t, cases[3], true).run);
  CHECK(a == b, "within(p,z) resident vs contains(z,p) zone-left streamed");
  ++g_checks;
}

void sparse_sides(Executor& ex, Tables& t) {
  std::vector<std::int64_t> const trip_ids{1001, 1002, 1007, 1010, 1013, 1016, 1017, 1020,
                                           1022, 1028, 1029, 1033, 1037, 1043};
  std::vector<std::int64_t> const zone_ids{1, 3, 5};
  std::vector<JoinCase> const cases{
      {"sparse_points_pr", {"spatial:within", false, std::nullopt}, false, trip_ids, {}},
      {"sparse_points_rp", {"spatial:contains", true, std::nullopt}, true, trip_ids, {}},
      {"sparse_zones_pr", {"spatial:intersects", false, std::nullopt}, false, {}, zone_ids},
      {"sparse_zones_rp", {"spatial:covers", true, std::nullopt}, true, {}, zone_ids},
      {"sparse_both", {"spatial:within", false, std::nullopt}, true, trip_ids, zone_ids},
  };
  for (auto const& c : cases) {
    check_case(ex, t, c, false);
    check_case(ex, t, c, true);
  }
}

void paging(Executor& ex, Tables& t) {
  JoinCase const counted{"pages_counted", {"spatial:intersects", false, std::nullopt}, false};
  JoinCase const pairs{"pages_pairs", {"spatial:contains", true, std::nullopt}, true,
                       {}, {}, Consumer::kPairs};
  JoinCase const sparse{"pages_sparse", {"spatial:within", false, std::nullopt}, true,
                        {1001, 1002, 1007, 1010, 1016, 1020, 1028, 1033}, {1, 4, 5}};
  for (auto const capacity : {std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{7}}) {
    for (auto const streamed : {false, true}) {
      check_case(ex, t, counted, streamed, capacity);
      check_case(ex, t, pairs, streamed, capacity);
      check_case(ex, t, sparse, streamed, capacity);
    }
  }
  // Capacity 1: one pair per page, so pages == pairs.
  auto const one = run_case(ex, t, counted, false, 1);
  CHECK(one.hooks.spatial_join_pages == one.hooks.spatial_join_pairs &&
            one.hooks.spatial_join_pages > 1,
        "capacity 1: %llu pages for %llu pairs",
        static_cast<unsigned long long>(one.hooks.spatial_join_pages),
        static_cast<unsigned long long>(one.hooks.spatial_join_pairs));
  ++g_checks;
}

void pair_results(Executor& ex, Tables& t) {
  std::vector<JoinCase> const cases{
      {"pairs_trip_left", {"spatial:within", false, std::nullopt}, false, {}, {},
       Consumer::kPairs},
      {"pairs_zone_left", {"spatial:covers", true, std::nullopt}, true, {}, {},
       Consumer::kPairs},
      {"pairs_sparse", {"spatial:intersects", true, std::nullopt}, false,
       {1001, 1007, 1013, 1017, 1022, 1029}, {2, 3, 5}, Consumer::kPairs},
  };
  for (auto const& c : cases) {
    check_case(ex, t, c, false);
    check_case(ex, t, c, true);
  }
}

void dwithin_join(Executor& ex, Tables& t) {
  // Distances here are 0, 0.5, sqrt(0.5), 1, ...; 0.75 is never an edge case.
  std::vector<JoinCase> const cases{
      {"dwithin_pr", {"spatial:dwithin", false, 0.75}, false},
      {"dwithin_rp", {"spatial:dwithin", true, 0.75}, true},
      {"dwithin_pairs", {"spatial:dwithin", true, 0.75}, false, {}, {1, 2, 5},
       Consumer::kPairs},
  };
  for (auto const& c : cases) {
    check_case(ex, t, c, false);
    check_case(ex, t, c, true);
  }
}


std::string oracle_check(JoinCase const& c, bool streamed, std::uint64_t capacity) {
  return std::string{c.label} + (streamed ? " streamed" : " resident") + " capacity " +
         std::to_string(capacity);
}

// Runs `c` and compares it with its oracle case (cells, or the SQLSTATE's
// status and PostgreSQL's message). On success: the join ran once per frame
// and prepared its index `preparations` times.
Observed check_oracle(Executor& ex, Tables& t, JoinCase const& c, bool streamed,
                      std::uint64_t capacity = 0, std::uint64_t preparations = 1) {
  auto observed = run_case(ex, t, c, streamed, capacity);
  auto const check = oracle_check(c, streamed, capacity);
  compare_or_status(check, observed.run, find_case(c.label));
  if (observed.run.status != CUGEO_GEOMETRY_CUDF_SUCCESS) return observed;
  auto const& hooks = observed.hooks;
  CHECK(hooks.spatial_join_index_preparations == preparations,
        "[%s] %llu index preparations, want %llu", check.c_str(),
        static_cast<unsigned long long>(hooks.spatial_join_index_preparations),
        static_cast<unsigned long long>(preparations));
  CHECK(hooks.spatial_join_runs == (streamed ? t.chunks.tables.size() : 1),
        "[%s] %llu join runs", check.c_str(),
        static_cast<unsigned long long>(hooks.spatial_join_runs));
  if (capacity != 0) {
    CHECK(hooks.spatial_join_first_page_capacity == capacity, "[%s] page capacity",
          check.c_str());
    auto const minimum = (hooks.spatial_join_pairs + capacity - 1) / capacity;
    CHECK(hooks.spatial_join_pages >= minimum, "[%s] %llu pages for %llu pairs",
          check.c_str(), static_cast<unsigned long long>(hooks.spatial_join_pages),
          static_cast<unsigned long long>(hooks.spatial_join_pairs));
  }
  if (!c.trip_ids.empty()) {
    CHECK(hooks.spatial_join_compacted_point_runs >= 1, "[%s] sparse Points compacted",
          check.c_str());
  }
  ++g_checks;
  return observed;
}

// Two oracle cases hold the same rows (as multisets): PostgreSQL itself
// proves the operand-swapped forms equivalent over this data.
void same_oracle(char const* a, char const* b) {
  auto const rows = [](oracle::Case const& value) {
    auto const width = std::strlen(value.types);
    std::vector<std::string> out;
    for (std::size_t r = 0; r < value.rows; ++r) {
      std::string row;
      for (std::size_t c = 0; c < width; ++c) {
        auto const* cell = value.cells[r * width + c];
        row += (cell == nullptr ? std::string{"\x1e"} : std::string{cell}) + '\x1f';
      }
      out.push_back(row);
    }
    std::sort(out.begin(), out.end());
    return out;
  };
  CHECK(rows(find_case(a)) == rows(find_case(b)), "oracle %s != %s", a, b);
  ++g_checks;
}

void oracle_topology(Executor& ex, Tables& t) {
  struct Form final {
    char const* oracle;
    Predicate predicate;
  };
  std::vector<Form> const forms{
      {"sj_q4_within", {"spatial:within", false, std::nullopt}},
      {"sj_q4_contains", {"spatial:contains", true, std::nullopt}},
      {"sj_q4_intersects", {"spatial:intersects", false, std::nullopt}},
      {"sj_q4_intersects_rp", {"spatial:intersects", true, std::nullopt}},
      {"sj_q4_covered_by", {"spatial:covered_by", false, std::nullopt}},
      {"sj_q4_covers", {"spatial:covers", true, std::nullopt}},
  };
  // Every SQL operand order in both join-input orders: the SQL form fixes
  // the operand order; the input order is free (the oracle's FROM order does
  // not change an inner join's bag).
  for (auto const& form : forms) {
    for (auto const zones_left : {false, true}) {
      JoinCase const c{form.oracle, form.predicate, zones_left};
      check_oracle(ex, t, c, false);
      check_oracle(ex, t, c, true);
    }
  }
  same_oracle("sj_q4_within", "sj_q4_contains");
  same_oracle("sj_q4_intersects", "sj_q4_intersects_rp");
  same_oracle("sj_q4_covered_by", "sj_q4_covers");
  // Native agrees with itself across orientation and residency, too.
  JoinCase const within{"sj_q4_within", {"spatial:within", false, std::nullopt}, false};
  JoinCase const contains{"sj_q4_contains", {"spatial:contains", true, std::nullopt}, true};
  expect_same("within(p,z) trip-left resident vs contains(z,p) zone-left streamed",
              run_case(ex, t, within, false).run, run_case(ex, t, contains, true).run, false);
  JoinCase const covered{"sj_q4_covered_by", {"spatial:covered_by", false, std::nullopt}, true};
  JoinCase const covers{"sj_q4_covers", {"spatial:covers", true, std::nullopt}, false};
  expect_same("covered_by(p,z) zone-left streamed vs covers(z,p) trip-left resident",
              run_case(ex, t, covered, true).run, run_case(ex, t, covers, false).run, false);
  // Point-side values through the pair frame.
  for (auto const zones_left : {false, true}) {
    JoinCase const c{"sj_q4_values", {"spatial:within", false, std::nullopt}, zones_left, {},
                     {}, Consumer::kValues};
    check_oracle(ex, t, c, false);
    check_oracle(ex, t, c, true);
  }
}

void oracle_dwithin(Executor& ex, Tables& t) {
  std::vector<JoinCase> const cases{
      {"sj_dwithin_zero", {"spatial:dwithin", false, 0.0}, false},
      {"sj_dwithin_zero", {"spatial:dwithin", false, 0.0}, true},
      {"sj_dwithin_count", {"spatial:dwithin", false, 0.5}, false},
      {"sj_dwithin_count", {"spatial:dwithin", false, 0.5}, true},
      {"sj_dwithin_count_rp", {"spatial:dwithin", true, 1.25}, true},
      {"sj_dwithin_count_rp", {"spatial:dwithin", true, 1.25}, false},
      {"sj_dwithin_null", {"spatial:dwithin", false, std::nullopt, true}, false},
      {"sj_dwithin_null", {"spatial:dwithin", true, std::nullopt, true}, true},
      {"sj_dwithin_negative", {"spatial:dwithin", false, -1.0}, false},
      {"sj_dwithin_negative", {"spatial:dwithin", true, -1.0}, true},
      {"sj_pairs_dwithin", {"spatial:dwithin", true, 0.75}, true, {}, {}, Consumer::kPairs},
      {"sj_pairs_dwithin", {"spatial:dwithin", false, 0.75}, false, {}, {}, Consumer::kPairs},
  };
  for (auto const& c : cases) {
    check_oracle(ex, t, c, false);
    check_oracle(ex, t, c, true);
  }
}

void oracle_pairs_and_selections(Executor& ex, Tables& t) {
  std::vector<std::int64_t> const trips{1001, 1002, 1007, 1010, 1013, 1016, 1017,
                                        1020, 1022, 1028, 1029, 1033, 1037, 1043};
  std::vector<std::int64_t> const zones{2, 4, 5};
  std::vector<JoinCase> const cases{
      {"sj_pairs_project", {"spatial:covered_by", false, std::nullopt}, false, {}, {},
       Consumer::kProject},
      {"sj_pairs_project", {"spatial:covered_by", false, std::nullopt}, true, {}, {},
       Consumer::kProject},
      {"sj_sparse_points", {"spatial:within", false, std::nullopt}, false, trips},
      {"sj_sparse_points", {"spatial:within", false, std::nullopt}, true, trips},
      {"sj_sparse_points_pairs", {"spatial:contains", true, std::nullopt}, true, trips, {},
       Consumer::kPairs},
      {"sj_sparse_points_pairs", {"spatial:contains", true, std::nullopt}, false, trips, {},
       Consumer::kPairs},
      {"sj_sparse_zones", {"spatial:intersects", false, std::nullopt}, false, {}, zones},
      {"sj_sparse_zones", {"spatial:intersects", false, std::nullopt}, true, {}, zones},
      {"sj_sparse_both_pairs", {"spatial:covers", true, std::nullopt}, true, trips, zones,
       Consumer::kPairs},
      {"sj_sparse_both_pairs", {"spatial:covers", true, std::nullopt}, false, trips, zones,
       Consumer::kPairs},
  };
  for (auto const& c : cases) {
    check_oracle(ex, t, c, false);
    check_oracle(ex, t, c, true);
  }
  // Both inputs reordered by a SORT: same bags.
  for (auto const zones_left : {false, true}) {
    JoinCase q4{"sj_q4_contains", {"spatial:contains", true, std::nullopt}, zones_left};
    q4.reorder = true;
    JoinCase pairs{"sj_pairs_project", {"spatial:covered_by", false, std::nullopt},
                   zones_left, {}, {}, Consumer::kProject};
    pairs.reorder = true;
    for (auto const capacity : {std::uint64_t{0}, std::uint64_t{2}}) {
      check_oracle(ex, t, q4, false, capacity);
      check_oracle(ex, t, pairs, false, capacity);
    }
  }
  // No selected region: the index is never prepared; COUNT(*) is 0.
  JoinCase const empty{"sj_empty_zones", {"spatial:intersects", false, std::nullopt}, false,
                       {}, {99}, Consumer::kKeylessCount};
  check_oracle(ex, t, empty, false, 0, 0);
  check_oracle(ex, t, empty, true, 0, 0);
}

void oracle_ordered(Executor& ex, Tables& t) {
  // TOP_K over PAIRS keyed by zone_id only, SORT over PROJECT(PAIRS) keyed by
  // the trip id only: ties break through the pair row identity (the left
  // input's row id, then the right input's lineage id), across pages and
  // chunks. With the key's own side on the left the left row id decides a
  // tie (one pair per trip x zone); with it on the right the left row ids
  // tie too and the lineage column decides. Both give the oracle's order
  // (trip row = id - 1000, zone row = zone_id - 1).
  for (auto const zones_left : {false, true}) {
    JoinCase const top{"sj_topk_zone_desc", {"spatial:intersects", false, std::nullopt},
                       zones_left, {}, {}, Consumer::kTopKZoneDesc};
    JoinCase const sort{"sj_sort_trip", {"spatial:covers", true, std::nullopt}, zones_left,
                        {}, {}, Consumer::kSortTrip};
    for (auto const capacity : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{3}}) {
      for (auto const streamed : {false, true}) {
        check_oracle(ex, t, top, streamed, capacity);
        check_oracle(ex, t, sort, streamed, capacity);
      }
    }
  }
}

void oracle_two_consumers(Executor& ex, Tables& t) {
  // One join, two breakers (grouped and keyless counts) and a constant join
  // of their outputs: the join runs once per frame and prepares one index.
  JoinCase const c{"sj_two_consumers", {"spatial:intersects", false, std::nullopt}, false, {},
                   {}, Consumer::kTwoConsumers};
  for (auto const capacity : {std::uint64_t{0}, std::uint64_t{2}}) {
    for (auto const streamed : {false, true}) check_oracle(ex, t, c, streamed, capacity);
  }
  JoinCase const zone_left{"sj_two_consumers", {"spatial:intersects", true, std::nullopt},
                           true, {}, {}, Consumer::kTwoConsumers};
  check_oracle(ex, t, zone_left, false);
  check_oracle(ex, t, zone_left, true);
}

void oracle_consumers(Executor& ex, Tables& t) {
  // A generic FILTER over PAIRS reading both sides, and a Text grouping key.
  for (auto const zones_left : {false, true}) {
    JoinCase const cross{"sj_filter_cross", {"spatial:intersects", false, std::nullopt},
                         zones_left, {}, {}, Consumer::kFilterCross};
    JoinCase const name{"sj_text_key", {"spatial:intersects", true, std::nullopt}, zones_left,
                        {}, {}, Consumer::kNameCount};
    for (auto const capacity : {std::uint64_t{0}, std::uint64_t{2}}) {
      for (auto const streamed : {false, true}) {
        check_oracle(ex, t, cross, streamed, capacity);
        check_oracle(ex, t, name, streamed, capacity);
      }
    }
  }
  // LIMIT 3 over PAIRS: pair order is unspecified, so any 3 distinct pairs
  // of the join (sj_sort_trip lists every covers pair; for Points covers =
  // intersects).
  auto const& all = find_case("sj_sort_trip");
  std::vector<std::pair<std::int64_t, std::int64_t>> bag;
  for (std::size_t r = 0; r < all.rows; ++r) {
    bag.emplace_back(std::stoll(all.cells[2 * r]), std::stoll(all.cells[2 * r + 1]));
  }
  for (auto const zones_left : {false, true}) {
    for (auto const streamed : {false, true}) {
      JoinCase const c{"limit", {"spatial:intersects", false, std::nullopt}, zones_left, {}, {},
                       Consumer::kLimit3};
      auto const observed = run_case(ex, t, c, streamed, 2);
      CHECK(observed.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "LIMIT 3 over PAIRS: %d %s",
            observed.run.status, observed.run.message.c_str());
      auto const got = native_pairs(observed.run);
      CHECK(got.size() == 3 && std::adjacent_find(got.begin(), got.end()) == got.end(),
            "LIMIT 3 over PAIRS: %zu rows", got.size());
      for (auto const& pair : got) {
        CHECK(std::find(bag.begin(), bag.end(), pair) != bag.end(),
              "LIMIT 3 over PAIRS: (%lld, %lld) is not a pair",
              static_cast<long long>(pair.first), static_cast<long long>(pair.second));
      }
      ++g_checks;
    }
  }
}

// Degenerate chunks: an empty first chunk, a NULL-only chunk (trip 1003) and
// an EMPTY-only chunk (trip 1005), in every orientation.
void oracle_odd_chunks(Executor& ex, Tables& t, Context const& context) {
  Chunks odd;
  odd.input_id = sb::kTrip;
  odd.total_rows = oracle::kTripRows;
  std::vector<std::size_t> const bounds{0, 0, 3, 4, 5, 6, oracle::kTripRows};
  append_chunks(odd, bounds, [&](std::size_t first, std::size_t last) {
    return import_trip(context, first, last);
  });
  std::swap(t.chunks, odd);
  std::vector<JoinCase> const cases{
      {"sj_q4_within", {"spatial:within", false, std::nullopt}, false},
      {"sj_q4_contains", {"spatial:contains", true, std::nullopt}, true},
      {"sj_dwithin_count_rp", {"spatial:dwithin", true, 1.25}, false},
      {"sj_pairs_project", {"spatial:covered_by", false, std::nullopt}, true, {}, {},
       Consumer::kProject},
      {"sj_two_consumers", {"spatial:intersects", true, std::nullopt}, true, {}, {},
       Consumer::kTwoConsumers},
      {"sj_topk_zone_desc", {"spatial:intersects", false, std::nullopt}, true, {}, {},
       Consumer::kTopKZoneDesc},
  };
  for (auto const& c : cases) {
    check_oracle(ex, t, c, true);
    check_oracle(ex, t, c, true, 1);
  }
  std::swap(t.chunks, odd);
  for (auto* chunk : odd.tables) cugeo_geometry_cudf_table_release(chunk);
}

void observed_family_refusals(Executor& ex, Tables& t, Context const& context) {
  auto const multipoint = std::string{"010400000001000000"} + oracle::kTripPickupWkb[0];
  constexpr auto families = CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING |
      CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT | CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING |
      CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON;
  for (bool region_probe : {false, true}) {
    Chunks chunks;
    chunks.input_id = sb::kTrip;
    std::vector<std::vector<char const*>> const rows{
        {}, {nullptr}, {oracle::kTripPickupWkb[5]},
        {region_probe ? oracle::kZoneBoundaryWkb[0] : oracle::kTripPickupWkb[0]},
        {region_probe ? multipoint.c_str() : oracle::kZoneBoundaryWkb[0]}};
    for (auto const& values : rows) {
      TableImport table(context, values.size());
      std::vector<std::optional<std::int64_t>> ids;
      if (!values.empty()) ids.push_back(oracle::kTripId[chunks.total_rows]);
      table.fixed<std::int64_t>(trip::kId, "id", sb::int64(false), ids);
      table.geometry(trip::kPickupWkb, "pickup_wkb", true,
                     decode_wkb(context, values, CUGEO_GEOMETRY_CUDA_ANY));
      chunks.tables.push_back(table.import(sb::kTrip, sb::kTripRows));
      chunks.firsts.push_back(chunks.total_rows);
      chunks.total_rows += values.size();
    }
    StageProgramBuilder b;
    auto const trips = b.read(sb::kTrip, sb::kTripRows,
                              sb::trip_fields({trip::kId, trip::kPickupWkb}));
    auto const zones = b.read(sb::kZone, sb::kZoneRows,
                              sb::zone_fields({zone::kZoneId, zone::kBoundaryWkb}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const probe = sb::geom_from_wkb(b, b.field_in(trips, trip::kPickupWkb), families);
    auto const region = boundary_of(b, zones);
    auto const joined = b.join(trips, zones,
                               sb::spatial_predicate(b, "spatial:intersects", probe, region));
    b.result(project_pairs(b, joined));
    auto const run = ex.run(b, {{sb::kTrip, chunks.tables.front()}, {sb::kZone, t.zone}}, &chunks);
    CHECK(run.status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "%s family refusal: %d %s",
          region_probe ? "region" : "Point", run.status, run.message.c_str());
    CHECK(run.reason == CUGEO_GEOMETRY_CUDF_REASON_OBSERVED_FAMILY_REFUSAL,
          "%s family refusal reason: %u", region_probe ? "region" : "Point", run.reason);
    for (auto* chunk : chunks.tables) cugeo_geometry_cudf_table_release(chunk);
    ++g_checks;
  }
}

// The pickups under a declared mask of Point, Polygon and MultiPolygon
// (CUGEO_GEOMETRY_CUDA_ANY), streamed in chunks [0,3) [3,4) [4,14) [14,15) [15,48): the
// NULL-only chunks [3,4) and [14,15) decode in the region layout with the
// declared families, after the first chunk decided the Point probe. Each
// joins to no pair, so ST_Intersects pairs equal sj_pairs_intersects in both
// input orders, at the derived page capacity and at 1, with no Point-layout
// conversion attempted or declined.
void declared_null_chunks(Executor& ex, Tables& t, Context const& context) {
  constexpr PickupDecode declared{
      CUGEO_GEOMETRY_CUDA_ANY, CUGEO_GEOMETRY_CUDA_FAMILY_POINT | CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON};
  Chunks chunks;
  chunks.input_id = sb::kTrip;
  chunks.total_rows = oracle::kTripRows;
  std::vector<std::size_t> const bounds{0, 3, 4, 14, 15, oracle::kTripRows};
  append_chunks(chunks, bounds, [&](std::size_t first, std::size_t last) {
    return import_trip(context, first, last, true, nullptr, declared);
  });
  std::swap(t.chunks, chunks);
  for (auto const zones_left : {false, true}) {
    JoinCase const c{"sj_pairs_intersects", {"spatial:intersects", zones_left, std::nullopt},
                     zones_left, {}, {}, Consumer::kPairs};
    for (auto const capacity : {std::uint64_t{0}, std::uint64_t{1}}) {
      auto const observed = check_oracle(ex, t, c, true, capacity);
      auto const& h = observed.hooks;
      CHECK(h.point_layout_conversions == 0 && h.point_layout_declines == 0,
            "[%s, declared NULL-only chunks] %llu conversions, %llu declined",
            oracle_check(c, true, capacity).c_str(),
            static_cast<unsigned long long>(h.point_layout_conversions),
            static_cast<unsigned long long>(h.point_layout_declines));
    }
  }
  std::swap(t.chunks, chunks);
  for (auto* chunk : chunks.tables) cugeo_geometry_cudf_table_release(chunk);
}

void oracle_pages(Executor& ex, Tables& t) {
  std::vector<std::int64_t> const trips{1001, 1002, 1007, 1010, 1013, 1016, 1017,
                                        1020, 1022, 1028, 1029, 1033, 1037, 1043};
  std::vector<JoinCase> const cases{
      {"sj_q4_intersects", {"spatial:intersects", false, std::nullopt}, false},
      {"sj_q4_contains", {"spatial:contains", true, std::nullopt}, true},
      {"sj_sparse_both_pairs", {"spatial:covers", true, std::nullopt}, true, trips, {2, 4, 5},
       Consumer::kPairs},
      {"sj_pairs_project", {"spatial:covered_by", false, std::nullopt}, true, {}, {},
       Consumer::kProject},
      {"sj_dwithin_count_rp", {"spatial:dwithin", true, 1.25}, false},
  };
  for (auto const capacity : {std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{7}}) {
    for (auto const& c : cases) {
      check_oracle(ex, t, c, false, capacity);
      check_oracle(ex, t, c, true, capacity);
    }
  }
  // The derived page capacity is Env::page_bytes over 16 + 8 + 8 * 2 + 64
  // bytes per pair for lineage-free inputs (stage_join.hpp, "Pages"): a
  // quarter of what the envelope still holds when the run opens. The run
  // opens with the program's earlier allocations live, so the capacity is
  // below a quarter of the whole envelope at that size, and never 0. A small
  // envelope forces several pages.
  JoinCase const c{"sj_q4_intersects", {"spatial:intersects", false, std::nullopt}, false};
  for (auto const bytes : {std::uint64_t{8} << 10, std::uint64_t{64} << 10}) {
    ex.relational_bytes = bytes;
    auto const observed = check_oracle(ex, t, c, false);
    ex.relational_bytes.reset();
    auto const whole = bytes / 4 / 104;
    auto const capacity = observed.hooks.spatial_join_first_page_capacity;
    CHECK(capacity >= 1 && capacity < whole, "envelope %llu: page capacity %llu, want in [1, %llu)",
          static_cast<unsigned long long>(bytes), static_cast<unsigned long long>(capacity),
          static_cast<unsigned long long>(whole));
    auto const pairs = observed.hooks.spatial_join_pairs;
    CHECK(observed.hooks.spatial_join_pages == (pairs + capacity - 1) / capacity,
          "envelope %llu: %llu pages for %llu pairs", static_cast<unsigned long long>(bytes),
          static_cast<unsigned long long>(observed.hooks.spatial_join_pages),
          static_cast<unsigned long long>(pairs));
    ++g_checks;
  }
}

// Rule 31: in-process fault injection at every spatial call of one join
// execution. Each failure is a clean LIMIT_EXCEEDED (the injected capacity
// failure), leaks no provider bytes, and the next execution in the same
// process returns the oracle's answer.
// `only`: one case's label, or every case (nullptr).
void fault_injection(Executor& ex, Tables& t, Context const& context, char const* only) {
  std::vector<std::int64_t> const trips{1001, 1002, 1007, 1010, 1013, 1016, 1017,
                                        1020, 1022, 1028, 1029, 1033, 1037, 1043};
  std::vector<JoinCase> const cases{
      // Dense regions, contiguous Points, POINT_REGION.
      {"sj_q4_within", {"spatial:within", false, std::nullopt}, false},
      // Selected regions, compacted Points, REGION_POINT, pairs.
      {"sj_sparse_both_pairs", {"spatial:covers", true, std::nullopt}, true, trips, {2, 4, 5},
       Consumer::kPairs},
      // Two consumers of one join.
      {"sj_two_consumers", {"spatial:intersects", false, std::nullopt}, false, {}, {},
       Consumer::kTwoConsumers},
  };
  auto const baseline = context.spatial_owned_bytes();
  for (auto const& c : cases) {
    if (only != nullptr && std::strcmp(only, c.label) != 0) continue;
    for (auto const streamed : {false, true}) {
      auto const name = oracle_check(c, streamed, 3);
      stage::StageRuntimeTestHooks hooks;
      hooks.spatial_join_page_capacity = 3;
      auto const execute = [&](std::uint64_t fail) {
        hooks.faults.fail_spatial_call = fail;
        hooks.faults.spatial_calls = 0;
        stage::set_stage_runtime_test_hooks(&hooks);
        StageProgramBuilder b;
        build_join(b, c);
        std::vector<Input> inputs{{sb::kZone, t.zone}, {sb::kTrip, t.trip}};
        auto run = ex.run(b, inputs, streamed ? &t.chunks : nullptr);
        stage::set_stage_runtime_test_hooks(nullptr);
        return run;
      };
      auto const& expected = find_case(c.label);
      inject_every_spatial_call(
          "fault_injection " + name, 6,
          [&](std::uint64_t n) {
            auto run = execute(n);
            return FaultRun{std::move(run), hooks.faults.spatial_calls};
          },
          [&](std::string const& check, Run const& run) { compare_case(check, run, expected); },
          [&] { return static_cast<std::int64_t>(context.spatial_owned_bytes() - baseline); });
    }
  }
  CHECK(context.spatial_owned_bytes() == baseline, "fault injection: final baseline");
}

// While set, cugeo_geometry_cuda_pair_cursor_create fails as the SDK does when it cannot
// allocate the cursor's cancellation token: CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED,
// no cursor, and kCancellationExhausted as its diagnostic.
bool g_cursor_cancellation_exhausted = false;
std::uint64_t g_cursor_cancellation_failures = 0;
constexpr char kCancellationExhausted[] = "cursor cancellation allocation failed";

}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_pair_cursor_create(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* points,
                                                 cugeo_geometry_cuda_index* index,
                                                 cugeo_geometry_cuda_prepared_request const* request,
                                                 cugeo_geometry_cuda_pair_cursor** out, cugeo_geometry_cuda_stats* stats,
                                                 cugeo_geometry_cuda_diagnostic* diagnostic) {
  if (g_cursor_cancellation_exhausted) {
    ++g_cursor_cancellation_failures;
    if (out != nullptr) *out = nullptr;
    if (diagnostic != nullptr) {
      diagnostic->status = CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED;
      std::snprintf(diagnostic->message, sizeof(diagnostic->message), "%s",
                    kCancellationExhausted);
    }
    return CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED;
  }
  using Function = cugeo_geometry_cuda_status (*)(cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry*, cugeo_geometry_cuda_index*,
                                    cugeo_geometry_cuda_prepared_request const*, cugeo_geometry_cuda_pair_cursor**,
                                    cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
  static auto const forward =
      cugeo::geometry::cuda::test_support::next_symbol<Function>("cugeo_geometry_cuda_pair_cursor_create");
  return forward(context, points, index, request, out, stats, diagnostic);
}

namespace {

// A pair cursor the SDK cannot create for want of host memory for its
// cancellation token fails the join with CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED (api.h:
// host memory exhaustion, the cugeo-geometry-cuda child's
// CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED included), never a device exhaustion, and
// carries the SDK's diagnostic. It leaks no provider bytes, and the next
// execution returns the oracle's answer.
void cursor_host_exhaustion(Executor& ex, Tables& t, Context const& context) {
  JoinCase const c{"sj_dwithin_count", {"spatial:dwithin", false, 0.5}, false};
  auto const baseline = context.spatial_owned_bytes();
  for (auto const streamed : {false, true}) {
    auto const name = oracle_check(c, streamed, 0);
    g_cursor_cancellation_failures = 0;
    g_cursor_cancellation_exhausted = true;
    auto const exhausted = run_case(ex, t, c, streamed);
    g_cursor_cancellation_exhausted = false;
    CHECK(g_cursor_cancellation_failures != 0, "[%s] the join created no pair cursor",
          name.c_str());
    CHECK(exhausted.run.status == CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED &&
              !exhausted.run.result.has_value(),
          "[%s] status %d %s, want CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED", name.c_str(),
          exhausted.run.status, exhausted.run.message.c_str());
    CHECK(cugeo::geometry::cudf::detail::status_exhausts_resources(exhausted.run.status),
          "[%s] host exhaustion is not a resource limit", name.c_str());
    CHECK(exhausted.run.message == kCancellationExhausted,
          "[%s] message '%s', want the SDK's", name.c_str(), exhausted.run.message.c_str());
    CHECK(context.spatial_owned_bytes() == baseline, "[%s] leaked provider bytes",
          name.c_str());
    compare_case(name + " after host exhaustion", run_case(ex, t, c, streamed).run,
                 find_case(c.label));
    ++g_checks;
  }
}


void not_executable(Executor& ex, Tables& t, Context const& context) {
  std::vector<Input> const both{{sb::kZone, t.zone}, {sb::kTrip, t.trip}};
  {
    JoinCase const c{"left", {"spatial:within", false, std::nullopt}, true};
    auto const observed = run_case(ex, t, c, false, 0, CUGEO_GEOMETRY_CUDF_JOIN_LEFT);
    ++g_checks;
    CHECK(observed.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS &&
              observed.hooks.spatial_join_unmatched_rows == 2,
          "left join: status %d (%s), unmatched %llu", observed.run.status,
          observed.run.message.c_str(),
          static_cast<unsigned long long>(observed.hooks.spatial_join_unmatched_rows));
  }
  for (auto const streamed : {false, true}) {
    JoinCase c{"residual", {"spatial:within", false, std::nullopt}, false};
    c.residual = true;
    auto const observed = run_case(ex, t, c, streamed, 2);
    CHECK(observed.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "residual AND: status %d %s",
          observed.run.status, observed.run.message.c_str());
    auto want = grouped_counts(expected_pairs(c));
    std::erase_if(want, [](auto const& entry) { return entry.first != 1; });
    CHECK(native_counts(observed.run) == want, "residual AND (streamed %d): %s", streamed,
          describe(native_counts(observed.run)).c_str());
    CHECK(observed.hooks.spatial_join_pairs > observed.hooks.spatial_join_residual_pairs,
          "residual AND: the residual rejected pairs");
    ++g_checks;
  }
  // A chained Point side: the second join's Point operand reads PAIRS.
  {
    auto const observed = run_program(ex, both, nullptr, [](StageProgramBuilder& b) {
      auto const trips =
          b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kPickupWkb}));
      auto const zones = b.read(sb::kZone, sb::kZoneRows, sb::zone_fields({zone::kBoundaryWkb}));
      auto const first = within_join(b, trips, zones);
      // Region side of the second join: a second zone Read whose geometry a
      // PROJECT mints as field 41 (the join's field ids stay unique).
      auto const zones_again =
          b.read(sb::kZone, sb::kZoneRows, sb::zone_fields({zone::kBoundaryWkb}));
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const boundary =
          sb::geom_from_wkb(b, b.field_in(zones_again, zone::kBoundaryWkb), sb::kRegionFamilies);
      auto const second_zones =
          b.project(zones_again, {boundary}, {{41, "region", b.occurrence_type(boundary)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
      auto const point =
          sb::geom_from_wkb(b, b.field_in(first, trip::kPickupWkb), sb::kPointFamily);
      auto const region = b.field_in(second_zones, 41);
      auto const second = b.join(first, second_zones,
                                 sb::spatial_predicate(b, "spatial:intersects", point, region),
                                 CUGEO_GEOMETRY_CUDF_JOIN_INNER);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
      b.result(b.aggregate(second, {}, {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                           {{kOutCount, "n", sb::int64(false)}}));
    });
    compare_or_status("chained point side", observed.run, find_case("sj2_chain_point"));
  }
  // A FILTER over PAIRS under its AGGREGATE's REDUCE term: the region point
  // count reads each page's Points gathered by position. Both routes return
  // the host model's count: the Within join's pairs whose pickup lies inside
  // the square (2, 8) x (2, 8), which keeps some of them.
  std::map<std::int64_t, std::pair<double, double>> pickups;
  for (auto const& trip : host_trips()) {
    if (trip.pickup.has_value()) pickups.emplace(trip.id, *trip.pickup);
  }
  std::int64_t within_square = 0;
  auto const join_pairs =
      expected_pairs(JoinCase{"square", {"spatial:within", false, std::nullopt}, false});
  for (auto const& [trip_id, zone_id] : join_pairs) {
    auto const [x, y] = pickups.at(trip_id);
    if (x > 2 && x < 8 && y > 2 && y < 8) ++within_square;
  }
  ++g_checks;
  CHECK(within_square != 0 && within_square < static_cast<std::int64_t>(join_pairs.size()),
        "[region point count over PAIRS] the square keeps %lld of %zu pairs",
        static_cast<long long>(within_square), join_pairs.size());
  for (auto const streamed : {false, true}) {
    auto const program = [](bool reduce) {
      return [reduce](StageProgramBuilder& b) {
        auto const trips =
            b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kPickupWkb}));
        auto const zones = b.read(sb::kZone, sb::kZoneRows,
                                  sb::zone_fields({zone::kZoneId, zone::kBoundaryWkb}));
        auto const joined = within_join(b, trips, zones);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const point =
            sb::geom_from_wkb(b, b.field_in(joined, trip::kPickupWkb), sb::kPointFamily);
        auto const filtered = b.filter(
            joined, sb::spatial_predicate(
                        b, "spatial:within", point,
                        b.literal_geometry("POLYGON ((2 2, 8 2, 8 8, 2 8, 2 2))")));
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
        auto const aggregated =
            b.aggregate(filtered, {}, {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                        {{kOutCount, "n", sb::int64(false)}});
        if (reduce) b.demand(CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE, filtered, aggregated);
        b.result(aggregated);
      };
    };
    auto* chunks = streamed ? &t.chunks : nullptr;
    auto const generic = run_program(ex, both, chunks, program(false));
    auto const counted = run_program(ex, both, chunks, program(true));
    for (auto const* run : {&generic.run, &counted.run}) {
      ++g_checks;
      CHECK(run->status == CUGEO_GEOMETRY_CUDF_SUCCESS && run->result.has_value() &&
                run->result->rows == 1 && run->result->columns[0].integer(0) == within_square,
            "[region point count over PAIRS, %s%s] status %d, want %lld",
            run == &counted.run ? "counted" : "DEFAULT", streamed ? ", streamed" : "",
            run->status, static_cast<long long>(within_square));
    }
    expect_same(streamed ? "region point count over PAIRS, streamed"
                         : "region point count over PAIRS",
                counted.run, generic.run, true);
    ++g_checks;
    CHECK(generic.hooks.region_point_count_frames == 0 &&
              counted.hooks.region_point_count_frames != 0 &&
              counted.hooks.region_point_count_declines == 0,
          "[region point count over PAIRS] %llu counted, %llu declined pages",
          static_cast<unsigned long long>(counted.hooks.region_point_count_frames),
          static_cast<unsigned long long>(counted.hooks.region_point_count_declines));
  }
  // A streamed region uses pair evaluation instead of a resident index.
  {
    Chunks zones;
    zones.input_id = sb::kZone;
    zones.total_rows = oracle::kZoneRows;
    std::vector<std::size_t> const zone_bounds{0, 2, 5};
    append_chunks(zones, zone_bounds, [&](std::size_t first, std::size_t last) {
      return import_zone_rows(context, first, last);
    });
    for (auto const zones_left : {false, true}) {
      for (auto const consumer : {Consumer::kPairs, Consumer::kGroupedCount}) {
        JoinCase const c{"streamed region", {"spatial:within", false, std::nullopt},
                         zones_left, {}, {}, consumer};
        auto const observed = run_program(ex, both, &zones, [&](StageProgramBuilder& b) {
          build_join(b, c);
        });
        expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, observed.run, "streamed region side");
        auto const expected = expected_pairs(c);
        if (consumer == Consumer::kPairs) {
          CHECK(native_pairs(observed.run) == expected, "streamed region side: pairs");
        } else {
          CHECK(native_counts(observed.run) == grouped_counts(expected),
                "streamed region side: grouped counts");
        }
      }
    }
    for (auto* chunk : zones.tables) cugeo_geometry_cudf_table_release(chunk);
  }
  // A stream-driven join whose resident side depends on the stream (it would
  // need a second pass): zones constant-joined with the trip count.
  {
    auto const observed = run_program(ex, both, &t.chunks, [](StageProgramBuilder& b) {
      auto const trips =
          b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kPickupWkb}));
      auto const zones = b.read(sb::kZone, sb::kZoneRows,
                                sb::zone_fields({zone::kZoneId, zone::kBoundaryWkb}));
      auto const counted = keyless_count(b, trips, kOutTotal);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const counted_zones = b.constant_join(zones, counted);
      auto const joined = within_join(b, trips, counted_zones);
      b.result(grouped_count(b, joined));
    });
    expect_refused("region side after the stream", observed.run, observed.hooks,
                   "stream contract: the resident side depends on the streamed input", true);
  }
}

// Chained joins preserve each repeated region row, directly over PAIRS or
// through SORT and PROJECT. A resident materialized region uses its index.
// Fused region consumers require a resident region side; a resident side
// that depends on an unfinished stream still requires another pass.
enum class Via : std::uint8_t { kDirect, kSort, kProjectOverSort };

void chained_joins(Executor& ex, Tables& t) {
  std::vector<Input> const both{{sb::kZone, t.zone}, {sb::kTrip, t.trip}};
  for (auto const region_side : {false, true}) {
    for (auto const via : {Via::kDirect, Via::kSort, Via::kProjectOverSort}) {
      for (auto const streamed : {false, true}) {
        auto const observed =
            run_program(ex, both, streamed ? &t.chunks : nullptr, [&](StageProgramBuilder& b) {
              auto const trips = b.read(sb::kTrip, sb::kTripRows,
                                        sb::trip_fields({trip::kId, trip::kPickupWkb}));
              auto const zones = b.read(sb::kZone, sb::kZoneRows,
                                        sb::zone_fields({zone::kZoneId, zone::kBoundaryWkb}));
              b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
              auto const point =
                  sb::geom_from_wkb(b, b.field_in(trips, trip::kPickupWkb), sb::kPointFamily);
              auto const region = sb::geom_from_wkb(b, b.field_in(zones, zone::kBoundaryWkb),
                                                    sb::kRegionFamilies);
              auto const first = b.join(
                  zones, trips, sb::spatial_predicate(b, "spatial:within", point, region),
                  CUGEO_GEOMETRY_CUDF_JOIN_INNER);
              // The side of the second join that derives from PAIRS.
              auto derived = first;
              if (via != Via::kDirect) {
                b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
                derived = b.sort(first, {{b.field_in(first, trip::kId), true, false}});
              }
              std::optional<std::uint64_t> projected;  // field 43
              if (via == Via::kProjectOverSort) {
                b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
                auto const g =
                    region_side
                        ? sb::geom_from_wkb(b, b.field_in(derived, zone::kBoundaryWkb),
                                            sb::kRegionFamilies)
                        : sb::geom_from_wkb(b, b.field_in(derived, trip::kPickupWkb),
                                            sb::kPointFamily);
                derived = b.project(derived, {g}, {{43, "derived", b.occurrence_type(g)}});
                projected = 43;
              }
              // The other side: a fresh Read whose geometry a PROJECT mints
              // as field 42 (the join's field ids stay unique).
              std::uint64_t other{};
              if (region_side) {
                auto const again =
                    b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kPickupWkb}));
                b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
                auto const g = sb::geom_from_wkb(b, b.field_in(again, trip::kPickupWkb),
                                                 sb::kPointFamily);
                other = b.project(again, {g}, {{42, "pickup2", b.occurrence_type(g)}});
              } else {
                auto const again =
                    b.read(sb::kZone, sb::kZoneRows, sb::zone_fields({zone::kBoundaryWkb}));
                b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
                auto const g = sb::geom_from_wkb(b, b.field_in(again, zone::kBoundaryWkb),
                                                 sb::kRegionFamilies);
                other = b.project(again, {g}, {{42, "region2", b.occurrence_type(g)}});
              }
              b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
              auto const other_geometry = b.field_in(other, 42);
              std::uint64_t derived_geometry{};
              if (projected.has_value()) {
                derived_geometry = b.field_in(derived, *projected);
              } else if (region_side) {
                derived_geometry = sb::geom_from_wkb(
                    b, b.field_in(derived, zone::kBoundaryWkb), sb::kRegionFamilies);
              } else {
                derived_geometry = sb::geom_from_wkb(b, b.field_in(derived, trip::kPickupWkb),
                                                     sb::kPointFamily);
              }
              auto const condition =
                  region_side ? sb::spatial_predicate(b, "spatial:intersects", other_geometry,
                                                      derived_geometry)
                              : sb::spatial_predicate(b, "spatial:intersects",
                                                      derived_geometry, other_geometry);
              auto const second = b.join(derived, other, condition, CUGEO_GEOMETRY_CUDF_JOIN_INNER);
              b.result(keyless_count(b, second));
            });
        std::string const check = std::string{"chained "} +
                                  (region_side ? "region" : "point") + " side via " +
                                  (via == Via::kDirect ? "PAIRS"
                                   : via == Via::kSort ? "SORT"
                                                       : "PROJECT over SORT") +
                                  (streamed ? " streamed" : " resident");
        if (!region_side) {
          compare_or_status(check, observed.run, find_case("sj2_chain_point"));
        } else if (via != Via::kDirect && !streamed) {
          compare_or_status(check, observed.run, find_case("sj2_chain_region"));
          CHECK(observed.hooks.spatial_join_index_preparations == 2, "[%s] preparations",
                check.c_str());
        } else if (via != Via::kDirect) {
          expect_refused(check.c_str(), observed.run, observed.hooks,
                         "stream contract: the resident side depends on the streamed input",
                         true);
        } else if (streamed) {
          expect_status(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, observed.run, check);
          expect_names(check, observed.run, "the region side must be resident");
        } else {
          compare_or_status(check, observed.run, find_case("sj2_chain_region"));
        }
        ++g_checks;
      }
    }
  }
}

// A CONSTANT_JOIN whose constant side is driven by the join that drives its
// row side (COUNT(*) over J joined back to J's pairs, then a FILTER reading
// the constant): resident, J's page loop runs twice (pass 0 finalizes the
// COUNT, pass 1 feeds the grouped count over the constant join), and the
// result equals PostgreSQL's; streamed, it would need a second pass over the
// stream, so it is refused at classify time (review regression: resident
// used to fail with INTERNAL_FAILURE "breaker output before the stream
// end"). Two breakers of one join joined together stay executable
// (sj_two_consumers).
void constant_cycle(Executor& ex, Tables& t) {
  std::vector<Input> const both{{sb::kZone, t.zone}, {sb::kTrip, t.trip}};
  for (auto const streamed : {false, true}) {
    for (auto const through_project : {false, true}) {
      for (auto const capacity : {std::uint64_t{0}, std::uint64_t{2}}) {
        stage::StageRuntimeTestHooks hooks;
        hooks.spatial_join_page_capacity = capacity;
        stage::set_stage_runtime_test_hooks(&hooks);
        StageProgramBuilder b;
        auto const trips =
            b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kPickupWkb}));
        auto const zones =
            b.read(sb::kZone, sb::kZoneRows, sb::zone_fields({zone::kZoneId, zone::kBoundaryWkb}));
        auto const joined = within_join(b, trips, zones);
        auto total = keyless_count(b, joined, kOutTotal);
        if (through_project) {
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          total = b.project(total, {b.field_in(total, kOutTotal)},
                            {{kOutTotal, "total", sb::int64(false)}});
        }
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const cj = b.constant_join(joined, total);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const kept = b.filter(
            cj, sb::compare(b, "core:less_than", "int64",
                            {b.field_in(cj, zone::kZoneId), b.field_in(cj, kOutTotal)}));
        b.result(grouped_count(b, kept));
        auto run = ex.run(b, both, streamed ? &t.chunks : nullptr);
        stage::set_stage_runtime_test_hooks(nullptr);
        std::string const check = std::string{"constant side driven by the row side's join"} +
                                  (through_project ? " (PROJECT)" : "") +
                                  (streamed ? " streamed" : " resident") + " capacity " +
                                  std::to_string(capacity);
        if (streamed) {
          expect_refused(check.c_str(), run, hooks,
                         "CONSTANT_JOIN: a constant side that depends on the join driving the "
                         "row side needs a second pass over the streamed input",
                         true);
          continue;
        }
        compare_or_status(check, run, find_case("sj2_constant_cycle"));
        CHECK(hooks.spatial_join_runs == 2 && hooks.spatial_join_index_preparations == 1,
              "[%s] two passes over one index: runs %llu, preparations %llu", check.c_str(),
              static_cast<unsigned long long>(hooks.spatial_join_runs),
              static_cast<unsigned long long>(hooks.spatial_join_index_preparations));
        ++g_checks;
      }
    }
  }
}

// A capacity injection does not advance the real cursor; retries still use
// the ACTIVE cursor.
void capacity_halving(Executor& ex, Tables& t, Context const& context) {
  std::vector<std::int64_t> const trips{1001, 1002, 1007, 1010, 1013, 1016, 1017,
                                        1020, 1022, 1028, 1029, 1033, 1037, 1043};
  std::vector<JoinCase> const cases{
      {"sj_q4_within", {"spatial:within", false, std::nullopt}, false},
      {"sj_sparse_both_pairs", {"spatial:covers", true, std::nullopt}, true, trips, {2, 4, 5},
       Consumer::kPairs},
      {"sj_pairs_project", {"spatial:covered_by", false, std::nullopt}, true, {}, {},
       Consumer::kProject},
  };
  constexpr std::uint64_t kCapacity = 8;
  struct Window final {
    std::uint64_t first;
    std::uint64_t count;
  };
  // Before the first page (8 -> 4 -> 2), after one page down to one pair
  // (8 -> 4 -> 2 -> 1), and mid-stream after pages were emitted (8 -> 4).
  // Streamed, the later windows land in a later chunk's cursor.
  std::vector<Window> const windows{{1, 2}, {2, 3}, {3, 1}, {4, 1}};
  auto const baseline = context.spatial_owned_bytes();
  auto const execute = [&](JoinCase const& c, bool streamed, Window w) {
    stage::StageRuntimeTestHooks hooks;
    hooks.spatial_join_page_capacity = kCapacity;
    hooks.faults.pair_capacity_first = w.first;
    hooks.faults.pair_capacity_count = w.count;
    stage::set_stage_runtime_test_hooks(&hooks);
    StageProgramBuilder b;
    build_join(b, c);
    std::vector<Input> inputs{{sb::kZone, t.zone}, {sb::kTrip, t.trip}};
    auto run = ex.run(b, inputs, streamed ? &t.chunks : nullptr);
    stage::set_stage_runtime_test_hooks(nullptr);
    return Observed{std::move(run), hooks};
  };
  for (auto const& c : cases) {
    for (auto const streamed : {false, true}) {
      // A window that never fires still counts the advances.
      auto const clean = execute(c, streamed, {std::numeric_limits<std::uint64_t>::max(), 1});
      auto const name = oracle_check(c, streamed, kCapacity);
      auto const advances = clean.hooks.faults.pair_advances;
      std::fprintf(stderr, "[capacity_halving %s] %llu pair advances, %llu pages\n",
                   name.c_str(), static_cast<unsigned long long>(advances),
                   static_cast<unsigned long long>(clean.hooks.spatial_join_pages));
      // The dense case must reach every window (mid-stream retries).
      CHECK(std::string_view{c.label} != "sj_q4_within" || advances >= 4,
            "[%s] %llu pair advances", name.c_str(), static_cast<unsigned long long>(advances));
      compare_case(name + " no injection", clean.run, find_case(c.label));
      CHECK(clean.hooks.spatial_join_capacity_retries == 0, "[%s] clean retries %llu",
            name.c_str(),
            static_cast<unsigned long long>(clean.hooks.spatial_join_capacity_retries));
      for (auto const w : windows) {
        // Advances before `first` are the run's own; the window's calls are
        // consecutive retries of advance `first` (capacity stays > 1). The
        // advance count is not deterministic (page fill depends on the SDK
        // cursor's warp-aggregated slot reservation), so a window the clean
        // run reached may lie past this run's last advance: then no retry.
        if (w.first > advances) continue;
        auto const check = name + " capacity injected at advances [" +
                           std::to_string(w.first) + ", +" + std::to_string(w.count) + ")";
        auto const observed = execute(c, streamed, w);
        compare_case(check, observed.run, find_case(c.label));
        auto const& hooks = observed.hooks;
        auto const want = hooks.faults.pair_advances >= w.first ? w.count : 0;
        CHECK(hooks.spatial_join_capacity_retries == want, "[%s] %llu retries, want %llu",
              check.c_str(), static_cast<unsigned long long>(hooks.spatial_join_capacity_retries),
              static_cast<unsigned long long>(want));
        CHECK(hooks.spatial_join_pairs == clean.hooks.spatial_join_pairs,
              "[%s] %llu pairs, want %llu", check.c_str(),
              static_cast<unsigned long long>(hooks.spatial_join_pairs),
              static_cast<unsigned long long>(clean.hooks.spatial_join_pairs));
        // Every page is within the halved-or-full capacity (page counts
        // differ between runs, see above, so they are not compared).
        CHECK(hooks.spatial_join_max_page_pairs <= kCapacity, "[%s] %llu pairs in a page",
              check.c_str(), static_cast<unsigned long long>(hooks.spatial_join_max_page_pairs));
        CHECK(context.spatial_owned_bytes() == baseline, "[%s] leaked provider bytes",
              check.c_str());
      }
      // 8 -> 4 -> 2 -> 1, then CAPACITY at one pair: exhausted.
      auto const exhausted = execute(c, streamed, {1, 4});
      expect_status(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, exhausted.run, name + " capacity exhausted at one pair");
      CHECK(context.spatial_owned_bytes() == baseline, "[%s] exhaustion leaked provider bytes",
            name.c_str());
      compare_case(name + " after exhaustion", execute(c, streamed, {0, 0}).run,
                   find_case(c.label));
    }
  }
}
}


// nv-pip-intra-zone-trips: the spatial residual (dropoff in the pair's zone)
// in ON (either conjunct driving; served by the join's region index, see
// live_stage_join_residual_test.cpp), and as a FILTER over PAIRS through
// cugeo_geometry_cuda_evaluate_pairing_device; a REGION_POINT pair bag; a Point/Point
// DWithin residual and FILTER over PAIRS through
// cugeo_geometry_cuda_measure_distance_pairs_device. The per-pair calls copy no row map to
// the device.
void residuals(Executor& ex, Tables& t) {
  for (auto const zones_left : {false, true}) {
    for (auto const dropoff_first : {false, true}) {
      expect_oracle(ex, t, "sj2_intra_zone",
                    std::string{"intra-zone ON"} + (zones_left ? " zones left" : "") +
                        (dropoff_first ? " dropoff drives" : ""),
                    [&](StageProgramBuilder& b) {
                      auto const trips = all_trips(b, true);
                      auto const zones = all_zones(b);
                      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
                      auto const p = sb::spatial_predicate(b, "spatial:within", pickup_of(b, trips),
                                                           boundary_of(b, zones));
                      auto const d = sb::spatial_predicate(
                          b, "spatial:within", dropoff_of(b, trips), boundary_of(b, zones));
                      auto const on = dropoff_first ? sb::and_(b, d, p) : sb::and_(b, p, d);
                      auto const j = zones_left ? b.join(zones, trips, on, CUGEO_GEOMETRY_CUDF_JOIN_INNER)
                                                : b.join(trips, zones, on, CUGEO_GEOMETRY_CUDF_JOIN_INNER);
                      b.result(grouped_count(b, j));
                    },
                    false, [](Observed const& o, bool) {
                      CHECK(o.hooks.spatial_join_indexed_residual_rejects > 0,
                            "intra-zone: the indexed residual rejected pairs");
                    });
    }
  }
  expect_oracle(ex, t, "sj2_intra_zone", "intra-zone FILTER over PAIRS",
                [](StageProgramBuilder& b) {
                  auto const trips = all_trips(b, true);
                  auto const zones = all_zones(b);
                  auto const j = within_join(b, trips, zones);
                  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
                  auto const kept = b.filter(
                      j, sb::spatial_predicate(b, "spatial:within", dropoff_of(b, j),
                                               boundary_of(b, j)));
                  b.result(grouped_count(b, kept));
                },
                false, [](Observed const& o, bool) {
                  expect_device_maps(o, "intra-zone FILTER over PAIRS");
                });
  expect_oracle(ex, t, "sj2_intra_zone_pairs", "intra-zone region-first pairs",
                [](StageProgramBuilder& b) {
                  auto const trips = all_trips(b, true);
                  auto const zones = all_zones(b);
                  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
                  auto const on = sb::and_(
                      b,
                      sb::spatial_predicate(b, "spatial:contains", boundary_of(b, zones),
                                            pickup_of(b, trips)),
                      sb::spatial_predicate(b, "spatial:intersects", boundary_of(b, zones),
                                            dropoff_of(b, trips)));
                  b.result(project_pairs(b, b.join(zones, trips, on, CUGEO_GEOMETRY_CUDF_JOIN_INNER)));
                });
  expect_oracle(ex, t, "sj2_residual_dwithin", "Point/Point DWithin residual",
                [](StageProgramBuilder& b) {
                  auto const trips = all_trips(b, true);
                  auto const zones = all_zones(b);
                  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
                  auto const on = sb::and_(
                      b,
                      sb::spatial_predicate(b, "spatial:within", pickup_of(b, trips),
                                            boundary_of(b, zones)),
                      sb::dwithin(b, pickup_of(b, trips), dropoff_of(b, trips), radius(b, 2.0)));
                  b.result(grouped_count(b, b.join(trips, zones, on, CUGEO_GEOMETRY_CUDF_JOIN_INNER)));
                },
                false, [](Observed const& o, bool) {
                  expect_device_maps(o, "Point/Point DWithin residual");
                });
  // The same bag as the residual: an inner join filtered by its conjunct.
  expect_oracle(ex, t, "sj2_residual_dwithin", "Point/Point DWithin FILTER over PAIRS",
                [](StageProgramBuilder& b) {
                  auto const trips = all_trips(b, true);
                  auto const j = within_join(b, trips, all_zones(b));
                  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
                  auto const kept = b.filter(
                      j, sb::dwithin(b, pickup_of(b, j), dropoff_of(b, j), radius(b, 2.0)));
                  b.result(grouped_count(b, kept));
                },
                false, [](Observed const& o, bool) {
                  expect_device_maps(o, "Point/Point DWithin FILTER over PAIRS");
                });
}

// SPATIAL_JOIN(SPATIAL_JOIN(trip, zp), zd): nv-multi-od-matrix (grouped by
// both zone keys), Q11-core / nv-idiom-cross-county-count (keyless count of
// zp <> zd, as a FILTER and as a residual of the chained join). The second
// join runs inside every page of the first (nested paging), streamed too.
void chains(Executor& ex, Tables& t) {
  for (auto const zd_left : {false, true}) {
    expect_oracle(ex, t, "sj2_od_matrix", std::string{"OD matrix"} + (zd_left ? " zd left" : ""),
                  [&](StageProgramBuilder& b) {
                    auto const trips = all_trips(b, true);
                    auto const zones = all_zones(b);
                    auto const first = within_join(b, trips, zones);
                    auto const zd = destination_zones(b);
                    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
                    auto const second =
                        zd_left ? b.join(zd, first,
                                         sb::spatial_predicate(b, "spatial:contains",
                                                               b.field_in(zd, kRegionD),
                                                               dropoff_of(b, first)),
                                         CUGEO_GEOMETRY_CUDF_JOIN_INNER)
                                : b.join(first, zd,
                                         sb::spatial_predicate(b, "spatial:within",
                                                               dropoff_of(b, first),
                                                               b.field_in(zd, kRegionD)),
                                         CUGEO_GEOMETRY_CUDF_JOIN_INNER);
                    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
                    b.result(b.aggregate(
                        second, {b.field_in(second, zone::kZoneId), b.field_in(second, kZoneD)},
                        {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                        {{kOutZoneId, "zp", sb::int64(false)},
                         {kOutZoneD, "zd", sb::int64(false)},
                         {kOutCount, "n", sb::int64(false)}}));
                  },
                  false, [](Observed const& o, bool) {
                    CHECK(o.hooks.spatial_join_index_preparations == 1,
                          "OD matrix: one index of the zone geometry for both joins");
                  });
  }
  for (auto const as_residual : {false, true}) {
    expect_oracle(ex, t, "sj2_q11_core",
                  std::string{"Q11-core "} + (as_residual ? "residual" : "FILTER"),
                  [&](StageProgramBuilder& b) {
                    auto const trips = all_trips(b, true);
                    auto const zones = all_zones(b);
                    auto const first = within_join(b, trips, zones);
                    auto const zd = destination_zones(b);
                    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
                    auto const within = sb::spatial_predicate(
                        b, "spatial:within", dropoff_of(b, first), b.field_in(zd, kRegionD));
                    auto const differ = [&](std::uint64_t left, std::uint64_t right) {
                      return sb::not_(b, sb::compare(b, "core:equal", "int64",
                                                     {b.field_in(left, zone::kZoneId),
                                                      b.field_in(right, kZoneD)}));
                    };
                    std::uint64_t counted{};
                    if (as_residual) {
                      // The value conjunct first: the spatial one still drives.
                      counted = b.join(first, zd, sb::and_(b, differ(first, zd), within),
                                       CUGEO_GEOMETRY_CUDF_JOIN_INNER);
                    } else {
                      auto const second = b.join(first, zd, within, CUGEO_GEOMETRY_CUDF_JOIN_INNER);
                      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
                      counted = b.filter(second, differ(second, second));
                    }
                    b.result(keyless_count(b, counted));
                  });
  }
}

// Region-side prefilters: an attribute FILTER on the resident region Read
// (q6-x-subtype-filter's shape) feeds cugeo_geometry_cuda_index_prepare_selected; the
// literal-polygon Intersects (Q6) runs cugeo_geometry_cuda_filter_literal_region_intersects
// in either operand order, also as a residual in ON; any other topology
// predicate against a constant region pairs through a region-pair cursor.
void region_prefilters(Executor& ex, Tables& t) {
  auto const join_filtered = [](StageProgramBuilder& b, std::uint64_t zones) {
    auto const trips = all_trips(b);
    b.result(grouped_count(b, within_join(b, trips, zones)));
  };
  expect_oracle(ex, t, "sj2_name_filter", "zone name filter", [&](StageProgramBuilder& b) {
    auto const zones = all_zones(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const kept = b.filter(
        zones, sb::compare(b, "core:in_list", "text_binary",
                           {b.field_in(zones, zone::kName), b.literal_text("dup"),
                            b.literal_text("hole")}));
    join_filtered(b, kept);
  }, false, [](Observed const& o, bool) {
    CHECK(o.hooks.spatial_join_index_preparations == 1, "name filter: one selected index");
  });
  for (auto const literal_first : {false, true}) {
    for (auto const q3 : {false, true}) {
      expect_oracle(ex, t, q3 ? "sj2_literal_q3" : "sj2_literal_prefilter",
                    std::string{"literal Intersects prefilter"} +
                        (literal_first ? " literal first" : "") + (q3 ? " q3" : ""),
                    [&](StageProgramBuilder& b) {
                      auto const zones = all_zones(b);
                      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
                      auto const literal = b.literal_geometry(q3 ? kQ3Literal : kSj2Literal);
                      auto const g = boundary_of(b, zones);
                      auto const kept = b.filter(
                          zones, literal_first
                                     ? sb::spatial_predicate(b, "spatial:intersects", literal, g)
                                     : sb::spatial_predicate(b, "spatial:intersects", g, literal));
                      join_filtered(b, kept);
                    });
    }
  }
  expect_oracle(ex, t, "sj2_literal_prefilter", "literal Intersects residual in ON",
                [](StageProgramBuilder& b) {
                  auto const trips = all_trips(b);
                  auto const zones = all_zones(b);
                  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
                  auto const on = sb::and_(
                      b,
                      sb::spatial_predicate(b, "spatial:intersects",
                                            b.literal_geometry(kSj2Literal),
                                            boundary_of(b, zones)),
                      sb::spatial_predicate(b, "spatial:within", pickup_of(b, trips),
                                            boundary_of(b, zones)));
                  b.result(grouped_count(b, b.join(trips, zones, on, CUGEO_GEOMETRY_CUDF_JOIN_INNER)));
                });
  // Any other topology predicate against a constant region pairs the rows
  // with it through a region-pair cursor.
  for (auto const* predicate : {"spatial:within", "spatial:covered_by"}) {
    expect_oracle(ex, t, "sj2_big_covered_by", std::string{"constant region "} + predicate,
                  [&](StageProgramBuilder& b) {
                    auto const zones = all_zones(b);
                    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
                    auto const kept = b.filter(
                        zones, sb::spatial_predicate(
                                   b, predicate, boundary_of(b, zones),
                                   b.literal_geometry(
                                       "POLYGON ((-1 -1, 11 -1, 11 11, -1 11, -1 -1))")));
                    join_filtered(b, kept);
                  });
  }
  expect_oracle(ex, t, "sj2_hole_touches", "constant region touches",
                [&](StageProgramBuilder& b) {
                  auto const zones = all_zones(b);
                  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
                  auto const kept = b.filter(
                      zones, sb::spatial_predicate(
                                 b, "spatial:touches",
                                 b.literal_geometry("POLYGON ((4 4, 6 4, 6 6, 4 6, 4 4))"),
                                 boundary_of(b, zones)));
                  join_filtered(b, kept);
                });
}

// LIMIT over PAIRS stops pulling pages once the LIMIT holds its rows (and
// skips later chunks), without changing the result: LIMIT n returns n pairs
// of the full pair bag. A second, non-LIMIT consumer keeps every page.
void limit_early_stop(Executor& ex, Tables& t) {
  JoinCase const within{"within", {"spatial:within", false, std::nullopt}, false};
  auto const bag = expected_pairs(within);
  for (auto const streamed : {false, true}) {
    for (auto const capacity : {std::uint64_t{1}, std::uint64_t{2}}) {
      auto const observed = run_built(ex, t, streamed, capacity, [](StageProgramBuilder& b) {
        auto const joined = within_join(b, all_trips(b), all_zones(b));
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        b.result(project_pairs(b, b.limit(joined, 3)));
      });
      auto const check = std::string{"LIMIT 3 early stop"} + (streamed ? " streamed" : "") +
                         " capacity " + std::to_string(capacity);
      CHECK(observed.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] status %d %s", check.c_str(),
            observed.run.status, observed.run.message.c_str());
      auto const pairs = native_pairs(observed.run);
      CHECK(pairs.size() == 3, "[%s] %zu pairs", check.c_str(), pairs.size());
      for (auto const& pair : pairs) {
        CHECK(std::find(bag.begin(), bag.end(), pair) != bag.end(), "[%s] pair outside the bag",
              check.c_str());
      }
      auto const& hooks = observed.hooks;
      CHECK(hooks.spatial_join_early_stops == 1 && hooks.spatial_join_runs == 1 &&
                hooks.spatial_join_pages <= (3 + capacity - 1) / capacity,
            "[%s] early stop: stops %llu runs %llu pages %llu", check.c_str(),
            static_cast<unsigned long long>(hooks.spatial_join_early_stops),
            static_cast<unsigned long long>(hooks.spatial_join_runs),
            static_cast<unsigned long long>(hooks.spatial_join_pages));
      ++g_checks;
    }
  }
  // Two consumers (LIMIT and a grouped count): every page is read.
  for (auto const streamed : {false, true}) {
    auto const observed = run_built(ex, t, streamed, 2, [](StageProgramBuilder& b) {
      auto const joined = within_join(b, all_trips(b), all_zones(b));
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const few = b.limit(joined, 1);
      auto const counts = grouped_count(b, joined);
      auto const total = keyless_count(b, few, kOutTotal);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      b.result(b.constant_join(counts, total));
    });
    CHECK(observed.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && observed.hooks.spatial_join_early_stops == 0 &&
              observed.hooks.spatial_join_pairs == bag.size(),
          "LIMIT beside a grouped count: status %d, stops %llu, pairs %llu",
          observed.run.status,
          static_cast<unsigned long long>(observed.hooks.spatial_join_early_stops),
          static_cast<unsigned long long>(observed.hooks.spatial_join_pairs));
    ++g_checks;
  }
}

// Rule 31 in-process fault injection over the part-2 paths: every spatial
// call of a chained join, a per-pair residual, a repeated-region chain, the
// literal prefilter and carried TOP_K geometry fails once in turn; each is
// CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, leaks no provider bytes, and the next run is exact.
// `oracles`: the shapes to inject (by oracle case), or every other shape
// when `others`; `calls`: the share of each shape's calls to inject.
void part2_faults(Executor& ex, Tables& t, Context const& context,
                  std::vector<std::string> const& oracles, bool others,
                  FaultCalls calls = {}) {
  struct Shape final {
    char const* oracle;
    bool streamed;
    Program build;
  };
  auto const od = [](StageProgramBuilder& b) {
    auto const first = within_join(b, all_trips(b, true), all_zones(b));
    auto const zd = destination_zones(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const second = b.join(first, zd,
                               sb::spatial_predicate(b, "spatial:within", dropoff_of(b, first),
                                                     b.field_in(zd, kRegionD)),
                               CUGEO_GEOMETRY_CUDF_JOIN_INNER);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    b.result(b.aggregate(second, {b.field_in(second, zone::kZoneId), b.field_in(second, kZoneD)},
                         {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                         {{kOutZoneId, "zp", sb::int64(false)},
                          {kOutZoneD, "zd", sb::int64(false)},
                          {kOutCount, "n", sb::int64(false)}}));
  };
  auto const intra = [](StageProgramBuilder& b) {
    auto const trips = all_trips(b, true);
    auto const zones = all_zones(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const on = sb::and_(
        b, sb::spatial_predicate(b, "spatial:within", pickup_of(b, trips), boundary_of(b, zones)),
        sb::spatial_predicate(b, "spatial:within", dropoff_of(b, trips), boundary_of(b, zones)));
    b.result(grouped_count(b, b.join(trips, zones, on, CUGEO_GEOMETRY_CUDF_JOIN_INNER)));
  };
  auto const region_chain = [](StageProgramBuilder& b) {
    auto const zones = all_zones(b);
    auto const trips = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kPickupWkb}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const first = b.join(zones, trips,
                              sb::spatial_predicate(b, "spatial:within", pickup_of(b, trips),
                                                    boundary_of(b, zones)),
                              CUGEO_GEOMETRY_CUDF_JOIN_INNER);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const sorted = b.sort(first, {{b.field_in(first, trip::kId), true, false}});
    auto const again = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kPickupWkb}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const g = pickup_of(b, again);
    auto const other = b.project(again, {g}, {{42, "pickup2", b.occurrence_type(g)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const second = b.join(sorted, other,
                               sb::spatial_predicate(b, "spatial:intersects",
                                                     b.field_in(other, 42),
                                                     boundary_of(b, sorted)),
                               CUGEO_GEOMETRY_CUDF_JOIN_INNER);
    b.result(keyless_count(b, second));
  };
  auto const literal = [](StageProgramBuilder& b) {
    auto const zones = all_zones(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const kept = b.filter(zones, sb::spatial_predicate(b, "spatial:intersects",
                                                            b.literal_geometry(kSj2Literal),
                                                            boundary_of(b, zones)));
    b.result(grouped_count(b, within_join(b, all_trips(b), kept)));
  };
  auto const topk = [](StageProgramBuilder& b) {
    auto const trips = all_trips(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
    auto const kept = b.top_k(trips, {{b.field_in(trips, trip::kTip), true, false}}, 12);
    b.result(grouped_count(b, within_join(b, kept, all_zones(b))));
  };
  std::vector<Shape> const shapes{
      {"sj2_od_matrix", false, od},          {"sj2_od_matrix", true, od},
      {"sj2_intra_zone", false, intra},      {"sj2_intra_zone", true, intra},
      {"sj2_chain_region", false, region_chain}, {"sj2_literal_prefilter", true, literal},
      {"sj2_topk_join", true, topk}};
  auto const baseline = context.spatial_owned_bytes();
  for (auto const& shape : shapes) {
    auto const listed =
        std::find(oracles.begin(), oracles.end(), shape.oracle) != oracles.end();
    if (listed == others) continue;
    auto const name = std::string{"faults "} + shape.oracle + (shape.streamed ? " streamed" : "");
    auto const& expected = find_case(shape.oracle);
    inject_every_spatial_call(
        name, 6,
        [&](std::uint64_t n) {
          auto observed = run_built(ex, t, shape.streamed, 3, shape.build, n);
          return FaultRun{std::move(observed.run), observed.hooks.faults.spatial_calls};
        },
        [&](std::string const& check, Run const& run) { compare_case(check, run, expected); },
        [&] {
          return static_cast<std::int64_t>(context.spatial_owned_bytes() - baseline);
        },
        calls);
  }
  CHECK(context.spatial_owned_bytes() == baseline, "part-2 fault injection: final baseline");
}

namespace {


namespace pt = pair_tables;

enum class Side : std::uint8_t {
  kPickups,   // pp_trip pickups; the selected rows are pp_trip's
  kPolygon,   // pp_trip pickups; the selected rows are pp_bldg's
  kLine,      // pp_bldg_mixed geom; the selected rows are pp_bldg_mixed's
  kConstant,  // POINT (0 0) projected over pp_trip and kept by LIMIT 1, a
              // constant operand; the selected rows are pp_bldg's
};

enum class Selection : std::uint8_t { kImported, kFiltered };

struct EmptySideCase final {
  char const* oracle;
  Side side;
  std::vector<std::int64_t> keys;  // the selected rows
  double radius;
  Selection selection{Selection::kImported};
  // The rows imported for a FILTER to select from; empty: every row.
  std::vector<std::int64_t> imported{};
};

// Row positions of `ids` (n rows) whose id is one of `keys`, in table order.
std::vector<std::size_t> rows_with(std::optional<std::int64_t> const* ids, std::size_t n,
                                   std::vector<std::int64_t> const& keys) {
  std::vector<std::size_t> out;
  for (std::size_t row = 0; row < n; ++row) {
    if (ids[row].has_value() && std::find(keys.begin(), keys.end(), *ids[row]) != keys.end()) {
      out.push_back(row);
    }
  }
  return out;
}

std::vector<std::size_t> all_rows(std::size_t n) {
  std::vector<std::size_t> out(n);
  for (std::size_t row = 0; row < n; ++row) out[row] = row;
  return out;
}

// Every row position of an n-row table, the first one whose geometry is NULL
// first: a stream whose first chunk is that row holds no non-NULL row.
std::vector<std::size_t> null_row_first(char const* const* geometry, std::size_t n) {
  std::vector<std::size_t> out;
  for (std::size_t row = 0; row < n; ++row) {
    if (geometry[row] == nullptr && out.empty()) out.push_back(row);
  }
  CHECK(!out.empty(), "a NULL geometry row");
  for (std::size_t row = 0; row < n; ++row) {
    if (row != out.front()) out.push_back(row);
  }
  return out;
}

template <typename T>
std::vector<T> at_rows(T const* values, std::vector<std::size_t> const& rows, std::size_t begin,
                       std::size_t end) {
  std::vector<T> out;
  for (auto i = begin; i < end; ++i) out.push_back(values[rows[i]]);
  return out;
}

cugeo_geometry_cudf_table* import_trip_at(Context const& context, std::vector<std::size_t> const& rows,
                            std::size_t begin, std::size_t end) {
  auto const& t = pt::kPpTrip;
  TableImport table(context, end - begin);
  table.fixed<std::int64_t>(pt::kTripId, "id", sb::int64(false), at_rows(t.id, rows, begin, end));
  table.fixed<std::int64_t>(pt::kTripDist, "dist", sb::decimal(15, 5, true),
                            at_rows(t.dist, rows, begin, end));
  table.geometry(pt::kTripPickup, "pickup", true,
                 decode_wkb(context, at_rows(t.pickup, rows, begin, end), CUGEO_GEOMETRY_CUDA_POINT));
  table.geometry(pt::kTripDropoff, "dropoff", true,
                 decode_wkb(context, at_rows(t.dropoff, rows, begin, end), CUGEO_GEOMETRY_CUDA_POINT));
  return table.import(t.input, t.domain);
}

// The declared families lay out a chunk of only NULL rows in the region
// layout, as a file source's schema does, so it is not taken for Points.
cugeo_geometry_cudf_table* import_bldg_at(Context const& context, pt::BldgRows const& t,
                            std::vector<std::size_t> const& rows, std::size_t begin,
                            std::size_t end, std::uint32_t declared_families) {
  TableImport table(context, end - begin);
  table.fixed<std::int64_t>(pt::kBldgId, "id", sb::int64(true), at_rows(t.id, rows, begin, end));
  table.geometry(pt::kBldgGeom, "geom", true,
                 decode_wkb(context, at_rows(t.geom, rows, begin, end), CUGEO_GEOMETRY_CUDA_ANY, 0, nullptr,
                            declared_families));
  return table.import(t.input, t.domain);
}

constexpr std::uint32_t kEmptySideB = 1480;
constexpr std::uint32_t kEmptySideN = 1481;
constexpr std::uint32_t kConstantPoint = 1482;
constexpr std::uint32_t kRegionAndLine =
    sb::kRegionFamilies | static_cast<std::uint32_t>(CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING);
constexpr std::uint32_t kDecodedRegions = CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON;
constexpr std::uint32_t kDecodedRegionsAndLines = kDecodedRegions | CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING;

// FILTER id IN (keys) over `relation`.
std::uint64_t keep_keys(StageProgramBuilder& b, std::uint64_t relation, std::uint32_t id,
                        std::vector<std::int64_t> const& keys) {
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  std::vector<std::uint64_t> args{b.field_in(relation, id)};
  for (auto const key : keys) {
    args.push_back(b.literal(sb::int64(false), true, sb::signed_bits(key)));
  }
  return b.filter(relation, sb::compare(b, "core:in_list", "int64", args));
}

void empty_side_program(StageProgramBuilder& b, EmptySideCase const& c) {
  auto const filtered = c.selection == Selection::kFiltered;
  auto side = c.side == Side::kLine ? pt::bldg_read(b, pt::kPpBldgMixed, true)
                                    : pt::trip_read(b, pt::kPpTrip);
  if (c.side == Side::kConstant) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const point = b.literal_geometry("POINT (0 0)");
    side = b.project(side, {point}, {{kConstantPoint, "p", b.occurrence_type(point)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    side = b.limit(side, 1);
  } else if (filtered && c.side == Side::kPickups) {
    side = keep_keys(b, side, pt::kTripId, c.keys);
  } else if (filtered && c.side == Side::kLine) {
    side = keep_keys(b, side, pt::kBldgOtherId, c.keys);
  }
  auto bldg = pt::bldg_read(b, pt::kPpBldg);
  if (filtered && c.side == Side::kPolygon) {
    bldg = keep_keys(b, bldg, pt::kBldgId, c.keys);
  }
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  auto const operand =
      c.side == Side::kConstant ? b.field_in(side, kConstantPoint)
      : c.side == Side::kLine
          ? sb::geom_from_wkb(b, b.field_in(side, pt::kBldgOtherGeom), kRegionAndLine)
          : sb::geom_from_wkb(b, b.field_in(side, pt::kTripPickup), sb::kPointFamily);
  auto const geom = sb::geom_from_wkb(b, b.field_in(bldg, pt::kBldgGeom), sb::kRegionFamilies);
  auto const joined =
      b.join(side, bldg, sb::dwithin(b, operand, geom, radius(b, c.radius)), CUGEO_GEOMETRY_CUDF_JOIN_INNER);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
  b.result(b.aggregate(joined, {b.field_in(joined, pt::kBldgId)},
                       {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                       {{kEmptySideB, "b_id", sb::int64(true)},
                        {kEmptySideN, "n", sb::int64(false)}}));
}

// The selected side and the other one: whole, and as the streams of the
// three run forms.
struct EmptySideTables final {
  char const* selected_input;
  char const* other_input;
  pt::Chunked selected;  // one row per chunk
  pt::Chunked other;     // its NULL-geometry row, then the rest
};

void empty_side_tables(EmptySideTables& out, Context const& context, EmptySideCase const& c) {
  auto const& trip = pt::kPpTrip;
  auto const& bldg = pt::kPpBldg;
  auto const& mixed = pt::kPpBldgMixed;
  auto const filtered = c.selection == Selection::kFiltered;
  auto const trip_import = [](std::vector<std::size_t> rows) {
    return [rows = std::move(rows)](Context const& ctx, std::size_t begin, std::size_t end) {
      return import_trip_at(ctx, rows, begin, end);
    };
  };
  auto const bldg_import = [](pt::BldgRows const& t, std::vector<std::size_t> rows,
                              std::uint32_t declared) {
    return [&t, rows = std::move(rows), declared](Context const& ctx, std::size_t begin,
                                                  std::size_t end) {
      return import_bldg_at(ctx, t, rows, begin, end, declared);
    };
  };
  auto const selected_rows = [&](std::optional<std::int64_t> const* ids, std::size_t n) {
    if (!filtered) return rows_with(ids, n, c.keys);
    return c.imported.empty() ? all_rows(n) : rows_with(ids, n, c.imported);
  };
  auto const selected_chunks = [&](char const* input, std::size_t rows, auto import) {
    pt::chunk(out.selected, context, input, rows, {}, import);
  };
  auto const other_chunks = [&](char const* input, std::size_t rows, auto import) {
    pt::chunk(out.other, context, input, rows, {0, 1, rows}, import);
  };
  std::size_t selected = 0;
  switch (c.side) {
    case Side::kPickups: {
      auto rows = selected_rows(trip.id, trip.rows);
      selected = rows.size();
      out.selected_input = trip.input;
      out.other_input = bldg.input;
      selected_chunks(trip.input, selected, trip_import(std::move(rows)));
      other_chunks(bldg.input, bldg.rows,
                   bldg_import(bldg, null_row_first(bldg.geom, bldg.rows), kDecodedRegions));
      break;
    }
    case Side::kPolygon:
    case Side::kConstant: {
      auto rows = selected_rows(bldg.id, bldg.rows);
      selected = rows.size();
      out.selected_input = bldg.input;
      out.other_input = trip.input;
      selected_chunks(bldg.input, selected, bldg_import(bldg, std::move(rows), kDecodedRegions));
      other_chunks(trip.input, trip.rows, trip_import(null_row_first(trip.pickup, trip.rows)));
      break;
    }
    case Side::kLine: {
      auto rows = selected_rows(mixed.id, mixed.rows);
      selected = rows.size();
      out.selected_input = mixed.input;
      out.other_input = bldg.input;
      selected_chunks(mixed.input, selected,
                      bldg_import(mixed, std::move(rows), kDecodedRegionsAndLines));
      other_chunks(bldg.input, bldg.rows,
                   bldg_import(bldg, null_row_first(bldg.geom, bldg.rows), kDecodedRegions));
      break;
    }
  }
  auto const want = !filtered ? c.keys.size() : !c.imported.empty() ? c.imported.size() : selected;
  CHECK(selected == want, "%s: %zu selected rows", c.oracle, selected);
}

char const* selection_name(Selection selection) {
  return selection == Selection::kFiltered ? " filtered" : " imported";
}

// Each case resident, with the selected side streamed one row per chunk, and
// with the other side streamed from a first chunk of one NULL operand row.
// Where the selected rows are imported alone, that first run finds no
// non-NULL row on the other side and leaves the join deciding no pair: the
// radius check falls to the next run's decided return. A constant other
// side holds its value in that first run, so the check is made there. A
// FILTER selection over every row of a table decides the strategy from its
// geometry, so a region-pair run whose streamed EMPTY side holds no row in
// its frame returns before the cursor; forms that would stream a decided
// Point x region join's region side are left out.
void empty_operand_sides(Executor& ex, Context const& context) {
  std::vector<EmptySideCase> const cases{
      {"pp_dwithin_negative_emptyonly", Side::kPickups, {27, 1}, -1.0},
      {"pp_dwithin_zero_emptyonly", Side::kPickups, {27, 1}, 0.0},
      {"pp_dwithin_negative_nullonly", Side::kPickups, {31, 3}, -1.0},
      {"pp_dwithin_negative_empty_polygon", Side::kPolygon, {12}, -1.0},
      {"pp_dwithin_zero_empty_polygon", Side::kPolygon, {12}, 0.0},
      {"pp_dwithin_negative_empty_line", Side::kLine, {13}, -1.0},
      {"pp_dwithin_zero_empty_line", Side::kLine, {13}, 0.0},
      {"pp_dwithin_negative_emptyonly", Side::kPickups, {27, 1}, -1.0, Selection::kFiltered},
      {"pp_dwithin_zero_emptyonly", Side::kPickups, {27, 1}, 0.0, Selection::kFiltered},
      {"pp_dwithin_negative_nullonly", Side::kPickups, {31, 3}, -1.0, Selection::kFiltered},
      {"pp_dwithin_negative_empty_polygon", Side::kPolygon, {12}, -1.0, Selection::kFiltered},
      {"pp_dwithin_zero_empty_polygon", Side::kPolygon, {12}, 0.0, Selection::kFiltered},
      {"pp_dwithin_negative_empty_line", Side::kLine, {13}, -1.0, Selection::kFiltered},
      {"pp_dwithin_zero_empty_line", Side::kLine, {13}, 0.0, Selection::kFiltered},
      // A geometry of one NULL and one EMPTY Polygon, filtered to the NULL
      // row: its frame holds no non-NULL row though its geometry does.
      {"pp_dwithin_negative_null_polygon", Side::kPolygon, {11}, -1.0, Selection::kFiltered,
       {11, 12}},
      // Only the NULL LineString row of pp_bldg_mixed: a region-pair join
      // whose run holds no non-NULL row on that side, as the probe
      // (resident, selected side streamed) and as the index (other side
      // streamed).
      {"pp_dwithin_negative_null_line", Side::kLine, {12}, -1.0},
      {"pp_dwithin_negative_null_line", Side::kLine, {12}, -1.0, Selection::kFiltered},
      {"pp_dwithin_negative_constant_point", Side::kConstant, {12}, -1.0},
      {"pp_dwithin_zero_constant_point", Side::kConstant, {12}, 0.0},
  };
  enum class Form : std::uint8_t { kResident, kSelectedStreamed, kOtherStreamed };
  for (auto const& c : cases) {
    EmptySideTables tables;
    empty_side_tables(tables, context, c);
    auto const& expected = find_case(c.oracle);
    for (auto const form : {Form::kResident, Form::kSelectedStreamed, Form::kOtherStreamed}) {
      // A decided Point x region join keeps its region side resident.
      auto const streams_region =
          (form == Form::kSelectedStreamed && c.side == Side::kPolygon) ||
          (form == Form::kOtherStreamed && c.side == Side::kPickups);
      if (c.selection == Selection::kFiltered && streams_region) continue;
      StageProgramBuilder b;
      empty_side_program(b, c);
      std::vector<Input> inputs{{tables.selected_input, tables.selected.whole},
                                {tables.other_input, tables.other.whole}};
      Chunks* chunks = form == Form::kSelectedStreamed ? &tables.selected.chunks
                       : form == Form::kOtherStreamed  ? &tables.other.chunks
                                                       : nullptr;
      auto const run = ex.run(b, inputs, chunks);
      if (chunks != nullptr) chunks->next = 1;
      auto const check = std::string{c.oracle} + selection_name(c.selection) +
                         (form == Form::kResident           ? " resident"
                          : form == Form::kSelectedStreamed ? " selected side streamed"
                                                            : " other side streamed");
      compare_or_status(check, run, expected);
      ++g_checks;
    }
  }
}

// ST_DWithin value errors raised as PostgreSQL raises them, over the pp_*
// tables (oracle_pair_cases.py): one side's rows, imported alone with their
// SRID, joined with another table's. Each side is read as a geometry field of
// its imported families and SRID.
enum class Table : std::uint8_t { kTrip, kBldg, kBldgMixed, kBldgPoints, kEmptySrid, kKnnSrid };
// The first operand as a constant: the Point literal `POINT (0 0)` or a NULL
// geometry literal, projected over the first side beside the id 5 and kept
// to one row by LIMIT 1; or the first side's first row, kept by LIMIT 1,
// carried through a CONSTANT_JOIN with pp_trip and kept to one row by a
// second LIMIT 1 (its geometry storage holds every first-side row); or the
// Point literal projected without the LIMIT, a per-row operand reading no
// join input, which admission refuses.
enum class Constant : std::uint8_t { kNone, kPoint, kNull, kCarried, kPointPerRow };
constexpr std::int64_t kConstantId = 5;

struct ValueSide final {
  Table table;
  std::vector<std::int64_t> keys;  // the imported rows; empty: every row
  std::int32_t srid{};
};

// The join's two inputs as a residual reads them: the relation, id field and
// geometry field of the first (0) and second (1) side.
struct JoinSides final {
  std::uint64_t relation[2];
  std::uint32_t id[2];
  std::uint32_t geom[2];
};
// A conjunct of the ON condition beside the join predicate.
using Residual = std::function<std::uint64_t(StageProgramBuilder&, JoinSides const&)>;

struct ValueErrorCase final {
  char const* oracle{};
  ValueSide first;   // the join's left input, read by SQL operand 0
  ValueSide second;  // the right input, read by SQL operand 1
  std::optional<double> radius{};  // nullopt: NULL
  bool group_first{};              // the grouping key is the first side's id
  std::vector<Residual> after{};  // the conjuncts written after the predicate
  int join{CUGEO_GEOMETRY_CUDF_JOIN_INNER};
  // The topology predicate the join is ON (`radius` unused); nullptr:
  // ST_DWithin.
  char const* predicate{};
  Constant constant{};
  // The second side's rows a FILTER before the join keeps, by id; empty: no
  // FILTER.
  std::vector<std::int64_t> filter{};
  // A capability gap instead of the reference's answer (`oracle` is then a
  // label): CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, refusal class MissingCapability
  // (contracts/status-classes.toml), with no diagnostic reason, raised at
  // admission or by a SPATIAL_JOIN run.
  enum class Refusal : std::uint8_t { kNone, kAdmission, kRun } refusal{};
  // The predicate reads the second side's geometry as SQL operand 0 and the
  // first side's as operand 1.
  bool swapped{};
  // The root: LIMIT n over the pairs' first and second side ids (the first
  // side's only for a SEMI or ANTI join); nullopt: the count per group.
  std::optional<std::uint64_t> limit{};
  // The second side, the nonempty region side of a Point x region join that
  // no residual ordered before the predicate answers, is never streamed: the
  // stream contract refuses it.
  bool resident_second{};
  // Instead of the predicate join (`radius`, `predicate`, `after` and `join`
  // unused), a KNN_JOIN of each first-side row's `k` nearest second-side
  // rows under the null contract `nulls`, whose root is LIMIT `limit` over
  // the first side's id and the pair's ST_Distance.
  struct Knn final {
    std::uint64_t k{};
    std::uint32_t nulls{};
  };
  std::optional<Knn> knn{};
};

// x.id < y.id, x and y naming the first (0) or second (1) side.
Residual less_id(int x, int y) {
  return [=](StageProgramBuilder& b, JoinSides const& s) {
    return sb::compare(b, "core:less_than", "int64",
                       {b.field_in(s.relation[x], s.id[x]), b.field_in(s.relation[y], s.id[y])});
  };
}

pt::BldgRows const& bldg_rows(Table table) {
  switch (table) {
    case Table::kBldgMixed: return pt::kPpBldgMixed;
    case Table::kBldgPoints: return pt::kPpBldgPoints;
    case Table::kEmptySrid: return pt::kPpEmptySrid;
    case Table::kKnnSrid: return pt::kPpKnnSrid;
    default: return pt::kPpBldg;
  }
}

// The side's input id and domain, its rows' ids and WKB.
struct SideRows final {
  char const* input;
  char const* domain;
  std::size_t rows;
  std::optional<std::int64_t> const* id;
  char const* const* geom;
};

SideRows side_rows(Table table) {
  if (table == Table::kTrip) {
    auto const& t = pt::kPpTrip;
    return {t.input, t.domain, t.rows, t.id, t.pickup};
  }
  auto const& t = bldg_rows(table);
  return {t.input, t.domain, t.rows, t.id, t.geom};
}

// The id and geometry field ids of a side; the first side of two pp_bldg-
// shaped tables reads them under the other ids.
std::pair<std::uint32_t, std::uint32_t> side_fields(ValueErrorCase const& c, bool first) {
  auto const& side = first ? c.first : c.second;
  if (side.table == Table::kTrip) return {pt::kTripId, pt::kTripPickup};
  auto const other = first && c.second.table != Table::kTrip;
  return other ? std::pair{pt::kBldgOtherId, pt::kBldgOtherGeom}
               : std::pair{pt::kBldgId, pt::kBldgGeom};
}

// Imports the side's `rows[begin, end)`; `declared` (CUGEO_GEOMETRY_CUDA_FAMILY_* bits, 0
// for the table's default) is the family mask of a chunk with no present row.
// Stores the geometry's family mask, which its Read's type declares.
cugeo_geometry_cudf_table* import_side(Context const& context, ValueSide const& side,
                         std::vector<std::size_t> const& rows, std::size_t begin,
                         std::size_t end, std::uint32_t declared, std::uint32_t* families) {
  auto const t = side_rows(side.table);
  auto const trip = side.table == Table::kTrip;
  auto const points = trip || side.table == Table::kBldgPoints;
  if (declared == 0 && !points) {
    declared = side.table == Table::kBldg || side.table == Table::kKnnSrid
                   ? kDecodedRegions
                   : kDecodedRegionsAndLines;
  }
  TableImport table(context, end - begin);
  table.fixed<std::int64_t>(trip ? pt::kTripId : pt::kBldgId, "id", sb::int64(!trip),
                            at_rows(t.id, rows, begin, end));
  auto decoded = decode_wkb(context, at_rows(t.geom, rows, begin, end),
                            points ? CUGEO_GEOMETRY_CUDA_POINT : CUGEO_GEOMETRY_CUDA_ANY, side.srid, nullptr, declared);
  *families = decoded.info.family_mask;
  table.geometry(trip ? pt::kTripPickup : pt::kBldgGeom, trip ? "pickup" : "geom", true,
                 decoded, side.srid);
  return table.import(t.input, t.domain);
}

// Reads one side as a geometry field of `families` and the side's SRID.
std::uint64_t side_read(StageProgramBuilder& b, ValueErrorCase const& c, bool first,
                        std::uint32_t families) {
  auto const& side = first ? c.first : c.second;
  auto const t = side_rows(side.table);
  auto const trip = side.table == Table::kTrip;
  auto const [id, geom] = side_fields(c, first);
  auto const type = sb::geometry(families, true, true, side.srid);
  if (id == pt::kBldgOtherId) {
    return b.read(t.input, t.domain,
                  {{id, "id", sb::int64(true), pt::kBldgId},
                   {geom, "geom", type, pt::kBldgGeom}});
  }
  return b.read(t.input, t.domain,
                {{id, "id", sb::int64(!trip)}, {geom, trip ? "pickup" : "geom", type}});
}

void value_error_program(StageProgramBuilder& b, ValueErrorCase const& c,
                         std::uint32_t const (&families)[2]) {
  auto const carried = c.constant == Constant::kCarried;
  auto const trips = carried ? pt::trip_read(b, pt::kPpTrip) : 0;
  auto first = side_read(b, c, true, families[0]);
  auto second = side_read(b, c, false, families[1]);
  auto const [first_id, first_geom] = side_fields(c, true);
  auto const [second_id, second_geom] = side_fields(c, false);
  if (!c.filter.empty()) second = keep_keys(b, second, second_id, c.filter);
  if (carried) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    first = b.limit(first, 1);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    first = b.constant_join(trips, first);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    first = b.limit(first, 1);
  } else if (c.constant != Constant::kNone) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const value = c.constant != Constant::kNull
                           ? b.literal_geometry("POINT (0 0)")
                           : b.literal(sb::geometry(sb::kPointFamily, true), false, 0);
    auto const id = b.literal(sb::int64(false), true, sb::signed_bits(kConstantId));
    first = b.project(first, {value, id},
                      {{first_geom, "p", b.occurrence_type(value)},
                       {first_id, "cid", sb::int64(false)}});
    if (c.constant != Constant::kPointPerRow) {
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      first = b.limit(first, 1);
    }
  }
  if (c.knn.has_value()) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const pairs = b.knn_join(first, second, b.field_in(first, first_geom),
                                  b.field_in(second, second_geom), c.knn->k, c.knn->nulls);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const id = b.field_in(pairs, first_id);
    auto const distance =
        sb::distance(b, b.field_in(pairs, first_geom), b.field_in(pairs, second_geom));
    auto const rows = b.project(pairs, {id, distance},
                                {{kEmptySideB, "id", b.occurrence_type(id)},
                                 {kEmptySideN, "d", b.occurrence_type(distance)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.limit(rows, c.limit.value()));
    return;
  }
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  JoinSides const sides{{first, second}, {first_id, second_id}, {first_geom, second_geom}};
  std::optional<std::uint64_t> condition;
  auto const conjunct = [&](std::uint64_t value) {
    condition = condition ? sb::and_(b, *condition, value) : value;
  };
  auto const operands = [&] {
    auto const a = b.field_in(first, first_geom);
    auto const g = b.field_in(second, second_geom);
    return c.swapped ? std::pair{g, a} : std::pair{a, g};
  };
  if (c.predicate != nullptr) {
    auto const [a, g] = operands();
    conjunct(sb::spatial_predicate(b, c.predicate, a, g));
  } else {
    auto const radius = b.literal(sb::float64(!c.radius.has_value()), c.radius.has_value(),
                                  sb::float_bits(c.radius.value_or(0.0)));
    auto const [a, g] = operands();
    conjunct(sb::dwithin(b, a, g, radius));
  }
  for (auto const& residual : c.after) conjunct(residual(b, sides));
  auto const joined = b.join(first, second, *condition, c.join);
  if (c.limit.has_value()) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    std::vector<std::uint64_t> items{b.field_in(joined, first_id)};
    std::vector<sb::FieldSpec> outputs{{kEmptySideB, "id", b.occurrence_type(items[0])}};
    if (c.join != CUGEO_GEOMETRY_CUDF_JOIN_SEMI && c.join != CUGEO_GEOMETRY_CUDF_JOIN_ANTI) {
      items.push_back(b.field_in(joined, second_id));
      outputs.push_back({kEmptySideN, "other", b.occurrence_type(items[1])});
    }
    auto const pairs = b.project(joined, items, outputs);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.limit(pairs, *c.limit));
    return;
  }
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
  auto const key = c.group_first ? first_id : second_id;
  b.result(b.aggregate(joined, {b.field_in(joined, key)},
                       {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                       {{kEmptySideB, "id", sb::int64(true)},
                        {kEmptySideN, "n", sb::int64(false)}}));
}

// The status of the CPU admission (StagePlan) of the case's program.
cugeo_geometry_cudf_status admission_status(ValueErrorCase const& c, std::uint32_t const (&families)[2]) {
  StageProgramBuilder b;
  value_error_program(b, c, families);
  try {
    stage::StagePlan const plan(b.finish());
  } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
    return error.status();
  }
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

// Each case resident, and with each side streamed one row per chunk. A
// geometry source's type states its families, so a side streams only when
// every chunk holds the whole side's families (a chunk of only NULL rows
// declares them). `partitioned`: instead, each case with its second side
// partitioned one row per partition. `only_streamed`: only the run of that
// mode (-1 resident, 0 or 1 the side streamed).
void run_value_error_cases(Executor& ex, Context const& context,
                           std::vector<ValueErrorCase> const& cases,
                           std::vector<std::uint64_t> const& capacities = {0},
                           bool partitioned = false,
                           std::optional<int> only_streamed = std::nullopt) {
  for (auto const& c : cases) {
    std::fprintf(stderr, "value-error inputs %s\n", c.oracle);
    pt::Chunked sides[2];
    std::uint32_t families[2]{};
    bool streams[2]{true, true};
    cugeo_geometry_cudf_table* no_rows{};
    for (int k = 0; k < 2; ++k) {
      auto const& side = k == 0 ? c.first : c.second;
      auto const t = side_rows(side.table);
      auto const rows =
          side.keys.empty() ? all_rows(t.rows) : rows_with(t.id, t.rows, side.keys);
      CHECK(side.keys.empty() || rows.size() == side.keys.size(), "%s: %zu rows of side %d",
            c.oracle, rows.size(), k);
      sides[k].whole = import_side(context, side, rows, 0, rows.size(), 0, &families[k]);
      std::vector<std::size_t> bounds;
      for (std::size_t row = 0; row <= rows.size(); ++row) bounds.push_back(row);
      sides[k].chunks.input_id = t.input;
      sides[k].chunks.total_rows = rows.size();
      append_chunks(sides[k].chunks, bounds, [&](std::size_t first, std::size_t last) {
        std::uint32_t chunk_families{};
        auto* chunk = import_side(context, side, rows, first, last, families[k], &chunk_families);
        streams[k] = streams[k] && chunk_families == families[k];
        return chunk;
      });
      if (partitioned && k == 1) {
        std::uint32_t declared{};
        no_rows = import_side(context, side, rows, 0, 0, families[k], &declared);
      }
    }
    // A carried constant's side feeds the CONSTANT_JOIN, which refuses to
    // stream the input its constant depends on.
    if (c.constant == Constant::kCarried) streams[0] = false;
    if (c.resident_second) streams[1] = false;
    pt::Chunked trips;
    if (c.constant == Constant::kCarried) {
      trips.whole = pt::import_trip_rows(context, pt::kPpTrip, 0, pt::kPpTrip.rows);
    }
    CHECK(streams[0] || streams[1], "%s: neither side streams", c.oracle);
    auto const refused = c.refusal != ValueErrorCase::Refusal::kNone;
    auto const* expected = refused ? nullptr : &find_case(c.oracle);
    for (auto const capacity : capacities) {
      for (int streamed = partitioned ? 2 : -1; streamed < (partitioned ? 3 : 2); ++streamed) {
        if (streamed >= 0 && streamed < 2 && !streams[streamed]) continue;
        if (only_streamed && *only_streamed != streamed) continue;
        std::fprintf(stderr, "value-error begin %s capacity=%llu streamed=%d\n", c.oracle,
                     static_cast<unsigned long long>(capacity), streamed);
        StageProgramBuilder b;
        value_error_program(b, c, families);
        std::vector<Input> inputs{
            {side_rows(c.first.table).input, sides[0].whole},
            {side_rows(c.second.table).input, partitioned ? no_rows : sides[1].whole}};
        if (trips.whole != nullptr) inputs.push_back({pt::kPpTrip.input, trips.whole});
        Chunks* chunks = streamed < 0 || partitioned ? nullptr : &sides[streamed].chunks;
        Chunks* parts = partitioned ? &sides[1].chunks : nullptr;
        stage::StageRuntimeTestHooks hooks;
        hooks.spatial_join_page_capacity = capacity;
        hooks.knn_join_page_capacity = capacity;
        hooks.faults.fail_spatial_call = std::numeric_limits<std::uint64_t>::max();
        stage::set_stage_runtime_test_hooks(&hooks);
        auto const run = ex.run(b, inputs, chunks, parts);
        stage::set_stage_runtime_test_hooks(nullptr);
        if (chunks != nullptr) chunks->next = 1;
        if (parts != nullptr) parts->next = 1;
        auto check = std::string{c.oracle} + (streamed < 0    ? " resident"
                                              : streamed == 0 ? " first side streamed"
                                              : streamed == 1 ? " second side streamed"
                                                              : " second side partitioned");
        if (capacity != 0) check += " page capacity " + std::to_string(capacity);
        if (!refused) {
          compare_or_status(check, run, *expected);
          CHECK(!partitioned || run.status != CUGEO_GEOMETRY_CUDF_SUCCESS || hooks.region_partition_pulls != 0,
                "[%s] no partition pulled", check.c_str());
        } else {
          expect_status(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, run, check);
          expect_names(check, run, "SPATIAL_JOIN");
          CHECK(run.reason == CUGEO_GEOMETRY_CUDF_REASON_NONE, "[%s] reason %u", check.c_str(), run.reason);
          auto const admission = c.refusal == ValueErrorCase::Refusal::kAdmission;
          auto const admitted = admission_status(c, families);
          CHECK(admitted == (admission ? CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE : CUGEO_GEOMETRY_CUDF_SUCCESS),
                "[%s] CPU admission status %d", check.c_str(), admitted);
        }
        ++g_checks;
        std::fprintf(stderr, "value-error end %s capacity=%llu streamed=%d\n", c.oracle,
                     static_cast<unsigned long long>(capacity), streamed);
        std::fprintf(stderr, "value-error work calls=%llu pages=%llu pairs=%llu\n",
                     static_cast<unsigned long long>(hooks.faults.spatial_calls),
                     static_cast<unsigned long long>(hooks.spatial_join_pages),
                     static_cast<unsigned long long>(hooks.spatial_join_pairs));
      }
    }
    if (no_rows != nullptr) cugeo_geometry_cudf_table_release(no_rows);
  }
}

// An EMPTY-only side of pp_empty_srid against another table, which
// srid_empty_sides and srid_empty_topology both run.
struct EmptySridPair final {
  char const* name;
  Table other;
  std::int64_t mixed;  // the SRID-4326 row of pp_empty_srid
  std::int64_t same;   // its SRID-0 twin
  std::vector<std::int64_t> nulls;  // the other table's NULL geometry rows
  bool polygon;                     // the pp_empty_srid rows are Polygons
};

// The EMPTY Polygon against SRID-0 Point pickups, and the EMPTY LineString
// and EMPTY Polygon against SRID-0 Polygons.
std::vector<EmptySridPair> const& empty_srid_pairs() {
  static std::vector<EmptySridPair> const pairs{
      {"polygon_points", Table::kTrip, 1, 3, {31, 3}, true},
      {"line_polygons", Table::kBldg, 2, 4, {11}, false},
      {"polygon_polygons", Table::kBldg, 1, 3, {11}, true}};
  return pairs;
}

// Mixed SRIDs over an EMPTY-only side of every family: an EMPTY SRID-4326
// Polygon or LineString of pp_empty_srid, imported alone, against SRID-0
// Point pickups or Polygons, at radius 1 (the SRID error), -1 (the radius
// error, checked first) and NULL (nothing); the SRID-0 EMPTY rows at
// radius 1, and a side of only NULL rows at radius 1, raise nothing.
void srid_empty_sides(Executor& ex, Context const& context) {
  auto const& pairs = empty_srid_pairs();
  std::vector<ValueErrorCase> cases;
  std::vector<std::string> names;
  names.reserve(5 * pairs.size());  // no reallocation: cases point into it
  auto const name = [&](std::string text) {
    names.push_back(std::move(text));
    return names.back().c_str();
  };
  for (auto const& pair : pairs) {
    auto const suffix = std::string{"_empty_"} + pair.name;
    auto const empty = [&](std::int64_t key) {
      return ValueSide{Table::kEmptySrid, {key}, key == pair.mixed ? 4326 : 0};
    };
    ValueSide const other{pair.other, {}, 0};
    cases.push_back({name("pp_dwithin_srid" + suffix), empty(pair.mixed), other, 1.0, true});
    cases.push_back({name("pp_dwithin_same_srid" + suffix), empty(pair.same), other, 1.0, true});
    cases.push_back(
        {name("pp_dwithin_null_srid" + suffix), empty(pair.mixed), other, std::nullopt, true});
    cases.push_back(
        {name("pp_dwithin_negative_srid" + suffix), empty(pair.mixed), other, -1.0, true});
    cases.push_back({name(std::string{"pp_dwithin_srid_nullonly_"} + pair.name),
                     empty(pair.mixed), ValueSide{pair.other, pair.nulls, 0}, 1.0, true});
  }
  run_value_error_cases(ex, context, cases);
}

// The topology predicates' SRID check over an EMPTY-only side, as
// srid_empty_sides: ST_Intersects over every pair of srid_empty_sides and
// ST_Contains over the Polygon side's, with the EMPTY SRID-4326 row (the
// predicate's SRID error), its SRID-0 twin and the other side's NULL rows
// (nothing); ST_Within, ST_CoveredBy and ST_Touches raise over the
// SRID-4326 row with their own message prefixes, and ST_Covers, FALSE for an
// EMPTY operand before its SRID check, raises nothing over it.
void srid_empty_topology(Executor& ex, Context const& context) {
  auto const& polygon_points = empty_srid_pairs().front();
  struct Predicate final {
    char const* name;
    char const* call;
    bool polygons_only;  // only the pairs whose EMPTY side is a Polygon
  };
  std::vector<Predicate> const predicates{{"intersects", "spatial:intersects", false},
                                          {"contains", "spatial:contains", true}};
  std::vector<ValueErrorCase> cases;
  std::vector<std::string> names;
  names.reserve(3 * 5);  // five pairs of three cases; no reallocation: cases point into them
  auto const name = [&](std::string text) {
    names.push_back(std::move(text));
    return names.back().c_str();
  };
  auto const topology = [](char const* oracle, ValueSide first, ValueSide second,
                           char const* call) {
    return ValueErrorCase{oracle, std::move(first), std::move(second), std::nullopt, true, {},
                          CUGEO_GEOMETRY_CUDF_JOIN_INNER, call};
  };
  for (auto const& predicate : predicates) {
    for (auto const& pair : empty_srid_pairs()) {
      if (predicate.polygons_only && !pair.polygon) continue;
      auto const empty = [&](std::int64_t key) {
        return ValueSide{Table::kEmptySrid, {key}, key == pair.mixed ? 4326 : 0};
      };
      auto const prefix = std::string{"pp_"} + predicate.name + "_";
      ValueSide const other{pair.other, {}, 0};
      cases.push_back(topology(name(prefix + "srid_empty_" + pair.name), empty(pair.mixed),
                               other, predicate.call));
      cases.push_back(topology(name(prefix + "same_srid_empty_" + pair.name), empty(pair.same),
                               other, predicate.call));
      cases.push_back(topology(name(prefix + "srid_nullonly_" + pair.name), empty(pair.mixed),
                               ValueSide{pair.other, pair.nulls, 0}, predicate.call));
    }
  }
  for (auto const& [oracle, call] :
       {std::pair{"pp_within_srid_empty_polygon_points", "spatial:within"},
        std::pair{"pp_covers_srid_empty_polygon_points", "spatial:covers"},
        std::pair{"pp_coveredby_srid_empty_polygon_points", "spatial:covered_by"},
        std::pair{"pp_touches_srid_empty_polygon_points", "spatial:touches"}}) {
    cases.push_back(topology(oracle, ValueSide{Table::kEmptySrid, {polygon_points.mixed}, 4326},
                             ValueSide{Table::kTrip, {}, 0}, call));
  }
  run_value_error_cases(ex, context, cases);
}

void srid_ordered_topology(Executor& ex, Context const& context) {
  std::vector<std::int64_t> trips_from_20;
  for (std::size_t row = 0; row < pt::kPpTrip.rows; ++row) {
    if (*pt::kPpTrip.id[row] >= 20) trips_from_20.push_back(*pt::kPpTrip.id[row]);
  }
  ValueSide const polygon{Table::kBldg, {10}, 4326};
  ValueSide const pickups{Table::kTrip, trips_from_20, 0};
  struct Predicate final {
    char const* name;
    char const* call;
    bool polygon_first;
  };
  std::vector<Predicate> const predicates{{"intersects", "spatial:intersects", true},
                                          {"contains", "spatial:contains", true},
                                          {"within", "spatial:within", false},
                                          {"covers", "spatial:covers", true},
                                          {"coveredby", "spatial:covered_by", false},
                                          {"touches", "spatial:touches", true}};
  std::vector<std::string> names;
  names.reserve(2 * predicates.size());  // no reallocation: cases point into it
  std::vector<ValueErrorCase> cases;
  for (auto const& p : predicates) {
    // (building, trip) as SQL operand sides: t.id < b.id rejects every pair.
    auto const b = p.polygon_first ? 0 : 1;
    for (auto const keeps : {false, true}) {
      names.push_back(std::string{"pp_"} + p.name + "_srid_ordered_" +
                      (keeps ? "keeps" : "rejects"));
      cases.push_back({names.back().c_str(), p.polygon_first ? polygon : pickups,
                       p.polygon_first ? pickups : polygon, std::nullopt, p.polygon_first,
                       {keeps ? less_id(b, 1 - b) : less_id(1 - b, b)}, CUGEO_GEOMETRY_CUDF_JOIN_INNER,
                       p.call});
    }
  }
  cases.push_back({"pp_covers_srid_ordered_keeps_empty", polygon,
                   ValueSide{Table::kTrip, {1, 23}, 0}, std::nullopt, true, {less_id(1, 0)},
                   CUGEO_GEOMETRY_CUDF_JOIN_INNER, "spatial:covers"});
  cases.push_back({"pp_covers_srid_ordered_keeps_empty_null", polygon,
                   ValueSide{Table::kTrip, {1, 27, 31}, 0}, std::nullopt, true,
                   {less_id(0, 1)}, CUGEO_GEOMETRY_CUDF_JOIN_INNER, "spatial:covers"});
  run_value_error_cases(ex, context, cases);
}

// A constant ST_DWithin operand's SRID against an EMPTY-only column side:
// `POINT (0 0)` (SRID 0; a geometry literal has no other), kept alone by
// LIMIT 1, at radius 1 against pp_empty_srid's SRID-4326 EMPTY Polygon or
// LineString (the SRID error), its SRID-0 EMPTY Polygon, or pp_bldg's NULL
// row read at SRID 4326 (nothing); a NULL constant raises nothing. Behind
// an id comparison with the constant's id 5 ordered before ST_DWithin, the
// SRID error is raised only when the comparison keeps the pair. A constant
// carried from pp_bldg_mixed's Polygon 1 and LineString 3 at SRID 4326 (the
// Polygon kept) names its own row's family under ST_DWithin and
// ST_Intersects. A carried EMPTY constant, pp_empty_srid's SRID-4326 EMPTY
// Polygon 1, raises nothing under ST_Covers against pp_bldg's SRID-0 Polygon
// 10, behind an id comparison that keeps the pair.
void srid_constant_sides(Executor& ex, Context const& context) {
  auto const constant = [](char const* oracle, Constant value, ValueSide column,
                           std::vector<Residual> after = {}) {
    return ValueErrorCase{oracle, ValueSide{Table::kTrip, {}, 0}, std::move(column), 1.0, false,
                          std::move(after), CUGEO_GEOMETRY_CUDF_JOIN_INNER, nullptr, value};
  };
  auto const carried = [](char const* oracle, char const* predicate,
                          ValueSide source = ValueSide{Table::kBldgMixed, {1, 3}, 4326},
                          ValueSide column = ValueSide{Table::kEmptySrid, {3}, 0},
                          std::vector<Residual> after = {}) {
    return ValueErrorCase{oracle,
                          std::move(source),
                          std::move(column),
                          predicate == nullptr ? std::optional{1.0} : std::nullopt,
                          false,
                          std::move(after),
                          CUGEO_GEOMETRY_CUDF_JOIN_INNER,
                          predicate,
                          Constant::kCarried};
  };
  auto const empty = [](std::int64_t key) {
    return ValueSide{Table::kEmptySrid, {key}, key <= 2 ? 4326 : 0};
  };
  run_value_error_cases(
      ex, context,
      {constant("pp_dwithin_srid_constant_empty_polygon", Constant::kPoint, empty(1)),
       constant("pp_dwithin_srid_constant_empty_line", Constant::kPoint, empty(2)),
       constant("pp_dwithin_same_srid_constant_empty", Constant::kPoint, empty(3)),
       constant("pp_dwithin_null_constant_empty", Constant::kNull, empty(1)),
       constant("pp_dwithin_srid_constant_nullonly", Constant::kPoint,
                ValueSide{Table::kBldg, {11}, 4326}),
       constant("pp_dwithin_srid_constant_rejects", Constant::kPoint, empty(1), {less_id(0, 1)}),
       constant("pp_dwithin_srid_constant_keeps", Constant::kPoint, empty(1), {less_id(1, 0)}),
       carried("pp_dwithin_carried_constant_empty", nullptr),
       carried("pp_intersects_carried_constant_empty", "spatial:intersects"),
       carried("pp_covers_carried_constant_empty", "spatial:covers", empty(1),
               ValueSide{Table::kBldg, {10}, 0}, {less_id(0, 1)})});
}

// The spatial provider calls one resident run of case `c` announces
// (Env::spatial_call), counted by the fault hooks with no call failing.
std::uint64_t spatial_calls(Executor& ex, Context const& context, ValueErrorCase const& c) {
  cugeo_geometry_cudf_table* tables[2]{};
  std::uint32_t families[2]{};
  for (int k = 0; k < 2; ++k) {
    auto const& side = k == 0 ? c.first : c.second;
    auto const t = side_rows(side.table);
    tables[k] = import_side(context, side, rows_with(t.id, t.rows, side.keys), 0,
                            side.keys.size(), 0, &families[k]);
  }
  auto* const trips = pt::import_trip_rows(context, pt::kPpTrip, 0, pt::kPpTrip.rows);
  StageProgramBuilder b;
  value_error_program(b, c, families);
  stage::StageRuntimeTestHooks hooks;
  hooks.faults.fail_spatial_call = std::numeric_limits<std::uint64_t>::max();
  stage::set_stage_runtime_test_hooks(&hooks);
  auto const run = ex.run(b, {{side_rows(c.first.table).input, tables[0]},
                              {side_rows(c.second.table).input, tables[1]},
                              {pt::kPpTrip.input, trips}});
  stage::set_stage_runtime_test_hooks(nullptr);
  compare_or_status(std::string{c.oracle} + " counted", run, find_case(c.oracle));
  for (auto* table : {tables[0], tables[1], trips}) cugeo_geometry_cudf_table_release(table);
  return hooks.faults.spatial_calls;
}

// The subject of each spatial provider call of one run of case `c` with its
// second side streamed `chunk_rows` rows per chunk, in call order: the run
// is repeated with call k failing as a device fault, which every caller
// propagates, for k = 1, 2, ... until a run makes no k-th call.
std::vector<std::string> streamed_spatial_subjects(Executor& ex, Context const& context,
                                                   ValueErrorCase const& c,
                                                   std::size_t chunk_rows) {
  constexpr std::string_view kInjected = "injected spatial provider device fault: ";
  cugeo_geometry_cudf_table* first{};
  std::uint32_t families[2]{};
  auto const t = side_rows(c.first.table);
  first = import_side(context, c.first, rows_with(t.id, t.rows, c.first.keys), 0,
                      c.first.keys.size(), 0, &families[0]);
  auto const s = side_rows(c.second.table);
  auto const rows = rows_with(s.id, s.rows, c.second.keys);
  auto* const whole = import_side(context, c.second, rows, 0, rows.size(), 0, &families[1]);
  pt::Chunked chunks;
  std::vector<std::size_t> bounds;
  for (std::size_t row = 0; row < rows.size(); row += chunk_rows) bounds.push_back(row);
  bounds.push_back(rows.size());
  chunks.chunks.input_id = s.input;
  chunks.chunks.total_rows = rows.size();
  append_chunks(chunks.chunks, bounds, [&](std::size_t begin, std::size_t end) {
    std::uint32_t declared{};
    return import_side(context, c.second, rows, begin, end, families[1], &declared);
  });
  auto* const trips = pt::import_trip_rows(context, pt::kPpTrip, 0, pt::kPpTrip.rows);
  std::vector<std::string> subjects;
  for (std::uint64_t call = 1; call < 1000; ++call) {
    StageProgramBuilder b;
    value_error_program(b, c, families);
    stage::StageRuntimeTestHooks hooks;
    hooks.faults.fail_spatial_call = call;
    hooks.faults.fail_spatial_as = stage::StageFaults::Failure::kDeviceFault;
    stage::set_stage_runtime_test_hooks(&hooks);
    auto const run = ex.run(b,
                            {{t.input, first}, {s.input, whole}, {pt::kPpTrip.input, trips}},
                            &chunks.chunks);
    stage::set_stage_runtime_test_hooks(nullptr);
    chunks.chunks.next = 1;
    if (run.status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
      compare_or_status(std::string{c.oracle} + " streamed in " + std::to_string(chunk_rows) +
                            "-row chunks",
                        run, find_case(c.oracle));
      break;
    }
    auto const at = run.message.find(kInjected);
    CHECK(at != std::string::npos, "[%s call %llu] status %d: %s", c.oracle,
          static_cast<unsigned long long>(call), run.status, run.message.c_str());
    subjects.push_back(run.message.substr(at + kInjected.size()));
  }
  for (auto* table : {first, whole, trips}) cugeo_geometry_cudf_table_release(table);
  return subjects;
}

void constant_operands(Executor& ex, Context const& context) {
  using Refusal = ValueErrorCase::Refusal;
  ValueSide const trips{Table::kTrip, {}, 0};
  ValueSide const polygon{Table::kBldg, {10}, 0};
  ValueSide const points{Table::kBldgPoints, {1, 4}, 0};
  auto const point = [&](char const* oracle, ValueSide column, std::optional<double> radius,
                         std::vector<std::int64_t> filter = {}, Refusal refusal = Refusal::kNone,
                         std::vector<Residual> after = {},
                         Constant constant = Constant::kPoint) {
    return ValueErrorCase{oracle,   trips,           std::move(column), radius,
                          false,    std::move(after), CUGEO_GEOMETRY_CUDF_JOIN_INNER,  nullptr,
                          constant, std::move(filter), refusal};
  };
  auto const carried = [](char const* oracle, ValueSide source, char const* predicate,
                          ValueSide column, Refusal refusal) {
    return ValueErrorCase{oracle,
                          std::move(source),
                          std::move(column),
                          predicate == nullptr ? std::optional{1.0} : std::nullopt,
                          false,
                          {},
                          CUGEO_GEOMETRY_CUDF_JOIN_INNER,
                          predicate,
                          Constant::kCarried,
                          {},
                          refusal};
  };
  ValueSide const mixed{Table::kBldgMixed, {1}, 0};
  ValueSide const empty{Table::kEmptySrid, {3}, 0};
  ValueSide const narrowed{Table::kBldg, {10, 12}, 0};
  auto const filtered_zero = point("pp_dwithin_zero_constant_point", narrowed, 0.0, {12});
  auto const negative = point("pp_dwithin_negative_constant_nonempty", polygon, -1.0);
  auto const refused =
      point("constant Point against Polygon 10", polygon, 1.0, {}, Refusal::kRun);
  run_value_error_cases(
      ex, context,
      {filtered_zero,
       point("pp_dwithin_negative_constant_point", narrowed, -1.0, {12}),
       negative,
       point("pp_dwithin_null_radius_constant_nonempty", polygon, std::nullopt),
       point("pp_dwithin_constant_nonempty_rejects", polygon, 1.0, {}, Refusal::kNone,
             {less_id(1, 0)}),
       point("pp_dwithin_constant_residual_keeps_empty", ValueSide{Table::kBldg, {3, 12}, 0},
             1.0, {}, Refusal::kNone, {less_id(0, 1)}),
       refused,
       point("constant Point against Polygon 10 behind a kept comparison", polygon, 1.0, {},
             Refusal::kRun, {less_id(0, 1)}),
       point("pp_dwithin_constant_empty_point", ValueSide{Table::kBldgPoints, {8}, 0}, 1.0),
       point("pp_dwithin_constant_null_point", ValueSide{Table::kBldgPoints, {7}, 0}, 1.0),
       point("constant Point against Points", points, 1.0, {}, Refusal::kRun),
       carried("pp_dwithin_carried_empty_constant_polygon", empty, nullptr, polygon,
               Refusal::kNone),
       carried("pp_dwithin_carried_empty_constant_points", empty, nullptr, points,
               Refusal::kNone),
       carried("carried Polygon against Points", mixed, nullptr, points, Refusal::kRun),
       carried("carried Polygon intersecting Polygon 10", mixed, "spatial:intersects", polygon,
               Refusal::kRun),
       point("per-row Point against Polygon 10", polygon, 1.0, {}, Refusal::kAdmission, {},
             Constant::kPointPerRow)},
      {0, 1, 3});
  run_value_error_cases(ex, context, {filtered_zero, negative, refused}, {1, 3}, true);

  for (auto const& after : {std::vector<Residual>{}, std::vector<Residual>{less_id(0, 1)}}) {
    auto c = carried("pp_dwithin_carried_empty_constant_polygon", empty, nullptr, polygon,
                     Refusal::kNone);
    c.after = after;
    auto const ordered = spatial_calls(ex, context, c);
    c.swapped = true;
    auto const swapped = spatial_calls(ex, context, c);
    CHECK(ordered != 0 && swapped == ordered,
          "EMPTY constant as operand 1 (%zu residuals): %llu provider calls, %llu as operand 0",
          after.size(), static_cast<unsigned long long>(swapped),
          static_cast<unsigned long long>(ordered));
    ++g_checks;
  }
  // Performance: the join decides an EMPTY constant before it reads a
  // column operand, and reads the constant's row state once per execution
  // (contracts/carried-geometry.md, "Point consumers over region-layout
  // rows"). Points 1 and 4 streamed one per chunk run the join twice; the
  // second run reads no row state beyond those of one chunk of both rows.
  auto const empty_constant = carried("pp_dwithin_carried_empty_constant_points", empty,
                                      nullptr, points, Refusal::kNone);
  auto const per_row = streamed_spatial_subjects(ex, context, empty_constant, 1);
  auto const one_chunk =
      streamed_spatial_subjects(ex, context, empty_constant, empty_constant.second.keys.size());
  auto const borrows = [](std::vector<std::string> const& subjects) {
    return std::count(subjects.begin(), subjects.end(), "borrow geometry row states");
  };
  CHECK(borrows(one_chunk) != 0 && per_row.size() > one_chunk.size() &&
            borrows(per_row) == borrows(one_chunk),
        "streamed EMPTY constant: %td row-state reads over %zu calls in two chunks, %td over "
        "%zu calls in one",
        borrows(per_row), per_row.size(), borrows(one_chunk), one_chunk.size());
  ++g_checks;
}

std::uint64_t float_literal(StageProgramBuilder& b, double value) {
  return b.literal(sb::float64(false), true, sb::float_bits(value));
}
std::uint64_t float_call(StageProgramBuilder& b, char const* name, char const* detail,
                         std::uint64_t left, std::uint64_t right) {
  return b.call(name, detail, {left, right}, sb::float64(sb::any_nullable(b, {left, right})));
}
std::uint64_t float_less(StageProgramBuilder& b, std::uint64_t left, std::uint64_t right) {
  return sb::compare(b, "core:less_than", "float64", {left, right});
}
std::uint64_t geom(StageProgramBuilder& b, JoinSides const& s, int side) {
  return b.field_in(s.relation[side], s.geom[side]);
}
std::uint64_t area(StageProgramBuilder& b, std::uint64_t g) {
  return b.call("spatial:area", "geometry", {g}, sb::float64(b.occurrence_type(g).nullable));
}
std::uint64_t centroids(StageProgramBuilder& b, std::uint64_t g, int depth) {
  for (int k = 0; k < depth; ++k) {
    g = b.call("spatial:centroid", "planar_geometry", {g},
               sb::geometry(sb::kPointFamily, b.occurrence_type(g).nullable));
  }
  return g;
}

// ST_Area(<depth nested ST_Centroid>(first geometry)) < ST_Area(second
// geometry): FALSE or NULL on every pair of Points, and unable to raise.
Residual centroid_area(int depth) {
  return [=](StageProgramBuilder& b, JoinSides const& s) {
    return float_less(b, area(b, centroids(b, geom(b, s, 0), depth)), area(b, geom(b, s, 1)));
  };
}

// A rejecting residual settles pair membership even when the spatial
// predicate or another residual raises. The sampled form runs paged case i
// at the i-th of the page capacities, in kPagedSampledParts parts.
enum class OrderedForm { full, paged_sampled, joins };
constexpr std::size_t kPagedSampledParts = 4;
// The outer-join value-error runs' memcheck sections: one run each.
constexpr std::size_t kJoinValueErrorParts = 24;
void ordered_value_errors(Executor& ex, Context const& context,
                          OrderedForm form = OrderedForm::full, std::size_t part = 0,
                          std::size_t parts = 1) {
  std::vector<std::int64_t> trips_from_20;
  for (std::size_t row = 0; row < pt::kPpTrip.rows; ++row) {
    if (*pt::kPpTrip.id[row] >= 20) trips_from_20.push_back(*pt::kPpTrip.id[row]);
  }
  ValueSide const trips{Table::kTrip, trips_from_20, 0};
  ValueSide const bldg{Table::kBldg, {}, 0};
  ValueSide const points{Table::kBldgPoints, {}, 0};
  struct Strategy final {
    char const* name;
    ValueSide first;
    ValueSide second;
    double radius;
    bool group_first;
    std::pair<int, int> rejects;  // (low, high): low.id < high.id is never TRUE
  };
  std::vector<Strategy> const strategies{
      {"points", points, trips, -1.0, true, {1, 0}},
      {"point_region", trips, bldg, -1.0, false, {0, 1}},
      {"region_pair", {Table::kBldgMixed, {}, 0}, {Table::kBldg, {16, 17, 18, 19}, 0}, -1.0,
       false, {1, 0}},
      {"emptyonly", {Table::kTrip, {27}, 0}, bldg, -1.0, false, {0, 1}},
      {"srid", {Table::kEmptySrid, {1}, 4326}, trips, 1.0, true, {1, 0}},
  };
  std::vector<std::string> names;
  names.reserve(2 * strategies.size() + 6);  // no reallocation: cases point into it
  std::vector<ValueErrorCase> paged;
  for (auto const& s : strategies) {
    auto const [low, high] = s.rejects;
    names.push_back(std::string{"pp_dwithin_residual_"} + s.name + "_rejects");
    paged.push_back({names.back().c_str(), s.first, s.second, s.radius, s.group_first,
                     {less_id(low, high)}});
    names.push_back(std::string{"pp_dwithin_residual_"} + s.name + "_keeps");
    paged.push_back({names.back().c_str(), s.first, s.second, s.radius, s.group_first,
                     {less_id(high, low)}});
  }
  paged.push_back({"pp_dwithin_residual_null_pairs", points, {Table::kTrip, {3, 90}, 0}, -1.0,
                   true, {less_id(1, 0)}});
  paged.push_back({"pp_dwithin_residual_later_page", {Table::kTrip, {}, 0}, points, -1.0, false,
                   {less_id(0, 1)}});
  // ST_X(first) / (ST_X(second) - ST_X(second)) < 1.
  auto const division = [](StageProgramBuilder& b, JoinSides const& s) {
    auto const x = [&] { return sb::st_x(b, geom(b, s, 1)); };
    auto const divisor = float_call(b, "core:subtract", "float64", x(), x());
    return float_less(b,
                      float_call(b, "core:divide", "float64_checked", sb::st_x(b, geom(b, s, 0)),
                                 divisor),
                      float_literal(b, 1.0));
  };
  paged.push_back({"pp_dwithin_rejected_division", points, trips, -1.0, true,
                   {less_id(1, 0), division}});
  paged.push_back({"pp_dwithin_rejected_division_first", points, trips, -1.0, true,
                   {division, less_id(1, 0)}});
  paged.push_back({"pp_dwithin_srid_later_row", {Table::kBldgMixed, {1, 3}, 0},
                   {Table::kEmptySrid, {2}, 4326}, 1.0, true, {less_id(1, 0)}});
  std::vector<std::uint64_t> const capacities{0, 1, 3};
  if (form == OrderedForm::paged_sampled) {
    CHECK(part < parts && part < paged.size(), "paged value-error part %zu/%zu selects no case",
          part, parts);
    for (std::size_t i = part; i < paged.size(); i += parts) {
      run_value_error_cases(ex, context, {paged[i]}, {capacities[i % capacities.size()]});
    }
    return;
  }
  if (form == OrderedForm::full) run_value_error_cases(ex, context, paged, capacities);

  // ST_Area(<21 ST_Centroid>(first)) / (ST_X(second) - ST_X(second)) < 1.
  auto const trailing_division = [](StageProgramBuilder& b, JoinSides const& s) {
    auto const x = [&] { return sb::st_x(b, geom(b, s, 1)); };
    auto const divisor = float_call(b, "core:subtract", "float64", x(), x());
    return float_less(b,
                      float_call(b, "core:divide", "float64_checked",
                                 area(b, centroids(b, geom(b, s, 0), 21)), divisor),
                      float_literal(b, 1.0));
  };
  // The rows whose id is neither NULL nor repeated, for the outer joins,
  // which group by it.
  ValueSide const point_keys{Table::kBldgPoints, {1, 2, 3, 4, 6, 7, 8, 9, 10, 11}, 0};
  std::vector<ValueErrorCase> cases{
      {"pp_dwithin_before_centroid", points, trips, -1.0, true, {centroid_area(1)}},
      {"pp_dwithin_trailing_raising", points, trips, -1.0, true,
       {less_id(0, 1), trailing_division}},
  };
  for (auto const& [join, kind] : {std::pair{"left", CUGEO_GEOMETRY_CUDF_JOIN_LEFT},
                                   std::pair{"semi", CUGEO_GEOMETRY_CUDF_JOIN_SEMI},
                                   std::pair{"anti", CUGEO_GEOMETRY_CUDF_JOIN_ANTI}}) {
    for (auto const keeps : {false, true}) {
      names.push_back(std::string{"pp_dwithin_residual_"} + join +
                      (keeps ? "_keeps" : "_rejects"));
      cases.push_back({names.back().c_str(), point_keys, trips, -1.0, true,
                       {keeps ? less_id(0, 1) : less_id(1, 0)}, kind});
    }
  }
  if (form == OrderedForm::joins) {
    // Share `part` of `parts` over each case's three runs: run j is case
    // j / 3 in mode j % 3 - 1.
    std::uint64_t const executions = g_executions;
    for (std::size_t j = part; j < 3 * cases.size(); j += parts) {
      run_value_error_cases(ex, context, {cases[j / 3]}, {0}, false,
                            static_cast<int>(j % 3) - 1);
    }
    CHECK(g_executions != executions, "join value-error share %zu/%zu ran no program", part,
          parts);
  } else {
    run_value_error_cases(ex, context, cases);
  }
}

// Zero-area rows and unmatched or NULL pickups exclude their division
// errors. A centroid-area comparison rejects every pair of Points and
// absorbs the negative-radius error. Each oracle entry records full rows
// independently of PostgreSQL's evaluation order.
void qual_order_leniency(Executor& ex, Context const& context) {
  auto const& expected = find_case("pp_lenient_filter_area_division");
  auto const& bldg = pt::kPpBldg;
  pt::Chunked side;
  pt::chunk(side, context, bldg.input, bldg.rows, {},
            [&, rows = all_rows(bldg.rows)](Context const& ctx, std::size_t begin,
                                            std::size_t end) {
              return import_bldg_at(ctx, bldg, rows, begin, end, kDecodedRegions);
            });
  for (auto const streamed : {false, true}) {
    StageProgramBuilder b;
    auto const read = pt::bldg_read(b, bldg);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const g = sb::geom_from_wkb(b, b.field_in(read, pt::kBldgGeom), sb::kRegionFamilies);
    auto const positive_area = float_less(b, float_literal(b, 0.0), area(b, g));
    auto const id = sb::to_float64(b, b.field_in(read, pt::kBldgId));
    auto const divisor = float_call(b, "core:subtract", "float64", id, float_literal(b, 4.0));
    auto const division = float_less(
        b, float_literal(b, 0.0),
        float_call(b, "core:divide", "float64_checked", float_literal(b, 1.0), divisor));
    auto const kept = b.filter(read, sb::and_(b, positive_area, division));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.project(kept, {b.field_in(kept, pt::kBldgId)},
                       {{kEmptySideB, "id", sb::int64(true)}}));
    auto const run = ex.run(b, {{bldg.input, side.whole}},
                            streamed ? &side.chunks : nullptr);
    if (streamed) side.chunks.next = 1;
    compare_or_status(std::string{expected.name} + (streamed ? " streamed" : " resident"), run,
                      expected);
    ++g_checks;
  }

  // ST_X(first) / (to_float64(second.id) - at) compared with `bound`.
  auto const id_division = [](double at, bool less, double bound) {
    return [=](StageProgramBuilder& b, JoinSides const& s) {
      auto const id = sb::to_float64(b, b.field_in(s.relation[1], s.id[1]));
      auto const quotient =
          float_call(b, "core:divide", "float64_checked", sb::st_x(b, geom(b, s, 0)),
                     float_call(b, "core:subtract", "float64", id, float_literal(b, at)));
      return less ? float_less(b, quotient, float_literal(b, bound))
                  : float_less(b, float_literal(b, bound), quotient);
    };
  };
  std::vector<std::int64_t> trips_from_20;
  for (std::size_t row = 0; row < pt::kPpTrip.rows; ++row) {
    if (*pt::kPpTrip.id[row] >= 20) trips_from_20.push_back(*pt::kPpTrip.id[row]);
  }
  ValueSide const points{Table::kBldgPoints, {}, 0};
  run_value_error_cases(
      ex, context,
      {{"pp_lenient_dwithin_unmatched_division", points, {Table::kTrip, {}, 0}, 1.0, true,
        {id_division(9.0, true, 0.3)}},
       {"pp_lenient_dwithin_after_centroid", points, {Table::kTrip, trips_from_20, 0}, -1.0,
        true, {centroid_area(21)}},
       {"pp_lenient_dwithin_null_pair_division", points, {Table::kTrip, {9, 31}, 0}, -1.0, true,
        {id_division(31.0, false, 1.0)}}});
}

// A join's row errors under LIMIT n (contracts/limit.md), the pp_limit_*
// cases of oracle_pair_cases.py: pp_trip rows 31 (a NULL pickup) and 40
// against a side whose pair with row 40 raises the predicate's SRID or radius
// error; rows 2 and 40 with an id comparison ordered before the radius error
// that rejects row 2's pair; and a division by zero ordered after
// ST_DWithin, also read through IS NULL (`_wrapped`). An `_enough` case has
// exactly n rows that raise nothing, a `_few` case fewer; in a `_matched`
// case a SEMI or ANTI join's row matches before its pair that raises, so
// nothing raises. Each case resident and with
// each side streamed, but the nonempty Polygon side the stream contract keeps
// resident, at the default page and one pair per page; the Point x Point
// cases also with the second (grid) side partitioned. `pass` runs one of
// the three: the Polygon-side cases, the Point x Point cases, or those
// partitioned.
enum class LimitPass { regions, grids, partitioned };

void limit_value_errors(Executor& ex, Context const& context, LimitPass pass) {
  struct Limit final {
    char const* suffix;
    std::uint64_t n;
  };
  using Joins = std::vector<std::pair<int, std::vector<Limit>>>;
  std::vector<Limit> const few{{"few", 1}};
  std::vector<Limit> const both{{"enough", 1}, {"few", 2}};
  Joins const every{{CUGEO_GEOMETRY_CUDF_JOIN_INNER, few},
                    {CUGEO_GEOMETRY_CUDF_JOIN_LEFT, both},
                    {CUGEO_GEOMETRY_CUDF_JOIN_SEMI, few},
                    {CUGEO_GEOMETRY_CUDF_JOIN_ANTI, both}};
  Joins const preserving{{CUGEO_GEOMETRY_CUDF_JOIN_LEFT, both}, {CUGEO_GEOMETRY_CUDF_JOIN_ANTI, both}};
  Joins const no_semi{{CUGEO_GEOMETRY_CUDF_JOIN_INNER, few}, {CUGEO_GEOMETRY_CUDF_JOIN_LEFT, both}, {CUGEO_GEOMETRY_CUDF_JOIN_ANTI, both}};
  std::deque<std::string> names;  // stable: cases point into it
  std::vector<ValueErrorCase> regions;
  std::vector<ValueErrorCase> grids;
  auto const add = [&](char const* form, ValueErrorCase c, Joins const& joins, bool grid) {
    for (auto const& [join, limits] : joins) {
      for (auto const& limit : limits) {
        auto const* name = join == CUGEO_GEOMETRY_CUDF_JOIN_INNER  ? "inner"
                           : join == CUGEO_GEOMETRY_CUDF_JOIN_LEFT ? "left"
                           : join == CUGEO_GEOMETRY_CUDF_JOIN_SEMI ? "semi"
                                                     : "anti";
        names.push_back(std::string{"pp_limit_"} + form + "_" + name + "_" + limit.suffix);
        c.oracle = names.back().c_str();
        c.join = join;
        c.limit = limit.n;
        (grid ? grids : regions).push_back(c);
      }
    }
  };
  ValueSide const trips{Table::kTrip, {31, 40}, 0};
  ValueSide const ordered{Table::kTrip, {2, 40}, 0};
  ValueSide const empty{Table::kEmptySrid, {1}, 4326};
  add("intersects_srid", {.first = trips, .second = empty, .predicate = "spatial:intersects"},
      every, false);
  add("dwithin_srid", {.first = trips, .second = empty, .radius = 1.0}, preserving, false);
  add("dwithin_negative_polygon",
      {.first = trips,
       .second = {Table::kBldg, {10}, 0},
       .radius = -1.0,
       .resident_second = true},
      no_semi, false);
  add("dwithin_negative_points",
      {.first = trips, .second = {Table::kBldgPoints, {1}, 0}, .radius = -1.0}, every, true);
  add("dwithin_negative_points_ordered",
      {.first = ordered,
       .second = {Table::kBldgPoints, {6}, 0},
       .radius = -1.0,
       .after = {less_id(1, 0)}},
      preserving, true);
  add("dwithin_negative_polygon_ordered",
      {.first = ordered,
       .second = {Table::kBldg, {3}, 0},
       .radius = -1.0,
       .after = {less_id(1, 0)}},
      preserving, false);
  // ST_Area(<21 ST_Centroid>(first)) / (second.id - key).
  auto const quotient = [](StageProgramBuilder& b, JoinSides const& s, double key) {
    auto const id = sb::to_float64(b, b.field_in(s.relation[1], s.id[1]));
    auto const divisor = float_call(b, "core:subtract", "float64", id, float_literal(b, key));
    return float_call(b, "core:divide", "float64_checked",
                      area(b, centroids(b, geom(b, s, 0), 21)), divisor);
  };
  // quotient < 1, or, `wrapped`, (second.id / (second.id - key) IS NULL OR
  // (second.id <> key AND NOT ST_IsEmpty(<21 ST_Centroid>(first)))), the
  // division in int8 and no float8 arithmetic, which a raising pair would
  // make NULL whole: TRUE on a pair the division raised on once it yields
  // NULL there.
  auto const trailing_division = [&](double key, bool wrapped = false) -> Residual {
    return [=](StageProgramBuilder& b, JoinSides const& s) {
      if (!wrapped) return float_less(b, quotient(b, s, key), float_literal(b, 1.0));
      auto const int8 = [&](char const* name, std::uint64_t left, std::uint64_t right) {
        return b.call(name, "int64_int64", {left, right},
                      sb::int64(sb::any_nullable(b, {left, right})));
      };
      auto const id = b.field_in(s.relation[1], s.id[1]);
      auto const at = b.literal(sb::int64(false), true,
                                sb::signed_bits(static_cast<std::int64_t>(key)));
      auto const other =
          sb::and_(b, sb::not_(b, sb::compare(b, "core:equal", "int64", {id, at})),
                   sb::not_(b, sb::is_empty(b, centroids(b, geom(b, s, 0), 21))));
      return sb::or_(b, sb::is_null(b, int8("core:divide", id, int8("core:subtract", id, at))),
                     other);
    };
  };
  std::vector<Limit> const pairs{{"enough", 2}, {"few", 3}};
  for (auto const wrapped : {false, true}) {
    auto const* form = wrapped ? "dwithin_residual_wrapped" : "dwithin_residual";
    add(form,
        {.first = {Table::kBldgPoints, {1}, 0},
         .second = {Table::kTrip, {17, 23, 40}, 0},
         .radius = 1.0,
         .after = {trailing_division(40.0, wrapped)}},
        {{CUGEO_GEOMETRY_CUDF_JOIN_INNER, pairs}, {CUGEO_GEOMETRY_CUDF_JOIN_LEFT, pairs}}, true);
    add(form,
        {.first = {Table::kBldgPoints, {1, 4}, 0},
         .second = {Table::kTrip, {17, 2}, 0},
         .radius = 1.0,
         .after = {trailing_division(2.0, wrapped)}},
        {{CUGEO_GEOMETRY_CUDF_JOIN_SEMI, both}}, true);
    add(form,
        {.first = {Table::kBldgPoints, {1, 4}, 0},
         .second = {Table::kTrip, {2}, 0},
         .radius = 1.0,
         .after = {trailing_division(2.0, wrapped)}},
        {{CUGEO_GEOMETRY_CUDF_JOIN_ANTI, both}}, true);
  }
  std::vector<Limit> const matched{{"matched", 2}};
  add("dwithin_residual",
      {.first = {Table::kBldgPoints, {1}, 0},
       .second = {Table::kTrip, {17, 40}, 0},
       .radius = 1.0,
       .after = {trailing_division(40.0)}},
      {{CUGEO_GEOMETRY_CUDF_JOIN_SEMI, matched}, {CUGEO_GEOMETRY_CUDF_JOIN_ANTI, matched}}, true);
  if (pass == LimitPass::regions) run_value_error_cases(ex, context, regions, {0, 1});
  if (pass == LimitPass::grids) run_value_error_cases(ex, context, grids, {0, 1});
  if (pass == LimitPass::partitioned) run_value_error_cases(ex, context, grids, {0, 1}, true);
}

// A KNN_JOIN's SRID error under LIMIT n (contracts/limit.md), the
// pp_limit_knn_* cases of oracle_pair_cases.py: pp_trip rows 31 (a NULL
// pickup) and 40 (an SRID-0 Point) against pp_knn_srid's SRID-4326 Polygons
// after a NULL row, k = 2. Ranked, row 31 takes two NULL distances and row
// 40 raises; filtered, only row 40 is a query row. Each case resident and
// with the query side streamed one row per chunk, at the default page and
// one pair per page, and with the target side partitioned one row per
// partition.
void limit_knn_errors(Executor& ex, Context const& context) {
  ValueSide const trips{Table::kTrip, {31, 40}, 0};
  ValueSide const targets{Table::kKnnSrid, {}, 4326};
  struct Limit final {
    char const* oracle;
    std::uint32_t nulls;
    std::uint64_t n;
  };
  std::vector<ValueErrorCase> cases;
  for (auto const& [oracle, nulls, n] :
       {Limit{"pp_limit_knn_ranked_enough", CUGEO_GEOMETRY_CUDF_NULL_KNN_RANKS_NULL_EMPTY_LAST, 2},
        Limit{"pp_limit_knn_ranked_few", CUGEO_GEOMETRY_CUDF_NULL_KNN_RANKS_NULL_EMPTY_LAST, 3},
        Limit{"pp_limit_knn_filtered_few", CUGEO_GEOMETRY_CUDF_NULL_KNN_SKIPS_NULL_EMPTY, 1}}) {
    cases.push_back({.oracle = oracle,
                     .first = trips,
                     .second = targets,
                     .limit = n,
                     .resident_second = true,
                     .knn = ValueErrorCase::Knn{2, nulls}});
  }
  run_value_error_cases(ex, context, cases, {0, 1});
  run_value_error_cases(ex, context, cases, {0, 1}, true);
}

// The search's pages stay within the context's row bound, which an SDK
// call in a residual refuses to pass: ST_X(ST_Centroid(first)) <
// ST_X(first), whose ST_X calls the SDK per pair, over 12 x 16 pairs in a
// context bounded at 64 rows.
void search_row_bound() {
  auto const centroid_x = [](StageProgramBuilder& b, JoinSides const& s) {
    return float_less(b, sb::st_x(b, centroids(b, geom(b, s, 0), 1)), sb::st_x(b, geom(b, s, 0)));
  };
  ContextResources resources;
  resources.maximum_rows = 64;
  Context context{resources};
  Executor ex{context};
  std::vector<std::int64_t> trips_from_20;
  for (std::size_t row = 0; row < pt::kPpTrip.rows; ++row) {
    if (*pt::kPpTrip.id[row] >= 20) trips_from_20.push_back(*pt::kPpTrip.id[row]);
  }
  run_value_error_cases(ex, context,
                        {{"pp_dwithin_before_centroid_x", {Table::kBldgPoints, {}, 0},
                          {Table::kTrip, trips_from_20, 0}, -1.0, true, {centroid_x}}});
}

// The search's fold and first-row pass over a BOOL8 column sliced at row 1
// whose NULL row's payload byte is never written: they read validity first
// and that payload never (its initcheck entry checks the second).
void search_null_rows() {
  auto const stream = ::cuda::stream_ref{::cudf::get_default_stream()};
  auto const mr = rmm::mr::get_current_device_resource_ref();
  auto const runtime = [](cudaError_t status, char const* what) {
    CHECK(status == cudaSuccess, "%s: %s", what, cudaGetErrorString(status));
  };
  // Rows 0, 1 and 3 hold `written`; row 2 is NULL and its byte is left as
  // allocated. The view starts at row 1: (written[1], NULL, written[3]).
  auto const sliced = [&](rmm::device_buffer& payload, rmm::device_buffer& valid,
                          std::array<std::uint8_t, 4> const& written) {
    payload = rmm::device_buffer{4, stream, mr};
    valid = rmm::device_buffer{sizeof(::cudf::bitmask_type), stream, mr};
    auto* const bytes = static_cast<std::uint8_t*>(payload.data());
    runtime(cudaMemcpyAsync(bytes, written.data(), 2, cudaMemcpyHostToDevice, stream.get()),
            "write rows 0 and 1");
    runtime(cudaMemcpyAsync(bytes + 3, written.data() + 3, 1, cudaMemcpyHostToDevice,
                            stream.get()),
            "write row 3");
    ::cudf::bitmask_type const bits = 0b1011;
    runtime(cudaMemcpyAsync(valid.data(), &bits, sizeof(bits), cudaMemcpyHostToDevice,
                            stream.get()),
            "write validity");
    runtime(cudaStreamSynchronize(stream.get()), "write column");
    return ::cudf::column_view{::cudf::data_type{::cudf::type_id::BOOL8}, 3, bytes,
                             static_cast<::cudf::bitmask_type const*>(valid.data()), 1, 1};
  };
  namespace stage = cugeo::geometry::cudf::detail::stage;
  rmm::device_buffer payload;
  rmm::device_buffer valid;
  {
    auto const mask = sliced(payload, valid, {0, 1, 0, 1});
    rmm::device_buffer keep{3, stream, mr};
    runtime(cudaMemsetAsync(keep.data(), 1, 3, stream.get()), "clear keep");
    stage::and_into(static_cast<std::uint8_t*>(keep.data()), mask, stream);
    std::array<std::uint8_t, 3> kept{};
    runtime(cudaMemcpyAsync(kept.data(), keep.data(), 3, cudaMemcpyDeviceToHost, stream.get()),
            "read keep");
    runtime(cudaStreamSynchronize(stream.get()), "read keep");
    ++g_checks;
    CHECK((kept == std::array<std::uint8_t, 3>{1, 0, 1}), "and_into kept %u %u %u", kept[0],
          kept[1], kept[2]);
  }
  {
    auto const flags = sliced(payload, valid, {0, 0, 0, 1});
    rmm::device_buffer found{sizeof(std::int32_t), stream, mr};
    rmm::device_buffer scratch;
    stage::first_set(flags, static_cast<std::int32_t*>(found.data()), scratch, stream, mr);
    std::int32_t first{-1};
    runtime(cudaMemcpyAsync(&first, found.data(), sizeof(first), cudaMemcpyDeviceToHost,
                            stream.get()),
            "read first");
    runtime(cudaStreamSynchronize(stream.get()), "read first");
    ++g_checks;
    CHECK(first == 2, "first_set found row %d", first);
  }
}

}

int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  Tables tables;
  tables.trip = import_trip(context, 0, oracle::kTripRows);
  tables.zone = import_zone(context);
  // Contiguous chunks [0,17) [17,17) [17,30) [30,48): the empty chunk is
  // admitted by the chunk-stream contract.
  std::vector<std::size_t> const bounds{0, 17, 17, 30, oracle::kTripRows};
  tables.chunks.input_id = sb::kTrip;
  tables.chunks.total_rows = oracle::kTripRows;
  append_chunks(tables.chunks, bounds, [&](std::size_t first, std::size_t last) {
    return import_trip(context, first, last);
  });
  {
    Executor executor{context};
    sections("orientations", [&] { orientations(executor, tables); });
    sections("sparse_sides", [&] { sparse_sides(executor, tables); });
    sections("paging", [&] { paging(executor, tables); });
    sections("pair_results", [&] { pair_results(executor, tables); });
    sections("dwithin_join", [&] { dwithin_join(executor, tables); });
    sections("oracle_topology", [&] { oracle_topology(executor, tables); });
    sections("oracle_dwithin", [&] { oracle_dwithin(executor, tables); });
    sections("oracle_pairs_and_selections", [&] { oracle_pairs_and_selections(executor, tables); });
    sections("oracle_ordered", [&] { oracle_ordered(executor, tables); });
    sections("oracle_two_consumers", [&] { oracle_two_consumers(executor, tables); });
    sections("oracle_consumers", [&] { oracle_consumers(executor, tables); });
    sections("oracle_odd_chunks", [&] { oracle_odd_chunks(executor, tables, context); });
    sections("observed_family_refusals", [&] { observed_family_refusals(executor, tables, context); });
    sections("declared_null_chunks", [&] { declared_null_chunks(executor, tables, context); });
    sections("oracle_pages", [&] { oracle_pages(executor, tables); });
    for (auto const* label : {"sj_q4_within", "sj_sparse_both_pairs", "sj_two_consumers"}) {
      auto const section = std::string{"fault_injection_"} + (label + 3);
      sections(section.c_str(), [&] { fault_injection(executor, tables, context, label); });
    }
    sections("capacity_halving", [&] { capacity_halving(executor, tables, context); });
    sections("cursor_host_exhaustion",
             [&] { cursor_host_exhaustion(executor, tables, context); });
    sections("not_executable", [&] { not_executable(executor, tables, context); });
    sections("chained_joins", [&] { chained_joins(executor, tables); });
    sections("constant_cycle", [&] { constant_cycle(executor, tables); });
    sections("residuals", [&] { residuals(executor, tables); });
    sections("chains", [&] { chains(executor, tables); });
    sections("region_prefilters", [&] { region_prefilters(executor, tables); });
    sections("limit_early_stop", [&] { limit_early_stop(executor, tables); });
    sections("part2_faults_od", [&] {
      part2_faults(executor, tables, context, {"sj2_od_matrix"}, false);
    });
    sections("part2_faults_intra", [&] {
      part2_faults(executor, tables, context, {"sj2_intra_zone"}, false);
    });
    for (std::uint64_t part = 0; part < 2; ++part) {
      auto const name = "part2_faults_chain_" + std::to_string(part);
      sections(name.c_str(), [&] {
        part2_faults(executor, tables, context, {"sj2_chain_region"}, false, {part, 2});
      });
    }
    sections("empty_operand_sides", [&] { empty_operand_sides(executor, context); });
    sections("srid_empty_sides", [&] { srid_empty_sides(executor, context); });
    sections("srid_empty_topology", [&] { srid_empty_topology(executor, context); });
    sections("srid_ordered_topology", [&] { srid_ordered_topology(executor, context); });
    sections("srid_constant_sides", [&] { srid_constant_sides(executor, context); });
    sections("constant_operands", [&] { constant_operands(executor, context); });
    sections("ordered_value_errors", [&] { ordered_value_errors(executor, context); });
    for (std::size_t part = 0; part < kPagedSampledParts; ++part) {
      auto const name = "ordered_value_errors_paged_sampled_" + std::to_string(part);
      sections.named_only(name.c_str(), [&] {
        ordered_value_errors(executor, context, OrderedForm::paged_sampled, part,
                             kPagedSampledParts);
      });
    }
    sections.named_only("ordered_value_errors_joins",
                        [&] { ordered_value_errors(executor, context, OrderedForm::joins); });
    for (std::size_t part = 0; part < kJoinValueErrorParts; ++part) {
      auto const name = "ordered_value_errors_joins_" + std::to_string(part);
      sections.named_only(name.c_str(), [&] {
        ordered_value_errors(executor, context, OrderedForm::joins, part, kJoinValueErrorParts);
      });
    }
    sections("qual_order_leniency", [&] { qual_order_leniency(executor, context); });
    sections("limit_value_errors",
             [&] { limit_value_errors(executor, context, LimitPass::regions); });
    sections("limit_value_errors_grids",
             [&] { limit_value_errors(executor, context, LimitPass::grids); });
    sections("limit_value_errors_partitioned",
             [&] { limit_value_errors(executor, context, LimitPass::partitioned); });
    sections("limit_knn_errors", [&] { limit_knn_errors(executor, context); });
    sections("search_row_bound", [&] { search_row_bound(); });
    sections("search_null_rows", [&] { search_null_rows(); });
    sections("part2_faults", [&] {
      part2_faults(executor, tables, context,
                   {"sj2_od_matrix", "sj2_intra_zone", "sj2_chain_region"}, true);
    });
  }
  sections.finish();
  for (auto* chunk : tables.chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(tables.zone);
  cugeo_geometry_cudf_table_release(tables.trip);
  std::printf("S3 L3a native SPATIAL_JOIN parts 1+2 (host + PostgreSQL oracle): %d checks PASS\n",
              g_checks);
  return 0;
}
