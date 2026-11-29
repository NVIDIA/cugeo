// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_program_builder.hpp"
#include "sdk_fast_path_fault.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "live_stage_join_support.hpp"
#include "stage_plan/stage_runtime.hpp"

#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace {

#include "live_stage_grouped_region_shapes.inc"

struct GraTables final {
  Tables t;
  cugeo_geometry_cudf_table* zone_n{};
  cugeo_geometry_cudf_table* zone_k{};
};

Observed run(Executor& ex, GraTables& g, Shape const& s, bool reduce, bool streamed,
             std::uint64_t capacity,
             std::function<void(stage::StageRuntimeTestHooks&)> const& setup = {}) {
  stage::StageRuntimeTestHooks hooks;
  hooks.spatial_join_page_capacity = capacity;
  if (setup) setup(hooks);
  stage::set_stage_runtime_test_hooks(&hooks);
  StageProgramBuilder b;
  b.result(grouped_region(b, s, reduce));
  auto* zones = s.regions == Regions::kZoneN   ? g.zone_n
                : s.regions == Regions::kZoneK ? g.zone_k
                                               : g.t.zone;
  auto result =
      ex.run(b, {{sb::kZone, zones}, {sb::kTrip, g.t.trip}}, streamed ? &g.t.chunks : nullptr);
  stage::set_stage_runtime_test_hooks(nullptr);
  return {std::move(result), hooks};
}

std::string label(Shape const& s, char const* what, bool streamed, std::uint64_t capacity) {
  return std::string{what} + " " + oracle_of(s) + (s.zones_left ? " zones-left" : "") +
         (streamed ? " streamed" : " resident") + " capacity " + std::to_string(capacity);
}

// Point frames of one execution: the resident relation, or the 4 chunks
// [0,17) [17,17) [17,30) [30,48). A TOP_K Point side is resident.
std::uint64_t point_frames(Shape const& s, bool streamed) {
  return streamed && s.points != Points::kTopK ? 4 : 1;
}

bool ordered(Shape const& s) { return s.tail != Tail::kNone || s.keys == Keys::kNone; }

// Region reduction == oracle == DEFAULT twin (no REDUCE term), resident and
// streamed, at the budget page capacity and at 1 and 3, compared on full
// result rows. `reduced`: the strategy reduces every run and the join forms
// no pair (else no run is reduced and the join pairs every frame).
void expect_reduced(Executor& ex, GraTables& g, Shape const& s, bool reduced = true) {
  for (auto const streamed : {false, true}) {
    for (auto const capacity : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{3}}) {
      auto const strategy = run(ex, g, s, true, streamed, capacity);
      auto const twin = run(ex, g, s, false, streamed, capacity);
      auto const oracle = find_case(oracle_of(s));
      compare_or_status(label(s, "strategy", streamed, capacity), strategy.run, oracle);
      compare_or_status(label(s, "DEFAULT twin", streamed, capacity), twin.run, oracle);
      expect_same(label(s, "strategy == DEFAULT", streamed, capacity), strategy.run, twin.run,
                  ordered(s));
      auto const& h = strategy.hooks;
      auto const frames = point_frames(s, streamed);
      auto const want = reduced ? frames : 0;
      CHECK(h.region_reduction_runs == want && h.region_reduction_declines == 0 &&
                (h.spatial_join_runs == 0) == reduced && twin.hooks.region_reduction_runs == 0,
            "[%s] reduced %llu declined %llu join runs %llu",
            label(s, "strategy runs", streamed, capacity).c_str(),
            static_cast<unsigned long long>(h.region_reduction_runs),
            static_cast<unsigned long long>(h.region_reduction_declines),
            static_cast<unsigned long long>(h.spatial_join_runs));
      ++g_checks;
    }
  }
}

// Every predicate form and operand order, both join input orders (the Q4 /
// Q6 / Q8 / Q10 orientations), INNER. Runs the forms `i`
// with i % kFormParts == part.
constexpr std::size_t kFormParts = 2;

void forms(Executor& ex, GraTables& g, std::size_t part) {
  for (std::size_t i = part; i < std::size(kForms); i += kFormParts) {
    auto const& form = kForms[i];
    for (auto const zones_left : {false, true}) {
      Shape s;
      s.form = form;
      s.zones_left = zones_left;
      expect_reduced(ex, g, s);
    }
  }
}

// Q10: zone LEFT JOIN trip. Unmatched zones reach the AGGREGATE as their one
// null-extended row (COUNT(*) 1, COUNT(t.id) 0, SUM / AVG NULL); a sparse
// Point side is compacted; over an empty one every zone is unmatched; a NULL
// region row is never matched.
void region_preserving_left(Executor& ex, GraTables& g) {
  struct Case final {
    char const* oracle;
    Points points;
    Regions regions;
    std::uint64_t unmatched;
  };
  for (auto const& c : {Case{"gra_q10", Points::kAll, Regions::kZone, 2},
                        Case{"gra_q10_sparse", Points::kSparse, Regions::kZone, 2},
                        Case{"gra_q10_empty", Points::kEmpty, Regions::kZone, 5},
                        Case{"gra_q10_null_region", Points::kAll, Regions::kZoneN, 3}}) {
    Shape s;
    s.oracle = c.oracle;
    s.zones_left = true;
    s.join_kind = CUGEO_GEOMETRY_CUDF_JOIN_LEFT;
    s.points = c.points;
    s.regions = c.regions;
    s.keys = Keys::kIdName;
    s.tail = Tail::kById;
    expect_reduced(ex, g, s);
    for (auto const streamed : {false, true}) {
      auto const strategy = run(ex, g, s, true, streamed, 0);
      CHECK(strategy.hooks.spatial_join_unmatched_rows == c.unmatched,
            "[%s] unmatched rows %llu", label(s, "unmatched", streamed, 0).c_str(),
            static_cast<unsigned long long>(strategy.hooks.spatial_join_unmatched_rows));
    }
  }
  Shape inner;
  inner.oracle = "gra_null_region";
  inner.regions = Regions::kZoneN;
  inner.keys = Keys::kIdName;
  expect_reduced(ex, g, inner);
  Shape keyless;
  keyless.oracle = "gra_keyless_left";
  keyless.zones_left = true;
  keyless.join_kind = CUGEO_GEOMETRY_CUDF_JOIN_LEFT;
  keyless.keys = Keys::kNone;
  keyless.aggregates = Aggregates::kExact;
  expect_reduced(ex, g, keyless);
}

// Q6 (literal prefilter: a selected region index), Q4 (the TOP_K Point
// side: carried Points, compacted), Q8 (DWithin, TOP_K over the groups).
void canonical_shapes(Executor& ex, GraTables& g) {
  Shape q6;
  q6.oracle = "gra_q6";
  q6.regions = Regions::kPrefilter;
  q6.keys = Keys::kIdName;
  expect_reduced(ex, g, q6);
  Shape q4;
  q4.oracle = "gra_q4";
  q4.zones_left = true;
  q4.points = Points::kTopK;
  q4.keys = Keys::kIdName;
  q4.aggregates = Aggregates::kCount;
  q4.tail = Tail::kByCountDesc;
  expect_reduced(ex, g, q4);
  Shape q8;
  q8.oracle = "gra_q8";
  q8.form = kForms[6];
  q8.keys = Keys::kIdName;
  q8.aggregates = Aggregates::kCount;
  q8.tail = Tail::kTop3;
  expect_reduced(ex, g, q8);
}

// SQL keys repeated across region rows (the two 'dup' zones; zone_k's two
// (3, 'dup') rows) or NULL (zone_k) merge into one group, INNER and LEFT.
void keys(Executor& ex, GraTables& g) {
  for (auto const left : {false, true}) {
    Shape names;
    names.oracle = left ? "gra_dup_names_left" : "gra_dup_names";
    names.keys = Keys::kName;
    names.zones_left = left;
    names.join_kind = left ? CUGEO_GEOMETRY_CUDF_JOIN_LEFT : CUGEO_GEOMETRY_CUDF_JOIN_INNER;
    expect_reduced(ex, g, names);
    Shape keyed = names;
    keyed.oracle = left ? "gra_keyed_left" : "gra_keyed";
    keyed.keys = Keys::kIdName;
    keyed.regions = Regions::kZoneK;
    expect_reduced(ex, g, keyed);
  }
}

// One reduced frame whose region rows repeat a key must still fold them into
// one group: resident executions merge a single frame's partials, and a
// LEFT join over an empty Point side folds only its unmatched rows. Both 'dup'
// zones match under Intersects and DWithin. Keyless aggregates (every region
// row one group) likewise, INNER and LEFT, and a keyless INNER COUNT(*)
// whose region side comes from the operands' declared families. Each also
// with every frame declined in turn and with the region index declined.
// Runs the shapes `i` with i % kRepeatedKeyParts == part.
constexpr std::size_t kRepeatedKeyParts = 3;

void repeated_keys_in_one_merge(Executor& ex, GraTables& g, std::size_t part) {
  std::vector<Shape> shapes;
  for (auto const left : {false, true}) {
    for (auto const dwithin : {false, true}) {
      for (auto const zones_left : {false, true}) {
        if (left && !zones_left) continue;
        Shape s;
        s.form = dwithin ? kForms[6] : kForms[2];
        s.oracle = dwithin ? (left ? "gra_dup_names_dwithin_left" : "gra_dup_names_dwithin")
                           : (left ? "gra_dup_names_intersects_left" : "gra_dup_names_intersects");
        s.keys = Keys::kName;
        s.zones_left = zones_left;
        s.join_kind = left ? CUGEO_GEOMETRY_CUDF_JOIN_LEFT : CUGEO_GEOMETRY_CUDF_JOIN_INNER;
        shapes.push_back(s);
      }
    }
  }
  for (auto const regions : {Regions::kZone, Regions::kPrefilter}) {
    Shape s;
    s.oracle = regions == Regions::kZone ? "gra_dup_names_left_empty"
                                         : "gra_dup_names_prefilter_left_empty";
    s.regions = regions;
    s.points = Points::kEmpty;
    s.keys = Keys::kName;
    s.zones_left = true;
    s.join_kind = CUGEO_GEOMETRY_CUDF_JOIN_LEFT;
    shapes.push_back(s);
  }
  for (auto const zones_left : {false, true}) {
    Shape keyless;
    keyless.oracle = "gra_keyless";
    keyless.keys = Keys::kNone;
    keyless.zones_left = zones_left;
    shapes.push_back(keyless);
    Shape intersects = keyless;
    intersects.oracle = "gra_keyless_intersects";
    intersects.form = kForms[2];
    shapes.push_back(intersects);
    Shape count = keyless;
    count.oracle = "gra_keyless_count";
    count.aggregates = Aggregates::kCount;
    shapes.push_back(count);
    Shape contains = count;
    contains.form = kForms[1];
    shapes.push_back(contains);
  }
  Shape keyless_empty;
  keyless_empty.oracle = "gra_keyless_left_empty";
  keyless_empty.keys = Keys::kNone;
  keyless_empty.points = Points::kEmpty;
  keyless_empty.zones_left = true;
  keyless_empty.join_kind = CUGEO_GEOMETRY_CUDF_JOIN_LEFT;
  shapes.push_back(keyless_empty);
  for (std::size_t i = part; i < shapes.size(); i += kRepeatedKeyParts) {
    auto const& s = shapes[i];
    expect_reduced(ex, g, s);
    for (auto const streamed : {false, true}) {
      auto const frames = point_frames(s, streamed);
      for (std::uint64_t decline = 1; decline <= frames + 1; ++decline) {
        auto const strategy = run(ex, g, s, true, streamed, 3, [&](auto& hooks) {
          if (decline > frames) {
            hooks.region_reduction_index_capacity = true;
          } else {
            hooks.region_reduction_run_decline_first = decline;
            hooks.region_reduction_run_decline_count = 1;
          }
        });
        auto const check = label(s, decline > frames ? "index decline" : "frame decline",
                                 streamed, 3) + " attempt " + std::to_string(decline);
        compare_or_status(check, strategy.run, find_case(oracle_of(s)));
      }
    }
  }
}

// The zones ST_Within pairs reach and their trips (the stored gra_q10 rows):
// zones 1, 4 and 5 hold 12, 2 and 17; zones 2 and 3 none.
std::map<std::int64_t, std::int64_t> const kWithinTrips{{1, 12}, {4, 2}, {5, 17}};

// Each result row's first column (an int8 key) -> its second (COUNT(*)),
// or -> 0 without a second column.
std::map<std::int64_t, std::int64_t> keyed(Run const& run) {
  std::map<std::int64_t, std::int64_t> rows;
  if (!run.result) return rows;
  auto const& r = *run.result;
  for (std::size_t row = 0; row < r.rows; ++row) {
    rows[r.columns[0].integer(row)] = r.columns.size() > 1 ? r.columns[1].integer(row) : 0;
  }
  return rows;
}

// Group keys evaluate only on the region rows that reach the AGGREGATE, as
// under DEFAULT: `100 / (zone_id - k)` raises CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO only
// when zone k does. INNER with k = 2 (no pair) groups zones 1, 4 and 5; INNER
// with k = 4 (two pairs) and LEFT with k = 2 (zone 2's null-extended row)
// raise, on both routes, resident and streamed.
void key_errors(Executor& ex, GraTables& g) {
  struct Case final {
    std::int64_t zero_at;
    bool left;
    bool raises;
  };
  for (auto const& c : {Case{2, false, false}, Case{4, false, true}, Case{2, true, true}}) {
    Shape s;
    s.oracle = "gra_key_errors";
    s.keys = Keys::kQuotient;
    s.key_zero = c.zero_at;
    s.aggregates = Aggregates::kCount;
    s.zones_left = c.left;
    s.join_kind = c.left ? CUGEO_GEOMETRY_CUDF_JOIN_LEFT : CUGEO_GEOMETRY_CUDF_JOIN_INNER;
    for (auto const streamed : {false, true}) {
      auto const check = label(s, "key errors", streamed, 0) + " zero at " +
                         std::to_string(c.zero_at);
      auto const strategy = run(ex, g, s, true, streamed, 0);
      auto const twin = run(ex, g, s, false, streamed, 0);
      ++g_checks;
      if (c.raises) {
        CHECK(strategy.run.status == CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO &&
                  twin.run.status == CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO,
              "[%s] statuses %d / %d, want CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO: %s", check.c_str(),
              strategy.run.status, twin.run.status, strategy.run.message.c_str());
        continue;
      }
      expect_same(check, strategy.run, twin.run, false);
      std::map<std::int64_t, std::int64_t> want;
      for (auto const& [zone, trips] : kWithinTrips) want[100 / (zone - c.zero_at)] = trips;
      CHECK(keyed(strategy.run) == want, "[%s] groups differ from the stored rows", check.c_str());
      CHECK(strategy.hooks.region_reduction_runs == point_frames(s, streamed) &&
                strategy.hooks.spatial_join_runs == 0,
            "[%s] reduced %llu, join runs %llu", check.c_str(),
            static_cast<unsigned long long>(strategy.hooks.region_reduction_runs),
            static_cast<unsigned long long>(strategy.hooks.spatial_join_runs));
    }
  }
}

// An AGGREGATE of keys only (GROUP BY zone_id, no aggregate): the zones a
// pair reaches INNER, every zone LEFT, as DEFAULT groups them.
void keys_only(Executor& ex, GraTables& g) {
  for (auto const left : {false, true}) {
    Shape s;
    s.oracle = "gra_keys_only";
    s.aggregates = Aggregates::kNone;
    s.zones_left = left;
    s.join_kind = left ? CUGEO_GEOMETRY_CUDF_JOIN_LEFT : CUGEO_GEOMETRY_CUDF_JOIN_INNER;
    for (auto const streamed : {false, true}) {
      auto const check = label(s, left ? "keys only, LEFT" : "keys only", streamed, 0);
      auto const strategy = run(ex, g, s, true, streamed, 0);
      auto const twin = run(ex, g, s, false, streamed, 0);
      expect_same(check, strategy.run, twin.run, false);
      std::map<std::int64_t, std::int64_t> want;
      for (std::int64_t zone = 1; zone <= 5; ++zone) {
        if (left || kWithinTrips.contains(zone)) want[zone] = 0;
      }
      CHECK(keyed(strategy.run) == want, "[%s] %zu groups differ from the stored zones",
            check.c_str(), keyed(strategy.run).size());
      CHECK(strategy.hooks.region_reduction_runs == point_frames(s, streamed) &&
                strategy.hooks.spatial_join_runs == 0,
            "[%s] reduced %llu, join runs %llu", check.c_str(),
            static_cast<unsigned long long>(strategy.hooks.region_reduction_runs),
            static_cast<unsigned long long>(strategy.hooks.spatial_join_runs));
      ++g_checks;
    }
  }
}

// An Int64 SUM (exact, whatever the reduction's signed-overflow admission
// decides), and a Float64 AVG / SUM: outside the reduction, the join runs
// DEFAULT on every frame, exactly.
void aggregate_types(Executor& ex, GraTables& g) {
  Shape big;
  big.oracle = "gra_big_sum";
  big.form = kForms[2];
  big.aggregates = Aggregates::kBig;
  for (auto const streamed : {false, true}) {
    auto const strategy = run(ex, g, big, true, streamed, 3);
    auto const twin = run(ex, g, big, false, streamed, 3);
    expect_same(label(big, "strategy == DEFAULT", streamed, 3), strategy.run, twin.run, false);
    auto const& h = strategy.hooks;
    CHECK(h.region_reduction_runs + h.region_reduction_declines == point_frames(big, streamed),
          "[%s] reduced %llu declined %llu", label(big, "big", streamed, 3).c_str(),
          static_cast<unsigned long long>(h.region_reduction_runs),
          static_cast<unsigned long long>(h.region_reduction_declines));
    std::fprintf(stderr, "[gra_big_sum %s] reduced %llu declined %llu\n",
                 streamed ? "streamed" : "resident",
                 static_cast<unsigned long long>(h.region_reduction_runs),
                 static_cast<unsigned long long>(h.region_reduction_declines));
  }
  Shape floats;
  floats.oracle = "gra_float_avg";
  floats.aggregates = Aggregates::kFloat;
  expect_reduced(ex, g, floats, false);
  floats.oracle = "gra_float_avg_left";
  floats.zones_left = true;
  floats.join_kind = CUGEO_GEOMETRY_CUDF_JOIN_LEFT;
  expect_reduced(ex, g, floats, false);
}

// Injected declines: a whole run, the prepared reduction of a run
// (cugeo-geometry-cuda's signed-overflow admission), and the region index
// (every run DEFAULT's). Each declined run pairs as DEFAULT in the same
// stream, and the AGGREGATE folds its pairs beside the reduced runs' partial
// groups; LEFT marks of reduced and paired runs combine.
void declines(Executor& ex, GraTables& g) {
  Shape q10;
  q10.oracle = "gra_q10";
  q10.zones_left = true;
  q10.join_kind = CUGEO_GEOMETRY_CUDF_JOIN_LEFT;
  q10.keys = Keys::kIdName;
  q10.tail = Tail::kById;
  Shape inner;
  for (auto const* shape : {&q10, &inner}) {
    auto const& s = *shape;
    for (auto const streamed : {false, true}) {
      auto const frames = point_frames(s, streamed);
      for (std::uint64_t first = 1; first <= frames; ++first) {
        for (auto const reduction : {false, true}) {
          auto const strategy = run(ex, g, s, true, streamed, 3, [&](auto& hooks) {
            if (reduction) {
              hooks.region_reduction_decline_first = first;
              hooks.region_reduction_decline_count = 1;
            } else {
              hooks.region_reduction_run_decline_first = first;
              hooks.region_reduction_run_decline_count = 1;
            }
          });
          auto const check = label(s, reduction ? "reduction decline" : "frame decline",
                                   streamed, 3) + " attempt " + std::to_string(first);
          compare_or_status(check, strategy.run, find_case(oracle_of(s)));
          auto const& h = strategy.hooks;
          // The empty chunk [17,17) never reaches the reduction.
          auto const reached = !reduction || !streamed || first <= 3;
          auto const declined = reached ? std::uint64_t{1} : 0;
          CHECK(h.region_reduction_declines == declined &&
                    h.region_reduction_runs + h.region_reduction_declines == frames,
                "[%s] reduced %llu declined %llu", check.c_str(),
                static_cast<unsigned long long>(h.region_reduction_runs),
                static_cast<unsigned long long>(h.region_reduction_declines));
          ++g_checks;
        }
      }
      auto const strategy = run(ex, g, s, true, streamed, 3, [](auto& hooks) {
        hooks.region_reduction_index_capacity = true;
      });
      auto const check = label(s, "index decline", streamed, 3);
      compare_or_status(check, strategy.run, find_case(oracle_of(s)));
      auto const& h = strategy.hooks;
      // The first run declines the index; every later one is DEFAULT's.
      CHECK(h.region_reduction_runs == 0 && h.region_reduction_declines == frames,
            "[%s] reduced %llu declined %llu", check.c_str(),
            static_cast<unsigned long long>(h.region_reduction_runs),
            static_cast<unsigned long long>(h.region_reduction_declines));
      ++g_checks;
    }
  }
}

// The last trip chunk's first pull is refused for device memory: the input
// reclaim reaches the AGGREGATE's state, which spills, and the same chunk is
// pulled again; the result is that of the unrefused run.
void input_reclaim(Executor& ex, GraTables& g) {
  Shape q10;
  q10.oracle = "gra_q10_sparse";
  q10.zones_left = true;
  q10.join_kind = CUGEO_GEOMETRY_CUDF_JOIN_LEFT;
  q10.points = Points::kSparse;
  q10.keys = Keys::kIdName;
  q10.tail = Tail::kById;
  auto& chunks = g.t.chunks;
  auto const baseline = run(ex, g, q10, true, true, 3);
  chunks.exhaust_chunk = chunks.tables.size() - 1;
  chunks.exhaust_pulls = 1;
  auto const refused = run(ex, g, q10, true, true, 3);
  auto const exhausted = chunks.exhausted;
  chunks.exhaust_chunk = 0;
  chunks.exhaust_pulls = 0;
  auto const name = label(q10, "input reclaim", true, 3);
  expect_same(name, refused.run, baseline.run, true);
  compare_or_status(name, refused.run, find_case(oracle_of(q10)));
  ++g_checks;
  CHECK(exhausted == 1 && refused.hooks.input_reclaims == 1 &&
            refused.hooks.hull.spilled_rows != 0 && baseline.hooks.hull.spilled_rows == 0,
        "[%s] refused %zu, reclaims %llu, spilled %llu rows (baseline %llu)", name.c_str(),
        exhausted, static_cast<unsigned long long>(refused.hooks.input_reclaims),
        static_cast<unsigned long long>(refused.hooks.hull.spilled_rows),
        static_cast<unsigned long long>(baseline.hooks.hull.spilled_rows));
}

// Every provider call of a reduced execution fails once, in process: the
// execution is CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, leaks no provider bytes, and the next
// one is exact. Q10 (LEFT marks), Q10 with a declined run (paired and
// reduced runs mixed), Q6 (region selection), Q4 (compacted Points).
void faults(Executor& ex, GraTables& g, Context const& context) {
  auto const baseline = context.spatial_owned_bytes();
  Shape q10;
  q10.oracle = "gra_q10_sparse";
  q10.zones_left = true;
  q10.join_kind = CUGEO_GEOMETRY_CUDF_JOIN_LEFT;
  q10.points = Points::kSparse;
  q10.keys = Keys::kIdName;
  q10.tail = Tail::kById;
  Shape q6;
  q6.oracle = "gra_q6";
  q6.regions = Regions::kPrefilter;
  q6.keys = Keys::kIdName;
  Shape q4;
  q4.oracle = "gra_q4";
  q4.points = Points::kTopK;
  q4.keys = Keys::kIdName;
  q4.aggregates = Aggregates::kCount;
  q4.tail = Tail::kByCountDesc;
  struct Case final {
    Shape const* shape;
    bool declined_frame;
  };
  for (auto const& c : {Case{&q10, false}, Case{&q10, true}, Case{&q6, false}, Case{&q4, false}}) {
    for (auto const streamed : {false, true}) {
      auto const& s = *c.shape;
      auto const name = label(s, c.declined_frame ? "faults with a declined frame" : "faults",
                              streamed, 3);
      inject_every_spatial_call(
          name, 4,
          [&](std::uint64_t n) {
            auto observed = run(ex, g, s, true, streamed, 3, [&](auto& hooks) {
              hooks.faults.fail_spatial_call = n;
              if (c.declined_frame) {
                hooks.region_reduction_run_decline_first = streamed ? 3 : 1;
                hooks.region_reduction_run_decline_count = 1;
              }
            });
            return FaultRun{std::move(observed.run), observed.hooks.faults.spatial_calls};
          },
          [&](std::string const& check, Run const& result) {
            compare_or_status(check, result, find_case(oracle_of(s)));
          },
          [&] { return static_cast<std::int64_t>(context.spatial_owned_bytes() - baseline); });
    }
  }
  CHECK(context.spatial_owned_bytes() == baseline, "region reduction faults: final baseline");
}

void sdk_statuses(Executor& ex, GraTables& g, bool exhaustive) {
  using namespace sdk_fast_path_fault;
  for (auto entry : {Entry::index, Entry::selected_index, Entry::reduce}) {
    Shape shape;
    if (entry == Entry::selected_index) {
      shape.oracle = "gra_q6";
      shape.regions = Regions::kPrefilter;
      shape.keys = Keys::kIdName;
    }
    for (auto streamed : {false, true}) {
      for (auto const& fault : sdk_decode_fault::kFaults) {
        if (!exhaustive && fault.status != CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED &&
            fault.status != CUGEO_GEOMETRY_CUDA_SUCCESS) continue;
        for (auto publish : {false, true}) {
          if (publish && fault.status == CUGEO_GEOMETRY_CUDA_SUCCESS) continue;
          auto const check = std::string{"grouped SDK "} + fault.name;
          {
            Armed injection{entry, fault, publish};
            auto const got = run(ex, g, shape, true, streamed, 3);
            CHECK(injection.fired, "[%s] injection not reached", check.c_str());
            if (!publish && sdk_status_expectations::declines(fault.status)) {
              compare_or_status(check, got.run, find_case(oracle_of(shape)));
              CHECK(got.hooks.region_reduction_declines != 0,
                    "[%s] no declined run", check.c_str());
            } else {
              auto const want = sdk_status_expectations::expected(
                  fault.status, &cugeo::geometry::cudf::detail::SdkStatusMap::spatial);
              CHECK(got.run.status == want && !got.run.result,
                    "[%s] status %d want %d", check.c_str(), got.run.status, want);
            }
            ++g_checks;
          }
          compare_or_status(check + " then clean",
                            run(ex, g, shape, true, streamed, 3).run,
                            find_case(oracle_of(shape)));
        }
      }
    }
  }
}

// A real index over a copy of the regions under another identity (the same
// rows and extent) carries a key version that is not the regions' identity:
// the whole or the selected preparation (`entry`) refuses it as
// CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH with every provider byte released, and the next
// execution is exact.
void other_geometry_index(Executor& ex, GraTables& g, Context const& context,
                          sdk_fast_path_fault::Entry entry) {
  using namespace sdk_fast_path_fault;
  auto const baseline = context.spatial_owned_bytes();
  Shape shape;
  if (entry == Entry::selected_index) {
    shape.oracle = "gra_q6";
    shape.regions = Regions::kPrefilter;
    shape.keys = Keys::kIdName;
  }
  for (auto streamed : {false, true}) {
    auto const check = std::string{"grouped index over another geometry, "} +
                       (entry == Entry::index ? "whole" : "selected") +
                       (streamed ? ", streamed" : "");
    {
      OtherGeometry injection{entry};
      auto const got = run(ex, g, shape, true, streamed, 3);
      CHECK(injection.fired, "[%s] injection not reached", check.c_str());
      CHECK(got.run.status == CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH && !got.run.result,
            "[%s] status %d want CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH", check.c_str(), got.run.status);
      ++g_checks;
    }
    CHECK(context.spatial_owned_bytes() == baseline, "[%s] provider bytes held", check.c_str());
    compare_or_status(check + " then clean", run(ex, g, shape, true, streamed, 3).run,
                      find_case(oracle_of(shape)));
  }
}

}

int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  GraTables g;
  g.t.trip = import_trip(context, 0, oracle::kTripRows);
  g.t.zone = import_zone(context);
  g.zone_n = import_zones(
      context, oracle::kZoneNullRows,
      {std::begin(oracle::kZoneNullId), std::end(oracle::kZoneNullId)},
      slice(oracle::kZoneNullName, 0, oracle::kZoneNullRows),
      slice(oracle::kZoneNullBoundaryWkb, 0, oracle::kZoneNullRows), false);
  g.zone_k = import_zones(
      context, oracle::kZoneKeyedRows,
      {std::begin(oracle::kZoneKeyedId), std::end(oracle::kZoneKeyedId)},
      slice(oracle::kZoneKeyedName, 0, oracle::kZoneKeyedRows),
      slice(oracle::kZoneKeyedBoundaryWkb, 0, oracle::kZoneKeyedRows), true);
  std::vector<std::size_t> const bounds{0, 17, 17, 30, oracle::kTripRows};
  g.t.chunks.input_id = sb::kTrip;
  g.t.chunks.total_rows = oracle::kTripRows;
  append_chunks(g.t.chunks, bounds, [&](std::size_t first, std::size_t last) {
    return import_trip(context, first, last);
  });
  {
    Executor executor{context};
    for (std::size_t part = 0; part < kFormParts; ++part) {
      auto const name = "forms_" + std::to_string(part);
      sections(name.c_str(), [&] { forms(executor, g, part); });
    }
    sections("region_preserving_left", [&] { region_preserving_left(executor, g); });
    sections("canonical_shapes", [&] { canonical_shapes(executor, g); });
    sections("keys", [&] { keys(executor, g); });
    for (std::size_t part = 0; part < kRepeatedKeyParts; ++part) {
      auto const name = "repeated_keys_in_one_merge_" + std::to_string(part);
      sections(name.c_str(), [&] { repeated_keys_in_one_merge(executor, g, part); });
    }
    sections("aggregate_types", [&] { aggregate_types(executor, g); });
    sections("key_errors", [&] { key_errors(executor, g); });
    sections("keys_only", [&] { keys_only(executor, g); });
    sections("declines", [&] { declines(executor, g); });
    sections("sdk_statuses", [&] { sdk_statuses(executor, g, true); });
    sections("sdk_statuses_merge", [&] { sdk_statuses(executor, g, false); });
    sections("faults", [&] { faults(executor, g, context); });
    sections("input_reclaim", [&] { input_reclaim(executor, g); });
    sections("other_geometry_whole_index", [&] {
      other_geometry_index(executor, g, context, sdk_fast_path_fault::Entry::index);
    });
    sections("other_geometry_selected_index", [&] {
      other_geometry_index(executor, g, context, sdk_fast_path_fault::Entry::selected_index);
    });
  }
  sections.finish();
  for (auto* chunk : g.t.chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(g.zone_k);
  cugeo_geometry_cudf_table_release(g.zone_n);
  cugeo_geometry_cudf_table_release(g.t.zone);
  cugeo_geometry_cudf_table_release(g.t.trip);
  std::printf("SPATIAL_JOIN region reduction (PostgreSQL oracle + DEFAULT twin): %d checks PASS\n",
              g_checks);
  return 0;
}
