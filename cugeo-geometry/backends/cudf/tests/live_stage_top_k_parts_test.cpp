// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A resident TOP_K folding the finish parts of a grouped AGGREGATE into its
// winners (StageRuntime::top_k_of_parts) on the GPU, through the public C
// ABI, against PostgreSQL / PostGIS
// (top_k_parts_aggregate, top_k_parts_hull in stage_oracle.inc). Under ties
// at the limit it is compared with the TOP_K reading the whole input
// (StageRuntimeTestHooks::top_k_whole_input), any tied group completing it.
#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "live_stage_join_support.hpp"
#include "live_stage_tables.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace {

constexpr std::uint32_t kAggKey = 900;
constexpr std::uint32_t kAggRows = 901;
constexpr std::uint32_t kAggSum = 902;
constexpr std::uint32_t kAggCollect = 903;
constexpr std::uint32_t kOutKey = 910;
constexpr std::uint32_t kOutValue = 911;
constexpr std::uint32_t kOutRows = 912;

using Program = std::function<void(StageProgramBuilder&)>;

std::uint64_t read_trip(StageProgramBuilder& b) {
  return b.read(sb::kTrip, sb::kTripRows,
                sb::trip_fields({trip::kRkey, trip::kPassengers, trip::kPickupWkb}));
}

// The stages between the aggregate and the TOP_K: kHaving's HAVING
// (count(*) > 0) keeps every group, kNoGroupProject's (count(*) < 0) none.
enum class Above : std::uint8_t { kNone, kProject, kHaving, kHavingProject, kNoGroupProject };

// SELECT rkey, count(*), sum(passengers) FROM trip GROUP BY rkey, then
// ORDER BY count DESC (, rkey NULLS FIRST when `total`) LIMIT `limit`.
Program aggregate_top_k(Above above, bool total, std::uint64_t limit) {
  return [=](StageProgramBuilder& b) {
    auto const rows = read_trip(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    auto relation = b.aggregate(
        rows, {b.field_in(rows, trip::kRkey)},
        {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)},
         {sb::AggKind::SUM, b.field_in(rows, trip::kPassengers), sb::int64(true)}},
        {{kAggKey, "rkey", sb::int64(true)},
         {kAggRows, "rows", sb::int64(false)},
         {kAggSum, "passengers", sb::int64(true)}});
    std::uint32_t key = kAggKey;
    std::uint32_t count = kAggRows;
    if (above != Above::kNone && above != Above::kProject) {
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const zero = b.literal(sb::int64(false), true, 0);
      auto const count_rows = b.field_in(relation, kAggRows);
      relation = b.filter(
          relation, sb::compare(b, "core:less_than", "int64",
                                above == Above::kNoGroupProject
                                    ? std::vector<std::uint64_t>{count_rows, zero}
                                    : std::vector<std::uint64_t>{zero, count_rows}));
    }
    if (above != Above::kNone && above != Above::kHaving) {
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      relation = b.project(relation,
                           {b.field_in(relation, kAggKey), b.field_in(relation, kAggRows),
                            b.field_in(relation, kAggSum)},
                           {{kOutKey, "rkey", sb::int64(true)},
                            {kOutRows, "rows", sb::int64(false)},
                            {kOutValue, "passengers", sb::int64(true)}});
      key = kOutKey;
      count = kOutRows;
    }
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
    std::vector<sb::KeySpec> order{{b.field_in(relation, count), true, false}};
    if (total) order.push_back({b.field_in(relation, key), false, true});
    b.result(b.top_k(relation, order, limit));
  };
}

// SELECT rkey, ST_Area(ST_ConvexHull(ST_Collect(pickup))), count(*) FROM
// trip GROUP BY rkey, then ORDER BY area DESC NULLS LAST (, rkey NULLS FIRST
// when `total`) LIMIT `limit`: AGGREGATE, PROJECT and TOP_K stages, the
// AGGREGATE under its hull-members strategy when `terms` (a VALUE demand
// term for the hull), with complete members otherwise.
Program hull_top_k(bool terms, bool total, std::uint64_t limit) {
  return [=](StageProgramBuilder& b) {
    auto const rows = read_trip(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    auto const geometry = pickup_of(b, rows);
    auto collected = b.occurrence_type(geometry);
    collected.nullable = true;
    auto const grouped = b.aggregate(rows, {b.field_in(rows, trip::kRkey)},
                                     {{sb::AggKind::COLLECT, geometry, collected},
                                      {sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                                     {{kAggKey, "rkey", sb::int64(true)},
                                      {kAggCollect, "collected", collected},
                                      {kAggRows, "rows", sb::int64(false)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    std::uint64_t hull = 0;
    auto const projected =
        b.project(grouped,
                  {b.field_in(grouped, kAggKey),
                   sb::hull_area(b, b.field_in(grouped, kAggCollect), &hull),
                   b.field_in(grouped, kAggRows)},
                  {{kOutKey, "rkey", sb::int64(true)},
                   {kOutValue, "area", sb::float64(true)},
                   {kOutRows, "rows", sb::int64(false)}});
    if (terms) b.demand(CUGEO_GEOMETRY_CUDF_DEMAND_VALUE, grouped, hull);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
    std::vector<sb::KeySpec> order{{b.field_in(projected, kOutValue), true, false}};
    if (total) order.push_back({b.field_in(projected, kOutKey), false, true});
    b.result(b.top_k(projected, order, limit));
  };
}

// Where a guarded HAVING's FILTER stage sits between the aggregate and the
// TOP_K: the stage under the TOP_K, under a PROJECT stage, or under another
// FILTER stage.
enum class Guarded : std::uint8_t { kTop, kUnderProject, kUnderFilter };

// SELECT rkey, count(*), sum(passengers / (passengers - passengers)) FROM
// trip GROUP BY rkey HAVING count(*) > 0 AND $1 ORDER BY count DESC LIMIT 4:
// the SUM's argument divides by zero on every row with passengers. `at`
// places the FILTER of `$1`; kUnderFilter tests count(*) > 0 in the FILTER
// above it. Without `top_k` the chain's last stage is the result, unordered.
Program guarded_top_k(Guarded at, bool top_k = true) {
  return [=](StageProgramBuilder& b) {
    auto const rows = read_trip(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    auto const passengers = b.field_in(rows, trip::kPassengers);
    auto const zero =
        b.call("core:subtract", "int32_int32", {passengers, passengers}, sb::int32(true));
    auto const quotient =
        b.call("core:divide", "int32_int32", {passengers, zero}, sb::int32(true));
    auto relation = b.aggregate(rows, {b.field_in(rows, trip::kRkey)},
                                {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)},
                                 {sb::AggKind::SUM, quotient, sb::int64(true)}},
                                {{kAggKey, "rkey", sb::int64(true)},
                                 {kAggRows, "rows", sb::int64(false)},
                                 {kAggSum, "quotients", sb::int64(true)}});
    auto const some_rows = [&](std::uint64_t input) {
      return sb::compare(b, "core:less_than", "int64",
                         {b.literal(sb::int64(false), true, 0), b.field_in(input, kAggRows)});
    };
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const enabled = b.parameter("enabled", sb::boolean(true));
    relation = b.filter(relation, at == Guarded::kUnderFilter
                                      ? enabled
                                      : sb::and_(b, some_rows(relation), enabled));
    std::uint32_t count = kAggRows;
    if (at == Guarded::kUnderFilter) {
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      relation = b.filter(relation, some_rows(relation));
    }
    if (at == Guarded::kUnderProject) {
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      relation = b.project(relation,
                           {b.field_in(relation, kAggKey), b.field_in(relation, kAggRows),
                            b.field_in(relation, kAggSum)},
                           {{kOutKey, "rkey", sb::int64(true)},
                            {kOutRows, "rows", sb::int64(false)},
                            {kOutValue, "quotients", sb::int64(true)}});
      count = kOutRows;
    }
    if (!top_k) {
      b.result(relation);
      return;
    }
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
    b.result(b.top_k(relation, {{b.field_in(relation, count), true, false}}, 4));
  };
}

struct TripTables final {
  cugeo_geometry_cudf_table* trip{};
  Chunks chunks;
};

// How the aggregate states are laid out and what the run injects.
struct Mode final {
  std::string name;
  bool partition{};
  bool spill{};
  ::cudf::size_type frame_row_bound{};
  std::uint64_t fold_failures{};
  std::uint64_t merge_failures{};
};

Observed run(Executor& ex, TripTables& t, Program const& build, bool streamed, Mode const& mode,
             bool whole_input) {
  stage::StageRuntimeTestHooks hooks;
  if (mode.partition) {
    hooks.hull_partition_bits = 3;
    hooks.hull_spill_ranges = mode.spill ? ~std::uint64_t{0} : 0;
    hooks.hull_finish_ranges = 1;
    hooks.hull_finish_batch_rows = 2;
    hooks.merge_rows = 2;
  }
  hooks.frame_row_bound = mode.frame_row_bound;
  hooks.top_k_whole_input = whole_input;
  hooks.top_k_fold_failures = mode.fold_failures;
  hooks.top_k_merge_failures = mode.merge_failures;
  stage::set_stage_runtime_test_hooks(&hooks);
  StageProgramBuilder b;
  build(b);
  auto observed = ex.run(b, {{sb::kTrip, t.trip}}, streamed ? &t.chunks : nullptr);
  stage::set_stage_runtime_test_hooks(nullptr);
  return {std::move(observed), hooks};
}

struct Shape final {
  char const* name;
  char const* oracle;
  // The program over ORDER BY with (`total`) or without a total order and
  // its LIMIT; `limit` and `tie_limit` the limits the two orders run with.
  std::function<Program(bool total, std::uint64_t limit)> program;
  std::uint64_t limit;
  std::uint64_t tie_limit;
  CompareOptions options;
  // Per result column, its oracle type tag (native_cell).
  char const* types;
};

// Any LIMIT larger than the trip table's groups.
constexpr std::uint64_t kEveryGroup = std::uint64_t{1} << 20;

// `got` and `want`, two runs of one ORDER BY `key` LIMIT program whose groups
// (column 0) are distinct, and `every`, the program without the LIMIT: the
// same keys in order, the same rows wherever the key is above the last
// row's, and at the last key any tied groups, each a row of `every`.
void same_up_to_ties(std::string const& label, Run const& got, Run const& want, Run const& every,
                     std::size_t key, char const* types) {
  ++g_checks;
  CHECK(got.status == CUGEO_GEOMETRY_CUDF_SUCCESS && want.status == CUGEO_GEOMETRY_CUDF_SUCCESS &&
            every.status == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "[%s] status %d / %d / %d", label.c_str(), got.status, want.status, every.status);
  auto const rows = [&](Run const& run) {
    std::vector<std::vector<std::string>> out(run.result->rows);
    for (std::size_t c = 0; c < run.result->columns.size(); ++c) {
      for (std::size_t r = 0; r < out.size(); ++r) {
        out[r].push_back(native_cell(run.result->columns[c], r, types[c]));
      }
    }
    return out;
  };
  auto const a = rows(got);
  auto const b = rows(want);
  auto const all = rows(every);
  CHECK(a.size() == b.size() && !a.empty(), "[%s] %zu rows, want %zu", label.c_str(), a.size(),
        b.size());
  std::multiset<std::vector<std::string>> above_a, above_b;
  std::set<std::string> groups;
  for (std::size_t r = 0; r < a.size(); ++r) {
    CHECK(a[r][key] == b[r][key], "[%s] row %zu key %s, want %s", label.c_str(), r,
          a[r][key].c_str(), b[r][key].c_str());
    CHECK(groups.insert(a[r][0]).second, "[%s] group %s twice", label.c_str(), a[r][0].c_str());
    if (a[r][key] == a.back()[key]) {
      CHECK(std::find(all.begin(), all.end(), a[r]) != all.end(),
            "[%s] row %zu (group %s) is no tied row of the whole relation", label.c_str(), r,
            a[r][0].c_str());
      continue;
    }
    above_a.insert(a[r]);
    above_b.insert(b[r]);
  }
  CHECK(above_a == above_b, "[%s] rows above the last key differ", label.c_str());
}

std::vector<Shape> shapes() {
  return {
      {"aggregate", "top_k_parts_aggregate",
       [](bool total, std::uint64_t limit) {
         return aggregate_top_k(Above::kNone, total, limit);
       },
       4, 4, {}, "iii"},
      {"aggregate, project", "top_k_parts_aggregate",
       [](bool total, std::uint64_t limit) {
         return aggregate_top_k(Above::kProject, total, limit);
       },
       4, 4, {}, "iii"},
      {"aggregate, having", "top_k_parts_aggregate",
       [](bool total, std::uint64_t limit) {
         return aggregate_top_k(Above::kHaving, total, limit);
       },
       4, 4, {}, "iii"},
      {"aggregate, having, project", "top_k_parts_aggregate",
       [](bool total, std::uint64_t limit) {
         return aggregate_top_k(Above::kHavingProject, total, limit);
       },
       4, 4, {}, "iii"},
      {"hull, hull members", "top_k_parts_hull",
       [](bool total, std::uint64_t limit) { return hull_top_k(true, total, limit); }, 3, 2,
       CompareOptions{{1}, {}, {}}, "ifi"},
      {"hull, complete members", "top_k_parts_hull",
       [](bool total, std::uint64_t limit) { return hull_top_k(false, total, limit); }, 3, 2,
       CompareOptions{{1}, {}, {}}, "ifi"},
  };
}

void layouts(Executor& ex, TripTables& t) {
  Mode const modes[] = {{"whole"},
                        {"partitioned", true},
                        {"partitioned, spilled", true, true},
                        {"partitioned, part retried", true, false, 0, 1},
                        {"partitioned, merge retried", true, false, 0, 0, 1}};
  for (auto const& shape : shapes()) {
    for (auto const& mode : modes) {
      for (auto const streamed : {false, true}) {
        auto const label = std::string{shape.name} + " (" + mode.name + ", " +
                           (streamed ? "streamed" : "resident") + ")";
        auto const folded = run(ex, t, shape.program(true, shape.limit), streamed, mode, false);
        compare_case(label, folded.run, find_case(shape.oracle), shape.options);
        CHECK(folded.hooks.top_k_fold_failures == 0 && folded.hooks.top_k_merge_failures == 0,
              "[%s] %llu + %llu injected failures left", label.c_str(),
              static_cast<unsigned long long>(folded.hooks.top_k_fold_failures),
              static_cast<unsigned long long>(folded.hooks.top_k_merge_failures));
        // A failed merge, injected or the allocator's, leaves the winners
        // holding the frames they held before the add, which the retry then
        // runs again.
        CHECK(mode.merge_failures == 0 || !folded.hooks.top_k_merge_rollbacks.empty(),
              "[%s] no failed merge recorded", label.c_str());
        for (auto const& [before, after] : folded.hooks.top_k_merge_rollbacks) {
          CHECK(after == before, "[%s] %llu frames held after a failed merge, %llu before",
                label.c_str(), static_cast<unsigned long long>(after),
                static_cast<unsigned long long>(before));
        }
        CHECK(!mode.partition || folded.hooks.hull.folded_parts > 1, "[%s] %llu parts folded",
              label.c_str(), static_cast<unsigned long long>(folded.hooks.hull.folded_parts));
        g_checks += 2;
        // Ties at the limit: the TOP_K over the whole concatenated input. Group
        // order differs between executions, so a tie may complete differently.
        auto const ties = shape.program(false, shape.tie_limit);
        auto const tied = run(ex, t, ties, streamed, mode, false);
        Mode const whole_mode{mode.name, mode.partition, mode.spill};
        auto const whole = run(ex, t, ties, streamed, whole_mode, true);
        auto const every =
            run(ex, t, shape.program(false, kEveryGroup), streamed, whole_mode, true);
        CHECK(whole.hooks.hull.folded_parts == 0, "[%s] the whole input folded parts",
              label.c_str());
        ++g_checks;
        same_up_to_ties(label + " ties", tied.run, whole.run, every.run, 1, shape.types);
      }
    }
  }
}

// Under a frame bound below the group count, the TOP_K cannot hold its whole
// input; folding, it holds fewer than 2 * limit rows at once.
void bounded(Executor& ex, TripTables& t) {
  for (auto const& shape : shapes()) {
    for (auto const spill : {false, true}) {
      for (auto const streamed : {false, true}) {
        Mode const mode{"bounded", true, spill, 12};
        auto const label = std::string{shape.name} + " (frame bound 12" +
                           (spill ? ", spilled, " : ", ") +
                           (streamed ? "streamed" : "resident") + ")";
        auto const whole = run(ex, t, shape.program(true, shape.limit), streamed, mode, true);
        CHECK(whole.run.status == CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED,
              "[%s] whole input: status %d (%s), want CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED", label.c_str(),
              whole.run.status, whole.run.message.c_str());
        auto const folded = run(ex, t, shape.program(true, shape.limit), streamed, mode, false);
        compare_case(label, folded.run, find_case(shape.oracle), shape.options);
        CHECK(folded.hooks.hull.folded_parts > 1, "[%s] %llu parts folded", label.c_str(),
              static_cast<unsigned long long>(folded.hooks.hull.folded_parts));
        g_checks += 2;
      }
    }
  }
}

// A HAVING whose parameter conjunct is false or NULL rejects its FILTER
// stage, wherever it sits between the aggregate and the TOP_K, or inside a
// part chain the result reads: no row is demanded, so the aggregate below
// it is never read and its division by zero is not raised, folding or
// reading the whole input, resident or streamed (AGENTS.md, "The reference
// defines semantics"). A true conjunct demands the groups, and the error is
// raised either way.
void guarded(Executor& ex, TripTables& t) {
  std::string const name = "enabled";
  auto const type = sb::boolean(true);
  struct Place final {
    Guarded at;
    bool top_k;
    char const* where;
  };
  for (auto const& [at, top_k, where] :
       {Place{Guarded::kTop, true, "under the TOP_K"},
        Place{Guarded::kUnderProject, true, "under a PROJECT"},
        Place{Guarded::kUnderFilter, true, "under a FILTER"},
        Place{Guarded::kUnderProject, false, "under a PROJECT, no TOP_K"},
        Place{Guarded::kUnderFilter, false, "under a FILTER, no TOP_K"}}) {
    for (auto const& [bound, enabled] : {std::pair{"false", std::optional<bool>{false}},
                                        std::pair{"NULL", std::optional<bool>{}},
                                        std::pair{"true", std::optional<bool>{true}}}) {
      auto value = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parameter_value);
      value.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN;
      value.nullable = 1;
      value.valid = enabled.has_value() ? 1 : 0;
      value.type_digest = sb::type_digest(type);
      value.name = {reinterpret_cast<std::uint8_t const*>(name.data()), name.size()};
      value.value_bits = enabled.value_or(false) ? 1 : 0;
      ex.parameters = {value};
      for (auto const& [streamed, whole_input] :
           {std::pair{false, false}, std::pair{false, true}, std::pair{true, false},
            std::pair{true, true}}) {
        auto const label = std::string{"guarded HAVING "} + where + ", $1 " + bound +
                           (streamed ? ", streamed" : ", resident") +
                           (whole_input ? ", whole input" : ", folded");
        auto const observed =
            run(ex, t, guarded_top_k(at, top_k), streamed, Mode{"whole"}, whole_input);
        if (enabled.value_or(false)) {
          CHECK(observed.run.status == CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO, "[%s] status %d (%s), want %d",
                label.c_str(), observed.run.status, observed.run.message.c_str(),
                CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO);
        } else {
          CHECK(observed.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && observed.run.result->rows == 0,
                "[%s] status %d (%s), want no row", label.c_str(), observed.run.status,
                observed.run.message.c_str());
          CHECK(observed.hooks.hull.folded_parts == 0, "[%s] %llu parts folded",
                label.c_str(),
                static_cast<unsigned long long>(observed.hooks.hull.folded_parts));
        }
        g_checks += 2;
      }
    }
  }
  ex.parameters.clear();
}

// A HAVING that keeps no group over many finish parts: every part folds to
// no row, the TOP_K holds no more frames than TopKWinners bounds (its limit
// plus one) and answers no row, resident and streamed, its state whole,
// partitioned and spilled.
void no_group(Executor& ex, TripTables& t) {
  Mode const modes[] = {{"whole"}, {"partitioned", true}, {"partitioned, spilled", true, true}};
  for (auto const& mode : modes) {
    for (auto const streamed : {false, true}) {
      auto const label = std::string{"no group ("} + mode.name + ", " +
                         (streamed ? "streamed" : "resident") + ")";
      auto const folded =
          run(ex, t, aggregate_top_k(Above::kNoGroupProject, true, 4), streamed, mode, false);
      CHECK(folded.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && folded.run.result->rows == 0,
            "[%s] status %d (%s), want no row", label.c_str(), folded.run.status,
            folded.run.message.c_str());
      CHECK(!mode.partition || folded.hooks.hull.folded_parts > 1, "[%s] %llu parts folded",
            label.c_str(), static_cast<unsigned long long>(folded.hooks.hull.folded_parts));
      CHECK(folded.hooks.hull.top_k_held_parts <= 4 + 1, "[%s] %llu frames held at once",
            label.c_str(), static_cast<unsigned long long>(folded.hooks.hull.top_k_held_parts));
      g_checks += 3;
    }
  }
}

// Under a device budget below the aggregate's whole output: SELECT k,
// count(*), sum(v) FROM nums GROUP BY k HAVING count(*) > 1 ORDER BY sum
// DESC LIMIT 3 over 2^22 groups of two rows, whose kept rows (about 100 MB)
// pass the 64 MiB relational envelope. Folded, the TOP_K holds fewer than six
// rows and the state spills and finishes in ranges, so the query answers;
// reading its input whole, the concatenated HAVING output does not fit. The
// context admits a chunk's rows and every chunk's input bytes; its
// relational envelope is the default one.
void budget() {
  ContextResources resources;
  resources.maximum_rows = std::uint64_t{1} << 20;
  resources.input_device_bytes = 256 * kMiB;
  resources.composite_device_bytes = resources.input_device_bytes +
                                     resources.spatial_device_bytes +
                                     resources.relational_device_bytes +
                                     resources.export_device_bytes + 16;
  Context context{resources};
  Executor ex{context};
  constexpr std::uint64_t kGroups = std::uint64_t{1} << 22;
  constexpr std::uint32_t kNumKey = 950;
  constexpr std::uint32_t kNumValue = 951;
  constexpr std::uint64_t kChunkRows = std::uint64_t{1} << 20;
  // Row i < kGroups is key i with value i; row kGroups + i is key i with 0;
  // streamed in chunks of kChunkRows.
  Chunks chunks;
  chunks.input_id = "nums";
  chunks.total_rows = 2 * kGroups;
  std::vector<std::size_t> bounds;
  for (std::uint64_t row = 0; row <= 2 * kGroups; row += kChunkRows) bounds.push_back(row);
  append_chunks(chunks, bounds, [&](std::size_t begin, std::size_t end) {
    std::vector<std::optional<std::int64_t>> keys;
    std::vector<std::optional<std::int32_t>> values;
    for (auto i = begin; i < end; ++i) {
      keys.emplace_back(static_cast<std::int64_t>(i % kGroups));
      values.emplace_back(i < kGroups ? static_cast<std::int32_t>(i) : 0);
    }
    TableImport table(context, end - begin);
    table.fixed<std::int64_t>(kNumKey, "k", sb::int64(false), keys);
    table.fixed<std::int32_t>(kNumValue, "v", sb::int32(false), values);
    return table.import("nums", "nums_rows");
  });
  Program const program = [&](StageProgramBuilder& b) {
    auto const rows = b.read("nums", "nums_rows",
                             {{kNumKey, "k", sb::int64(false)}, {kNumValue, "v", sb::int32(false)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    auto relation = b.aggregate(
        rows, {b.field_in(rows, kNumKey)},
        {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)},
         {sb::AggKind::SUM, b.field_in(rows, kNumValue), sb::int64(true)}},
        {{kAggKey, "k", sb::int64(false)},
         {kAggRows, "rows", sb::int64(false)},
         {kAggSum, "total", sb::int64(true)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    relation = b.filter(relation, sb::compare(b, "core:less_than", "int64",
                                              {b.literal(sb::int64(false), true, 1),
                                               b.field_in(relation, kAggRows)}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
    b.result(b.top_k(relation, {{b.field_in(relation, kAggSum), true, false}}, 3));
  };
  for (auto const whole_input : {false, true}) {
    auto const label = std::string{"budget, "} + (whole_input ? "whole input" : "folded");
    stage::StageRuntimeTestHooks hooks;
    hooks.top_k_whole_input = whole_input;
    stage::set_stage_runtime_test_hooks(&hooks);
    StageProgramBuilder b;
    program(b);
    auto const observed = ex.run(b, {{"nums", chunks.tables.front()}}, &chunks);
    stage::set_stage_runtime_test_hooks(nullptr);
    if (whole_input) {
      CHECK(observed.status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, "[%s] status %d (%s), want %d",
            label.c_str(), observed.status, observed.message.c_str(), CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED);
      ++g_checks;
      continue;
    }
    CHECK(observed.status == CUGEO_GEOMETRY_CUDF_SUCCESS && observed.result->rows == 3,
          "[%s] status %d (%s)", label.c_str(), observed.status, observed.message.c_str());
    for (std::size_t r = 0; r < 3; ++r) {
      auto const key = static_cast<std::int64_t>(kGroups - 1 - r);
      CHECK(observed.result->columns[0].integer(r) == key &&
                observed.result->columns[1].integer(r) == 2 &&
                observed.result->columns[2].integer(r) == key,
            "[%s] row %zu: %lld %lld %lld, want %lld 2 %lld", label.c_str(), r,
            static_cast<long long>(observed.result->columns[0].integer(r)),
            static_cast<long long>(observed.result->columns[1].integer(r)),
            static_cast<long long>(observed.result->columns[2].integer(r)),
            static_cast<long long>(key), static_cast<long long>(key));
    }
    CHECK(hooks.hull.spilled_rows > 0 && hooks.hull.folded_parts > 1,
          "[%s] %llu rows spilled, %llu parts folded", label.c_str(),
          static_cast<unsigned long long>(hooks.hull.spilled_rows),
          static_cast<unsigned long long>(hooks.hull.folded_parts));
    g_checks += 3;
  }
  for (auto* chunk : chunks.tables) cugeo_geometry_cudf_table_release(chunk);
}

}  // namespace

int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  TripTables t;
  t.trip = import_trip(context, 0, oracle::kTripRows);
  t.chunks.input_id = sb::kTrip;
  t.chunks.total_rows = oracle::kTripRows;
  append_chunks(t.chunks, std::vector<std::size_t>{0, 17, 17, 30, oracle::kTripRows},
                [&](std::size_t begin, std::size_t end) { return import_trip(context, begin, end); });
  {
    Executor executor{context};
    sections("layouts", [&] { layouts(executor, t); });
    sections("bounded", [&] { bounded(executor, t); });
    sections("guarded", [&] { guarded(executor, t); });
    sections("no_group", [&] { no_group(executor, t); });
    sections("budget", [&] { budget(); });
  }
  sections.finish();
  for (auto* chunk : t.chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(t.trip);
  std::printf("TOP_K over finish parts (PostgreSQL oracle): %d checks PASS\n", g_checks);
  return 0;
}
