// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// DATE_TRUNC stage programs on the GPU, through the public C ABI, against the
// pinned PostgreSQL stage oracle (the date_trunc_* cases of
// fixtures/stage_oracle/generate.py).
#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"

#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace {

constexpr std::uint32_t kOutId = 980;
constexpr std::uint32_t kOutMicros = 981;
constexpr std::uint32_t kOutMillis = 982;
constexpr std::uint32_t kOutWeek = 983;
constexpr std::uint32_t kOutRows = 984;

constexpr char const* kUnits[] = {"microseconds", "milliseconds", "second", "minute",
                                  "hour",         "day",          "week",   "month",
                                  "quarter",      "year",         "decade", "century",
                                  "millennium"};

struct Tables final {
  cugeo_geometry_cudf_table* trip{};
  Chunks chunks;
};

using Build = std::function<void(StageProgramBuilder&)>;

Run execute(Executor& executor, Build const& build, Tables& t, bool streamed) {
  StageProgramBuilder b;
  build(b);
  return executor.run(b, {{sb::kTrip, t.trip}}, streamed ? &t.chunks : nullptr);
}

// SELECT id, date_trunc(unit, pickup_ts), date_trunc(unit, event_ms)
// FROM trip ORDER BY id. The native trip table holds PostgreSQL's pickup_ts
// in pickup_ts_us (microseconds) and event_ms in pickup_ts (milliseconds).
void build_projection(StageProgramBuilder& b, char const* unit) {
  auto const read = b.read(sb::kTrip, sb::kTripRows,
                           sb::trip_fields({trip::kId, trip::kPickupTsUs, trip::kPickupTs}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const sorted = b.sort(read, {{b.field_in(read, trip::kId), false, false}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const micros = sb::date_trunc(b, unit, b.field_in(sorted, trip::kPickupTsUs));
  auto const millis = sb::date_trunc(b, unit, b.field_in(sorted, trip::kPickupTs));
  b.result(b.project(sorted, {b.field_in(sorted, trip::kId), micros, millis},
                     {{kOutId, "id", sb::int64(false)},
                      {kOutMicros, "pickup", b.occurrence_type(micros)},
                      {kOutMillis, "event", b.occurrence_type(millis)}}));
}

// SELECT date_trunc('week', pickup_ts), count(*) FROM trip GROUP BY 1.
void build_week_group(StageProgramBuilder& b) {
  auto const read = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kPickupTsUs}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
  auto const week = sb::date_trunc(b, "week", b.field_in(read, trip::kPickupTsUs));
  b.result(b.aggregate(read, {week}, {{AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                       {{kOutWeek, "week", b.occurrence_type(week)},
                        {kOutRows, "rows", sb::int64(false)}}));
}

void every_unit(Executor& ex, Tables& t) {
  for (auto const* unit : kUnits) {
    auto const name = std::string{"date_trunc_"} + unit;
    auto const& expected = find_case(name);
    auto const build = [unit](StageProgramBuilder& b) { build_projection(b, unit); };
    compare_case(name, execute(ex, build, t, false), expected);
    compare_case(name + "_streamed", execute(ex, build, t, true), expected);
  }
  compare_case("date_trunc_week_group", execute(ex, build_week_group, t, false),
               find_case("date_trunc_week_group"));
  compare_case("date_trunc_week_group_streamed", execute(ex, build_week_group, t, true),
               find_case("date_trunc_week_group"));
}

// SELECT date_trunc(unit, far_ts) FROM trip, where one far_ts is
// 4500-06-15 12:00:00 BC. PostgreSQL truncates it to the day but raises
// "timestamp out of range" for its millennium, 5000-01-01 BC, which is before
// 4714-11-24 BC (date_trunc_oracle.inc holds both cells).
void before_postgresql_minimum(Executor& ex, Context const& context) {
  constexpr std::int64_t k4500Bc = -204'127'646'400'000'000LL;
  std::vector<std::optional<std::int64_t>> far(std::begin(oracle::kTripFarUs),
                                               std::end(oracle::kTripFarUs));
  far[20] = k4500Bc;
  Tables t;
  t.trip = import_trip(context, 0, oracle::kTripRows, true, &far);
  std::vector<std::size_t> const bounds{0, 17, 17, 30, oracle::kTripRows};
  t.chunks.input_id = sb::kTrip;
  t.chunks.total_rows = oracle::kTripRows;
  append_chunks(t.chunks, bounds, [&](std::size_t first, std::size_t last) {
    return import_trip(context, first, last, true, &far);
  });
  for (bool const streamed : {false, true}) {
    auto const suffix = std::string{streamed ? "_streamed" : ""};
    for (auto const* unit : {"day", "millennium"}) {
      auto const build = [unit](StageProgramBuilder& b) {
        auto const read =
            b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kFarTsUs}));
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const truncated = sb::date_trunc(b, unit, b.field_in(read, trip::kFarTsUs));
        b.result(b.project(read, {truncated},
                           {{kOutMicros, "far", b.occurrence_type(truncated)}}));
      };
      auto const run = execute(ex, build, t, streamed);
      if (std::string_view{unit} == "day") {
        expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, run, "date_trunc_day_4500bc" + suffix);
      } else {
        expect_status(CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE, run, "date_trunc_millennium_4500bc" + suffix);
        expect_names("date_trunc_millennium_4500bc" + suffix, run, "timestamp out of range");
      }
    }
  }
  for (auto* chunk : t.chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(t.trip);
}

}

int main() {
  cuda_check(cuInit(0));
  Context context;
  Tables tables;
  tables.trip = import_trip(context, 0, oracle::kTripRows);
  std::vector<std::size_t> const bounds{0, 17, 17, 30, oracle::kTripRows};
  tables.chunks.input_id = sb::kTrip;
  tables.chunks.total_rows = oracle::kTripRows;
  append_chunks(tables.chunks, bounds, [&](std::size_t first, std::size_t last) {
    return import_trip(context, first, last);
  });
  {
    Executor executor{context};
    every_unit(executor, tables);
    before_postgresql_minimum(executor, context);
  }
  for (auto* chunk : tables.chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(tables.trip);
  std::printf("DATE_TRUNC stage programs (PostgreSQL oracle): %d checks PASS\n", g_checks);
  return 0;
}
