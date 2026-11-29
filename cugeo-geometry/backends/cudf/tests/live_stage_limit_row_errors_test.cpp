// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Row-level errors under a LIMIT above 0 on the GPU, through the public C ABI
// (contracts/limit.md): selected output errors and unresolved membership
// errors raise; discarded output errors do not replace the selected rows.
#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "live_stage_executor_support.hpp"
#include "exact_arithmetic_contract.hpp"
#include "stage_plan/stage_runtime.hpp"

#include <cuda.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace stage = cugeo::geometry::cudf::detail::stage;
namespace sd = cugeo::geometry::cudf::detail;

using F64 = std::optional<double>;
using I32 = std::optional<std::int32_t>;
using I64 = std::optional<std::int64_t>;
constexpr auto kNull = std::nullopt;

constexpr char const* kInput = "rl";
constexpr char const* kDomain = "rl_rows";
constexpr std::uint32_t kOrd = 1600;
constexpr std::uint32_t kX = 1601;  // float8
constexpr std::uint32_t kK = 1602;  // int8
constexpr std::uint32_t kA = 1603;  // int4
constexpr std::uint32_t kP = 1604;  // numeric(15,5)
constexpr std::uint32_t kQ = 1605;  // numeric(15,5)
constexpr std::uint32_t kD = 1606;  // date
constexpr std::uint32_t kE = 1607;  // date
constexpr std::uint32_t kT = 1608;  // timestamp (microseconds)
constexpr std::uint32_t kM = 1609;  // timestamp (milliseconds)
constexpr std::uint32_t kN = 1610;  // timestamp (milliseconds)
constexpr std::uint32_t kOutOrd = 1650;
constexpr std::uint32_t kOutValue = 1651;
constexpr std::uint32_t kOutConstant = 1652;

constexpr std::int32_t kMaxDate = 2145042905;          // 5874897-12-31
constexpr std::int32_t kMaxTimestampDate = 106751991;  // 294247-01-10
constexpr std::int64_t kFarUs = 9'100'000'000'000'000'000;
// Before 4713-11-24 BC and past signed 64-bit microseconds.
constexpr std::int64_t kBeforePostgresMs = -9'300'000'000'000'000;
// A PostgreSQL timestamp (294270) past signed 64-bit microseconds.
constexpr std::int64_t kPastMicrosecondsMs = 9'223'500'000'000'000;

constexpr std::size_t kRows = 8;
constexpr std::uint64_t kEnough = 3;
constexpr std::uint64_t kTooFew = kRows;

// Row r of every column: ord r. Rows 1 and 5 hold the values most classes
// raise on; row 3 the overflowing ones; row 7 is NULL.
struct Values final {
  std::vector<F64> x{1.0, 0.0, 2.0, 1e10, 3.0, 1e-30, 4.0, kNull};
  std::vector<I64> k{5, 0, 7, 4'000'000'000'000'000'000, 9, 0, 11, kNull};
  std::vector<I32> a{1, 2, 3, 1'000'000'000, 5, 6, 7, kNull};
  std::vector<I64> p{100000, 200000, 300000, 400000, 500000, 600000, 700000, kNull};
  std::vector<I64> q{100000, 0, 200000, 300000, 400000, 0, 600000, kNull};
  std::vector<I32> d{0, kMaxDate - 1, 100, 200, 300, kMaxDate, 400, kNull};
  std::vector<I32> e{0, kMaxTimestampDate + 4, 2, 3, 4, 5, 6, kNull};
  std::vector<I64> t{0, kFarUs, 2, 3, 4, kFarUs, 6, kNull};
  std::vector<I64> m{0, kBeforePostgresMs, 2, 3, 4, kBeforePostgresMs, 6, kNull};
  std::vector<I64> n{0, kPastMicrosecondsMs, 2, 3, 4, 5, 6, kNull};
};

constexpr sb::Type date_type(bool nullable) { return {CUGEO_GEOMETRY_CUDF_TYPE_DATE, 0, 0, 0, 0, nullable}; }

template <typename T>
std::vector<T> part(std::vector<T> const& values, std::size_t begin, std::size_t end) {
  return {values.begin() + static_cast<std::ptrdiff_t>(begin),
          values.begin() + static_cast<std::ptrdiff_t>(end)};
}

cugeo_geometry_cudf_table* import_rows(Context const& context, Values const& v, std::size_t begin,
                         std::size_t end) {
  TableImport table(context, end - begin);
  std::vector<I64> ord;
  for (auto row = begin; row < end; ++row) ord.emplace_back(static_cast<std::int64_t>(row));
  table.fixed<std::int64_t>(kOrd, "ord", sb::int64(false), ord);
  table.fixed<double>(kX, "x", sb::float64(true), part(v.x, begin, end));
  table.fixed<std::int64_t>(kK, "k", sb::int64(true), part(v.k, begin, end));
  table.fixed<std::int32_t>(kA, "a", sb::int32(true), part(v.a, begin, end));
  table.fixed<std::int64_t>(kP, "p", sb::decimal(15, 5, true), part(v.p, begin, end));
  table.fixed<std::int64_t>(kQ, "q", sb::decimal(15, 5, true), part(v.q, begin, end));
  table.fixed<std::int32_t>(kD, "d", date_type(true), part(v.d, begin, end));
  table.fixed<std::int32_t>(kE, "e", date_type(true), part(v.e, begin, end));
  table.fixed<std::int64_t>(kT, "t", sb::timestamp_us(true), part(v.t, begin, end));
  table.fixed<std::int64_t>(kM, "m", sb::timestamp_ms(true), part(v.m, begin, end));
  table.fixed<std::int64_t>(kN, "n", sb::timestamp_ms(true), part(v.n, begin, end));
  return table.import(kInput, kDomain);
}

std::uint64_t read_rows(StageProgramBuilder& b) {
  return b.read(kInput, kDomain,
                {{kOrd, "ord", sb::int64(false)},
                 {kX, "x", sb::float64(true)},
                 {kK, "k", sb::int64(true)},
                 {kA, "a", sb::int32(true)},
                 {kP, "p", sb::decimal(15, 5, true)},
                 {kQ, "q", sb::decimal(15, 5, true)},
                 {kD, "d", date_type(true)},
                 {kE, "e", date_type(true)},
                 {kT, "t", sb::timestamp_us(true)},
                 {kM, "m", sb::timestamp_ms(true)},
                 {kN, "n", sb::timestamp_ms(true)}});
}

// The table resident and one row per chunk.
struct Table final {
  cugeo_geometry_cudf_table* whole{};
  Chunks single;
  explicit Table(Context const& context) {
    Values const values;
    whole = import_rows(context, values, 0, kRows);
    single.input_id = kInput;
    single.total_rows = kRows;
    std::vector<std::size_t> each;
    for (std::size_t row = 0; row <= kRows; ++row) each.push_back(row);
    append_chunks(single, each, [&](std::size_t first, std::size_t last) {
      return import_rows(context, values, first, last);
    });
  }
  Table(Table const&) = delete;
  Table& operator=(Table const&) = delete;
  ~Table() {
    for (auto* chunk : single.tables) cugeo_geometry_cudf_table_release(chunk);
    cugeo_geometry_cudf_table_release(whole);
  }
};

std::uint64_t i64(StageProgramBuilder& b, std::int64_t value) {
  return b.literal(sb::int64(false), true, sb::signed_bits(value));
}
std::uint64_t i32(StageProgramBuilder& b, std::int32_t value) {
  return b.literal(sb::int32(false), true, sb::signed_bits(value));
}
std::uint64_t date_literal(StageProgramBuilder& b, std::int32_t days) {
  return b.literal(date_type(false), true, sb::signed_bits(days));
}
// x / y with a divisor not proven nonzero.
std::uint64_t checked_div(StageProgramBuilder& b, std::uint64_t x, std::uint64_t y) {
  return b.call("core:divide", "float64_checked", {x, y}, sb::float64(sb::any_nullable(b, {x, y})));
}
std::uint64_t div_literal(StageProgramBuilder& b, std::uint64_t x, double divisor) {
  return b.call("core:divide", "float64_nonzero_literal", {x, f64(b, divisor)},
                sb::float64(b.occurrence_type(x).nullable));
}
std::uint64_t exact(StageProgramBuilder& b, char const* name, std::uint64_t l, std::uint64_t r) {
  auto const x = b.occurrence_type(l);
  auto const y = b.occurrence_type(r);
  auto const overload = sd::exact_overload(*sd::exact_op(name), {x.logical, x.precision, x.scale},
                                           {y.logical, y.precision, y.scale});
  if (!overload.has_value()) throw std::logic_error("no exact overload");
  sb::Type result{overload->result.logical, overload->result.precision, overload->result.scale, 0,
                  0, sb::any_nullable(b, {l, r})};
  return b.call(name, std::string(overload->detail), {l, r}, result);
}
std::uint64_t add_days(StageProgramBuilder& b, std::uint64_t date, std::uint64_t days) {
  return b.call("core:add_days", "date_int32", {date, days},
                date_type(sb::any_nullable(b, {date, days})));
}
std::uint64_t to_timestamp(StageProgramBuilder& b, std::uint64_t date) {
  return b.call("core:to_timestamp", "date", {date},
                sb::timestamp_us(b.occurrence_type(date).nullable));
}
std::uint64_t extract_epoch(StageProgramBuilder& b, std::uint64_t timestamp) {
  return b.call("core:extract", "text_timestamp", {b.literal_text("epoch"), timestamp},
                sb::numeric(true));
}
std::uint64_t less_than(StageProgramBuilder& b, char const* detail, std::uint64_t l,
                        std::uint64_t r) {
  return sb::compare(b, "core:less_than", detail, {l, r});
}

using Value = std::function<std::uint64_t(StageProgramBuilder&, std::uint64_t)>;

struct Class final {
  char const* name;
  Value value;                        // over the rows of relation `rows`
  std::vector<std::int64_t> raising;  // the ords of the rows it raises on
  char const* message;
  cugeo_geometry_cudf_status status;
};

std::vector<Class> classes() {
  auto const field = [](StageProgramBuilder& b, std::uint64_t rows, std::uint32_t id) {
    return b.field_in(rows, id);
  };
  return {
      {"f8_division_by_zero",
       [=](auto& b, auto rows) { return checked_div(b, f64(b, 1.0), field(b, rows, kX)); },
       {1},
       "division by zero", CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO},
      {"f8_overflow", [=](auto& b, auto rows) { return div_literal(b, field(b, rows, kX), 1e-300); },
       {3}, "value out of range: overflow", CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE},
      {"f8_underflow", [=](auto& b, auto rows) { return div_literal(b, field(b, rows, kX), 1e300); },
       {5}, "value out of range: underflow", CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE},
      {"int8_division_by_zero",
       [=](auto& b, auto rows) { return exact(b, "core:divide", i64(b, 100), field(b, rows, kK)); },
       {1, 5},
       "division by zero", CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO},
      {"int8_out_of_range",
       [=](auto& b, auto rows) { return exact(b, "core:multiply", field(b, rows, kK), i64(b, 4)); },
       {3},
       "bigint out of range", CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE},
      {"int4_out_of_range",
       [=](auto& b, auto rows) { return exact(b, "core:multiply", field(b, rows, kA), i32(b, 3)); },
       {3},
       "integer out of range", CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE},
      {"numeric_division_by_zero",
       [=](auto& b, auto rows) {
         return exact(b, "core:divide", field(b, rows, kP), field(b, rows, kQ));
       },
       {1, 5},
       "division by zero", CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO},
      {"date_out_of_range",
       [=](auto& b, auto rows) { return add_days(b, field(b, rows, kD), i32(b, 5)); },
       {1, 5},
       "date out of range", CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE},
      {"date_out_of_range_for_timestamp",
       [=](auto& b, auto rows) { return to_timestamp(b, field(b, rows, kD)); },
       {1, 5},
       "date out of range for timestamp", CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE},
      {"interval_out_of_range",
       [=](auto& b, auto rows) {
         return sb::subtract_timestamp(
             b, field(b, rows, kT),
             b.literal(sb::timestamp_us(false), true, sb::signed_bits(oracle::kEarliestUs)));
       },
       {1, 5},
       "interval out of range", CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE},
      {"extract_out_of_range",
       [=](auto& b, auto rows) { return extract_epoch(b, field(b, rows, kM)); },
       {1, 5},
       "timestamp out of range", CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE},
      {"date_trunc_out_of_range",
       [=](auto& b, auto rows) { return sb::date_trunc(b, "day", field(b, rows, kM)); },
       {1, 5},
       "timestamp out of range", CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE},
  };
}

enum class Where : std::uint8_t { kFilter, kProject };

// SELECT * FROM rl WHERE <value> IS NOT NULL LIMIT n, or
// SELECT ord, <value> FROM rl LIMIT n; returns the Filter's or Project's
// relation id.
std::uint64_t build(StageProgramBuilder& b, Value const& value, Where where, std::uint64_t limit) {
  auto const rows = read_rows(b);
  std::uint64_t evaluated{};
  if (where == Where::kFilter) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    evaluated = b.filter(rows, sb::not_(b, sb::is_null(b, value(b, rows))));
  } else {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const item = value(b, rows);
    evaluated = b.project(rows, {b.field_in(rows, kOrd), item},
                          {{kOutOrd, "ord", sb::int64(false)},
                           {kOutValue, "value", b.occurrence_type(item)}});
  }
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  b.result(b.limit(evaluated, limit));
  return evaluated;
}

// `run` returned `count` rows, none of whose first column (an id or ord) is
// in `raising`.
void expect_rows_without(std::string const& check, Run const& run, std::uint64_t count,
                         std::vector<std::int64_t> const& raising) {
  ++g_checks;
  CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] status %d (%s)", check.c_str(), run.status,
        run.message.c_str());
  if (run.status != CUGEO_GEOMETRY_CUDF_SUCCESS) return;
  auto const& result = *run.result;
  CHECK(result.rows == count, "[%s] %llu rows, want %llu", check.c_str(),
        static_cast<unsigned long long>(result.rows), static_cast<unsigned long long>(count));
  for (std::size_t row = 0; row < result.rows; ++row) {
    auto const id = result.columns.at(0).integer(row);
    CHECK(std::find(raising.begin(), raising.end(), id) == raising.end(),
          "[%s] row %zu is %lld, which raises", check.c_str(), row, static_cast<long long>(id));
  }
}

void expect_error(std::string const& check, Run const& run, char const* message,
                  cugeo_geometry_cudf_status status) {
  ++g_checks;
  expect_status(status, run, check);
  expect_names(check, run, message);
}

// `run` returned the rows of ords 0 .. count - 1, in order.
void expect_first_ords(std::string const& check, Run const& run, std::uint64_t count) {
  ++g_checks;
  CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] status %d (%s)", check.c_str(), run.status,
        run.message.c_str());
  if (run.status != CUGEO_GEOMETRY_CUDF_SUCCESS) return;
  auto const& result = *run.result;
  CHECK(result.rows == count, "[%s] %llu rows, want %llu", check.c_str(),
        static_cast<unsigned long long>(result.rows), static_cast<unsigned long long>(count));
  for (std::size_t row = 0; row < result.rows && row < count; ++row) {
    CHECK(result.columns.at(0).integer(row) == static_cast<std::int64_t>(row),
          "[%s] row %zu is ord %lld", check.c_str(), row,
          static_cast<long long>(result.columns.at(0).integer(row)));
  }
}

Run execute_rows(Executor& executor, Table& table, Chunks* chunks,
                 std::function<void(StageProgramBuilder&)> const& program) {
  StageProgramBuilder b;
  program(b);
  auto run = executor.run(b, {{kInput, table.whole}}, chunks);
  if (chunks != nullptr) chunks->next = 1;
  return run;
}

// LIMIT keeps the input prefix. An error in that prefix is required;
// errors beyond it belong to discarded rows, in whole and chunked input.
void classes_under_limit(Executor& executor, Table& table) {
  for (auto const& c : classes()) {
    for (auto const where : {Where::kFilter, Where::kProject}) {
      for (auto* chunks : {static_cast<Chunks*>(nullptr), &table.single}) {
        auto const label = std::string(c.name) + (where == Where::kFilter ? "_filter" : "_project") +
                           (chunks != nullptr ? "_chunk1" : "");
        auto const enough = execute_rows(executor, table, chunks, [&](auto& b) {
          build(b, c.value, where, kEnough);
        });
        auto const first = *std::min_element(c.raising.begin(), c.raising.end());
        if (first < static_cast<std::int64_t>(kEnough)) {
          expect_error(label + "_required", enough, c.message, c.status);
        } else {
          expect_first_ords(label + "_enough", enough, kEnough);
        }
        auto const few = execute_rows(executor, table, chunks, [&](auto& b) {
          build(b, c.value, where, kTooFew);
        });
        expect_error(label + "_few", few, c.message, c.status);
      }
    }
  }
}

// A Project with no fields retains membership errors for a downstream count.
void columnless_membership(Executor& executor, Table& table) {
  auto const all = classes();
  auto const& division = all.front();
  for (auto* chunks : {static_cast<Chunks*>(nullptr), &table.single}) {
    for (auto const limit : {kTooFew, std::uint64_t{1}, kEnough}) {
      auto const label = std::string("columnless_membership_") + std::to_string(limit) +
                         (chunks != nullptr ? "_chunk1" : "_whole");
      auto const run = execute_rows(executor, table, chunks, [&](auto& b) {
        auto const rows = read_rows(b);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const filtered = b.filter(rows, sb::not_(b, sb::is_null(b, division.value(b, rows))));
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const projected = b.project(filtered, {}, {});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const limited = b.limit(projected, limit);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
        b.result(b.aggregate(limited, {}, {{AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                             {{kOutValue, "n", sb::int64(false)}}));
      });
      auto const first_error = *std::min_element(division.raising.begin(), division.raising.end());
      if (first_error < static_cast<std::int64_t>(limit)) {
        expect_status(division.status, run, label);
      } else {
        expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, run, label);
        auto const& result = *run.result;
        CHECK(result.rows == 1 && result.columns.size() == 1 &&
                  result.columns[0].logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 &&
                  result.columns[0].valid(0) && result.columns[0].integer(0) == 1,
              "[%s] expected the complete one-row count of the clean input prefix", label.c_str());
      }
      ++g_checks;
    }
  }
}

// One row per chunk, LIMIT 3 over a Filter that first raises on row 3: the
// LIMIT holds its count after chunk 2 and evaluates its input for no later
// chunk, so row 3 raises nothing. Resident, its unresolved row stays beyond
// the kept prefix.
void streamed_skip(Executor& executor, Table& table) {
  auto const all = classes();
  auto const& overflow = all[1];
  for (auto* chunks : {static_cast<Chunks*>(nullptr), &table.single}) {
    auto const check = std::string("skip") + (chunks != nullptr ? "_chunk1" : "");
    stage::StageRuntimeTestHooks hooks;
    stage::set_stage_runtime_test_hooks(&hooks);
    std::size_t filter_stage{};
    auto const run = execute_rows(executor, table, chunks, [&](auto& b) {
      filter_stage = b.stage_of(build(b, overflow.value, Where::kFilter, kEnough));
    });
    stage::set_stage_runtime_test_hooks(nullptr);
    expect_rows_without(check, run, kEnough, overflow.raising);
    ++g_checks;
    auto const want = chunks != nullptr ? kEnough : 1;
    CHECK(filter_stage < hooks.evaluations.size() && hooks.evaluations[filter_stage] == want,
          "[%s] the Filter was evaluated %llu times, want %llu", check.c_str(),
          static_cast<unsigned long long>(filter_stage < hooks.evaluations.size()
                                              ? hooks.evaluations[filter_stage]
                                              : 0),
          static_cast<unsigned long long>(want));
  }
}

// A Filter the LIMIT and a count read raises: the count reads every row.
void second_consumer(Executor& executor, Table& table) {
  auto const all = classes();
  auto const& division = all[0];
  for (auto* chunks : {static_cast<Chunks*>(nullptr), &table.single}) {
    auto const run = execute_rows(executor, table, chunks, [&](auto& b) {
      auto const rows = read_rows(b);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const filtered = b.filter(rows, sb::not_(b, sb::is_null(b, division.value(b, rows))));
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const limited = b.limit(filtered, kEnough);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
      auto const count = b.aggregate(filtered, {}, {{AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                                     {{kOutValue, "n", sb::int64(false)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      b.result(b.constant_join(count, limited));
    });
    expect_error(std::string("second_consumer") + (chunks != nullptr ? "_chunk1" : ""), run,
                 division.message, division.status);
  }
}

// A value past the tier, which PostgreSQL holds, raises
// CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED on row 1 under a LIMIT that enough rows reach.
void past_the_tier(Executor& executor, Table& table) {
  std::vector<std::pair<char const*, Value>> const values{
      {"to_timestamp_past_microseconds",
       [](auto& b, auto rows) { return to_timestamp(b, b.field_in(rows, kE)); }},
      {"extract_past_microseconds",
       [](auto& b, auto rows) { return extract_epoch(b, b.field_in(rows, kN)); }},
  };
  for (auto const& [name, value] : values) {
    for (auto const where : {Where::kFilter, Where::kProject}) {
      for (auto* chunks : {static_cast<Chunks*>(nullptr), &table.single}) {
        auto const run = execute_rows(executor, table, chunks,
                                      [&](auto& b) { build(b, value, where, kEnough); });
        expect_error(std::string(name) + (where == Where::kFilter ? "_filter" : "_project") +
                         (chunks != nullptr ? "_chunk1" : ""),
                     run, "64-bit Unix microseconds", CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED);
      }
    }
  }
}

enum class Order : std::uint8_t { kTopK, kSort };

char const* order_name(Order order) { return order == Order::kTopK ? "_topk" : "_sort"; }

// `projected` ORDER BY its field `key` LIMIT n, as a TOP_K or as a LIMIT over
// a SORT.
void ordered_limit(StageProgramBuilder& b, std::uint64_t projected, std::uint32_t key, Order order,
                   std::uint64_t limit) {
  if (order == Order::kTopK) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
    b.result(b.top_k(projected, {{b.field_in(projected, key), false, false}}, limit));
    return;
  }
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const sorted = b.sort(projected, {{b.field_in(projected, key), false, false}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  b.result(b.limit(sorted, limit));
}

// SELECT ord, <value> FROM rl ORDER BY ord (or ORDER BY <value> with
// `value_key`) LIMIT n.
void build_ordered(StageProgramBuilder& b, Value const& value, Order order, std::uint64_t limit,
                   bool value_key = false) {
  auto const rows = read_rows(b);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const item = value(b, rows);
  auto const projected =
      b.project(rows, {b.field_in(rows, kOrd), item},
                {{kOutOrd, "ord", sb::int64(false)}, {kOutValue, "value", b.occurrence_type(item)}});
  ordered_limit(b, projected, value_key ? kOutValue : kOutOrd, order, limit);
}

// A row-invariant row error, resident and one row per chunk: date_trunc of
// ord 1's m, broadcast by a constant join, in a Project under LIMIT 3 and
// under ORDER BY ord LIMIT 3, which evaluates it as a scalar whatever rows
// the frame holds. Over the rows of ord < 0 it is evaluated on none, so
// they return no row, as PostgreSQL returns re_invariant_div_no_rows; over
// ords 0 and 1 every row raises it.
void invariant_scalar(Executor& executor, Table& table) {
  for (auto const ordered : {false, true}) {
    for (auto const below : {0, 2}) {
      for (auto* chunks : {static_cast<Chunks*>(nullptr), &table.single}) {
        auto const run = execute_rows(executor, table, chunks, [&](auto& b) {
          auto const rows = read_rows(b);
          auto const other = read_rows(b);
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          auto const one = b.filter(other, sb::compare(b, "core:equal", "int64",
                                                       {b.field_in(other, kOrd), i64(b, 1)}));
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          auto const m = b.project(one, {b.field_in(one, kM)},
                                   {{kOutConstant, "m", sb::timestamp_ms(true)}});
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE);
          auto const first = b.limit(m, 1);
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          auto const join = b.constant_join(rows, first);
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          auto const kept =
              b.filter(join, less_than(b, "int64", b.field_in(join, kOrd), i64(b, below)));
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          auto const day = sb::date_trunc(b, "day", b.field_in(kept, kOutConstant));
          auto const projected = b.project(
              kept, {b.field_in(kept, kOrd), day},
              {{kOutOrd, "ord", sb::int64(false)}, {kOutValue, "day", sb::timestamp_us(true)}});
          if (ordered) {
            ordered_limit(b, projected, kOutOrd, Order::kTopK, kEnough);
          } else {
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
            b.result(b.limit(projected, kEnough));
          }
        });
        auto const check = std::string("invariant_scalar") + (ordered ? "_topk" : "") +
                           (below == 0 ? "_no_rows" : "_rows") +
                           (chunks != nullptr ? "_chunk1" : "");
        if (below == 0) {
          expect_first_ords(check, run, 0);
        } else {
          expect_error(check, run, "timestamp out of range", CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE);
        }
      }
    }
  }
}

// Each class in a Project item no sort key reads, under ORDER BY ord LIMIT
// n, resident and one row per chunk (each chunk a TOP_K merge): with n the
// first ord it raises on, the n rows before it return in order; one more,
// and the class's error raises.
void non_key_items(Executor& executor, Table& table) {
  for (auto const& c : classes()) {
    auto const first =
        static_cast<std::uint64_t>(*std::min_element(c.raising.begin(), c.raising.end()));
    for (auto const order : {Order::kTopK, Order::kSort}) {
      for (auto* chunks : {static_cast<Chunks*>(nullptr), &table.single}) {
        auto const label = std::string("non_key_") + c.name + order_name(order) +
                           (chunks != nullptr ? "_chunk1" : "");
        auto const enough = execute_rows(executor, table, chunks, [&](auto& b) {
          build_ordered(b, c.value, order, first);
        });
        expect_first_ords(label + "_enough", enough, first);
        auto const few = execute_rows(executor, table, chunks, [&](auto& b) {
          build_ordered(b, c.value, order, first + 1);
        });
        expect_error(label + "_few", few, c.message, c.status);
      }
    }
  }
}

// SELECT ord, 1.0 / max(x) FROM rl GROUP BY ord ORDER BY ord LIMIT n: the
// Project of the Aggregate's groups divides by group 1's zero; LIMIT 1
// returns group 0, LIMIT 2 raises.
void non_key_item_over_groups(Executor& executor, Table& table) {
  constexpr std::uint32_t kGroupOrd = 1660;
  constexpr std::uint32_t kGroupMax = 1661;
  for (auto const order : {Order::kTopK, Order::kSort}) {
    for (auto* chunks : {static_cast<Chunks*>(nullptr), &table.single}) {
      auto const label =
          std::string("non_key_groups") + order_name(order) + (chunks != nullptr ? "_chunk1" : "");
      for (std::uint64_t const limit : {1u, 2u}) {
        auto const run = execute_rows(executor, table, chunks, [&](auto& b) {
          auto const rows = read_rows(b);
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
          auto const groups =
              b.aggregate(rows, {b.field_in(rows, kOrd)},
                          {{AggKind::MAX, b.field_in(rows, kX), sb::float64(true)}},
                          {{kGroupOrd, "ord", sb::int64(false)},
                           {kGroupMax, "x", sb::float64(true)}});
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          auto const item = checked_div(b, f64(b, 1.0), b.field_in(groups, kGroupMax));
          auto const projected =
              b.project(groups, {b.field_in(groups, kGroupOrd), item},
                        {{kOutOrd, "ord", sb::int64(false)},
                         {kOutValue, "value", b.occurrence_type(item)}});
          ordered_limit(b, projected, kOutOrd, order, limit);
        });
        if (limit == 1) {
          expect_first_ords(label + "_enough", run, 1);
        } else {
          expect_error(label + "_few", run, "division by zero", CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO);
        }
      }
    }
  }
}

// PostgreSQL evaluates a sort key, and everything below its Sort, on every
// row: under ORDER BY … LIMIT 1, whose one row raises nothing, the class as
// the sort key, or in a Filter below the sort, still raises.
void keys_and_quals(Executor& executor, Table& table) {
  auto const all = classes();
  for (auto const& c : {all[0], all[3], all[7]}) {
    for (auto const order : {Order::kTopK, Order::kSort}) {
      for (auto* chunks : {static_cast<Chunks*>(nullptr), &table.single}) {
        auto const suffix =
            std::string(c.name) + order_name(order) + (chunks != nullptr ? "_chunk1" : "");
        auto const key = execute_rows(executor, table, chunks, [&](auto& b) {
          build_ordered(b, c.value, order, 1, true);
        });
        expect_error("sort_key_" + suffix, key, c.message, c.status);
        auto const qual = execute_rows(executor, table, chunks, [&](auto& b) {
          auto const rows = read_rows(b);
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          auto const kept = b.filter(rows, sb::not_(b, sb::is_null(b, c.value(b, rows))));
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          auto const projected =
              b.project(kept, {b.field_in(kept, kOrd)}, {{kOutOrd, "ord", sb::int64(false)}});
          ordered_limit(b, projected, kOutOrd, order, 1);
        });
        expect_error("qual_below_sort_" + suffix, qual, c.message, c.status);
      }
    }
  }
}

constexpr char const* kTripB = "trip_b";
constexpr char const* kTripBDomain = "trip_b_rows";
constexpr std::uint32_t kBId = 1680;
constexpr std::uint32_t kBTip = 1681;
constexpr std::uint32_t kBPickup = 1682;
constexpr std::uint32_t kOutA = 1690;
constexpr std::uint32_t kOutB = 1691;

// The trip rows [begin, end) as input trip_b: id, tip and the pickup Point.
cugeo_geometry_cudf_table* import_trip_b(Context const& context, std::size_t begin, std::size_t end) {
  TableImport table(context, end - begin);
  table.fixed<std::int64_t>(kBId, "id", sb::int64(false), slice(oracle::kTripId, begin, end));
  table.fixed<double>(kBTip, "tip", sb::float64(true), slice(oracle::kTripTip, begin, end));
  table.geometry(kBPickup, "pickup_wkb", true,
                 decode_wkb(context, slice(oracle::kTripPickupWkb, begin, end), CUGEO_GEOMETRY_CUDA_POINT));
  return table.import(kTripB, kTripBDomain);
}

// The trip ids whose `value` raises.
template <typename T, std::size_t N>
std::vector<std::int64_t> trip_ids(std::optional<T> const (&values)[N],
                                   std::function<bool(T)> const& raises) {
  std::vector<std::int64_t> ids;
  for (std::size_t row = 0; row < N; ++row) {
    if (values[row].has_value() && raises(*values[row])) ids.push_back(*oracle::kTripId[row]);
  }
  return ids;
}

// SELECT a.id, b.id FROM trip a JOIN trip_b b ON ST_DWithin(a.pickup,
// b.pickup, 1.0) WHERE 1.0 / b.tip > 0 LIMIT n, trip_b in partitions
// [0,14) [14,30) [30,48): the Filter raises on the zero tips of the
// partitions it evaluates, the first of which holds row 12's -0.0.
void partitioned_join(Executor& executor, Context const& context, Tables& t) {
  Chunks parts;
  parts.input_id = kTripB;
  parts.total_rows = oracle::kTripRows;
  std::vector<std::size_t> const bounds{0, 14, 30, oracle::kTripRows};
  append_chunks(parts, bounds, [&](std::size_t first, std::size_t last) {
    return import_trip_b(context, first, last);
  });
  auto* const empty = import_trip_b(context, 0, 0);
  auto const raising = trip_ids<double>(oracle::kTripTip, [](double tip) { return tip == 0.0; });
  for (std::uint64_t const limit : {kEnough, std::uint64_t{100000}}) {
    StageProgramBuilder b;
    auto const a = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kPickupWkb}));
    auto other = b.read(kTripB, kTripBDomain,
                        {{kBId, "id", sb::int64(false)},
                         {kBTip, "tip", sb::float64(true)},
                         {kBPickup, "pickup_wkb", sb::binary(true)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    other = b.filter(other, less_than(b, "float64", f64(b, 0.0),
                                      checked_div(b, f64(b, 1.0), b.field_in(other, kBTip))));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const p = sb::geom_from_wkb(b, b.field_in(a, trip::kPickupWkb), sb::kPointFamily);
    auto const q = sb::geom_from_wkb(b, b.field_in(other, kBPickup), sb::kPointFamily);
    auto const joined = b.join(a, other, sb::dwithin(b, p, q, f64(b, 1.0)), CUGEO_GEOMETRY_CUDF_JOIN_INNER);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const projected =
        b.project(joined, {b.field_in(joined, kBId), b.field_in(joined, trip::kId)},
                  {{kOutB, "b_id", sb::int64(false)}, {kOutA, "a_id", sb::int64(false)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.limit(projected, limit));
    auto const run = executor.run(b, {{sb::kTrip, t.trip}, {kTripB, empty}}, nullptr, &parts);
    if (limit == kEnough) {
      expect_rows_without("partitioned_join_enough", run, kEnough, raising);
    } else {
      expect_error("partitioned_join_few", run, "division by zero", CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO);
    }
  }
  cugeo_geometry_cudf_table_release(empty);
  for (auto* part : parts.tables) cugeo_geometry_cudf_table_release(part);
}

// SELECT a.id, b.id FROM trip a JOIN trip_b b ON ST_DWithin(a.pickup,
// b.pickup, -1.0) ORDER BY a.id LIMIT 1: the join below the sort raises its
// negative radius, as PostgreSQL's does before its Sort.
void join_below_sort(Executor& executor, Context const& context, Tables& t) {
  auto* const other = import_trip_b(context, 0, oracle::kTripRows);
  for (auto const order : {Order::kTopK, Order::kSort}) {
    StageProgramBuilder b;
    auto const a = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kPickupWkb}));
    auto const right = b.read(kTripB, kTripBDomain,
                              {{kBId, "id", sb::int64(false)},
                               {kBTip, "tip", sb::float64(true)},
                               {kBPickup, "pickup_wkb", sb::binary(true)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const p = sb::geom_from_wkb(b, b.field_in(a, trip::kPickupWkb), sb::kPointFamily);
    auto const q = sb::geom_from_wkb(b, b.field_in(right, kBPickup), sb::kPointFamily);
    auto const joined = b.join(a, right, sb::dwithin(b, p, q, f64(b, -1.0)), CUGEO_GEOMETRY_CUDF_JOIN_INNER);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const projected =
        b.project(joined, {b.field_in(joined, trip::kId), b.field_in(joined, kBId)},
                  {{kOutA, "a_id", sb::int64(false)}, {kOutB, "b_id", sb::int64(false)}});
    ordered_limit(b, projected, kOutA, order, 1);
    auto const run = executor.run(b, {{sb::kTrip, t.trip}, {kTripB, other}});
    expect_error(std::string("join_below_sort") + order_name(order), run,
                 "Tolerance cannot be less than zero", CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS);
  }
  cugeo_geometry_cudf_table_release(other);
}

// The trip table one row per chunk.
struct TripChunks final {
  Chunks single;
  explicit TripChunks(Context const& context) {
    single.input_id = sb::kTrip;
    single.total_rows = oracle::kTripRows;
    std::vector<std::size_t> each;
    for (std::size_t row = 0; row <= oracle::kTripRows; ++row) each.push_back(row);
    append_chunks(single, each, [&](std::size_t first, std::size_t last) {
      return import_trip(context, first, last);
    });
  }
  TripChunks(TripChunks const&) = delete;
  TripChunks& operator=(TripChunks const&) = delete;
  ~TripChunks() {
    for (auto* chunk : single.tables) cugeo_geometry_cudf_table_release(chunk);
  }
};

// The re_topk_* oracle cases, as a TOP_K and as a LIMIT over a SORT,
// resident and one trip row per chunk: SELECT id, <item> FROM trip ORDER BY
// id LIMIT n returns, or raises, as recorded. ST_Distance(pickup, P) / tip,
// which PostgreSQL evaluates on the rows kept only, returns 3 rows and
// raises under LIMIT 49 in both engines; 1.0 / tip, which PostgreSQL
// evaluates on every row and so raises, returns the 3 rows kept (the
// recorded leniency).
void oracle_top_k_cases(Executor& executor, Context const& context, Tables& t) {
  TripChunks chunked{context};
  Value const postponed = [](StageProgramBuilder& b, std::uint64_t rows) {
    auto const pickup = sb::geom_from_wkb(b, b.field_in(rows, trip::kPickupWkb), sb::kPointFamily);
    return checked_div(b, sb::distance(b, pickup, b.literal_geometry("POINT (5 5)")),
                       b.field_in(rows, trip::kTip));
  };
  Value const cheap = [](StageProgramBuilder& b, std::uint64_t rows) {
    return checked_div(b, f64(b, 1.0), b.field_in(rows, trip::kTip));
  };
  struct TopKCase final {
    char const* name;
    Value item;
    std::uint64_t limit;
    char const* status;
    char const* reference_status;
  };
  std::vector<TopKCase> const cases{
      {"re_topk_postponed_enough", postponed, kEnough, "CUGEO_GEOMETRY_CUDF_SUCCESS", "CUGEO_GEOMETRY_CUDF_SUCCESS"},
      {"re_topk_postponed_few", postponed, oracle::kTripRows + 1, "CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO",
       "CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO"},
      {"re_topk_cheap_lenient", cheap, kEnough, "CUGEO_GEOMETRY_CUDF_SUCCESS", "CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO"},
  };
  for (auto const& c : cases) {
    auto const& expected = find_case(c.name);
    ++g_checks;
    CHECK(std::string_view{expected.status} == c.status &&
              std::string_view{expected.reference_status} == c.reference_status,
          "[%s] oracle status %s, PostgreSQL %s", c.name, expected.status,
          expected.reference_status);
    for (auto const order : {Order::kTopK, Order::kSort}) {
      for (auto* chunks : {static_cast<Chunks*>(nullptr), &chunked.single}) {
        StageProgramBuilder b;
        auto const rows =
            b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kPickupWkb, trip::kTip}));
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const item = c.item(b, rows);
        auto const projected =
            b.project(rows, {b.field_in(rows, trip::kId), item},
                      {{kOutOrd, "id", sb::int64(false)}, {kOutValue, "value", sb::float64(true)}});
        ordered_limit(b, projected, kOutOrd, order, c.limit);
        auto const run = executor.run(b, {{sb::kTrip, t.trip}}, chunks);
        if (chunks != nullptr) chunks->next = 1;
        compare_or_status(std::string(c.name) + order_name(order) +
                              (chunks != nullptr ? "_chunk1" : ""),
                          run, expected);
      }
    }
  }
}

// The re_* oracle cases, resident and one trip row per chunk: an `_enough`
// case returns as many rows as PostgreSQL, none of which raises; a `_few`
// case raises PostgreSQL's error.
void oracle_cases(Executor& executor, Context const& context, Tables& t) {
  TripChunks chunked{context};
  auto& single = chunked.single;
  struct OracleCase final {
    char const* name;
    char const* few_status;
    std::vector<std::int64_t> raising;
    std::function<void(StageProgramBuilder&, std::uint64_t)> build;
  };
  constexpr std::int32_t kDate20000101 = 10957;
  std::vector<OracleCase> const cases{
      {"re_f8_div_filter", "CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO",
       trip_ids<double>(oracle::kTripTip, [](double tip) { return tip == 0.0; }),
       [](StageProgramBuilder& b, std::uint64_t limit) {
         auto const rows = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kTip}));
         b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
         auto const kept = b.filter(
             rows, less_than(b, "float64", f64(b, 0.0),
                             checked_div(b, f64(b, 1.0), b.field_in(rows, trip::kTip))));
         b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
         b.result(b.limit(kept, limit));
       }},
      {"re_nested_f8_div_filter", "CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO",
       trip_ids<double>(oracle::kTripTip, [](double tip) { return tip == 0.0; }),
       [](StageProgramBuilder& b, std::uint64_t limit) {
         auto const rows = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kTip}));
         b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
         auto const kept = b.filter(
             rows, less_than(b, "float64", f64(b, 0.0),
                             checked_div(b, f64(b, 1.0), b.field_in(rows, trip::kTip))));
         b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
         auto const inner = b.limit(kept, oracle::kTripRows + 1);
         b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
         b.result(b.limit(inner, limit));
       }},
      {"re_int8_div_filter", "CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO",
       trip_ids<std::int64_t>(oracle::kTripBig, [](std::int64_t big) { return big == 0; }),
       [](StageProgramBuilder& b, std::uint64_t limit) {
         auto const rows = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kBig}));
         b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
         auto const kept = b.filter(
             rows, sb::compare(b, "core:less_equal", "int64",
                               {i64(b, 0), exact(b, "core:divide", i64(b, 10),
                                                  b.field_in(rows, trip::kBig))}));
         b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
         b.result(b.limit(kept, limit));
       }},
      {"re_date_project", "CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE",
       trip_ids<std::int32_t>(oracle::kTripPassengers,
                              [](std::int32_t passengers) { return passengers >= 4; }),
       [](StageProgramBuilder& b, std::uint64_t limit) {
         auto const rows =
             b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kPassengers}));
         b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
         auto const shifted = add_days(b, date_literal(b, kMaxDate - 3),
                                       b.field_in(rows, trip::kPassengers));
         auto const days = b.call("core:subtract_date", "date_date",
                                  {shifted, date_literal(b, kDate20000101)},
                                  sb::int32(b.occurrence_type(shifted).nullable));
         auto const projected =
             b.project(rows, {b.field_in(rows, trip::kId), days},
                       {{kOutOrd, "id", sb::int64(false)}, {kOutValue, "days", sb::int32(true)}});
         b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
         b.result(b.limit(projected, limit));
       }},
  };
  for (auto const& c : cases) {
    auto const& enough = find_case(std::string(c.name) + "_enough");
    auto const& few = find_case(std::string(c.name) + "_few");
    ++g_checks;
    CHECK(std::string_view{enough.status} == "CUGEO_GEOMETRY_CUDF_SUCCESS" &&
              std::string_view{few.status} == c.few_status,
          "[%s] oracle statuses %s, %s", c.name, enough.status, few.status);
    for (auto* chunks : {static_cast<Chunks*>(nullptr), &single}) {
      auto const suffix = std::string(chunks != nullptr ? "_chunk1" : "");
      for (auto const* expected : {&enough, &few}) {
        StageProgramBuilder b;
        c.build(b, expected == &enough ? kEnough : oracle::kTripRows + 1);
        auto const run = executor.run(b, {{sb::kTrip, t.trip}}, chunks);
        if (chunks != nullptr) chunks->next = 1;
        auto const check = std::string(expected->name) + suffix;
        if (expected == &enough) {
          expect_rows_without(check, run, expected->rows, c.raising);
        } else {
          compare_or_status(check, run, *expected);
        }
      }
    }
  }
}

// The re_ordered_f8_div_* oracle cases, resident and one trip row per
// chunk: a Filter, or a Project item, dividing by the zero tips above ORDER
// BY id LIMIT 49, as a TOP_K and as a LIMIT over a SORT, under an outer
// LIMIT: LIMIT 3 returns PostgreSQL's three rows, LIMIT 49 raises.
void ordered_bounds(Executor& executor, Context const& context, Tables& t) {
  TripChunks chunked{context};
  for (auto const filter : {true, false}) {
    auto const name = std::string("re_ordered_f8_div_") + (filter ? "filter" : "project");
    auto const& enough = find_case(name + "_enough");
    auto const& few = find_case(name + "_few");
    ++g_checks;
    CHECK(std::string_view{enough.status} == "CUGEO_GEOMETRY_CUDF_SUCCESS" &&
              std::string_view{few.status} == "CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO",
          "[%s] oracle statuses %s, %s", name.c_str(), enough.status, few.status);
    for (auto const order : {Order::kTopK, Order::kSort}) {
      for (auto* chunks : {static_cast<Chunks*>(nullptr), &chunked.single}) {
        for (auto const* expected : {&enough, &few}) {
          StageProgramBuilder b;
          auto const rows =
              b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kTip}));
          std::uint64_t inner{};
          if (order == Order::kTopK) {
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
            inner = b.top_k(rows, {{b.field_in(rows, trip::kId), false, false}},
                            oracle::kTripRows + 1);
          } else {
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
            auto const sorted = b.sort(rows, {{b.field_in(rows, trip::kId), false, false}});
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
            inner = b.limit(sorted, oracle::kTripRows + 1);
          }
          std::uint64_t above{};
          if (filter) {
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
            auto const kept = b.filter(
                inner, less_than(b, "float64", f64(b, 0.0),
                                 checked_div(b, f64(b, 1.0), b.field_in(inner, trip::kTip))));
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
            above = b.project(kept, {b.field_in(kept, trip::kId)},
                              {{kOutOrd, "id", sb::int64(false)}});
          } else {
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
            above = b.project(
                inner,
                {b.field_in(inner, trip::kId),
                 checked_div(b, f64(b, 1.0), b.field_in(inner, trip::kTip))},
                {{kOutOrd, "id", sb::int64(false)}, {kOutValue, "value", sb::float64(true)}});
          }
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          b.result(b.limit(above, expected == &enough ? kEnough : oracle::kTripRows + 1));
          auto const run = executor.run(b, {{sb::kTrip, t.trip}}, chunks);
          if (chunks != nullptr) chunks->next = 1;
          compare_or_status(std::string(expected->name) + order_name(order) +
                                (chunks != nullptr ? "_chunk1" : ""),
                            run, *expected);
        }
      }
    }
  }
}

// The re_invariant_div_* oracle cases, resident and one trip row per chunk:
// SELECT t.id, 1.0 / (SELECT tip FROM trip WHERE id = 1016) FROM trip t
// WHERE t.id < b LIMIT 3, the scalar subquery a constant join of trip 1016's
// zero tip, under no ORDER BY and as a TOP_K on t.id. Under b = 0 the
// division is evaluated on no row and PostgreSQL returns none (`_no_rows`);
// under b = 1002 it raises on row 1000 (`_rows`).
void invariant_division(Executor& executor, Context const& context, Tables& t) {
  TripChunks chunked{context};
  struct InvariantCase final {
    char const* name;
    std::int64_t below;
    bool ordered;
  };
  std::vector<InvariantCase> const cases{
      {"re_invariant_div_no_rows", 0, false},
      {"re_invariant_div_rows", 1002, false},
      {"re_invariant_div_topk_no_rows", 0, true},
      {"re_invariant_div_topk_rows", 1002, true},
  };
  for (auto const& c : cases) {
    auto const& expected = find_case(c.name);
    for (auto* chunks : {static_cast<Chunks*>(nullptr), &chunked.single}) {
      StageProgramBuilder b;
      auto const rows = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId}));
      auto const other =
          b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kTip}));
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const zero = b.filter(other, sb::compare(b, "core:equal", "int64",
                                                    {b.field_in(other, trip::kId), i64(b, 1016)}));
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const tip = b.project(zero, {b.field_in(zero, trip::kTip)},
                                 {{kOutConstant, "tip", sb::float64(true)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE);
      auto const first = b.limit(tip, 1);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const join = b.constant_join(rows, first);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const kept =
          b.filter(join, less_than(b, "int64", b.field_in(join, trip::kId), i64(b, c.below)));
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const quotient = checked_div(b, f64(b, 1.0), b.field_in(kept, kOutConstant));
      auto const projected =
          b.project(kept, {b.field_in(kept, trip::kId), quotient},
                    {{kOutOrd, "id", sb::int64(false)}, {kOutValue, "value", sb::float64(true)}});
      if (c.ordered) {
        ordered_limit(b, projected, kOutOrd, Order::kTopK, kEnough);
      } else {
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        b.result(b.limit(projected, kEnough));
      }
      auto const run = executor.run(b, {{sb::kTrip, t.trip}}, chunks);
      if (chunks != nullptr) chunks->next = 1;
      compare_or_status(std::string(c.name) + (chunks != nullptr ? "_chunk1" : ""), run, expected);
    }
  }
}

// The re_sc_* oracle cases: trips 1003 (NULL pickup), 1005 (EMPTY pickup)
// and 1006, in that order, the pickup at SRID 0 and the dropoff at SRID 4326
// (and at SRID 0, for the negative radius).
constexpr char const* kSc = "sc";
constexpr char const* kScDomain = "sc_rows";
constexpr std::uint32_t kScId = 1700;
constexpr std::uint32_t kScPickup = 1701;
constexpr std::uint32_t kScDropoff = 1702;
constexpr std::uint32_t kScDropoffZero = 1703;
constexpr std::size_t kScTrips[] = {3, 5, 6};
constexpr std::size_t kScRows = std::size(kScTrips);

cugeo_geometry_cudf_table* import_sc(Context const& context, std::size_t begin, std::size_t end) {
  TableImport table(context, end - begin);
  std::vector<I64> ids;
  std::vector<char const*> pickup;
  std::vector<char const*> dropoff;
  for (auto row = begin; row < end; ++row) {
    ids.push_back(oracle::kTripId[kScTrips[row]]);
    pickup.push_back(oracle::kTripPickupWkb[kScTrips[row]]);
    dropoff.push_back(oracle::kTripDropoffWkb[kScTrips[row]]);
  }
  table.fixed<std::int64_t>(kScId, "id", sb::int64(false), ids);
  table.geometry(kScPickup, "pickup", true, decode_wkb(context, pickup, CUGEO_GEOMETRY_CUDA_POINT, 0), 0);
  table.geometry(kScDropoff, "dropoff", true, decode_wkb(context, dropoff, CUGEO_GEOMETRY_CUDA_POINT, 4326),
                 4326);
  table.geometry(kScDropoffZero, "dropoff_zero", true,
                 decode_wkb(context, dropoff, CUGEO_GEOMETRY_CUDA_POINT, 0), 0);
  return table.import(kSc, kScDomain);
}

std::uint64_t read_sc(StageProgramBuilder& b) {
  auto const point = [](std::int32_t srid) {
    return sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POINT, true, true, srid);
  };
  return b.read(kSc, kScDomain,
                {{kScId, "id", sb::int64(false)},
                 {kScPickup, "pickup", point(0)},
                 {kScDropoff, "dropoff", point(4326)},
                 {kScDropoffZero, "dropoff_zero", point(0)}});
}

// The sc table resident and one row per chunk.
struct ScTables final {
  cugeo_geometry_cudf_table* resident{};
  Chunks single;
  // Trip 1003, then 1005 and 1006 in one chunk.
  Chunks split;
  explicit ScTables(Context const& context) : resident(import_sc(context, 0, kScRows)) {
    auto const import = [&](std::size_t first, std::size_t last) {
      return import_sc(context, first, last);
    };
    single.input_id = kSc;
    single.total_rows = kScRows;
    std::vector<std::size_t> each;
    for (std::size_t row = 0; row <= kScRows; ++row) each.push_back(row);
    append_chunks(single, each, import);
    split.input_id = kSc;
    split.total_rows = kScRows;
    append_chunks(split, std::vector<std::size_t>{0, 1, kScRows}, import);
  }
  ScTables(ScTables const&) = delete;
  ScTables& operator=(ScTables const&) = delete;
  ~ScTables() {
    cugeo_geometry_cudf_table_release(resident);
    for (auto* chunk : single.tables) cugeo_geometry_cudf_table_release(chunk);
    for (auto* chunk : split.tables) cugeo_geometry_cudf_table_release(chunk);
  }
};

using Pair = std::function<std::uint64_t(StageProgramBuilder&, std::uint64_t, std::uint64_t)>;

std::uint64_t make_line(StageProgramBuilder& b, std::uint64_t a, std::uint64_t c) {
  return b.call("spatial:make_line", "point_point", {a, c},
                sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING, true));
}

std::uint64_t line_length(StageProgramBuilder& b, std::uint64_t a, std::uint64_t c) {
  return b.call("spatial:length", "geometry", {make_line(b, a, c)}, sb::float64(true));
}

constexpr std::uint32_t kAllFamilies = (CUGEO_GEOMETRY_CUDF_FAMILY_GEOMETRYCOLLECTION << 1) - 1;

// ST_Buffer(point, 1).
std::uint64_t buffer_one(StageProgramBuilder& b, std::uint64_t point) {
  return b.call("spatial:buffer", "geometry_float64", {point, f64(b, 1.0)},
                sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON, true));
}

// <overlay>(ST_Buffer(a, 1), ST_Buffer(c, 1)).
std::uint64_t buffered_shape(StageProgramBuilder& b, char const* name, std::uint64_t a,
                             std::uint64_t c) {
  return b.call(name, "geometry_geometry", {buffer_one(b, a), buffer_one(b, c)},
                sb::geometry(kAllFamilies, true));
}

// ST_Area(<overlay>(ST_Buffer(a, 1), ST_Buffer(c, 1))).
Pair buffered_overlay(char const* name) {
  return [name](StageProgramBuilder& b, std::uint64_t a, std::uint64_t c) {
    return b.call("spatial:area", "geometry", {buffered_shape(b, name, a, c)},
                  sb::float64(true));
  };
}

Pair predicate(char const* name) {
  return [name](StageProgramBuilder& b, std::uint64_t a, std::uint64_t c) {
    return sb::spatial_predicate(b, name, a, c);
  };
}

// The re_sc_* oracle cases, resident and one row per chunk: SELECT id,
// <item> FROM sc LIMIT n as a PROJECT returns the rows before
// trip 1005 (`_enough`) or raises PostgreSQL's error (`_few`); the Filter
// ST_DWithin(pickup, dropoff_zero, -1.0) IS NULL likewise;
// re_sc_makeline_qual_order's Filter evaluates ST_MakeLine only on the rows
// `pickup IS NULL` keeps, so it raises nothing; and re_sc_case_geometry_*'s
// item ST_Area(CASE WHEN id = 1006 THEN ST_Intersection(...) ELSE
// ST_Buffer(pickup, 1) END) raises only on trip 1006, the one row its THEN
// arm is evaluated on.
void spatial_calls(Executor& executor, Context const& context) {
  ScTables sc{context};
  struct ScCase final {
    char const* op;
    Pair item;
    sb::Type type;
  };
  std::vector<ScCase> const cases{
      {"distance", sb::distance, sb::float64(true)},
      {"intersects", predicate("spatial:intersects"), sb::boolean(true)},
      {"contains", predicate("spatial:contains"), sb::boolean(true)},
      {"within", predicate("spatial:within"), sb::boolean(true)},
      {"covers", predicate("spatial:covers"), sb::boolean(true)},
      {"coveredby", predicate("spatial:covered_by"), sb::boolean(true)},
      {"touches", predicate("spatial:touches"), sb::boolean(true)},
      {"dwithin",
       [](StageProgramBuilder& b, std::uint64_t a, std::uint64_t c) {
         return sb::dwithin(b, a, c, f64(b, 1.0));
       },
       sb::boolean(true)},
      {"length_makeline", line_length, sb::float64(true)},
      {"intersection", buffered_overlay("spatial:intersection"), sb::float64(true)},
      {"difference", buffered_overlay("spatial:difference"), sb::float64(true)},
      {"union", buffered_overlay("spatial:union"), sb::float64(true)},
      {"symdifference", buffered_overlay("spatial:sym_difference"), sb::float64(true)},
  };
  auto const run_case = [&](std::string const& check, oracle::Case const& expected,
                            Chunks* chunks, auto const& build) {
    StageProgramBuilder b;
    build(b);
    auto const run = executor.run(b, {{kSc, chunks != nullptr ? chunks->tables[0] : sc.resident}},
                                  chunks);
    if (chunks != nullptr) chunks->next = 1;
    compare_or_status(check, run, expected);
  };
  for (auto const& c : cases) {
    for (auto const* suffix : {"_enough", "_few"}) {
      auto const name = std::string("re_sc_") + c.op + suffix;
      auto const& expected = find_case(name);
      ++g_checks;
      CHECK(std::string_view{expected.status} ==
                (std::string_view{suffix} == "_enough" ? "CUGEO_GEOMETRY_CUDF_SUCCESS" : "CUGEO_GEOMETRY_CUDF_MIXED_SRID"),
            "[%s] oracle status %s", name.c_str(), expected.status);
      auto const limit = find_case(std::string("re_sc_") + c.op + "_enough").rows +
                         (std::string_view{suffix} == "_few" ? 1 : 0);
      for (auto* chunks : {static_cast<Chunks*>(nullptr), &sc.single}) {
        auto const check = name + (chunks != nullptr ? "_chunk1" : "");
        run_case(check, expected, chunks, [&](StageProgramBuilder& b) {
          auto const rows = read_sc(b);
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          auto const item = c.item(b, b.field_in(rows, kScPickup), b.field_in(rows, kScDropoff));
          auto const projected =
              b.project(rows, {b.field_in(rows, kScId), item},
                        {{kOutOrd, "id", sb::int64(false)}, {kOutValue, "value", c.type}});
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          b.result(b.limit(projected, limit));
        });
      }
    }
  }
  auto const filtered = [&](StageProgramBuilder& b, std::optional<std::uint64_t> limit,
                            auto const& conjunct) {
    auto const rows = read_sc(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const kept = b.filter(rows, conjunct(b, rows));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const projected =
        b.project(kept, {b.field_in(kept, kScId)}, {{kOutOrd, "id", sb::int64(false)}});
    if (!limit.has_value()) {
      b.result(projected);
      return;
    }
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.limit(projected, *limit));
  };
  for (auto const* suffix : {"_enough", "_few"}) {
    auto const name = std::string("re_sc_dwithin_negative_filter") + suffix;
    auto const& expected = find_case(name);
    ++g_checks;
    CHECK(std::string_view{expected.status} ==
              (std::string_view{suffix} == "_enough" ? "CUGEO_GEOMETRY_CUDF_SUCCESS" : "CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS"),
          "[%s] oracle status %s", name.c_str(), expected.status);
    auto const limit = find_case("re_sc_dwithin_negative_filter_enough").rows +
                       (std::string_view{suffix} == "_few" ? 1 : 0);
    for (auto* chunks : {static_cast<Chunks*>(nullptr), &sc.single}) {
      run_case(name + (chunks != nullptr ? "_chunk1" : ""), expected, chunks,
               [&](StageProgramBuilder& b) {
                 filtered(b, limit, [](StageProgramBuilder& b, std::uint64_t rows) {
                   return sb::is_null(b, sb::dwithin(b, b.field_in(rows, kScPickup),
                                                     b.field_in(rows, kScDropoffZero),
                                                     f64(b, -1.0)));
                 });
               });
    }
  }
  auto const& ordered = find_case("re_sc_makeline_qual_order");
  for (auto* chunks : {static_cast<Chunks*>(nullptr), &sc.single}) {
    run_case(std::string(ordered.name) + (chunks != nullptr ? "_chunk1" : ""), ordered, chunks,
             [&](StageProgramBuilder& b) {
               filtered(b, std::nullopt, [](StageProgramBuilder& b, std::uint64_t rows) {
                 auto const pickup = b.field_in(rows, kScPickup);
                 auto const line = sb::is_null(
                     b, line_length(b, pickup, b.field_in(rows, kScDropoff)));
                 return sb::and_(b, line, sb::is_null(b, pickup));
               });
             });
  }
  for (auto const* suffix : {"_enough", "_few"}) {
    auto const name = std::string("re_sc_case_geometry") + suffix;
    auto const& expected = find_case(name);
    ++g_checks;
    CHECK(std::string_view{expected.status} ==
              (std::string_view{suffix} == "_enough" ? "CUGEO_GEOMETRY_CUDF_SUCCESS" : "CUGEO_GEOMETRY_CUDF_MIXED_SRID"),
          "[%s] oracle status %s", name.c_str(), expected.status);
    auto const limit = find_case("re_sc_case_geometry_enough").rows +
                       (std::string_view{suffix} == "_few" ? 1 : 0);
    for (auto* chunks : {static_cast<Chunks*>(nullptr), &sc.single}) {
      run_case(name + (chunks != nullptr ? "_chunk1" : ""), expected, chunks,
               [&](StageProgramBuilder& b) {
                 auto const rows = read_sc(b);
                 b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
                 auto const pickup = b.field_in(rows, kScPickup);
                 auto const taken = sb::compare(b, "core:equal", "int64",
                                                {b.field_in(rows, kScId), i64(b, 1006)});
                 auto const shape = buffered_shape(b, "spatial:intersection", pickup,
                                                   b.field_in(rows, kScDropoff));
                 auto const selected =
                     b.call("core:case_when", "searched_geometry",
                            {taken, shape, buffer_one(b, pickup)},
                            sb::geometry(kAllFamilies, true));
                 auto const area =
                     b.call("spatial:area", "geometry", {selected}, sb::float64(true));
                 auto const projected = b.project(
                     rows, {b.field_in(rows, kScId), area},
                     {{kOutOrd, "id", sb::int64(false)}, {kOutValue, "value", sb::float64(true)}});
                 b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
                 b.result(b.limit(projected, limit));
               });
    }
  }
}

// The stored pp_trip_srid rows with per-value labels, resident and as trips
// 1-2 then 3-4: SELECT id, ST_Distance(pickup, dropoff) LIMIT 3 returns trip
// 1 (both SRID 0) and trip 3 (both SRID 4326) at distance 5, each a 3-4-5
// pair, and trip 2 (NULL pickup) as NULL; LIMIT 4 reaches trip 4 (SRID 0
// against 4326) and raises the mixed-SRID error.
void per_value_calls(Executor& executor, Context const& context) {
  constexpr char const* input = "pv";
  constexpr char const* domain = "pv_rows";
  constexpr std::size_t kRows = oracle::kPpTripSridRows;
  auto const import = [&](std::size_t first, std::size_t last) {
    TableImport table(context, last - first);
    table.fixed<std::int64_t>(1, "id", sb::int64(false),
                              {oracle::kPpTripSridId + first, oracle::kPpTripSridId + last});
    auto const decoded = [&](char const* const* wkb) {
      return decode_wkb(context, {wkb + first, wkb + last}, CUGEO_GEOMETRY_CUDA_POINT, 0, nullptr, 0, nullptr,
                        CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE);
    };
    table.geometry(2, "pickup", true, decoded(oracle::kPpTripSridPickupWkb), 0, std::nullopt,
                   std::nullopt, nullptr, true);
    table.geometry(3, "dropoff", true, decoded(oracle::kPpTripSridDropoffWkb), 0, std::nullopt,
                   std::nullopt, nullptr, true);
    return table.import(input, domain);
  };
  auto* resident = import(0, kRows);
  Chunks split;
  split.input_id = input;
  split.total_rows = kRows;
  append_chunks(split, std::vector<std::size_t>{0, 2, kRows}, import);
  auto point = sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POINT, true);
  point.unknown_crs = true;
  for (auto* chunks : {static_cast<Chunks*>(nullptr), &split}) {
    auto const label = std::string("per_value_distance") + (chunks != nullptr ? "_split" : "");
    auto const run = [&](std::uint64_t limit) {
      StageProgramBuilder b;
      auto const rows = b.read(input, domain,
                               {{1, "id", sb::int64(false)}, {2, "pickup", point},
                                {3, "dropoff", point}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const projected = b.project(
          rows, {b.field_in(rows, 1), sb::distance(b, b.field_in(rows, 2), b.field_in(rows, 3))},
          {{kOutOrd, "id", sb::int64(false)}, {kOutValue, "value", sb::float64(true)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      b.result(b.limit(projected, limit));
      auto result = executor.run(b, {{input, chunks != nullptr ? chunks->tables[0] : resident}},
                                 chunks);
      if (chunks != nullptr) chunks->next = 1;
      return result;
    };
    auto const enough = run(kRows - 1);
    ++g_checks;
    CHECK(enough.status == CUGEO_GEOMETRY_CUDF_SUCCESS && enough.result->rows == kRows - 1,
          "[%s_enough] status %d (%s)", label.c_str(), enough.status, enough.message.c_str());
    if (enough.status == CUGEO_GEOMETRY_CUDF_SUCCESS && enough.result->rows == kRows - 1) {
      auto const& result = *enough.result;
      auto const& value = result.columns.at(1);
      for (std::size_t row = 0; row < kRows - 1; ++row) {
        ++g_checks;
        CHECK(result.columns.at(0).integer(row) == static_cast<std::int64_t>(row + 1) &&
                  (row == 1 ? !value.valid(row)
                            : value.valid(row) &&
                                  std::abs(value.fixed<double>(row) - 5.0) <= 1e-12),
              "[%s_enough] row %zu", label.c_str(), row);
      }
    }
    ++g_checks;
    expect_status(CUGEO_GEOMETRY_CUDF_MIXED_SRID, run(kRows), label + "_few");
  }
  cugeo_geometry_cudf_table_release(resident);
  for (auto* table : split.tables) cugeo_geometry_cudf_table_release(table);
}

// SELECT id, ST_SRID(ST_MakeLine(pickup, dropoff)) over the stored
// pp_trip_srid rows with per-value labels, resident and as trips 1-2 then
// 3-4. The line inherits its endpoints' SRID (contracts/make-line.md; the
// stored make-line srid_rows and direct_rows): LIMIT 3 returns trip 1 (SRID
// 0), trip 2 (NULL pickup) as NULL and trip 3 (SRID 4326); LIMIT 4 reaches
// trip 4 (SRID 0 against 4326) and raises the stored MakeLine error.
void per_value_make_line(Executor& executor, Context const& context) {
  constexpr char const* input = "pv_line";
  constexpr char const* domain = "pv_line_rows";
  constexpr std::size_t kRows = oracle::kPpTripSridRows;
  auto const import = [&](std::size_t first, std::size_t last) {
    TableImport table(context, last - first);
    table.fixed<std::int64_t>(1, "id", sb::int64(false),
                              {oracle::kPpTripSridId + first, oracle::kPpTripSridId + last});
    auto const decoded = [&](char const* const* wkb) {
      return decode_wkb(context, {wkb + first, wkb + last}, CUGEO_GEOMETRY_CUDA_POINT, 0, nullptr, 0, nullptr,
                        CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE);
    };
    table.geometry(2, "pickup", true, decoded(oracle::kPpTripSridPickupWkb), 0, std::nullopt,
                   std::nullopt, nullptr, true);
    table.geometry(3, "dropoff", true, decoded(oracle::kPpTripSridDropoffWkb), 0, std::nullopt,
                   std::nullopt, nullptr, true);
    return table.import(input, domain);
  };
  auto* resident = import(0, kRows);
  Chunks split;
  split.input_id = input;
  split.total_rows = kRows;
  append_chunks(split, std::vector<std::size_t>{0, 2, kRows}, import);
  auto point = sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POINT, true);
  point.unknown_crs = true;
  std::optional<std::int32_t> const expected[] = {0, std::nullopt, 4326};
  for (auto* chunks : {static_cast<Chunks*>(nullptr), &split}) {
    auto const label = std::string("per_value_make_line") + (chunks != nullptr ? "_split" : "");
    auto const run = [&](std::uint64_t limit) {
      StageProgramBuilder b;
      auto const rows = b.read(input, domain,
                               {{1, "id", sb::int64(false)}, {2, "pickup", point},
                                {3, "dropoff", point}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const srid = b.call("spatial:srid", "geometry",
                               {make_line(b, b.field_in(rows, 2), b.field_in(rows, 3))},
                               sb::int32(true));
      auto const projected = b.project(
          rows, {b.field_in(rows, 1), srid},
          {{kOutOrd, "id", sb::int64(false)}, {kOutValue, "value", sb::int32(true)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      b.result(b.limit(projected, limit));
      auto result = executor.run(b, {{input, chunks != nullptr ? chunks->tables[0] : resident}},
                                 chunks);
      if (chunks != nullptr) chunks->next = 1;
      return result;
    };
    auto const enough = run(kRows - 1);
    ++g_checks;
    CHECK(enough.status == CUGEO_GEOMETRY_CUDF_SUCCESS && enough.result->rows == kRows - 1,
          "[%s_enough] status %d (%s)", label.c_str(), enough.status, enough.message.c_str());
    if (enough.status == CUGEO_GEOMETRY_CUDF_SUCCESS && enough.result->rows == kRows - 1) {
      auto const& result = *enough.result;
      auto const& value = result.columns.at(1);
      for (std::size_t row = 0; row < kRows - 1; ++row) {
        ++g_checks;
        CHECK(result.columns.at(0).integer(row) == static_cast<std::int64_t>(row + 1) &&
                  value.valid(row) == expected[row].has_value() &&
                  (!expected[row] || value.fixed<std::int32_t>(row) == *expected[row]),
              "[%s_enough] row %zu", label.c_str(), row);
      }
    }
    auto const few = run(kRows);
    expect_status(CUGEO_GEOMETRY_CUDF_MIXED_SRID, few, label + "_few");
    ++g_checks;
    CHECK(few.message.find(error_message("re_sc_length_makeline_few")) != std::string::npos,
          "[%s_few] message %s", label.c_str(), few.message.c_str());
  }
  cugeo_geometry_cudf_table_release(resident);
  for (auto* table : split.tables) cugeo_geometry_cudf_table_release(table);
}

// The central angle in radians between two longitude/latitude Points in
// degrees on the unit sphere (Vincenty's formula).
double central_angle(double lon1, double lat1, double lon2, double lat2) {
  auto const radians = [](double degrees) { return degrees * (std::acos(-1.0) / 180.0); };
  auto const f1 = radians(lat1);
  auto const f2 = radians(lat2);
  auto const dl = radians(lon2 - lon1);
  auto const x = std::cos(f2) * std::sin(dl);
  auto const y = std::cos(f1) * std::sin(f2) - std::sin(f1) * std::cos(f2) * std::cos(dl);
  return std::atan2(std::hypot(x, y),
                    std::sin(f1) * std::sin(f2) + std::cos(f1) * std::cos(f2) * std::cos(dl));
}

// ST_DistanceSphere(pickup, dropoff, r) over the stored pp_trip_srid rows,
// per-value labels, in SQL order: trip 4 pairs SRID 0 with 4326. With trip
// 4's radius NULL, trips 1 and 3 keep their angles (radius 1), trip 2 (NULL
// pickup) and trip 4 are NULL. Trip 4 once more with radius 1 appended:
// LIMIT 4 returns the same rows, LIMIT 5 raises the mixed-SRID error.
void per_value_sphere_radius(Executor& executor, Context const& context) {
  constexpr char const* input = "pv_sphere";
  constexpr char const* domain = "pv_sphere_rows";
  auto const import = [&](std::vector<std::size_t> const& trips, std::vector<F64> const& radii) {
    TableImport table(context, trips.size());
    std::vector<I64> ids;
    std::vector<char const*> pickups;
    std::vector<char const*> dropoffs;
    for (auto const trip : trips) {
      ids.push_back(oracle::kPpTripSridId[trip]);
      pickups.push_back(oracle::kPpTripSridPickupWkb[trip]);
      dropoffs.push_back(oracle::kPpTripSridDropoffWkb[trip]);
    }
    auto const decoded = [&](std::vector<char const*> const& wkb) {
      return decode_wkb(context, wkb, CUGEO_GEOMETRY_CUDA_POINT, 0, nullptr, 0, nullptr, CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE);
    };
    table.fixed<std::int64_t>(1, "id", sb::int64(false), ids);
    table.geometry(2, "pickup", true, decoded(pickups), 0, std::nullopt, std::nullopt, nullptr,
                   true);
    table.geometry(3, "dropoff", true, decoded(dropoffs), 0, std::nullopt, std::nullopt, nullptr,
                   true);
    table.fixed<double>(4, "r", sb::float64(true), radii);
    return table.import(input, domain);
  };
  auto point = sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POINT, true);
  point.unknown_crs = true;
  auto const run = [&](cugeo_geometry_cudf_table* table, std::uint64_t limit) {
    StageProgramBuilder b;
    auto const rows = b.read(input, domain,
                             {{1, "id", sb::int64(false)}, {2, "pickup", point},
                              {3, "dropoff", point}, {4, "r", sb::float64(true)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const sphere = b.call("spatial:distance_sphere", "geometry_geometry_radius",
                               {b.field_in(rows, 2), b.field_in(rows, 3), b.field_in(rows, 4)},
                               sb::float64(true));
    auto const projected = b.project(
        rows, {b.field_in(rows, 1), sphere},
        {{kOutOrd, "id", sb::int64(false)}, {kOutValue, "value", sb::float64(true)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.limit(projected, limit));
    return executor.run(b, {{input, table}}, nullptr);
  };
  F64 const expected[] = {central_angle(0, 0, 3, 4), std::nullopt, central_angle(1, 1, 4, 5),
                          std::nullopt};
  auto const expect_rows = [&](std::string const& label, Run const& result) {
    ++g_checks;
    CHECK(result.status == CUGEO_GEOMETRY_CUDF_SUCCESS && result.result->rows == 4,
          "[%s] status %d (%s)", label.c_str(), result.status, result.message.c_str());
    if (result.status != CUGEO_GEOMETRY_CUDF_SUCCESS || result.result->rows != 4) return;
    auto const& value = result.result->columns.at(1);
    for (std::size_t row = 0; row < 4; ++row) {
      ++g_checks;
      CHECK(result.result->columns.at(0).integer(row) == static_cast<std::int64_t>(row + 1) &&
                value.valid(row) == expected[row].has_value() &&
                (!expected[row] || std::abs(value.fixed<double>(row) - *expected[row]) <= 1e-12),
            "[%s] row %zu", label.c_str(), row);
    }
  };
  auto* stored = import({0, 1, 2, 3}, {1.0, 1.0, 1.0, std::nullopt});
  expect_rows("per_value_sphere_null_radius", run(stored, 4));
  auto* repeated = import({0, 1, 2, 3, 3}, {1.0, 1.0, 1.0, std::nullopt, 1.0});
  expect_rows("per_value_sphere_retry_enough", run(repeated, 4));
  ++g_checks;
  expect_status(CUGEO_GEOMETRY_CUDF_MIXED_SRID, run(repeated, 5), "per_value_sphere_retry_few");
  cugeo_geometry_cudf_table_release(stored);
  cugeo_geometry_cudf_table_release(repeated);
}

// ST_DistanceSphere(a, b) without a radius over per-value labels: it casts
// both Points to geography, where SRID 0 reads as 4326, so (1 1) at SRID 0
// beside (2 2) at 4326 and the same pair with the labels exchanged both give
// the stored PostGIS distance (crates/execution/tests/fixtures/
// distance-sphere, default-radius-srid0-4326 and default-radius-srid4326-0).
// With a radius (geometry_distance_spheroid) the labels compare exactly and
// the pair raises the mixed-SRID error.
void per_value_sphere_default(Executor& executor, Context const& context) {
  constexpr char const* input = "pv_sphere_default";
  constexpr char const* domain = "pv_sphere_default_rows";
  // The stored distance and its two-operand tolerance, in metres.
  constexpr double kDistance = 157225.64850166;
  constexpr double kTolerance = 1.5658592527879592e-08;
  std::vector<char const*> const a{"0101000000000000000000f03f000000000000f03f",
                                   "0101000020e6100000000000000000f03f000000000000f03f"};
  std::vector<char const*> const b{"0101000020e610000000000000000000400000000000000040",
                                   "010100000000000000000000400000000000000040"};
  auto const decoded = [&](std::vector<char const*> const& wkb) {
    return decode_wkb(context, wkb, CUGEO_GEOMETRY_CUDA_POINT, 0, nullptr, 0, nullptr, CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE);
  };
  TableImport import(context, 2);
  import.fixed<std::int64_t>(1, "id", sb::int64(false), std::vector<I64>{1, 2});
  import.geometry(2, "a", true, decoded(a), 0, std::nullopt, std::nullopt, nullptr, true);
  import.geometry(3, "b", true, decoded(b), 0, std::nullopt, std::nullopt, nullptr, true);
  auto* table = import.import(input, domain);
  auto point = sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POINT, true);
  point.unknown_crs = true;
  auto const run = [&](bool radius) {
    StageProgramBuilder builder;
    auto const rows = builder.read(input, domain,
                                   {{1, "id", sb::int64(false)}, {2, "a", point}, {3, "b", point}});
    builder.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    std::vector<std::uint64_t> arguments{builder.field_in(rows, 2), builder.field_in(rows, 3)};
    if (radius) arguments.push_back(f64(builder, 1.0));
    auto const sphere =
        builder.call("spatial:distance_sphere",
                     radius ? "geometry_geometry_radius" : "geometry_geometry", arguments,
                     sb::float64(true));
    builder.result(builder.project(
        rows, {builder.field_in(rows, 1), sphere},
        {{kOutOrd, "id", sb::int64(false)}, {kOutValue, "value", sb::float64(true)}}));
    return executor.run(builder, {{input, table}}, nullptr);
  };
  auto const result = run(false);
  ++g_checks;
  CHECK(result.status == CUGEO_GEOMETRY_CUDF_SUCCESS && result.result->rows == 2,
        "[per_value_sphere_default] status %d (%s)", result.status, result.message.c_str());
  if (result.status == CUGEO_GEOMETRY_CUDF_SUCCESS && result.result->rows == 2) {
    auto const& value = result.result->columns.at(1);
    for (std::size_t row = 0; row < 2; ++row) {
      ++g_checks;
      CHECK(value.valid(row) && std::abs(value.fixed<double>(row) - kDistance) <= kTolerance,
            "[per_value_sphere_default] row %zu", row);
    }
  }
  ++g_checks;
  expect_status(CUGEO_GEOMETRY_CUDF_MIXED_SRID, run(true), "per_value_sphere_default_radius");
  cugeo_geometry_cudf_table_release(table);
}

// CASE WHEN id IN (...) THEN ST_DistanceSphere(a, b) ELSE -1.0 END over two
// stored tables, resident and streamed (contracts/expressions.md, CASE; and
// contracts/point-pair-metric.md, ST_DistanceSphere): the call's refusals
// count only on the rows its arm selects, and a selected refused row is 25.
// - Trips 1003 (NULL pickup), 1005 (EMPTY pickup) and 1006 labelled SRID
//   3857, which the geography cast refuses on a row of two present
//   operands: selecting trip 1003 gives NULL there (strict) and -1 elsewhere;
//   selecting trip 1006 is 25.
// - The zone_m boundaries at SRID 0 (Points beside Polygons and a
//   MultiPolygon) as both operands: selecting the Point, NULL and EMPTY rows
//   gives each Point's distance to itself, 0, and NULL for NULL and EMPTY;
//   selecting Polygon zone 2 is 25.
void sphere_case_demand(Executor& executor, Context const& context) {
  // The stored ST_DistanceSphere fixture's two-operand tolerance, in metres
  // (crates/execution/tests/fixtures/distance-sphere).
  constexpr double kTolerance = 1.5658592527879592e-08;
  struct Source final {
    char const* input;
    char const* domain;
    std::uint32_t kind;
    sb::Type type;
    std::vector<std::size_t> bounds;
    std::vector<I64> ids;
    std::vector<char const*> wkb[2];
    std::vector<std::int64_t> selected;
    std::vector<F64> expected;
    std::int64_t refused;
  };
  std::vector<I64> trip_ids;
  std::vector<char const*> pickups;
  std::vector<char const*> dropoffs;
  for (auto const trip : kScTrips) {
    trip_ids.push_back(oracle::kTripId[trip]);
    pickups.push_back(oracle::kTripPickupWkb[trip]);
    dropoffs.push_back(oracle::kTripDropoffWkb[trip]);
  }
  Source const trips{"sphere_trips", "sphere_trips_rows", CUGEO_GEOMETRY_CUDA_POINT,
                     sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POINT, true, true, 3857), {0, 1, 2, kScRows},
                     trip_ids, {pickups, dropoffs}, {1003}, {kNull, -1.0, -1.0}, 1006};
  std::vector<I64> zone_ids;
  std::vector<char const*> boundaries;
  for (std::size_t zone = 0; zone < oracle::kZoneMixedRows; ++zone) {
    zone_ids.push_back(oracle::kZoneMixedId[zone]);
    boundaries.push_back(oracle::kZoneMixedBoundaryWkb[zone]);
  }
  Source const zones{"sphere_zones", "sphere_zones_rows", CUGEO_GEOMETRY_CUDA_ANY,
                     sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POINT | sb::kRegionFamilies, true, true, 0),
                     {0, 1, 3, oracle::kZoneMixedRows}, zone_ids, {boundaries, boundaries},
                     {1, 3, 4, 6}, {0.0, -1.0, kNull, kNull, -1.0, 0.0, -1.0}, 2};
  auto const import = [&](Source const& s, std::size_t first, std::size_t last) {
    TableImport table(context, last - first);
    table.fixed<std::int64_t>(1, "id", sb::int64(false), part(s.ids, first, last));
    for (std::uint32_t i = 0; i < 2; ++i) {
      table.geometry(2 + i, i == 0 ? "a" : "b", true,
                     decode_wkb(context, part(s.wkb[i], first, last), s.kind, s.type.srid),
                     s.type.srid);
    }
    return table.import(s.input, s.domain);
  };
  auto const run = [&](Source const& s, cugeo_geometry_cudf_table* table, Chunks* chunks,
                       std::vector<std::int64_t> const& ids) {
    StageProgramBuilder b;
    auto const rows =
        b.read(s.input, s.domain, {{1, "id", sb::int64(false)}, {2, "a", s.type}, {3, "b", s.type}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    std::optional<std::uint64_t> taken;
    for (auto const id : ids) {
      auto const equal = sb::compare(b, "core:equal", "int64", {b.field_in(rows, 1), i64(b, id)});
      taken = taken.has_value() ? sb::or_(b, *taken, equal) : equal;
    }
    auto const sphere = b.call("spatial:distance_sphere", "geometry_geometry",
                               {b.field_in(rows, 2), b.field_in(rows, 3)}, sb::float64(true));
    auto const chosen = b.call("core:case_when", "searched_float64",
                               {*taken, sphere, f64(b, -1.0)}, sb::float64(true));
    b.result(b.project(rows, {b.field_in(rows, 1), chosen},
                       {{kOutOrd, "id", sb::int64(false)}, {kOutValue, "value", sb::float64(true)}}));
    auto result = executor.run(b, {{s.input, table}}, chunks);
    if (chunks != nullptr) chunks->next = 1;
    return result;
  };
  for (auto const* source : {&trips, &zones}) {
    auto const& s = *source;
    auto const count = s.ids.size();
    auto* resident = import(s, 0, count);
    Chunks chunks;
    chunks.input_id = s.input;
    chunks.total_rows = count;
    append_chunks(chunks, s.bounds,
                  [&](std::size_t first, std::size_t last) { return import(s, first, last); });
    for (auto* streamed : {static_cast<Chunks*>(nullptr), &chunks}) {
      auto const label = std::string(s.input) + (streamed != nullptr ? "_chunks" : "");
      auto* table = streamed != nullptr ? streamed->tables[0] : resident;
      auto const result = run(s, table, streamed, s.selected);
      ++g_checks;
      CHECK(result.status == CUGEO_GEOMETRY_CUDF_SUCCESS && result.result->rows == count,
            "[%s_selected] status %d (%s)", label.c_str(), result.status, result.message.c_str());
      if (result.status == CUGEO_GEOMETRY_CUDF_SUCCESS && result.result->rows == count) {
        auto const& value = result.result->columns.at(1);
        for (std::size_t row = 0; row < count; ++row) {
          auto const& want = s.expected[row];
          ++g_checks;
          CHECK(result.result->columns.at(0).integer(row) == *s.ids[row] &&
                    value.valid(row) == want.has_value() &&
                    (!want || std::abs(value.fixed<double>(row) - *want) <= kTolerance),
                "[%s_selected] row %zu", label.c_str(), row);
        }
      }
      ++g_checks;
      expect_status(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, run(s, table, streamed, {s.refused}),
                    label + "_refused");
    }
    cugeo_geometry_cudf_table_release(resident);
    for (auto* chunk : chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  }
}

// The re_sc_{distance,length_makeline}_topk_*, re_sc_distance_key and
// re_sc_distance_nested{,_filter}_* oracle cases, as a PROJECT under a
// TOP_K and a LIMIT over a SORT, resident and one
// row per chunk: ORDER BY id LIMIT 1 keeps trip 1003, on which the item no
// sort key reads raises nothing, and returns it; LIMIT 2 keeps 1005 and
// raises. Ordered by the distance itself, NULLS FIRST so that trip 1003
// leads, every row evaluates it and LIMIT 1 raises. Under ORDER BY id LIMIT
// 3 read by an outer LIMIT, the outer LIMIT decides as the inner one did,
// also through a Filter (id < 1005) that the raising rows fail, and through
// a Project forwarding both columns.
void ordered_spatial_calls(Executor& executor, Context const& context) {
  ScTables sc{context};
  struct OrderedCase final {
    char const* name;
    Pair item;
    std::uint64_t limit;
    bool key;
    bool nested;
    bool filtered;
  };
  std::vector<OrderedCase> const cases{
      {"re_sc_distance_topk_enough", sb::distance, 1, false, false, false},
      {"re_sc_distance_topk_few", sb::distance, 2, false, false, false},
      {"re_sc_length_makeline_topk_enough", line_length, 1, false, false, false},
      {"re_sc_length_makeline_topk_few", line_length, 2, false, false, false},
      {"re_sc_distance_key", sb::distance, 1, true, false, false},
      {"re_sc_distance_nested_enough", sb::distance, 1, false, true, false},
      {"re_sc_distance_nested_few", sb::distance, 2, false, true, false},
      {"re_sc_distance_nested_filter_enough", sb::distance, 1, false, true, true},
      {"re_sc_distance_nested_filter_few", sb::distance, 2, false, true, true},
  };
  for (auto const& c : cases) {
    auto const& expected = find_case(c.name);
    for (bool const reproject : {false, true}) {
      if (reproject && !c.nested) continue;
      for (auto const order : {Order::kTopK, Order::kSort}) {
        for (auto* chunks : {static_cast<Chunks*>(nullptr), &sc.single}) {
          StageProgramBuilder b;
          auto const rows = read_sc(b);
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          auto const item = c.item(b, b.field_in(rows, kScPickup), b.field_in(rows, kScDropoff));
          auto const projected = b.project(
              rows, {b.field_in(rows, kScId), item},
              {{kOutOrd, "id", sb::int64(false)}, {kOutValue, "value", sb::float64(true)}});
          auto const keys = [&] {
            std::vector<sb::KeySpec> out;
            out.reserve(2);
            if (c.key) out.push_back({b.field_in(projected, kOutValue), false, true});
            out.push_back({b.field_in(projected, kOutOrd), false, false});
            return out;
          };
          auto const bound = c.nested ? kScRows : c.limit;
          std::uint64_t kept{};
          if (order == Order::kTopK) {
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
            kept = b.top_k(projected, keys(), bound);
          } else {
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
            auto const sorted = b.sort(projected, keys());
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
            kept = b.limit(sorted, bound);
          }
          if (c.filtered) {
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
            kept = b.filter(kept, less_than(b, "int64", b.field_in(kept, kOutOrd), i64(b, 1005)));
          }
          if (reproject) {
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
            kept = b.project(kept, {b.field_in(kept, kOutOrd), b.field_in(kept, kOutValue)},
                             {{kOutOrd, "id", sb::int64(false)},
                              {kOutValue, "value", sb::float64(true)}});
          }
          if (c.nested) {
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
            kept = b.limit(kept, c.limit);
          }
          b.result(kept);
          auto const run = executor.run(
              b, {{kSc, chunks != nullptr ? chunks->tables[0] : sc.resident}}, chunks);
          if (chunks != nullptr) chunks->next = 1;
          compare_or_status(std::string(c.name) + (reproject ? "_projected" : "") +
                                order_name(order) +
                                (chunks != nullptr ? "_chunk1" : ""),
                            run, expected);
        }
      }
    }
  }
}

// The re_sc_first_item_* oracle cases, as a PROJECT under a TOP_K and a
// LIMIT over a SORT, resident and one
// row per chunk: q = ST_Distance(pickup, dropoff at SRID 0) / (id - 1006)
// raises on trip 1006 only, d = ST_Distance(pickup, dropoff at 4326) on 1005
// and 1006. A kept row raises its first raising item's error: ORDER BY id
// LIMIT 2 keeps 1005 (d's CUGEO_GEOMETRY_CUDF_MIXED_SRID), DESC LIMIT 1 keeps 1006 (q's
// division by zero).
void first_item(Executor& executor, Context const& context) {
  ScTables sc{context};
  struct FirstCase final {
    char const* name;
    std::uint64_t limit;
    bool descending;
  };
  std::vector<FirstCase> const cases{
      {"re_sc_first_item_enough", 1, false},
      {"re_sc_first_item_few", 2, false},
      {"re_sc_first_item_desc", 1, true},
  };
  for (auto const& c : cases) {
    auto const& expected = find_case(c.name);
    for (auto const order : {Order::kTopK, Order::kSort}) {
      for (auto* chunks : {static_cast<Chunks*>(nullptr), &sc.single}) {
        StageProgramBuilder b;
        auto const rows = read_sc(b);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const pickup = [&] { return b.field_in(rows, kScPickup); };
        auto const q = checked_div(
            b, sb::distance(b, pickup(), b.field_in(rows, kScDropoffZero)),
            sb::to_float64(b, exact(b, "core:subtract", b.field_in(rows, kScId), i64(b, 1006))));
        auto const d = sb::distance(b, pickup(), b.field_in(rows, kScDropoff));
        auto const projected = b.project(rows, {b.field_in(rows, kScId), q, d},
                                         {{kOutOrd, "id", sb::int64(false)},
                                          {kOutValue, "q", sb::float64(true)},
                                          {kOutConstant, "d", sb::float64(true)}});
        auto const keys = [&] {
          return std::vector<sb::KeySpec>{
              {b.field_in(projected, kOutOrd), c.descending, c.descending}};
        };
        std::uint64_t kept{};
        if (order == Order::kTopK) {
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
          kept = b.top_k(projected, keys(), c.limit);
        } else {
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          auto const sorted = b.sort(projected, keys());
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          kept = b.limit(sorted, c.limit);
        }
        b.result(kept);
        auto const run = executor.run(
            b, {{kSc, chunks != nullptr ? chunks->tables[0] : sc.resident}}, chunks);
        if (chunks != nullptr) chunks->next = 1;
        compare_or_status(std::string(c.name) + order_name(order) +
                              (chunks != nullptr ? "_chunk1" : ""),
                          run, expected);
      }
    }
  }
}

// The re_sc_case_kept_* oracle cases, under a TOP_K and a LIMIT over a
// SORT, resident and one row per chunk: one item, a CASE whose THEN arm
// divides by zero on trip 1006 and whose ELSE arm raises on 1005, either
// ST_DWithin(pickup, pickup, -1.0) over the EMPTY pickup
// (CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS) or 1e308 / (id - 1004.5), a float8 overflow
// (CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE). A kept row raises the error the item
// raises on it, whichever rows share its frame: ORDER BY id LIMIT 2 keeps
// 1005, DESC LIMIT 1 keeps 1006, also from a chunk that holds 1005 before it
// (ScTables::split).
void case_kept(Executor& executor, Context const& context) {
  ScTables sc{context};
  struct KeptCase final {
    char const* name;
    std::uint64_t limit;
    bool descending;
    bool f8;
  };
  std::vector<KeptCase> const cases{
      {"re_sc_case_kept_enough", 1, false, false},
      {"re_sc_case_kept_few", 2, false, false},
      {"re_sc_case_kept_desc", 1, true, false},
      {"re_sc_case_kept_f8_enough", 1, false, true},
      {"re_sc_case_kept_f8_few", 2, false, true},
      {"re_sc_case_kept_f8_desc", 1, true, true},
  };
  for (auto const& c : cases) {
    auto const& expected = find_case(c.name);
    for (auto const order : {Order::kTopK, Order::kSort}) {
      for (auto* chunks : {static_cast<Chunks*>(nullptr), &sc.single, &sc.split}) {
        StageProgramBuilder b;
        auto const rows = read_sc(b);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const id = [&] { return b.field_in(rows, kScId); };
        auto const pickup = [&] { return b.field_in(rows, kScPickup); };
        auto const taken = sb::compare(b, "core:equal", "int64", {id(), i64(b, 1006)});
        auto const zero_at_1006 = sb::to_float64(b, exact(b, "core:subtract", id(), i64(b, 1006)));
        std::uint64_t item{};
        if (c.f8) {
          auto const quotient = checked_div(
              b, sb::distance(b, pickup(), b.field_in(rows, kScDropoffZero)), zero_at_1006);
          auto const half_at_1005 =
              b.call("core:subtract", "float64", {sb::to_float64(b, id()), f64(b, 1004.5)},
                     sb::float64(false));
          auto const overflow = checked_div(b, f64(b, 1e308), half_at_1005);
          item = b.call("core:case_when", "searched_float64", {taken, quotient, overflow},
                        sb::float64(true));
        } else {
          auto const positive =
              less_than(b, "float64", f64(b, 0.0), checked_div(b, f64(b, 1.0), zero_at_1006));
          auto const negative = sb::dwithin(b, pickup(), pickup(), f64(b, -1.0));
          item = b.call("core:case_when", "searched_value", {taken, positive, negative},
                        sb::boolean(true));
        }
        auto const projected =
            b.project(rows, {id(), item},
                      {{kOutOrd, "id", sb::int64(false)},
                       {kOutValue, "v", c.f8 ? sb::float64(true) : sb::boolean(true)}});
        auto const keys = [&] {
          return std::vector<sb::KeySpec>{
              {b.field_in(projected, kOutOrd), c.descending, c.descending}};
        };
        std::uint64_t kept{};
        if (order == Order::kTopK) {
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
          kept = b.top_k(projected, keys(), c.limit);
        } else {
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          auto const sorted = b.sort(projected, keys());
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          kept = b.limit(sorted, c.limit);
        }
        b.result(kept);
        auto const run = executor.run(
            b, {{kSc, chunks != nullptr ? chunks->tables[0] : sc.resident}}, chunks);
        if (chunks != nullptr) chunks->next = 1;
        compare_or_status(std::string(c.name) + order_name(order) +
                              (chunks == &sc.single  ? "_chunk1"
                               : chunks == &sc.split ? "_split"
                                                     : ""),
                          run, expected);
      }
    }
  }
}

// ST_IsEmpty(ST_GeomFromWKB(wkb)) over Binary rows, the emptiness-only
// decode (src/stage_plan/stage_wkb_emptiness.cpp): the damaged table of
// crates/execution/tests/fixtures/limit-zero-output, whose PostgreSQL cases give the
// answers: 1 a Point (f), 2 a Point record cut short, 3 NULL, 4 an EMPTY
// Point (t).
constexpr char const* kDamaged = "damaged";
constexpr char const* kDamagedDomain = "damaged_rows";
constexpr std::uint32_t kDamagedId = 1710;
constexpr std::uint32_t kDamagedWkb = 1711;
constexpr std::size_t kDamagedRows = 4;
constexpr std::int64_t kTruncatedId = 2;

std::vector<std::uint8_t> point_wkb(double x, double y) {
  std::vector<std::uint8_t> wkb{0x01, 0x01, 0x00, 0x00, 0x00};
  for (double const value : {x, y}) {
    std::uint8_t bytes[sizeof(double)];
    std::memcpy(bytes, &value, sizeof(double));
    wkb.insert(wkb.end(), bytes, bytes + sizeof(double));
  }
  return wkb;
}

cugeo_geometry_cudf_table* import_damaged(Context const& context, std::size_t begin, std::size_t end) {
  auto truncated = point_wkb(0.5, 0.5);
  truncated.resize(13);
  auto const nan = std::numeric_limits<double>::quiet_NaN();
  std::vector<std::optional<std::vector<std::uint8_t>>> const records{
      point_wkb(0.5, 0.5), truncated, std::nullopt, point_wkb(nan, nan)};
  TableImport table(context, end - begin);
  std::vector<I64> ids;
  std::vector<std::uint8_t> chars;
  std::vector<std::int64_t> offsets{0};
  std::vector<std::uint8_t> validity;
  for (auto row = begin; row < end; ++row) {
    ids.push_back(static_cast<std::int64_t>(row + 1));
    if (records[row].has_value()) chars.insert(chars.end(), records[row]->begin(), records[row]->end());
    offsets.push_back(static_cast<std::int64_t>(chars.size()));
    validity.push_back(records[row].has_value() ? 1 : 0);
  }
  table.fixed<std::int64_t>(kDamagedId, "id", sb::int64(false), ids);
  table.sliced_binary(kDamagedWkb, "wkb", sb::binary(true), std::move(chars), std::move(offsets),
                      std::move(validity));
  return table.import(kDamaged, kDamagedDomain);
}

void emptiness_decode(Executor& executor, Context const& context) {
  auto* const resident = import_damaged(context, 0, kDamagedRows);
  Chunks single;
  single.input_id = kDamaged;
  single.total_rows = kDamagedRows;
  std::vector<std::size_t> each;
  for (std::size_t row = 0; row <= kDamagedRows; ++row) each.push_back(row);
  append_chunks(single, each, [&](std::size_t first, std::size_t last) {
    return import_damaged(context, first, last);
  });
  auto const run = [&](Chunks* chunks, std::optional<std::uint64_t> limit, bool filter) {
    StageProgramBuilder b;
    auto rows = b.read(kDamaged, kDamagedDomain,
                       {{kDamagedId, "id", sb::int64(false)}, {kDamagedWkb, "wkb", sb::binary(true)}});
    auto const empty = [&](std::uint64_t relation) {
      return sb::is_empty(b, sb::geom_from_wkb(b, b.field_in(relation, kDamagedWkb),
                                               sb::kPointFamily));
    };
    if (filter) {
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const kept = sb::not_(b, empty(rows));
      auto const other = sb::not_(
          b, sb::compare(b, "core:equal", "int64", {b.field_in(rows, kDamagedId), i64(b, kTruncatedId)}));
      rows = b.filter(rows, sb::and_(b, kept, other));
    }
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    std::vector<std::uint64_t> items{b.field_in(rows, kDamagedId)};
    std::vector<sb::FieldSpec> outputs{{kOutOrd, "id", sb::int64(false)}};
    if (!filter) {
      items.push_back(empty(rows));
      outputs.push_back({kOutValue, "empty", sb::boolean(true)});
    }
    auto result = b.project(rows, items, outputs);
    if (limit.has_value()) {
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      result = b.limit(result, *limit);
    }
    b.result(result);
    auto out = executor.run(b, {{kDamaged, chunks != nullptr ? chunks->tables[0] : resident}}, chunks);
    if (chunks != nullptr) chunks->next = 1;
    return out;
  };
  for (auto* chunks : {static_cast<Chunks*>(nullptr), &single}) {
    auto const suffix = std::string(chunks != nullptr ? "_chunk1" : "");
    for (auto const& [name, limit] :
         std::vector<std::pair<char const*, std::optional<std::uint64_t>>>{
             {"re_damaged_unlimited", std::nullopt}, {"re_damaged_prefix", 1},
             {"re_damaged_three", 3}, {"re_damaged_all", kDamagedRows}}) {
      compare_or_status(std::string(name) + suffix, run(chunks, limit, false), find_case(name));
    }
    compare_or_status("re_damaged_guard" + suffix, run(chunks, std::nullopt, true),
                      find_case("re_damaged_guard"));
  }
  cugeo_geometry_cudf_table_release(resident);
  for (auto* chunk : single.tables) cugeo_geometry_cudf_table_release(chunk);
}

void batched_source_rejections(Executor& executor, Context const& context) {
  constexpr std::uint32_t peer = 1801, unused = 1802;
  for (auto const mark : std::array<std::uint8_t, 3>{0, CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED, 4}) {
    auto const import = [&](std::size_t begin, std::size_t end) {
      std::vector<char const*> records;
      for (auto row = begin; row < end; ++row)
        records.push_back(row == 0 ? "0101000000000000000000f03f0000000000000040" :
                          mark == 0 ? nullptr : "0101000000000000000000f03f");
      auto rejections = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_decode_rejections);
      auto decoded = decode_wkb(context, records, CUGEO_GEOMETRY_CUDA_POINT, 0, nullptr, CUGEO_GEOMETRY_CUDA_FAMILY_POINT, &rejections);
      auto peer_rejections = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_decode_rejections);
      auto peer_decoded = decode_wkb(context, records, CUGEO_GEOMETRY_CUDA_POINT, 0, nullptr, CUGEO_GEOMETRY_CUDA_FAMILY_POINT, &peer_rejections);
      auto unused_rejections = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_decode_rejections);
      auto unused_decoded = decode_wkb(context, records, CUGEO_GEOMETRY_CUDA_POINT, 0, nullptr, CUGEO_GEOMETRY_CUDA_FAMILY_POINT, &unused_rejections);
      std::array<std::uint8_t, 2> const wkb{0, mark}, native{0, static_cast<std::uint8_t>(mark ? CUGEO_GEOMETRY_CUDF_IO_ERROR : 0)}, invalid{255, 255};
      DeviceBytes w(context.cuda(), wkb.data() + begin, end - begin);
      DeviceBytes n(context.cuda(), native.data() + begin, end - begin);
      DeviceBytes u(context.cuda(), invalid.data() + begin, end - begin);
      auto supplied = rejections;
      supplied.rejected_bytes = end - begin;
      supplied.status = CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH;
      std::snprintf(supplied.message, sizeof(supplied.message), "batch geometry");
      supplied.encoding = CUGEO_GEOMETRY_CUDF_REJECTION_WKB_RECORDS;
      supplied.rejected = w.get<std::uint8_t>();
      auto const* rejection_view = begin == end ? nullptr : &supplied;
      TableImport table(context, end - begin);
      std::vector<I64> ids;
      for (auto row = begin; row < end; ++row) ids.push_back(static_cast<std::int64_t>(row + 1));
      table.fixed<std::int64_t>(kOrd, "ord", sb::int64(false), ids);
      table.geometry(kX, "g", true, decoded, 0, std::nullopt, std::nullopt, rejection_view);
      supplied.encoding = CUGEO_GEOMETRY_CUDF_REJECTION_NATIVE_STATUS;
      supplied.rejected = n.get<std::uint8_t>();
      table.geometry(peer, "h", true, peer_decoded, 0, std::nullopt, std::nullopt, rejection_view);
      supplied.encoding = CUGEO_GEOMETRY_CUDF_REJECTION_WKB_RECORDS;
      supplied.rejected = u.get<std::uint8_t>();
      table.geometry(unused, "unbound", true, unused_decoded, 0, std::nullopt, std::nullopt, rejection_view);
      auto* result = table.import("batch_rejections", "batch_rows");
      if (rejections.rejected_owner) cugeo_geometry_cudf_external_owner_release(rejections.rejected_owner);
      if (peer_rejections.rejected_owner) cugeo_geometry_cudf_external_owner_release(peer_rejections.rejected_owner);
      if (unused_rejections.rejected_owner) cugeo_geometry_cudf_external_owner_release(unused_rejections.rejected_owner);
      return result;
    };
    auto* resident = import(0, 2);
    Chunks chunks;
    chunks.input_id = "batch_rejections"; chunks.total_rows = 2;
    append_chunks(chunks, std::array<std::size_t, 4>{0, 1, 1, 2}, import);
    for (auto* split : {static_cast<Chunks*>(nullptr), &chunks}) {
      for (auto const guarded : {false, true}) {
        StageProgramBuilder b;
        auto rows = b.read("batch_rejections", "batch_rows", {
            {kOrd, "ord", sb::int64(false)}, {kX, "g", sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POINT, true)},
            {peer, "h", sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POINT, true)}});
        if (guarded) {
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          rows = b.filter(rows, sb::compare(b, "core:equal", "int64", {b.field_in(rows, kOrd), i64(b, 1)}));
        }
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto output = b.project(rows,
            {b.field_in(rows, kOrd), sb::st_x(b, b.field_in(rows, kX)), sb::st_x(b, b.field_in(rows, peer))},
            {{kOutOrd, "ord", sb::int64(false)}, {kOutValue, "x", sb::float64(true)}, {1803, "y", sb::float64(true)}});
        b.result(output);
        std::vector<std::size_t> feedback;
        stage::StageRuntimeTestHooks hooks;
        hooks.rejection_feedback = [&](std::size_t fields) { feedback.push_back(fields); };
        stage::set_stage_runtime_test_hooks(&hooks);
        auto run = executor.run(b, {{"batch_rejections", split ? split->tables[0] : resident}}, split);
        stage::set_stage_runtime_test_hooks(nullptr);
        if (split) split->next = 1;
        auto const expected = mark == 4 ? CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT : guarded || mark == 0 ? CUGEO_GEOMETRY_CUDF_SUCCESS : CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH;
        CHECK((mark == CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED && !guarded)
                  ? run.status == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH || run.status == CUGEO_GEOMETRY_CUDF_IO_ERROR
                  : run.status == expected,
              "batched marks %u guarded %d: status %d", unsigned(mark), guarded, run.status);
        if (run.status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
          CHECK(run.result.has_value(), "batched geometry result");
          auto const& r = *run.result;
          CHECK(r.rows == (guarded ? 1 : 2) && r.columns.size() == 3 &&
                r.names == std::vector<std::string>({"ord", "x", "y"}), "batched complete payload dimensions and names");
          std::vector<std::int64_t> ids;
          for (std::size_t row = 0; row < r.rows; ++row) {
            CHECK(r.columns[0].logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 && r.columns[0].valid(row), "batched row identity type");
            auto const id = r.columns[0].integer(row); ids.push_back(id);
            for (std::size_t col = 1; col < 3; ++col) {
              CHECK(r.columns[col].logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 && r.columns[col].valid(row) == (id == 1), "batched NULL and type");
              if (id == 1) CHECK(r.columns[col].fixed<double>(row) == 1., "batched copied ordinate");
            }
          }
          std::sort(ids.begin(), ids.end());
          CHECK(ids == (guarded ? std::vector<std::int64_t>{1} : std::vector<std::int64_t>{1, 2}),
                "batched source identities and multiplicity");
        } else CHECK(!run.result.has_value(), "rejected batch publishes no result");
        // stage_row_errors.hpp: one feedback download per Read batch, across bound fields.
        CHECK(!feedback.empty() && std::all_of(feedback.begin(), feedback.end(), [](auto n) { return n == 2; }) &&
              feedback.size() <= (split ? 2 : 1), "bound rejection fields share batch feedback");
        ++g_checks;
      }
    }
    cugeo_geometry_cudf_table_release(resident);
    for (auto* table : chunks.tables) cugeo_geometry_cudf_table_release(table);
  }
}

void source_rejection_encoding(Executor& executor, Context const& context) {
  struct Case {
    cugeo_geometry_cudf_rejection_encoding encoding;
    std::uint8_t mark;
    cugeo_geometry_cudf_status status;
    cugeo_geometry_cudf_status expected;
  };
  for (auto const test : std::array{
           Case{CUGEO_GEOMETRY_CUDF_REJECTION_UNIFORM, 1, CUGEO_GEOMETRY_CUDF_IO_ERROR, CUGEO_GEOMETRY_CUDF_IO_ERROR},
           Case{CUGEO_GEOMETRY_CUDF_REJECTION_NATIVE_STATUS, CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
                CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH},
           Case{CUGEO_GEOMETRY_CUDF_REJECTION_NATIVE_STATUS, CUGEO_GEOMETRY_CUDF_IO_ERROR, CUGEO_GEOMETRY_CUDF_IO_ERROR, CUGEO_GEOMETRY_CUDF_IO_ERROR},
           Case{CUGEO_GEOMETRY_CUDF_REJECTION_WKB_RECORDS, CUGEO_GEOMETRY_CUDA_WKB_ROW_LITTLE_ENDIAN,
                CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH},
           Case{CUGEO_GEOMETRY_CUDF_REJECTION_WKB_RECORDS, CUGEO_GEOMETRY_CUDA_WKB_ROW_BIG_ENDIAN,
                CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH},
           Case{CUGEO_GEOMETRY_CUDF_REJECTION_WKB_RECORDS, CUGEO_GEOMETRY_CUDA_WKB_ROW_MIXED_ENDIAN,
                CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH},
           Case{CUGEO_GEOMETRY_CUDF_REJECTION_WKB_RECORDS, 4, CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT},
           Case{CUGEO_GEOMETRY_CUDF_REJECTION_WKB_RECORDS, 5, CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT},
           Case{CUGEO_GEOMETRY_CUDF_REJECTION_WKB_RECORDS, 6, CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT},
           Case{CUGEO_GEOMETRY_CUDF_REJECTION_WKB_RECORDS, 7, CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT},
           Case{CUGEO_GEOMETRY_CUDF_REJECTION_WKB_RECORDS, 8, CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT},
           Case{CUGEO_GEOMETRY_CUDF_REJECTION_WKB_RECORDS, 9, CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT},
           Case{CUGEO_GEOMETRY_CUDF_REJECTION_WKB_RECORDS, CUGEO_GEOMETRY_CUDA_WKB_ROW_FIRST_FAILURE,
                CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH},
           Case{CUGEO_GEOMETRY_CUDF_REJECTION_WKB_RECORDS, CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED,
                CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH},
           Case{CUGEO_GEOMETRY_CUDF_REJECTION_WKB_RECORDS, CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_HEX,
                CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH},
           Case{CUGEO_GEOMETRY_CUDF_REJECTION_WKB_RECORDS, CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_HEX + 1,
                CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT},
           Case{CUGEO_GEOMETRY_CUDF_REJECTION_NATIVE_STATUS, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
                CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT},
           Case{CUGEO_GEOMETRY_CUDF_REJECTION_NATIVE_STATUS, 255, CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT},
           Case{CUGEO_GEOMETRY_CUDF_REJECTION_WKB_RECORDS, 255, CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT},
           Case{256, 1, CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT}}) {
    auto rejections = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_decode_rejections);
    auto decoded = decode_wkb(context,
        {"0101000000000000000000f03f0000000000000040", "0101000000000000000000f03f"},
        CUGEO_GEOMETRY_CUDA_POINT, 0, nullptr, CUGEO_GEOMETRY_CUDA_FAMILY_POINT, &rejections);
    std::array<std::uint8_t, 2> const marks{0, test.mark};
    DeviceBytes device(context.cuda(), marks.data(), marks.size());
    auto supplied = rejections;
    supplied.rejected = device.get<std::uint8_t>();
    supplied.encoding = test.encoding;
    supplied.status = test.status;
    TableImport table(context, marks.size());
    table.fixed<std::int64_t>(kOrd, "ord", sb::int64(false), {1, 2});
    table.geometry(kX, "g", true, decoded, 0, std::nullopt, std::nullopt, &supplied);
    auto imported = table.try_import("encoded", "encoded_rows");
    cugeo_geometry_cudf_external_owner_release(rejections.rejected_owner);
    if (test.encoding > CUGEO_GEOMETRY_CUDF_REJECTION_NATIVE_STATUS) {
      CHECK(imported.status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT && imported.table == nullptr,
            "unknown source rejection encoding: %d", imported.status);
      ++g_checks;
      continue;
    }
    CHECK(imported.status == CUGEO_GEOMETRY_CUDF_SUCCESS && imported.table != nullptr,
          "encoded source table: %d %s", imported.status, imported.message.c_str());
    for (auto const limited : {false, true}) {
      if (limited && test.expected != CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT) continue;
      StageProgramBuilder b;
      auto const rows = b.read("encoded", "encoded_rows",
          {{kOrd, "ord", sb::int64(false)}, {kX, "g", sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POINT, true)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const projected = b.project(rows,
          {b.field_in(rows, kOrd), sb::st_x(b, b.field_in(rows, kX))},
          {{kOutOrd, "ord", sb::int64(false)}, {kOutValue, "x", sb::float64(true)}});
      if (limited) b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      b.result(limited ? b.limit(projected, 1) : projected);
      auto const result = executor.run(b, {{"encoded", imported.table}});
      CHECK(result.status == test.expected && !result.result.has_value(),
            "source rejection encoding %u mark %u limit %d: status %d expected %d",
            test.encoding, unsigned(test.mark), int(limited), result.status, test.expected);
      ++g_checks;
    }
    cugeo_geometry_cudf_table_release(imported.table);
  }
  batched_source_rejections(executor, context);
}

// Constructed Envelopes over a NaN bound, whose rings close unequal, so
// ST_Distance raises CUGEO_GEOMETRY_CUDF_DISTANCE_EVALUATION_FAILED on those rows alone
// (contracts/limit.md, "Spatial calls in expressions").
constexpr char const* kBoxes = "boxes";
constexpr char const* kBoxesDomain = "boxes_rows";
constexpr std::uint32_t kBoxId = 1720;
constexpr std::uint32_t kBoxX1 = 1721;
constexpr std::uint32_t kBoxY1 = 1722;
constexpr std::uint32_t kBoxX2 = 1723;
constexpr std::uint32_t kBoxY2 = 1724;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
// Row r has id r + 1; ids 5 and 6 hold a NaN x1.
std::vector<F64> const kBoxX1s{0.0, 1.0, 6.0, 7.0, kNaN, kNaN};
std::vector<F64> const kBoxY1s{0.0, 6.0, 1.0, 7.0, 0.0, 2.0};
std::vector<F64> const kBoxX2s{2.0, 3.0, 8.0, 9.0, 2.0, 4.0};
std::vector<F64> const kBoxY2s{1.0, 8.0, 4.0, 9.0, 3.0, 4.0};
std::vector<std::int64_t> const kRaisingBoxes{5, 6};
constexpr std::size_t kBoxRows = 6;

cugeo_geometry_cudf_table* import_boxes(Context const& context, std::size_t begin, std::size_t end) {
  TableImport table(context, end - begin);
  std::vector<I64> ids;
  for (auto row = begin; row < end; ++row) ids.emplace_back(static_cast<std::int64_t>(row + 1));
  table.fixed<std::int64_t>(kBoxId, "id", sb::int64(false), ids);
  table.fixed<double>(kBoxX1, "x1", sb::float64(false), part(kBoxX1s, begin, end));
  table.fixed<double>(kBoxY1, "y1", sb::float64(false), part(kBoxY1s, begin, end));
  table.fixed<double>(kBoxX2, "x2", sb::float64(false), part(kBoxX2s, begin, end));
  table.fixed<double>(kBoxY2, "y2", sb::float64(false), part(kBoxY2s, begin, end));
  return table.import(kBoxes, kBoxesDomain);
}

// ST_Distance from row r's box to POINT (5 5), from its bounds.
double box_distance(std::size_t r) {
  auto const gap = [](double low, double high) {
    return std::max({low - 5.0, 0.0, 5.0 - high});
  };
  return std::hypot(gap(*kBoxX1s[r], *kBoxX2s[r]), gap(*kBoxY1s[r], *kBoxY2s[r]));
}

// SELECT id FROM boxes WHERE ST_Distance(ST_MakeEnvelope(x1, y1, x2, y2),
// 'POINT (5 5)') IS NOT NULL LIMIT n (a Filter), and SELECT id, ST_Distance(...)
// FROM boxes LIMIT n (a Project), resident and one row per chunk. LIMIT 4
// returns the four rows before the raising ones, with their distances, so the
// resident evaluation's marks on ids 5 and 6 raise nothing; LIMIT 5 and
// LIMIT 6 reach a raising row and raise, as PostgreSQL does
// (contracts/limit.md, "Row-level errors" and "Spatial calls in
// expressions").
void distance_marks(Executor& executor, Context const& context) {
  auto* const resident = import_boxes(context, 0, kBoxRows);
  Chunks single;
  single.input_id = kBoxes;
  single.total_rows = kBoxRows;
  std::vector<std::size_t> each;
  for (std::size_t row = 0; row <= kBoxRows; ++row) each.push_back(row);
  append_chunks(single, each, [&](std::size_t first, std::size_t last) {
    return import_boxes(context, first, last);
  });
  auto const run = [&](Chunks* chunks, Where where, std::uint64_t limit) {
    StageProgramBuilder b;
    auto const rows = b.read(kBoxes, kBoxesDomain,
                             {{kBoxId, "id", sb::int64(false)},
                              {kBoxX1, "x1", sb::float64(false)},
                              {kBoxY1, "y1", sb::float64(false)},
                              {kBoxX2, "x2", sb::float64(false)},
                              {kBoxY2, "y2", sb::float64(false)}});
    auto const distance = [&](std::uint64_t relation) {
      auto const box = b.call("spatial:make_envelope", "float64_float64_float64_float64",
                              {b.field_in(relation, kBoxX1), b.field_in(relation, kBoxY1),
                               b.field_in(relation, kBoxX2), b.field_in(relation, kBoxY2)},
                              sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON, false));
      return sb::distance(b, box, b.literal_geometry("POINT (5 5)"));
    };
    std::uint64_t evaluated{};
    if (where == Where::kFilter) {
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const kept = b.filter(rows, sb::not_(b, sb::is_null(b, distance(rows))));
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      evaluated = b.project(kept, {b.field_in(kept, kBoxId)}, {{kOutOrd, "id", sb::int64(false)}});
    } else {
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      evaluated = b.project(rows, {b.field_in(rows, kBoxId), distance(rows)},
                            {{kOutOrd, "id", sb::int64(false)},
                             {kOutValue, "distance", sb::float64(true)}});
    }
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.limit(evaluated, limit));
    auto out = executor.run(b, {{kBoxes, resident}}, chunks);
    if (chunks != nullptr) chunks->next = 1;
    return out;
  };
  constexpr std::uint64_t kKept = kBoxRows - 2;
  for (auto const where : {Where::kFilter, Where::kProject}) {
    for (auto* chunks : {static_cast<Chunks*>(nullptr), &single}) {
      auto const label = std::string("distance_marks") +
                         (where == Where::kFilter ? "_filter" : "_project") +
                         (chunks != nullptr ? "_chunk1" : "");
      auto const enough = run(chunks, where, kKept);
      expect_rows_without(label + "_enough", enough, kKept, kRaisingBoxes);
      if (enough.status == CUGEO_GEOMETRY_CUDF_SUCCESS && where == Where::kProject) {
        auto const& result = *enough.result;
        for (std::size_t row = 0; row < result.rows; ++row) {
          auto const r = static_cast<std::size_t>(result.columns.at(0).integer(row) - 1);
          auto const& value = result.columns.at(1);
          ++g_checks;
          CHECK(r < kBoxRows && value.valid(row) &&
                    std::abs(value.fixed<double>(row) - box_distance(r)) <= 1e-12,
                "[%s_enough] the distance of id %zu", label.c_str(), r + 1);
        }
      }
      for (auto const limit : {kKept + 1, std::uint64_t{kBoxRows}}) {
        ++g_checks;
        expect_status(CUGEO_GEOMETRY_CUDF_DISTANCE_EVALUATION_FAILED, run(chunks, where, limit),
                      label + "_limit" + std::to_string(limit));
      }
    }
  }
  cugeo_geometry_cudf_table_release(resident);
  for (auto* chunk : single.tables) cugeo_geometry_cudf_table_release(chunk);
}

}

int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  Tables tables = import_tables(context);
  {
    Executor executor{context};
    Table table{context};
    sections("classes", [&] { classes_under_limit(executor, table); });
    sections("columnless_membership", [&] { columnless_membership(executor, table); });
    sections("streamed_skip", [&] { streamed_skip(executor, table); });
    sections("second_consumer", [&] { second_consumer(executor, table); });
    sections("past_the_tier", [&] { past_the_tier(executor, table); });
    sections("invariant_scalar", [&] { invariant_scalar(executor, table); });
    sections("partitioned_join", [&] { partitioned_join(executor, context, tables); });
    sections("oracle_cases", [&] { oracle_cases(executor, context, tables); });
    sections("non_key_items", [&] { non_key_items(executor, table); });
    sections("non_key_item_over_groups", [&] { non_key_item_over_groups(executor, table); });
    sections("keys_and_quals", [&] { keys_and_quals(executor, table); });
    sections("join_below_sort", [&] { join_below_sort(executor, context, tables); });
    sections("oracle_top_k_cases", [&] { oracle_top_k_cases(executor, context, tables); });
    sections("ordered_bounds", [&] { ordered_bounds(executor, context, tables); });
    sections("invariant_division", [&] { invariant_division(executor, context, tables); });
    sections("spatial_calls", [&] { spatial_calls(executor, context); });
    sections("per_value_calls", [&] { per_value_calls(executor, context); });
    sections("per_value_make_line", [&] { per_value_make_line(executor, context); });
    sections("per_value_sphere_radius", [&] { per_value_sphere_radius(executor, context); });
    sections("per_value_sphere_default", [&] { per_value_sphere_default(executor, context); });
    sections("sphere_case_demand", [&] { sphere_case_demand(executor, context); });
    sections("ordered_spatial_calls", [&] { ordered_spatial_calls(executor, context); });
    sections("first_item", [&] { first_item(executor, context); });
    sections("case_kept", [&] { case_kept(executor, context); });
    sections("emptiness_decode", [&] { emptiness_decode(executor, context); });
    sections("source_rejection_encoding", [&] { source_rejection_encoding(executor, context); });
    sections("distance_marks", [&] { distance_marks(executor, context); });
  }
  sections.finish();
  release_tables(tables);
  std::printf("row-level errors under LIMIT: %d checks PASS\n", g_checks);
  return 0;
}
