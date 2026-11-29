// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Date values in stage programs on the GPU, through the public C ABI, against
// a host model of PostgreSQL's date semantics.
#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "stage_plan/stage_runtime.hpp"
#include "stage_plan/stage_values_internal.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/bit.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace {

namespace stage = cugeo::geometry::cudf::detail::stage;

constexpr char const* kInput = "cal";
constexpr char const* kDomain = "cal_rows";
constexpr std::uint32_t kOrd = 1700, kDt = 1701, kDe = 1702, kN = 1703, kTm = 1704,
                        kTw = 1705, kTu = 1706, kDx = 1707, kTx = 1708;
constexpr std::uint32_t kOutFirst = 1750;

using I32 = std::optional<std::int32_t>;
using I64 = std::optional<std::int64_t>;
using Cell = std::optional<std::int64_t>;
constexpr auto kNull = std::nullopt;

// PostgreSQL's date range and the last day a microsecond timestamp holds,
// in days since 1970-01-01.
constexpr std::int32_t kMinDate = -2440588;
constexpr std::int32_t kMaxDate = 2145042905;
constexpr std::int32_t kMaxTimestampDate = 106751991;
constexpr std::int64_t kMicrosPerDay = 86'400'000'000;
constexpr std::int64_t kFirstMillis = std::int64_t{kMinDate} * 86'400'000;
constexpr std::int64_t kLastMicros = INT64_MAX;
constexpr std::int64_t kWideMillis = 100'000'000'000'000'000;
constexpr std::int32_t kNullDays = kMaxDate;
constexpr std::int64_t kNullMillis = INT64_MAX;

constexpr sb::Type date_type(bool nullable) { return {CUGEO_GEOMETRY_CUDF_TYPE_DATE, 0, 0, 0, 0, nullable}; }

struct Rows final {
  std::vector<I32> dt{19723, 19724, kNull, -1, 0, 19723, kMinDate, kMaxDate,
                      kMaxTimestampDate, 18000, kNull, 19730, 0};
  std::vector<I32> de{19720, kNull, 19723, 0, -1, 19723, kMaxDate, kMinDate,
                      0, 18000, 1, kNull, 0};
  std::vector<I32> n{1, -1, 5, kNull, 0, 365, 0, 0, 0, -18000, 3, 2, 0};
  // Milliseconds; the last is PostgreSQL's first instant, 4714-11-24 BC.
  std::vector<I64> tm{1704067200000, 1704153600123, kNull, -1, 0, 1704067200000,
                      0, kNull, 9223372036854, -5, 7, 1704585600000, kFirstMillis};
  // Milliseconds: tm + 1, except the first row, past the last millisecond
  // count a microsecond count holds (about 3.17 million years AD).
  std::vector<I64> tw{kWideMillis, 1704153600124, kNull, 0, 1, 1704067200001,
                      1, kNull, 9223372036855, -4, 8, 1704585600001, kFirstMillis + 1};
  // Microseconds, for comparisons that widen tw.
  std::vector<I64> tu{0, 1704153600124000, 5, kNull, 1000, 1704067200001001,
                      -1, 2000, kNull, -4000, 8001, 0, 0};
  // A Date and millisecond timestamps whose NULL rows carry payloads out of
  // range (kNullDays, kNullMillis).
  std::vector<I32> dx{kNull, 0, kNull, 19723, kNull, kNull, -1, 1, kNull, 2, kNull, kNull, 3};
  std::vector<I64> tx{kNull, 0, kNull, 1704067200000, kNull, -5, kNull, kNull, 7, kNull,
                      1704585600000, kNull, kNull};
  [[nodiscard]] std::size_t size() const { return dt.size(); }
};

template <typename T>
std::vector<T> part(std::vector<T> const& values, std::size_t begin, std::size_t end) {
  return {values.begin() + static_cast<std::ptrdiff_t>(begin),
          values.begin() + static_cast<std::ptrdiff_t>(end)};
}

cugeo_geometry_cudf_table* import(Context const& context, Rows const& r, std::size_t begin, std::size_t end) {
  TableImport table(context, end - begin);
  std::vector<I64> ord;
  for (auto row = begin; row < end; ++row) ord.emplace_back(static_cast<std::int64_t>(row));
  table.fixed<std::int64_t>(kOrd, "ord", sb::int64(false), ord);
  table.fixed<std::int32_t>(kDt, "dt", date_type(true), part(r.dt, begin, end));
  table.fixed<std::int32_t>(kDe, "de", date_type(true), part(r.de, begin, end));
  table.fixed<std::int32_t>(kN, "n", sb::int32(true), part(r.n, begin, end));
  table.fixed<std::int64_t>(kTm, "tm", sb::timestamp_ms(true), part(r.tm, begin, end));
  table.fixed<std::int64_t>(kTw, "tw", sb::timestamp_ms(true), part(r.tw, begin, end));
  table.fixed<std::int64_t>(kTu, "tu", sb::timestamp_us(true), part(r.tu, begin, end));
  table.fixed<std::int32_t>(kDx, "dx", date_type(true), part(r.dx, begin, end), kNullDays);
  table.fixed<std::int64_t>(kTx, "tx", sb::timestamp_ms(true), part(r.tx, begin, end),
                            kNullMillis);
  return table.import(kInput, kDomain);
}

std::uint64_t read(StageProgramBuilder& b) {
  return b.read(kInput, kDomain,
                {{kOrd, "ord", sb::int64(false)},
                 {kDt, "dt", date_type(true)},
                 {kDe, "de", date_type(true)},
                 {kN, "n", sb::int32(true)},
                 {kTm, "tm", sb::timestamp_ms(true)},
                 {kTw, "tw", sb::timestamp_ms(true)},
                 {kTu, "tu", sb::timestamp_us(true)},
                 {kDx, "dx", date_type(true)},
                 {kTx, "tx", sb::timestamp_ms(true)}});
}

// A table resident, in chunks [0,2) [2,2) [2,rows), and one row per chunk.
struct Table final {
  cugeo_geometry_cudf_table* whole{};
  Chunks chunks;
  Chunks single;
  Table(Context const& context, Rows const& rows) {
    whole = import(context, rows, 0, rows.size());
    auto const fill = [&](Chunks& out, std::vector<std::size_t> const& bounds) {
      out.input_id = kInput;
      out.total_rows = rows.size();
      append_chunks(out, bounds, [&](std::size_t first, std::size_t last) {
        return import(context, rows, first, last);
      });
    };
    fill(chunks, {0, 2, 2, rows.size()});
    std::vector<std::size_t> each;
    for (std::size_t row = 0; row <= rows.size(); ++row) each.push_back(row);
    fill(single, each);
  }
  Table(Table const&) = delete;
  Table& operator=(Table const&) = delete;
  ~Table() {
    for (auto* chunk : chunks.tables) cugeo_geometry_cudf_table_release(chunk);
    for (auto* chunk : single.tables) cugeo_geometry_cudf_table_release(chunk);
    cugeo_geometry_cudf_table_release(whole);
  }
};

std::uint64_t date_literal(StageProgramBuilder& b, std::int32_t days) {
  return b.literal(date_type(false), true, sb::signed_bits(days));
}
std::uint64_t int32_literal(StageProgramBuilder& b, std::int32_t value) {
  return b.literal(sb::int32(false), true, sb::signed_bits(value));
}
std::uint64_t to_timestamp(StageProgramBuilder& b, std::uint64_t date) {
  return b.call("core:to_timestamp", "date", {date},
                sb::timestamp_us(b.occurrence_type(date).nullable));
}
std::uint64_t day_arithmetic(StageProgramBuilder& b, char const* name, std::uint64_t date,
                             std::uint64_t days) {
  return b.call(name, "date_int32", {date, days}, date_type(sb::any_nullable(b, {date, days})));
}
std::uint64_t subtract_date(StageProgramBuilder& b, std::uint64_t l, std::uint64_t r) {
  return b.call("core:subtract_date", "date_date", {l, r}, sb::int32(sb::any_nullable(b, {l, r})));
}

using Items = std::function<std::vector<std::uint64_t>(StageProgramBuilder&, std::uint64_t)>;
using Predicate = std::function<std::uint64_t(StageProgramBuilder&, std::uint64_t)>;
using Expected = std::vector<std::vector<Cell>>;  // rows of (ord, items...)

// SELECT ord, <items> FROM cal [WHERE <where>] ORDER BY ord.
void build(StageProgramBuilder& b, Items const& items, Predicate const& where) {
  auto rows = read(b);
  if (where) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    rows = b.filter(rows, where(b, rows));
  }
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto values = items(b, rows);
  values.insert(values.begin(), b.field_in(rows, kOrd));
  std::vector<sb::FieldSpec> outputs;
  for (std::size_t i = 0; i < values.size(); ++i) {
    outputs.push_back({static_cast<std::uint32_t>(kOutFirst + i), "v" + std::to_string(i),
                       b.occurrence_type(values[i])});
  }
  auto const projected = b.project(rows, values, outputs);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  b.result(b.sort(projected, {{b.field_in(projected, kOutFirst), false, false}}), outputs);
}

Cell cell(HostColumn const& column, std::size_t row) {
  if (!column.valid(row)) return kNull;
  if (column.logical == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN) return column.fixed<std::uint8_t>(row) != 0;
  return column.integer(row);
}

Expected observed(Run const& run, std::string const& check) {
  ++g_checks;
  CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] status %d (%s)", check.c_str(), run.status,
        run.message.c_str());
  Expected out;
  auto const& result = *run.result;
  for (std::size_t row = 0; row < result.rows; ++row) {
    std::vector<Cell> cells;
    for (auto const& column : result.columns) cells.push_back(cell(column, row));
    out.push_back(std::move(cells));
  }
  return out;
}

std::string render(Expected const& rows) {
  std::string out;
  for (auto const& row : rows) {
    for (auto const& value : row) out += value ? std::to_string(*value) + " " : "NULL ";
    out += "\n";
  }
  return out;
}

struct Suite final {
  Executor& executor;
  Table& table;

  Run run(Items const& items, Predicate const& where, Chunks* chunks) {
    StageProgramBuilder b;
    build(b, items, where);
    auto result = executor.run(b, {{kInput, table.whole}}, chunks);
    if (chunks != nullptr) chunks->next = 1;
    return result;
  }

  void rows(std::string const& name, Items const& items, Predicate const& where,
            Expected const& want) {
    for (auto const& [suffix, chunks] :
         {std::pair<char const*, Chunks*>{"", nullptr}, {"_streamed", &table.chunks},
          {"_chunk1", &table.single}}) {
      auto const check = name + suffix;
      auto const got = observed(run(items, where, chunks), check);
      CHECK(got == want, "[%s] rows differ:\n%s\nwant:\n%s", check.c_str(), render(got).c_str(),
            render(want).c_str());
    }
  }

  void error(std::string const& name, Items const& items, Predicate const& where,
             char const* message, cugeo_geometry_cudf_status status = CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE) {
    for (auto const& [suffix, chunks] :
         {std::pair<char const*, Chunks*>{"", nullptr}, {"_streamed", &table.chunks},
          {"_chunk1", &table.single}}) {
      auto const check = name + suffix;
      auto const result = run(items, where, chunks);
      expect_status(status, result, check);
      expect_names(check, result, message);
    }
  }
};

Cell strict(std::optional<std::int64_t> a, std::optional<std::int64_t> b,
            std::function<std::int64_t(std::int64_t, std::int64_t)> const& f) {
  if (!a || !b) return kNull;
  return f(*a, *b);
}
Cell of(I32 value) { return value ? Cell{*value} : kNull; }

void arithmetic(Suite& suite, Rows const& r) {
  // SELECT ord, dt + n, dt - n, dt - de, CASE WHEN n > 0 THEN dt ELSE de END,
  //        dt IS NULL, (CASE WHEN n > 0 THEN dt END) + 1 FROM cal ORDER BY ord.
  auto const items = [](StageProgramBuilder& b, std::uint64_t rows) {
    auto const dt = b.field_in(rows, kDt);
    auto const de = b.field_in(rows, kDe);
    auto const n = b.field_in(rows, kN);
    auto const positive = sb::compare(b, "core:less_than", "int32", {int32_literal(b, 0), n});
    auto const chosen = b.call("core:case_when", "searched_value", {positive, dt, de},
                               date_type(true));
    // CASE WHEN n > 0 THEN dt END + 1: the CASE leaves its unselected rows'
    // payload unwritten, which the calendar kernel must not read.
    auto const selected = b.call("core:case_when", "searched_value",
                                 {positive, dt, b.literal(date_type(true), false, 0)},
                                 date_type(true));
    return std::vector<std::uint64_t>{day_arithmetic(b, "core:add_days", dt, n),
                                      day_arithmetic(b, "core:subtract_days", dt, n),
                                      subtract_date(b, dt, de), chosen, sb::is_null(b, dt),
                                      day_arithmetic(b, "core:add_days", selected,
                                                     int32_literal(b, 1))};
  };
  Expected want;
  for (std::size_t i = 0; i < r.size(); ++i) {
    auto const dt = of(r.dt[i]);
    auto const de = of(r.de[i]);
    auto const n = of(r.n[i]);
    auto const pick = n && *n > 0 ? dt : de;
    want.push_back({static_cast<std::int64_t>(i), strict(dt, n, std::plus<>{}),
                    strict(dt, n, std::minus<>{}), strict(dt, de, std::minus<>{}), pick,
                    Cell{!dt.has_value()}, n && *n > 0 && dt ? Cell{*dt + 1} : kNull});
  }
  suite.rows("date_arithmetic", items, nullptr, want);
}

void widening(Suite& suite, Rows const& r) {
  // SELECT ord, dt::timestamp, tm - dt::timestamp FROM cal
  // WHERE dt <= DATE '294247-01-10' ORDER BY ord: the last day a microsecond
  // timestamp holds widens; the ms - us difference is exact microseconds.
  auto const items = [](StageProgramBuilder& b, std::uint64_t rows) {
    auto const widened = to_timestamp(b, b.field_in(rows, kDt));
    return std::vector<std::uint64_t>{widened,
                                      sb::subtract_timestamp(b, b.field_in(rows, kTm), widened)};
  };
  auto const where = [](StageProgramBuilder& b, std::uint64_t rows) {
    return sb::compare(b, "core:less_equal", "date",
                       {b.field_in(rows, kDt), date_literal(b, kMaxTimestampDate)});
  };
  Expected want;
  for (std::size_t i = 0; i < r.size(); ++i) {
    if (!r.dt[i] || *r.dt[i] > kMaxTimestampDate) continue;
    auto const micros = static_cast<std::int64_t>(*r.dt[i]) * kMicrosPerDay;
    Cell difference = r.tm[i] ? Cell{*r.tm[i] * 1000 - micros} : kNull;
    want.push_back({static_cast<std::int64_t>(i), micros, difference});
  }
  suite.rows("date_to_timestamp", items, where, want);
}

void literals(Suite& suite, Rows const& r) {
  // WHERE dt IN (DATE '2024-01-01', DATE '1970-01-01') OR dt < DATE '1969-12-31'.
  auto const items = [](StageProgramBuilder& b, std::uint64_t rows) {
    return std::vector<std::uint64_t>{b.field_in(rows, kDt)};
  };
  auto const where = [](StageProgramBuilder& b, std::uint64_t rows) {
    auto const dt = b.field_in(rows, kDt);
    auto const listed = b.call("core:in_list", "date",
                               {dt, date_literal(b, 19723), date_literal(b, 0)},
                               sb::boolean(true));
    return sb::or_(b, listed, sb::compare(b, "core:less_than", "date", {dt, date_literal(b, -1)}));
  };
  Expected want;
  for (std::size_t i = 0; i < r.size(); ++i) {
    auto const dt = r.dt[i];
    if (dt && (*dt == 19723 || *dt == 0 || *dt < -1)) {
      want.push_back({static_cast<std::int64_t>(i), *dt});
    }
  }
  suite.rows("date_literals", items, where, want);
}

// SELECT dt, min(de), max(de), count(*) FROM cal GROUP BY dt, and
// SELECT ord, dt FROM cal ORDER BY dt DESC NULLS FIRST, ord.
void keys(Executor& ex, Table& t, Rows const& r) {
  std::map<Cell, std::vector<Cell>> groups;
  for (std::size_t i = 0; i < r.size(); ++i) {
    auto& group = groups[of(r.dt[i])];
    if (group.empty()) group = {kNull, kNull, 0};
    auto const de = of(r.de[i]);
    if (de) {
      group[0] = group[0] ? std::min(*group[0], *de) : *de;
      group[1] = group[1] ? std::max(*group[1], *de) : *de;
    }
    group[2] = *group[2] + 1;
  }
  Expected want_groups;
  for (auto const& [key, values] : groups) {
    want_groups.push_back({key, values[0], values[1], values[2]});
  }
  std::vector<std::size_t> order(r.size());
  for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    if (!r.dt[a] || !r.dt[b]) return !r.dt[a] && r.dt[b];
    return *r.dt[a] > *r.dt[b];
  });
  Expected want_sorted;
  for (auto const i : order) want_sorted.push_back({static_cast<std::int64_t>(i), of(r.dt[i])});

  for (auto const& [suffix, chunks] :
       {std::pair<char const*, Chunks*>{"", nullptr}, {"_streamed", &t.chunks},
        {"_chunk1", &t.single}}) {
    {
      StageProgramBuilder b;
      auto const rows = read(b);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
      auto const de = b.field_in(rows, kDe);
      b.result(b.aggregate(rows, {b.field_in(rows, kDt)},
                           {{AggKind::MIN, de, date_type(true)},
                            {AggKind::MAX, de, date_type(true)},
                            {AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                           {{kOutFirst, "dt", date_type(true)},
                            {kOutFirst + 1, "lo", date_type(true)},
                            {kOutFirst + 2, "hi", date_type(true)},
                            {kOutFirst + 3, "rows", sb::int64(false)}}));
      auto const check = std::string{"date_groups"} + suffix;
      auto got = observed(ex.run(b, {{kInput, t.whole}}, chunks), check);
      if (chunks != nullptr) chunks->next = 1;
      std::sort(got.begin(), got.end());
      CHECK(got == want_groups, "[%s] groups differ:\n%s\nwant:\n%s", check.c_str(),
            render(got).c_str(), render(want_groups).c_str());
    }
    {
      StageProgramBuilder b;
      auto const rows = read(b);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const sorted = b.sort(rows, {{b.field_in(rows, kDt), true, true},
                                        {b.field_in(rows, kOrd), false, false}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      b.result(b.project(sorted, {b.field_in(sorted, kOrd), b.field_in(sorted, kDt)},
                         {{kOutFirst, "ord", sb::int64(false)},
                          {kOutFirst + 1, "dt", date_type(true)}}));
      auto const check = std::string{"date_sort"} + suffix;
      auto const got = observed(ex.run(b, {{kInput, t.whole}}, chunks), check);
      if (chunks != nullptr) chunks->next = 1;
      CHECK(got == want_sorted, "[%s] order differs:\n%s\nwant:\n%s", check.c_str(),
            render(got).c_str(), render(want_sorted).c_str());
    }
  }
}

// PostgreSQL raises date out of range past either end of the date range, and
// date out of range for timestamp from 294277-01-01. PostgreSQL 18.6
// converts the dates from 294247-01-11 to 294276-12-31, which a signed 64-bit
// Unix microsecond count does not hold: CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED. A batch
// holding a date of each kind reports PostgreSQL's error.
void range_errors(Suite& suite) {
  auto const shift = [](char const* name, std::int32_t days) {
    return [name, days](StageProgramBuilder& b, std::uint64_t rows) {
      return std::vector<std::uint64_t>{
          day_arithmetic(b, name, b.field_in(rows, kDt), int32_literal(b, days))};
    };
  };
  suite.error("date_past_maximum", shift("core:add_days", 1), nullptr, "date out of range");
  suite.error("date_before_minimum", shift("core:subtract_days", 1), nullptr,
              "date out of range");
  suite.error("date_before_minimum_negative", shift("core:add_days", -1), nullptr,
              "date out of range");
  suite.error(
      "date_past_timestamp",
      [](StageProgramBuilder& b, std::uint64_t rows) {
        return std::vector<std::uint64_t>{to_timestamp(b, b.field_in(rows, kDt))};
      },
      nullptr, "date out of range for timestamp");
  // WHERE dt = DATE '294247-01-10' (the last timestamp day), shifted by n days.
  auto const last_day = [](StageProgramBuilder& b, std::uint64_t rows) {
    return sb::compare(b, "core:equal", "date",
                       {b.field_in(rows, kDt), date_literal(b, kMaxTimestampDate)});
  };
  auto const shifted = [](std::int32_t days) {
    return [days](StageProgramBuilder& b, std::uint64_t rows) {
      return std::vector<std::uint64_t>{to_timestamp(
          b, day_arithmetic(b, "core:add_days", b.field_in(rows, kDt), int32_literal(b, days)))};
    };
  };
  constexpr std::int32_t kPostgresTimestampDays = 106762940 - kMaxTimestampDate;
  suite.error("date_past_microseconds", shifted(1), last_day, "64-bit Unix microseconds",
              CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED);
  suite.error("last_postgres_timestamp_date", shifted(kPostgresTimestampDays - 1), last_day,
              "64-bit Unix microseconds", CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED);
  suite.error("first_date_past_postgres", shifted(kPostgresTimestampDays), last_day,
              "date out of range for timestamp");
  // WHERE dt > 1000000: the last timestamp day (+1, past microseconds) and
  // 5874897-12-31 (past PostgreSQL's timestamp range) in one batch.
  Items const both = [](StageProgramBuilder& b, std::uint64_t rows) {
    auto const dt = b.field_in(rows, kDt);
    auto const last =
        sb::compare(b, "core:equal", "date", {dt, date_literal(b, kMaxTimestampDate)});
    auto const next = day_arithmetic(b, "core:add_days", dt, int32_literal(b, 1));
    auto const chosen = b.call("core:case_when", "searched_value", {last, next, dt},
                               date_type(true));
    return std::vector<std::uint64_t>{to_timestamp(b, chosen)};
  };
  Predicate const large_dates = [](StageProgramBuilder& b, std::uint64_t rows) {
    return sb::compare(b, "core:less_than", "date",
                       {date_literal(b, 1000000), b.field_in(rows, kDt)});
  };
  for (auto* chunks : {static_cast<Chunks*>(nullptr), &suite.table.chunks, &suite.table.single}) {
    auto const result = suite.run(both, large_dates, chunks);
    auto const capacity = result.status == CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED;
    expect_status(capacity ? CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED : CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE,
                  result, "both_classes");
    expect_names("both_classes", result,
                 capacity ? "64-bit Unix microseconds" : "date out of range for timestamp");
  }
}

// PostgreSQL evaluates a qual's later conjuncts, an AND's right operand and a
// CASE arm only over the rows that reach them, so a calendar call raises
// nothing on the rows its guard excludes (the first and last dates, whose
// neighbours or timestamps are out of range).
void guards(Suite& suite, Rows const& r) {
  auto const dates = [](StageProgramBuilder& b, std::uint64_t rows) {
    return std::vector<std::uint64_t>{b.field_in(rows, kDt)};
  };
  // WHERE dt > DATE min AND dt < DATE max AND dt + 1 > DATE '1970-01-01'
  //   AND dt - 1 < DATE max.
  auto const qual = [](StageProgramBuilder& b, std::uint64_t rows) {
    auto const dt = b.field_in(rows, kDt);
    auto const inside = sb::and_(
        b, sb::compare(b, "core:less_than", "date", {date_literal(b, kMinDate), dt}),
        sb::compare(b, "core:less_than", "date", {dt, date_literal(b, kMaxDate)}));
    auto const next = sb::compare(b, "core:less_than", "date",
                                  {date_literal(b, 0),
                                   day_arithmetic(b, "core:add_days", dt, int32_literal(b, 1))});
    auto const previous = sb::compare(
        b, "core:less_than", "date",
        {day_arithmetic(b, "core:subtract_days", dt, int32_literal(b, 1)),
         date_literal(b, kMaxDate)});
    return sb::and_(b, sb::and_(b, inside, next), previous);
  };
  Expected want_qual;
  for (std::size_t i = 0; i < r.size(); ++i) {
    auto const dt = r.dt[i];
    if (dt && *dt > kMinDate && *dt < kMaxDate && *dt + 1 > 0) {
      want_qual.push_back({static_cast<std::int64_t>(i), *dt});
    }
  }
  suite.rows("guarded_qual", dates, qual, want_qual);

  // SELECT ord, dt <= DATE '294247-01-10' AND tm < dt::timestamp FROM cal.
  auto const connective = [](StageProgramBuilder& b, std::uint64_t rows) {
    auto const dt = b.field_in(rows, kDt);
    auto const fits = sb::compare(b, "core:less_equal", "date",
                                  {dt, date_literal(b, kMaxTimestampDate)});
    auto const before = sb::compare(b, "core:less_than", "timestamp",
                                    {b.field_in(rows, kTm), to_timestamp(b, dt)});
    return std::vector<std::uint64_t>{sb::and_(b, fits, before)};
  };
  Expected want_connective;
  for (std::size_t i = 0; i < r.size(); ++i) {
    auto const dt = r.dt[i];
    auto const tm = r.tm[i];
    Cell left = dt ? Cell{*dt <= kMaxTimestampDate} : kNull;
    Cell right = dt && tm && *dt <= kMaxTimestampDate
                     ? Cell{*tm * 1000 < static_cast<std::int64_t>(*dt) * kMicrosPerDay}
                     : kNull;
    Cell value = kNull;
    if (left == Cell{0} || right == Cell{0}) {
      value = 0;
    } else if (left && right) {
      value = 1;
    }
    want_connective.push_back({static_cast<std::int64_t>(i), value});
  }
  suite.rows("guarded_and", connective, nullptr, want_connective);

  // WHERE CASE WHEN dt < DATE max THEN dt + 1 > de ELSE FALSE END.
  auto const selected = [](StageProgramBuilder& b, std::uint64_t rows) {
    auto const dt = b.field_in(rows, kDt);
    auto const de = b.field_in(rows, kDe);
    auto const condition =
        sb::compare(b, "core:less_than", "date", {dt, date_literal(b, kMaxDate)});
    auto const then_arm = sb::compare(
        b, "core:less_than", "date",
        {de, day_arithmetic(b, "core:add_days", dt, int32_literal(b, 1))});
    auto const else_arm = b.literal(sb::boolean(false), true, 0);
    return b.call("core:case_when", "searched_value", {condition, then_arm, else_arm},
                  sb::boolean(true));
  };
  Expected want_case;
  for (std::size_t i = 0; i < r.size(); ++i) {
    auto const dt = r.dt[i];
    auto const de = r.de[i];
    if (dt && *dt < kMaxDate && de && *de < *dt + 1) {
      want_case.push_back({static_cast<std::int64_t>(i), *dt});
    }
  }
  suite.rows("guarded_case", dates, selected, want_case);
}

// The timestamp calls raise too: tm - TIMESTAMP '294247-01-10
// 04:00:54.775807' leaves the interval range for a negative tm ("interval
// out of range"), and date_trunc('month', tm) of 4714-11-24 BC precedes the
// first timestamp ("timestamp out of range"); a guard keeps both from the
// rows it excludes.
void timestamp_guards(Suite& suite, Rows const& r) {
  auto const dates = [](StageProgramBuilder& b, std::uint64_t rows) {
    return std::vector<std::uint64_t>{b.field_in(rows, kDt)};
  };
  auto const after_epoch = [](StageProgramBuilder& b, std::uint64_t rows) {
    return sb::compare(b, "core:less_equal", "timestamp",
                       {b.literal(sb::timestamp_us(false), true, 0), b.field_in(rows, kTm)});
  };
  auto const until_last = [](StageProgramBuilder& b, std::uint64_t rows) {
    auto const last = b.literal(sb::timestamp_us(false), true, sb::signed_bits(kLastMicros));
    return sb::compare(b, "core:less_than", "duration",
                       {sb::subtract_timestamp(b, b.field_in(rows, kTm), last),
                        b.literal(sb::duration_us(false), true, 0)});
  };
  auto const truncated = [](StageProgramBuilder& b, std::uint64_t rows) {
    auto const tm = b.field_in(rows, kTm);
    return sb::compare(b, "core:less_equal", "timestamp", {sb::date_trunc(b, "month", tm), tm});
  };
  Expected want_rows;
  Expected want_values;
  for (std::size_t i = 0; i < r.size(); ++i) {
    auto const tm = r.tm[i];
    if (tm && *tm >= 0) want_rows.push_back({static_cast<std::int64_t>(i), of(r.dt[i])});
    // FALSE AND x is FALSE; NULL AND TRUE is NULL.
    want_values.push_back({static_cast<std::int64_t>(i), tm ? Cell{*tm >= 0} : kNull});
  }
  for (auto const& [name, guarded] :
       {std::pair<char const*, Predicate>{"guarded_subtract_timestamp", until_last},
        {"guarded_date_trunc", truncated}}) {
    auto const qual = [after_epoch, guarded](StageProgramBuilder& b, std::uint64_t rows) {
      return sb::and_(b, after_epoch(b, rows), guarded(b, rows));
    };
    suite.rows(std::string{name} + "_qual", dates, qual, want_rows);
    auto const connective = [qual](StageProgramBuilder& b, std::uint64_t rows) {
      return std::vector<std::uint64_t>{qual(b, rows)};
    };
    suite.rows(std::string{name} + "_and", connective, nullptr, want_values);
  }
  // Unguarded, both raise as PostgreSQL does.
  auto const unguarded = [](Predicate const& raising) {
    return [raising](StageProgramBuilder& b, std::uint64_t rows) {
      return std::vector<std::uint64_t>{raising(b, rows)};
    };
  };
  suite.error("subtract_timestamp_overflow", unguarded(until_last), nullptr,
              "interval out of range");
  suite.error("date_trunc_before_first", unguarded(truncated), nullptr, "timestamp out of range");
}

// A comparison with a millisecond operand compares at milliseconds and
// never raises: tm < tw directly, and tw < tu with each microsecond value
// folded to milliseconds, exact even for tw's first row, past the last
// millisecond count a microsecond count holds. The guarded forms (a qual,
// AND, CASE) agree with it.
void millisecond_guards(Suite& suite, Rows const& r) {
  auto const later = [](StageProgramBuilder& b, std::uint64_t rows) {
    return sb::compare(b, "core:less_than", "timestamp",
                       {b.field_in(rows, kTm), b.field_in(rows, kTw)});
  };
  auto const widened = [](StageProgramBuilder& b, std::uint64_t rows) {
    return sb::compare(b, "core:less_than", "timestamp",
                       {b.field_in(rows, kTw), b.field_in(rows, kTu)});
  };
  auto const after_first = [](StageProgramBuilder& b, std::uint64_t rows) {
    return sb::compare(b, "core:less_than", "int64",
                       {b.literal(sb::int64(false), true, 0), b.field_in(rows, kOrd)});
  };
  auto const ords = [](StageProgramBuilder&, std::uint64_t) {
    return std::vector<std::uint64_t>{};
  };
  // WHERE ord > 0 AND tw < tu.
  auto const qual = [after_first, widened](StageProgramBuilder& b, std::uint64_t rows) {
    return sb::and_(b, after_first(b, rows), widened(b, rows));
  };
  // SELECT ord, ord > 0 AND tw < tu,
  //        CASE WHEN ord > 0 THEN tw < tu END.
  auto const values = [after_first, widened](StageProgramBuilder& b, std::uint64_t rows) {
    auto const selected = b.call("core:case_when", "searched_value",
                                 {after_first(b, rows), widened(b, rows),
                                  b.literal(sb::boolean(true), false, 0)},
                                 sb::boolean(true));
    return std::vector<std::uint64_t>{sb::and_(b, after_first(b, rows), widened(b, rows)),
                                      selected};
  };
  Expected want_rows;
  Expected want_values;
  Expected want_later;
  for (std::size_t i = 0; i < r.size(); ++i) {
    auto const ord = static_cast<std::int64_t>(i);
    Cell const before = r.tw[i] && r.tu[i] ? Cell{*r.tw[i] * 1000 < *r.tu[i]}
                            : kNull;
    if (i > 0 && before == Cell{1}) want_rows.push_back({ord});
    want_values.push_back({ord, i == 0 ? Cell{0} : before, i == 0 ? kNull : before});
    want_later.push_back({ord, r.tm[i] && r.tw[i] ? Cell{*r.tm[i] < *r.tw[i]} : kNull});
  }
  suite.rows("millisecond_widened_qual", ords, qual, want_rows);
  suite.rows("millisecond_widened_guarded", values, nullptr, want_values);
  Expected want_widened;
  for (std::size_t i = 0; i < r.size(); ++i) {
    // Exact in 128 bits: tw's first row times 1000 leaves int64.
    want_widened.push_back(
        {static_cast<std::int64_t>(i),
         r.tw[i] && r.tu[i] ? Cell{static_cast<__int128_t>(*r.tw[i]) * 1000 < *r.tu[i]} : kNull});
  }
  suite.rows("millisecond_widened_unguarded",
             [widened](StageProgramBuilder& b, std::uint64_t rows) {
               return std::vector<std::uint64_t>{widened(b, rows)};
             },
             nullptr, want_widened);
  suite.rows("millisecond_compare_unguarded",
             [later](StageProgramBuilder& b, std::uint64_t rows) {
               return std::vector<std::uint64_t>{later(b, rows)};
             },
             nullptr, want_later);
}

// tm (milliseconds) against microsecond literals with and without a
// sub-millisecond part, on either side of each comparison, as PostgreSQL
// compares them in microseconds; and the guard counter of a qual of such
// comparisons beside a millisecond - microsecond column comparison.
void millisecond_literals(Suite& suite, Executor& executor, Table& table, Rows const& r) {
  std::vector<std::int64_t> const literals{-1500, -1000, -4500, 500, 7000, 7999,
                                           1704067200000500, kFirstMillis * 1000 + 1};
  auto const micros = [](StageProgramBuilder& b, std::int64_t value) {
    return b.literal(sb::timestamp_us(false), true, sb::signed_bits(value));
  };
  auto const items = [&](StageProgramBuilder& b, std::uint64_t rows) {
    std::vector<std::uint64_t> out;
    for (auto const literal : literals) {
      auto const tm = [&] { return b.field_in(rows, kTm); };
      out.push_back(sb::compare(b, "core:less_than", "timestamp", {tm(), micros(b, literal)}));
      out.push_back(sb::compare(b, "core:less_equal", "timestamp", {tm(), micros(b, literal)}));
      out.push_back(sb::compare(b, "core:less_than", "timestamp", {micros(b, literal), tm()}));
      out.push_back(sb::compare(b, "core:less_equal", "timestamp", {micros(b, literal), tm()}));
      out.push_back(sb::compare(b, "core:equal", "timestamp", {tm(), micros(b, literal)}));
      out.push_back(sb::compare(b, "core:equal", "timestamp", {micros(b, literal), tm()}));
      out.push_back(b.call("core:not_distinct", "timestamp", {tm(), micros(b, literal)},
                           sb::boolean(false)));
      out.push_back(sb::compare(b, "core:in_list", "timestamp",
                                {tm(), micros(b, literal), micros(b, 7000)}));
    }
    return out;
  };
  Expected want;
  for (std::size_t i = 0; i < r.size(); ++i) {
    std::vector<Cell> row{static_cast<std::int64_t>(i)};
    auto const tm = r.tm[i] ? I64{*r.tm[i] * 1000} : kNull;
    for (auto const literal : literals) {
      auto const op = [&](auto f) { return tm ? Cell{f(*tm, literal)} : kNull; };
      row.push_back(op([](auto a, auto b) { return a < b; }));
      row.push_back(op([](auto a, auto b) { return a <= b; }));
      row.push_back(op([](auto a, auto b) { return b < a; }));
      row.push_back(op([](auto a, auto b) { return b <= a; }));
      row.push_back(op([](auto a, auto b) { return a == b; }));
      row.push_back(op([](auto a, auto b) { return a == b; }));
      row.push_back(Cell{tm && *tm == literal});
      row.push_back(tm ? Cell{*tm == literal || *tm == 7000} : kNull);
    }
    want.push_back(std::move(row));
  }
  suite.rows("millisecond_literals", items, nullptr, want);

  // WHERE ord > 0 AND tm >= '...00.0005' AND tm < '...00.0075', and the
  // same with tw < tu last: no conjunct can raise, so none is evaluated over
  // a subset of the rows.
  auto const ords = [](StageProgramBuilder&, std::uint64_t) {
    return std::vector<std::uint64_t>{};
  };
  auto const folded = [&](StageProgramBuilder& b, std::uint64_t rows) {
    auto const tm = [&] { return b.field_in(rows, kTm); };
    auto const first = sb::compare(b, "core:less_than", "int64",
                                   {b.literal(sb::int64(false), true, 0), b.field_in(rows, kOrd)});
    return sb::and_(b, sb::and_(b, first, sb::compare(b, "core:less_equal", "timestamp",
                                                      {micros(b, 500), tm()})),
                    sb::compare(b, "core:less_than", "timestamp", {tm(), micros(b, 7500)}));
  };
  auto const widening = [&](StageProgramBuilder& b, std::uint64_t rows) {
    return sb::and_(b, folded(b, rows),
                    sb::compare(b, "core:less_than", "timestamp",
                                {b.field_in(rows, kTw), b.field_in(rows, kTu)}));
  };
  Expected want_folded;
  Expected want_widening;
  for (std::size_t i = 1; i < r.size(); ++i) {
    if (!r.tm[i] || *r.tm[i] * 1000 < 500 || *r.tm[i] * 1000 >= 7500) continue;
    want_folded.push_back({static_cast<std::int64_t>(i)});
    if (r.tw[i] && r.tu[i] && *r.tw[i] * 1000 < *r.tu[i]) {
      want_widening.push_back({static_cast<std::int64_t>(i)});
    }
  }
  auto const guards = [&](char const* name, Predicate const& where, Expected const& rows,
                          bool guarded) {
    stage::StageRuntimeTestHooks hooks;
    stage::set_stage_runtime_test_hooks(&hooks);
    StageProgramBuilder b;
    build(b, ords, where);
    auto const run = executor.run(b, {{kInput, table.whole}});
    stage::set_stage_runtime_test_hooks(nullptr);
    auto const got = observed(run, name);
    CHECK(got == rows, "[%s] rows differ:\n%s\nwant:\n%s", name, render(got).c_str(),
          render(rows).c_str());
    CHECK((hooks.guarded_evaluations != 0) == guarded, "[%s] guarded evaluations %llu", name,
          static_cast<unsigned long long>(hooks.guarded_evaluations));
  };
  guards("millisecond_folded_qual_unguarded", folded, want_folded, false);
  guards("millisecond_widening_qual_unguarded", widening, want_widening, false);
  suite.rows("millisecond_widening_qual", ords, widening, want_widening);
}

// A millisecond timestamp PostgreSQL holds past signed 64-bit Unix
// microseconds, 294250-06-01 12:00, and one past PostgreSQL's range,
// 294300-06-01. PostgreSQL 18.6 answers the first: extract(epoch)
// 9223479028800.000000, date_part('year') 294250, date_trunc('year')
// 294250-01-01 (past microseconds again), date_trunc('millennium')
// 294001-01-01, minus TIMESTAMP '2000-01-01' 106742272 days 12:00:00.
constexpr char const* kGapInput = "cal_gap";
constexpr char const* kGapDomain = "cal_gap_rows";
constexpr std::uint32_t kGapOrd = 1760, kGapTs = 1761;
constexpr std::int64_t kGapMillis = 9'223'479'028'800'000;
constexpr std::int64_t kBeyondMillis = 9'225'056'822'400'000;

void millisecond_past_microseconds(Executor& executor, Context const& context) {
  TableImport table(context, 4);
  table.fixed<std::int64_t>(kGapOrd, "ord", sb::int64(false), {0, 1, 2, 3});
  table.fixed<std::int64_t>(kGapTs, "tg", sb::timestamp_ms(true),
                            {0, kGapMillis, kBeyondMillis, kNull});
  auto* const imported = table.import(kGapInput, kGapDomain);
  using Item = std::function<std::uint64_t(StageProgramBuilder&, std::uint64_t)>;
  // SELECT ord, <item> FROM cal_gap WHERE ord IN (<ords>).
  auto const run = [&](Item const& item, std::vector<std::int64_t> const& ords) {
    StageProgramBuilder b;
    auto rows = b.read(kGapInput, kGapDomain,
                       {{kGapOrd, "ord", sb::int64(false)}, {kGapTs, "tg", sb::timestamp_ms(true)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    std::optional<std::uint64_t> selected;
    for (auto const ord : ords) {
      auto const equal = sb::compare(
          b, "core:equal", "int64",
          {b.field_in(rows, kGapOrd), b.literal(sb::int64(false), true, sb::signed_bits(ord))});
      selected = selected ? sb::or_(b, *selected, equal) : equal;
    }
    rows = b.filter(rows, *selected);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const value = item(b, b.field_in(rows, kGapTs));
    b.result(b.project(rows, {b.field_in(rows, kGapOrd), value},
                       {{kOutFirst, "ord", sb::int64(false)},
                        {kOutFirst + 1, "v", b.occurrence_type(value)}}));
    return executor.run(b, {{kGapInput, imported}}, nullptr);
  };
  auto const field = [](char const* name, char const* field_name, sb::Type type) {
    return [name, field_name, type](StageProgramBuilder& b, std::uint64_t ts) {
      return b.call(name, "text_timestamp", {b.literal_text(field_name), ts}, type);
    };
  };
  auto const truncate = [](char const* unit) {
    return [unit](StageProgramBuilder& b, std::uint64_t ts) { return sb::date_trunc(b, unit, ts); };
  };
  auto const epoch = field("core:extract", "epoch", sb::numeric(true));
  auto const past = "64-bit Unix microseconds";
  auto const gap_epoch = run(epoch, {1});
  expect_status(CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED, gap_epoch, "gap_extract_epoch");
  expect_names("gap_extract_epoch", gap_epoch, past);
  auto const gap_year = run(field("core:date_part", "year", sb::float64(true)), {1});
  expect_status(CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED, gap_year, "gap_date_part_year");
  expect_names("gap_date_part_year", gap_year, past);
  auto const gap_trunc = run(truncate("year"), {1});
  expect_status(CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED, gap_trunc, "gap_date_trunc_year");
  expect_names("gap_date_trunc_year", gap_trunc, past);
  auto const beyond = run(epoch, {2});
  expect_status(CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE, beyond, "beyond_extract_epoch");
  expect_names("beyond_extract_epoch", beyond, "timestamp out of range");
  auto const both = run(epoch, {1, 2});
  auto const capacity = both.status == CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED;
  expect_status(capacity ? CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED : CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE,
                both, "both_extract_epoch");
  expect_names("both_extract_epoch", both, capacity ? past : "timestamp out of range");
  auto const julian = field("core:extract", "julian", sb::numeric(true));
  auto const gap_julian = run(julian, {1});
  expect_status(CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED, gap_julian, "gap_extract_julian");
  expect_names("gap_extract_julian", gap_julian, past);
  auto const gap_part_julian = run(field("core:date_part", "julian", sb::float64(true)), {1});
  expect_status(CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED, gap_part_julian, "gap_date_part_julian");
  expect_names("gap_date_part_julian", gap_part_julian, past);
  auto const beyond_julian = run(julian, {2});
  expect_status(CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE, beyond_julian, "beyond_extract_julian");
  expect_names("beyond_extract_julian", beyond_julian, "timestamp out of range");
  auto const values = [&](std::string const& check, Item const& item, std::int64_t epoch_want,
                          std::int64_t gap_want) {
    auto const result = run(item, {0, 1, 3});
    auto const got = observed(result, check);
    Expected const expected{{0, epoch_want}, {1, gap_want}, {3, kNull}};
    CHECK(got == expected, "[%s] rows differ:\n%s", check.c_str(), render(got).c_str());
  };
  // 1970-01-01 truncates to 1001-01-01, Unix day -353920.
  values("gap_date_trunc_millennium", truncate("millennium"), -353'920LL * kMicrosPerDay,
         106'662'133LL * kMicrosPerDay);
  values(
      "gap_minus_microseconds",
      [](StageProgramBuilder& b, std::uint64_t ts) {
        constexpr std::int64_t k2000 = 946'684'800'000'000;
        return sb::subtract_timestamp(
            b, ts, b.literal(sb::timestamp_us(false), true, sb::signed_bits(k2000)));
      },
      -946'684'800'000'000LL, 106'742'272LL * kMicrosPerDay + 43'200'000'000LL);
  cugeo_geometry_cudf_table_release(imported);
}

// A NULL row's payload decides nothing: beside a present gap timestamp, a
// NULL row whose payload lies past PostgreSQL's range still reports the gap
// row's VALUE_LIMIT_EXCEEDED, and a NULL row alone yields NULL.
void null_payload_past_postgres(Executor& executor, Context const& context) {
  TableImport table(context, 2);
  table.fixed<std::int64_t>(kGapOrd, "ord", sb::int64(false), {0, 1});
  table.fixed_payloads<std::int64_t>(kGapTs, "tg", sb::timestamp_ms(true),
                                     {kGapMillis, kBeyondMillis}, {true, false});
  auto* const imported = table.import(kGapInput, kGapDomain);
  // SELECT ord, extract(epoch FROM tg) FROM cal_gap [WHERE ord = 1].
  auto const run = [&](bool null_only) {
    StageProgramBuilder b;
    auto rows = b.read(kGapInput, kGapDomain,
                       {{kGapOrd, "ord", sb::int64(false)}, {kGapTs, "tg", sb::timestamp_ms(true)}});
    if (null_only) {
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      rows = b.filter(rows, sb::compare(b, "core:equal", "int64",
                                        {b.field_in(rows, kGapOrd),
                                         b.literal(sb::int64(false), true, sb::signed_bits(1))}));
    }
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const value = b.call("core:extract", "text_timestamp",
                              {b.literal_text("epoch"), b.field_in(rows, kGapTs)}, sb::numeric(true));
    b.result(b.project(rows, {b.field_in(rows, kGapOrd), value},
                       {{kOutFirst, "ord", sb::int64(false)},
                        {kOutFirst + 1, "v", sb::numeric(true)}}));
    return executor.run(b, {{kGapInput, imported}}, nullptr);
  };
  auto const beside = run(false);
  expect_status(CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED, beside, "null_payload_beside_gap");
  expect_names("null_payload_beside_gap", beside, "64-bit Unix microseconds");
  auto const alone = observed(run(true), "null_payload_alone");
  ++g_checks;
  CHECK(alone == (Expected{{1, kNull}}), "[null_payload_alone] rows differ:\n%s",
        render(alone).c_str());
  cugeo_geometry_cudf_table_release(imported);
}

void null_payloads(Suite& suite, Rows const& r) {
  // SELECT ord, dx + 1, dx::timestamp, dx - dx, tx - tx,
  //        extract(epoch FROM tx) IS NULL, date_part('epoch', tx) IS NULL,
  //        date_trunc('month', tx) IS NULL,
  //        extract(epoch FROM NULL::timestamp(3)) IS NULL,
  //        date_part('epoch', NULL::timestamp(3)) IS NULL FROM cal ORDER BY ord:
  //        no call reads the out-of-range payload under a NULL row, so none
  //        raises, and none reads the unwritten payload of a NULL literal's
  //        rows.
  auto const items = [](StageProgramBuilder& b, std::uint64_t rows) {
    auto const dx = b.field_in(rows, kDx);
    auto const tx = b.field_in(rows, kTx);
    auto const null_tx = b.literal(sb::timestamp_ms(true), false, 0);
    auto const epoch = [&](char const* call, std::uint64_t value, sb::Type type) {
      return sb::is_null(b, b.call(call, "text_timestamp", {b.literal_text("epoch"), value}, type));
    };
    return std::vector<std::uint64_t>{day_arithmetic(b, "core:add_days", dx, int32_literal(b, 1)),
                                      to_timestamp(b, dx),
                                      subtract_date(b, dx, dx),
                                      sb::subtract_timestamp(b, tx, tx),
                                      epoch("core:extract", tx, sb::numeric(true)),
                                      epoch("core:date_part", tx, sb::float64(true)),
                                      sb::is_null(b, sb::date_trunc(b, "month", tx)),
                                      epoch("core:extract", null_tx, sb::numeric(true)),
                                      epoch("core:date_part", null_tx, sb::float64(true))};
  };
  Expected want;
  for (std::size_t i = 0; i < r.size(); ++i) {
    auto const dx = of(r.dx[i]);
    auto const null_tx = Cell{!r.tx[i].has_value()};
    want.push_back({static_cast<std::int64_t>(i), dx ? Cell{*dx + 1} : kNull,
                    dx ? Cell{*dx * kMicrosPerDay} : kNull, dx ? Cell{0} : kNull,
                    r.tx[i] ? Cell{0} : kNull, null_tx, null_tx, null_tx, Cell{true},
                    Cell{true}});
  }
  suite.rows("null_payloads", items, nullptr, want);
}

// date_part('epoch', ts) over a nullable TIMESTAMP_MILLISECONDS column
// sliced at offset 1: the NULL mask is read at the view offset (a NULL row's
// out-of-range payload would raise), each valid row's value is PostgreSQL's
// float8 bit for bit, and the result's NULL rows are the input's.
void sliced_extract(Context const& context) {
  CurrentContext current(context.cuda());
  cudaStream_t raw{};
  CHECK(cudaStreamCreateWithFlags(&raw, cudaStreamNonBlocking) == cudaSuccess, "stream");
  auto const stream = ::cuda::stream_ref{raw};
  rmm::mr::cuda_memory_resource upstream;
  rmm::device_async_resource_ref const mr{upstream};
  constexpr ::cudf::size_type kRows = 70;
  std::vector<std::int64_t> ticks(kRows);
  std::vector<::cudf::bitmask_type> mask(static_cast<std::size_t>(::cudf::num_bitmask_words(kRows)));
  // Row 0 and every third row after it NULL, with an out-of-range payload.
  auto const valid = [](::cudf::size_type row) { return row % 3 != 0; };
  for (::cudf::size_type row = 0; row < kRows; ++row) {
    ticks[row] = valid(row) ? 1704153600123 + std::int64_t{row} * 86'400'007 : kNullMillis;
    if (valid(row)) ::cudf::set_bit_unsafe(mask.data(), row);
  }
  auto column = ::cudf::make_fixed_width_column(
      ::cudf::data_type{::cudf::type_id::TIMESTAMP_MILLISECONDS}, kRows,
      ::cudf::mask_state::UNINITIALIZED, stream, mr);
  auto view = column->mutable_view();
  CHECK(cudaMemcpyAsync(view.head(), ticks.data(), ticks.size() * sizeof(ticks[0]),
                        cudaMemcpyHostToDevice, raw) == cudaSuccess &&
            cudaMemcpyAsync(view.null_mask(), mask.data(), mask.size() * sizeof(mask[0]),
                            cudaMemcpyHostToDevice, raw) == cudaSuccess,
        "upload sliced timestamps");
  CHECK(cudaStreamSynchronize(raw) == cudaSuccess, "upload sliced timestamps");
  column->set_null_count((kRows + 2) / 3);
  auto const sliced = ::cudf::slice(column->view(), {1, kRows}, stream).front();
  CHECK(sliced.offset() == 1 && sliced.null_count() == (kRows - 1) / 3, "sliced timestamps");
  auto const parts = stage::values_internal::extract_column(stage::ExtractField::kEpoch, false,
                                                            sliced, nullptr, stream, mr);
  auto const out = parts->view();
  auto const rows = static_cast<std::size_t>(out.size());
  CHECK(out.type().id() == ::cudf::type_id::FLOAT64 && out.size() == kRows - 1 &&
            out.nullable() && out.offset() == 0,
        "sliced date_part shape");
  std::vector<std::uint64_t> bits(rows);
  std::vector<::cudf::bitmask_type> got_mask(
      static_cast<std::size_t>(::cudf::num_bitmask_words(out.size())));
  CHECK(cudaMemcpyAsync(bits.data(), out.head(), rows * sizeof(bits[0]), cudaMemcpyDeviceToHost,
                        raw) == cudaSuccess &&
            cudaMemcpyAsync(got_mask.data(), out.null_mask(), got_mask.size() * sizeof(mask[0]),
                            cudaMemcpyDeviceToHost, raw) == cudaSuccess &&
            cudaStreamSynchronize(raw) == cudaSuccess,
        "download sliced date_part");
  for (std::size_t row = 0; row < rows; ++row) {
    auto const source = static_cast<::cudf::size_type>(row) + 1;
    auto const is_valid = ::cudf::bit_is_set(got_mask.data(), static_cast<::cudf::size_type>(row));
    CHECK(is_valid == valid(source), "sliced date_part row %zu validity", row);
    if (!is_valid) continue;
    auto const want = static_cast<double>(ticks[source] * 1000) / 1000000.0;
    CHECK(bits[row] == std::bit_cast<std::uint64_t>(want), "sliced date_part row %zu: %a, want %a",
          row, std::bit_cast<double>(bits[row]), want);
  }
  g_checks += static_cast<int>(rows) + 1;
  CHECK(cudaStreamDestroy(raw) == cudaSuccess, "stream destroy");
}

// EXTRACT(julian) and date_part('julian') over a nullable
// TIMESTAMP_MILLISECONDS column sliced at offset 1, whose NULL rows carry
// out-of-range payloads. The NUMERIC text is PostgreSQL 18.6's for each
// value cast to timestamp(3) (SELECT extract(julian FROM timestamp(3) '...')),
// at its display scale of 20, 24 or 28; the float8 is PostgreSQL's
// date2j + seconds / 86400 bit for bit. Ticks: 1970-01-01, its first and
// 865th millisecond, 2024-01-02 00:00:00.123 and .999, 1969-12-31
// 23:59:59.999, 4714-11-24 BC (Julian day 0) and its first millisecond,
// 2262-04-11 23:47:16.854 and 1970-01-01 23:59:59.999.
void julian_milliseconds(Context const& context) {
  CurrentContext current(context.cuda());
  cudaStream_t raw{};
  CHECK(cudaStreamCreateWithFlags(&raw, cudaStreamNonBlocking) == cudaSuccess, "stream");
  auto const stream = ::cuda::stream_ref{raw};
  rmm::mr::cuda_memory_resource upstream;
  rmm::device_async_resource_ref const mr{upstream};
  struct Row final {
    std::optional<std::int64_t> millis;
    char const* text;
  };
  std::vector<Row> const rows{
      {std::nullopt, nullptr},
      {0, "2440588.0000000000000000000000000000"},
      {1, "2440588.000000011574074074074074"},
      {std::nullopt, nullptr},
      {865, "2440588.000010011574074074074074"},
      {1704153600123, "2460312.000001423611111111111111"},
      {1704153600999, "2460312.000011562500000000000000"},
      {-1, "2440587.99999998842592592593"},
      {std::nullopt, nullptr},
      {kFirstMillis, "0.0000000000000000000000000000"},
      {kFirstMillis + 1, "0.000000011574074074074074"},
      {9223372036854, "2547339.99116729166666666667"},
      {86399999, "2440588.99999998842592592593"},
  };
  auto const count = static_cast<::cudf::size_type>(rows.size());
  std::vector<std::int64_t> ticks(rows.size());
  std::vector<::cudf::bitmask_type> mask(static_cast<std::size_t>(::cudf::num_bitmask_words(count)));
  for (::cudf::size_type row = 0; row < count; ++row) {
    ticks[row] = rows[row].millis.value_or(kNullMillis);
    if (rows[row].millis) ::cudf::set_bit_unsafe(mask.data(), row);
  }
  auto column = ::cudf::make_fixed_width_column(
      ::cudf::data_type{::cudf::type_id::TIMESTAMP_MILLISECONDS}, count,
      ::cudf::mask_state::UNINITIALIZED, stream, mr);
  auto view = column->mutable_view();
  CHECK(cudaMemcpyAsync(view.head(), ticks.data(), ticks.size() * sizeof(ticks[0]),
                        cudaMemcpyHostToDevice, raw) == cudaSuccess &&
            cudaMemcpyAsync(view.null_mask(), mask.data(), mask.size() * sizeof(mask[0]),
                            cudaMemcpyHostToDevice, raw) == cudaSuccess &&
            cudaStreamSynchronize(raw) == cudaSuccess,
        "upload julian timestamps");
  column->set_null_count(3);
  auto const sliced = ::cudf::slice(column->view(), {1, count}, stream).front();
  auto const result_rows = static_cast<std::size_t>(count - 1);

  auto const text = stage::values_internal::extract_column(stage::ExtractField::kJulian, true,
                                                           sliced, nullptr, stream, mr);
  ::cudf::strings_column_view const strings{text->view()};
  CHECK(text->type().id() == ::cudf::type_id::STRING && text->size() == count - 1 &&
            text->null_count() == 2 && strings.offsets().type().id() == ::cudf::type_id::INT32,
        "julian text shape");
  std::vector<std::int32_t> offsets(result_rows + 1);
  std::vector<char> chars(static_cast<std::size_t>(strings.chars_size(stream)));
  std::vector<::cudf::bitmask_type> text_mask(
      static_cast<std::size_t>(::cudf::num_bitmask_words(text->size())));
  CHECK(cudaMemcpyAsync(offsets.data(), strings.offsets().data<std::int32_t>(),
                        offsets.size() * sizeof(offsets[0]), cudaMemcpyDeviceToHost,
                        raw) == cudaSuccess &&
            (chars.empty() ||
             cudaMemcpyAsync(chars.data(), strings.chars_begin(stream), chars.size(),
                             cudaMemcpyDeviceToHost, raw) == cudaSuccess) &&
            cudaMemcpyAsync(text_mask.data(), text->view().null_mask(),
                            text_mask.size() * sizeof(text_mask[0]), cudaMemcpyDeviceToHost,
                            raw) == cudaSuccess &&
            cudaStreamSynchronize(raw) == cudaSuccess,
        "download julian text");

  auto const parts = stage::values_internal::extract_column(stage::ExtractField::kJulian, false,
                                                            sliced, nullptr, stream, mr);
  std::vector<std::uint64_t> bits(result_rows);
  std::vector<::cudf::bitmask_type> part_mask(
      static_cast<std::size_t>(::cudf::num_bitmask_words(parts->size())));
  CHECK(parts->type().id() == ::cudf::type_id::FLOAT64 && parts->size() == count - 1 &&
            cudaMemcpyAsync(bits.data(), parts->view().head(), result_rows * sizeof(bits[0]),
                            cudaMemcpyDeviceToHost, raw) == cudaSuccess &&
            cudaMemcpyAsync(part_mask.data(), parts->view().null_mask(),
                            part_mask.size() * sizeof(part_mask[0]), cudaMemcpyDeviceToHost,
                            raw) == cudaSuccess &&
            cudaStreamSynchronize(raw) == cudaSuccess,
        "download julian date_part");

  for (std::size_t row = 0; row < result_rows; ++row) {
    auto const& want = rows[row + 1];
    auto const index = static_cast<::cudf::size_type>(row);
    CHECK(::cudf::bit_is_set(text_mask.data(), index) == want.millis.has_value() &&
              ::cudf::bit_is_set(part_mask.data(), index) == want.millis.has_value(),
          "julian row %zu validity", row);
    if (!want.millis) continue;
    std::string const got{chars.data() + offsets[row],
                          static_cast<std::size_t>(offsets[row + 1] - offsets[row])};
    CHECK(got == want.text, "julian row %zu: %s, want %s", row, got.c_str(), want.text);
    // PostgreSQL's date_part: date2j + ((h * 60 + m) * 60 + s + fsec / 1e6) / 86400.
    constexpr std::int64_t kMillisPerDay = 86'400'000;
    auto const millis = *want.millis;
    auto const day = millis / kMillisPerDay - (millis % kMillisPerDay < 0 ? 1 : 0);
    auto const time = (millis - day * kMillisPerDay) * 1000;
    volatile double const seconds = static_cast<double>(time / 1'000'000) +
                                    static_cast<double>(time % 1'000'000) / 1000000.0;
    volatile double const fraction = seconds / 86400.0;
    double const value = static_cast<double>(day + 2'440'588) + fraction;
    CHECK(bits[row] == std::bit_cast<std::uint64_t>(value), "julian date_part row %zu: %a, want %a",
          row, std::bit_cast<double>(bits[row]), value);
  }
  g_checks += static_cast<int>(result_rows) * 2;
  CHECK(cudaStreamDestroy(raw) == cudaSuccess, "stream destroy");
}

}

int main() {
  cuda_check(cuInit(0));
  Context context;
  Rows const rows;
  {
    Table table(context, rows);
    Executor executor{context};
    Suite suite{executor, table};
    arithmetic(suite, rows);
    widening(suite, rows);
    literals(suite, rows);
    keys(executor, table, rows);
    range_errors(suite);
    guards(suite, rows);
    timestamp_guards(suite, rows);
    millisecond_guards(suite, rows);
    millisecond_literals(suite, executor, table, rows);
    millisecond_past_microseconds(executor, context);
    null_payload_past_postgres(executor, context);
    null_payloads(suite, rows);
  }
  sliced_extract(context);
  julian_milliseconds(context);
  std::printf("Date stage programs (PostgreSQL date model): %d checks PASS\n", g_checks);
  return 0;
}
