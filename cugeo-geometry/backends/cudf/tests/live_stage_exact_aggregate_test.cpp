// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Exact SUM / AVG / MIN / MAX and GROUP BY over Decimal and NUMERIC values
// on the GPU, through the public C ABI, against PostgreSQL 17 values written
// out below.
#include "live_stage_exact_support.hpp"
#include "live_stage_sections.hpp"

#include "stage_plan/stage_runtime.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <optional>
#include <string>
#include <vector>

namespace {

namespace stage = cugeo::geometry::cudf::detail::stage;

Rows aggregate_rows() {
  Rows r;
  r.a = {1, 1, 2, 2, 1, 3, 3, 3, 4, kNull, 2, 5};
  r.b = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
  r.c = {kI64Max, kI64Max, -5, 7, kI64Max, kI64Min, kI64Min, 1, 2, 3, kNull, 4};
  r.d = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
  r.p = {3000000000, 3000000000, -150000, kNull, 100000000000000, 10000000000000, 0, 0, 200000,
         100000, 500000, 2};
  r.q = {3162277660, 3162277660, 200000, 100000, 1000000, 100000, 7000000000, 700000, 100000,
         300000, kNull, 1};
  return r;
}

using Key = std::function<std::uint64_t(StageProgramBuilder&, std::uint64_t)>;
using Aggregates =
    std::function<std::vector<sb::AggSpec>(StageProgramBuilder&, std::uint64_t)>;

// SELECT [<key>,] <aggregates> FROM xa [WHERE <where>] [GROUP BY <key>
// ORDER BY <key> NULLS LAST].
void build_aggregate(StageProgramBuilder& b, Key const& key, Aggregates const& aggregates,
                     Predicate const& where) {
  auto rows = read(b);
  if (where) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    rows = b.filter(rows, where(b, rows));
  }
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, key ? CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS : CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
  std::vector<std::uint64_t> keys;
  std::vector<sb::FieldSpec> outputs;
  if (key) {
    keys.push_back(key(b, rows));
    outputs.push_back({kOutFirst, "k", b.occurrence_type(keys.front())});
  }
  auto const specs = aggregates(b, rows);
  for (std::size_t i = 0; i < specs.size(); ++i) {
    outputs.push_back({static_cast<std::uint32_t>(kOutFirst + 1 + i), "v" + std::to_string(i),
                       specs[i].result});
  }
  auto relation = b.aggregate(rows, keys, specs, outputs);
  if (key) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    relation = b.sort(relation, {{b.field_in(relation, kOutFirst), false, false}});
  }
  b.result(relation, outputs);
}

void expect_groups(std::string const& check, Run const& run, std::vector<Column> const& columns) {
  ++g_checks;
  CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] status %d (%s)", check.c_str(), run.status,
        run.message.c_str());
  auto const& result = *run.result;
  auto const rows = columns.front().cells.size();
  CHECK(result.rows == rows && result.columns.size() == columns.size(), "[%s] shape %llu x %zu",
        check.c_str(), static_cast<unsigned long long>(result.rows), result.columns.size());
  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t c = 0; c < columns.size(); ++c) {
      auto const want =
          oracle_cell(columns[c].cells.at(row) == N ? nullptr : columns[c].cells[row],
                      columns[c].tag);
      auto const got = native_cell(result.columns[c], row, columns[c].tag);
      CHECK(got == want, "[%s] row %zu column %zu: %s, want %s", check.c_str(), row, c,
            got.c_str(), want.c_str());
    }
  }
}

// The aggregate state partitioned into 8 ranges, every range spilled to the
// host, finished one range of 2 rows at a time, merged every 2 rows.
void spill_everything(stage::StageRuntimeTestHooks& h) {
  h.hull_partition_bits = 3;
  h.hull_spill_ranges = ~std::uint64_t{0};
  h.hull_finish_ranges = 1;
  h.hull_finish_batch_rows = 2;
  h.merge_rows = 2;
}

using Build = std::function<void(StageProgramBuilder&)>;

struct AggregateSuite final {
  Executor& executor;
  bool resident_only = false;

  Run run(Table& t, Key const& key, Aggregates const& aggregates, Predicate const& where,
          Chunks* chunks, bool spill) {
    return run(t, [&](StageProgramBuilder& b) { build_aggregate(b, key, aggregates, where); },
               chunks, spill);
  }

  // `build`'s program over table `t` (whole, or its `chunks`), with the
  // aggregate state spilled when `spill`.
  template <typename T>
  Run run(T& t, Build const& build, Chunks* chunks, bool spill) {
    StageProgramBuilder b;
    build(b);
    stage::StageRuntimeTestHooks hooks;
    if (spill) {
      spill_everything(hooks);
      stage::set_stage_runtime_test_hooks(&hooks);
    }
    auto result = executor.run(b, {{kInput, t.whole}}, chunks);
    stage::set_stage_runtime_test_hooks(nullptr);
    if (chunks != nullptr) chunks->next = 1;
    return result;
  }

  void groups(std::string const& name, Table& t, Key const& key, Aggregates const& aggregates,
              Predicate const& where, std::vector<Column> const& columns) {
    modes(name, t,
          [&](StageProgramBuilder& b) { build_aggregate(b, key, aggregates, where); }, columns);
  }

  // `build`'s result resident, streamed in chunks, one row per chunk, and
  // one row per chunk with the state spilled.
  template <typename T>
  void modes(std::string const& name, T& t, Build const& build,
             std::vector<Column> const& columns) {
    expect_groups(name, run(t, build, nullptr, false), columns);
    if (resident_only) return;
    expect_groups(name + "_streamed", run(t, build, &t.chunks, false), columns);
    expect_groups(name + "_chunk1", run(t, build, &t.single, false), columns);
    expect_groups(name + "_spilled", run(t, build, &t.single, true), columns);
  }

  void error(std::string const& name, Table& t, Aggregates const& aggregates,
             Predicate const& where, char const* message, cugeo_geometry_cudf_status status) {
    auto const resident = run(t, nullptr, aggregates, where, nullptr, false);
    expect_status(status, resident, name);
    expect_names(name, resident, message);
    auto const chunk1 = run(t, nullptr, aggregates, where, &t.single, false);
    expect_status(status, chunk1, name + "_chunk1");
    expect_names(name + "_chunk1", chunk1, message);
    auto const spilled = run(t, nullptr, aggregates, where, &t.single, true);
    expect_status(status, spilled, name + "_spilled");
    expect_names(name + "_spilled", spilled, message);
  }
};

std::uint64_t nonzero_q(StageProgramBuilder& b, std::uint64_t r) {
  return sb::not_(b, sb::compare(b, "core:equal", "decimal",
                                 {b.field_in(r, kQ), decimal_literal(b, 1, 0, 0)}));
}

std::uint64_t ratio(StageProgramBuilder& b, std::uint64_t r) {
  return quo(b, b.field_in(r, kP), b.field_in(r, kQ));
}

std::uint64_t product(StageProgramBuilder& b, std::uint64_t r) {
  return mul(b, b.field_in(r, kP), b.field_in(r, kQ));
}

// SUM's type: Decimal(38,s) over a Decimal of at most 18 digits, else NUMERIC.
sb::Type sum_of(StageProgramBuilder& b, std::uint64_t argument) {
  auto const type = b.occurrence_type(argument);
  return type.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC || type.precision > 18
             ? sb::numeric(true)
             : sb::decimal(38, type.scale, true);
}

std::uint64_t group_a(StageProgramBuilder& b, std::uint64_t r) { return b.field_in(r, kA); }

// PostgreSQL's keyless COUNT(*), COUNT(c), SUM(c), MIN(a), MAX(c) over `r`,
// as cells: NULLs are skipped, SUM(int8) is exact, and an aggregate over no
// value is NULL.
std::vector<std::string> keyless_integers(Rows const& r) {
  std::int64_t valid = 0;
  __int128_t sum = 0;
  std::optional<std::int64_t> min_a;
  std::optional<std::int64_t> max_c;
  for (auto const& value : r.c) {
    if (!value) continue;
    ++valid;
    sum += *value;
    max_c = max_c ? std::max(*max_c, std::int64_t{*value}) : std::int64_t{*value};
  }
  for (auto const& value : r.a) {
    if (value) min_a = min_a ? std::min(*min_a, std::int64_t{*value}) : std::int64_t{*value};
  }
  auto const text = [](__int128_t v) {
    auto magnitude = v < 0 ? -static_cast<__uint128_t>(v) : static_cast<__uint128_t>(v);
    std::string digits;
    do {
      digits.insert(digits.begin(), static_cast<char>('0' + magnitude % 10));
      magnitude /= 10;
    } while (magnitude != 0);
    return v < 0 ? "-" + digits : digits;
  };
  auto const cell = [](std::optional<std::int64_t> v) {
    return v ? std::to_string(*v) : std::string{N};
  };
  return {std::to_string(r.size()), std::to_string(valid), valid != 0 ? text(sum) : std::string{N},
          cell(min_a), cell(max_c)};
}

void numeric_cases(AggregateSuite& s, Table& t, bool nonnull) {
  using sb::AggSpec;
  auto const expected = [nonnull](std::vector<Column> columns,
                                  std::initializer_list<std::size_t> selected) {
    if (nonnull) {
      for (auto& column : columns) {
        std::vector<char const*> cells;
        for (auto row : selected) cells.push_back(column.cells.at(row));
        column.cells = std::move(cells);
      }
    }
    return columns;
  };
  // numeric(15,5) * numeric(15,5) is Decimal(30,10): coefficients of up to
  // 30 digits, summed exactly past 18.
  s.groups("wide_decimal", t, group_a,
           [](StageProgramBuilder& b, std::uint64_t r) {
             auto const x = product(b, r);
             return std::vector<AggSpec>{{sb::AggKind::SUM, x, sum_of(b, x)},
                                         {sb::AggKind::AVG, x, sb::numeric(true)},
                                         {sb::AggKind::COUNT_VALID, x, sb::int64(false)}};
           },
           nullptr,
           expected(
               {{'i', {"1", "2", "3", "4", "5", N}},
                {'n', {"11897366596.0000000000", "-3.0000000000", "100000000.0000000000",
                       "2.0000000000", "0.0000000002", "3.0000000000"}},
                {'n', {"3965788865.3333333333", "-3.0000000000000000", "33333333.333333333333",
                       "2.0000000000000000", "0.0000000002000000000000000000", "3.0000000000000000"}},
                {'i', {"3", "1", "3", "1", "1", "1"}}},
               {0, 1, 2, 3, 4}));
  // NUMERIC arguments; group 3's MIN ties 0 at display scales 24 and 20
  // (PostgreSQL prints the last scanned, scale 20).
  s.groups("numeric", t, group_a,
           [](StageProgramBuilder& b, std::uint64_t r) {
             auto const x = ratio(b, r);
             return std::vector<AggSpec>{{sb::AggKind::SUM, x, sb::numeric(true)},
                                         {sb::AggKind::AVG, x, sb::numeric(true)},
                                         {sb::AggKind::MIN, x, sb::numeric(true)},
                                         {sb::AggKind::MAX, x, sb::numeric(true)}};
           },
           nonzero_q,
           expected(
               {{'i', {"1", "2", "3", "4", "5", N}},
                {'n', {"100000001.89736659620205519840", "-0.75000000000000000000",
                       "100000000.000000000000000000000000", "2.0000000000000000",
                       "2.0000000000000000", "0.33333333333333333333"}},
                {'n', {"33333333.96578886540068506613", "-0.75000000000000000000",
                       "33333333.333333333333333333333333", "2.0000000000000000",
                       "2.0000000000000000", "0.33333333333333333333"}},
                {'n', {"0.94868329810102759920", "-0.75000000000000000000",
                       "0.000000000000000000000000", "2.0000000000000000", "2.0000000000000000",
                       "0.33333333333333333333"}},
                {'n', {"100000000.000000000000", "-0.75000000000000000000", "100000000.000000000000",
                       "2.0000000000000000", "2.0000000000000000", "0.33333333333333333333"}}},
               {0, 1, 2, 3, 4}));
  // GROUP BY p / q: 0 at display scales 24 and 20 is one group, printed at 24.
  s.groups("numeric_key", t, ratio,
           [](StageProgramBuilder& b, std::uint64_t r) {
             auto const c = b.field_in(r, kC);
             return std::vector<AggSpec>{{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)},
                                         {sb::AggKind::SUM, c, sb::decimal(38, 0, true)}};
           },
           nonzero_q,
           expected(
               {{'n', {"-0.75000000000000000000", "0.000000000000000000000000",
                       "0.33333333333333333333", "0.94868329810102759920", "2.0000000000000000",
                       "100000000.000000000000", N}},
                {'i', {"1", "2", "1", "2", "2", "2", "1"}},
                {'n', {"-5", "-9223372036854775807", "3", "18446744073709551614", "6", "-1", "7"}}},
               {0, 1, 3, 4, 5}));
}

void numeric_text_nonnull(Executor& executor, Context const& context) {
  auto rows = aggregate_rows();
  for (auto row = rows.a.size(); row-- != 0;) {
    if (rows.a[row] && rows.p[row] && rows.q[row]) continue;
    auto const erase = [row](auto& column) { column.erase(column.begin() + row); };
    erase(rows.a);
    erase(rows.b);
    erase(rows.c);
    erase(rows.d);
    erase(rows.p);
    erase(rows.q);
  }
  Table t(context, rows);
  AggregateSuite suite{executor, true};
  numeric_cases(suite, t, true);
}

// Keyless COUNT(*), COUNT(c) over c's one NULL, SUM(int8) past Int64,
// MIN(int4) and MAX(int8), expected from keyless_integers(). One row per
// chunk gives the chunks of a's and c's NULL an all-NULL MIN or MAX state.
void keyless_integer_cases(AggregateSuite& s, Context const& context) {
  Table t(context, aggregate_rows());
  using sb::AggSpec;
  auto const expected = keyless_integers(aggregate_rows());
  s.groups("keyless_integers", t, nullptr,
           [](StageProgramBuilder& b, std::uint64_t r) {
             auto const a = b.field_in(r, kA);
             auto const c = b.field_in(r, kC);
             return std::vector<AggSpec>{{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)},
                                         {sb::AggKind::COUNT_VALID, c, sb::int64(false)},
                                         {sb::AggKind::SUM, c, sb::decimal(38, 0, true)},
                                         {sb::AggKind::MIN, a, sb::int32(true)},
                                         {sb::AggKind::MAX, c, sb::int64(true)}};
           },
           nullptr,
           {{'i', {expected[0].c_str()}},
            {'i', {expected[1].c_str()}},
            {'n', {expected[2].c_str()}},
            {'i', {expected[3].c_str()}},
            {'i', {expected[4].c_str()}}});
}

void cases(AggregateSuite& s, Context const& context) {
  Table t(context, aggregate_rows());
  using sb::AggSpec;
  numeric_cases(s, t, false);
  s.groups("keyless", t, nullptr,
           [](StageProgramBuilder& b, std::uint64_t r) {
             auto const x = ratio(b, r);
             auto const w = product(b, r);
             auto const c = b.field_in(r, kC);
             return std::vector<AggSpec>{{sb::AggKind::SUM, x, sb::numeric(true)},
                                         {sb::AggKind::AVG, w, sb::numeric(true)},
                                         {sb::AggKind::MIN, x, sb::numeric(true)},
                                         {sb::AggKind::MAX, x, sb::numeric(true)},
                                         {sb::AggKind::AVG, c, sb::numeric(true)}};
           },
           nonzero_q,
           {{'n', {"200000005.480699929535388531730000"}},
            {'n', {"1199736659.8000000000"}},
            {'n', {"-0.75000000000000000000"}},
            {'n', {"100000000.000000000000"}},
            {'n', {"838488366986797802"}}});
  // AVG(int8) near the limits and AVG(int4), finalized on the device.
  s.groups("integer_average", t, group_a,
           [](StageProgramBuilder& b, std::uint64_t r) {
             return std::vector<AggSpec>{
                 {sb::AggKind::AVG, b.field_in(r, kC), sb::numeric(true)},
                 {sb::AggKind::AVG, b.field_in(r, kA), sb::numeric(true)}};
           },
           nullptr,
           {{'i', {"1", "2", "3", "4", "5", N}},
            {'n', {"9223372036854775807", "1.00000000000000000000", "-6148914691236517205",
                   "2.0000000000000000", "4.0000000000000000", "3.0000000000000000"}},
            {'n', {"1.00000000000000000000", "2.0000000000000000", "3.0000000000000000",
                   "4.0000000000000000", "5.0000000000000000", N}}});
  // An empty input: one keyless row of NULLs.
  s.groups("empty", t, nullptr,
           [](StageProgramBuilder& b, std::uint64_t r) {
             auto const x = ratio(b, r);
             auto const w = product(b, r);
             return std::vector<AggSpec>{{sb::AggKind::SUM, x, sb::numeric(true)},
                                         {sb::AggKind::SUM, w, sum_of(b, w)},
                                         {sb::AggKind::AVG, w, sb::numeric(true)},
                                         {sb::AggKind::MAX, x, sb::numeric(true)}};
           },
           [](StageProgramBuilder& b, std::uint64_t r) {
             return sb::compare(b, "core:less_than", "int32",
                                {b.field_in(r, kA), int_literal(b, sb::int32(false), 0)});
           },
           {{'n', {N}}, {'n', {N}}, {'n', {N}}, {'n', {N}}});
  // (p * q)^2 of rows 0 and 1 is about 9e17 at scale 20 (38 digits each);
  // their sum needs 39.
  auto const square = [](StageProgramBuilder& b, std::uint64_t r) {
    auto const w = product(b, r);
    return mul(b, w, w);
  };
  auto const small = [](StageProgramBuilder& b, std::uint64_t r) {
    return sb::and_(b, nonzero_q(b, r),
                    sb::compare(b, "core:less_than", "decimal",
                                {b.field_in(r, kP), decimal_literal(b, 5, 0, 50000)}));
  };
  s.groups("wide_sum", t, nullptr,
           [square](StageProgramBuilder& b, std::uint64_t r) {
             auto const w = square(b, r);
             return std::vector<AggSpec>{{sb::AggKind::SUM, w, sum_of(b, w)},
                                         {sb::AggKind::AVG, w, sb::numeric(true)}};
           },
           small,
           {{'n', {"1799999999808313630.00000000000000000004"}},
            {'n', {"224999999976039203.75000000000000000001"}}});
  // x = p*q*p*q*p (NUMERIC at scale 25, up to 55 digits): SUM, AVG, and SUM
  // of x + p / q (display scales 25 and select_div_scale's).
  auto const fifth = [](StageProgramBuilder& b, std::uint64_t r) {
    auto const w = product(b, r);
    return mul(b, mul(b, w, w), b.field_in(r, kP));
  };
  s.groups("wide_groups", t, group_a,
           [fifth](StageProgramBuilder& b, std::uint64_t r) {
             auto const x = fifth(b, r);
             auto const y = add(b, fifth(b, r), quo(b, b.field_in(r, kP), b.field_in(r, kQ)));
             return std::vector<AggSpec>{{sb::AggKind::SUM, x, sb::numeric(true)},
                                         {sb::AggKind::AVG, x, sb::numeric(true)},
                                         {sb::AggKind::SUM, y, sb::numeric(true)},
                                         {sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}};
           },
           nullptr,
           {{'i', {"1", "2", "3", "4", "5", N}},
            {'n', {"100000053999999994249408240000.0000000000000000000000000",
                   "-13.5000000000000000000000000",
                   "1000000000000000000000000.0000000000000000000000000",
                   "8.0000000000000000000000000", "0.0000000000000000000000008",
                   "9.0000000000000000000000000"}},
            {'n', {"33333351333333331416469413333.3333333333333333333333333",
                   "-13.5000000000000000000000000",
                   "333333333333333333333333.3333333333333333333333333",
                   "8.0000000000000000000000000",
                   "0.00000000000000000000000080000000000000000000",
                   "9.0000000000000000000000000"}},
            {'n', {"100000053999999994249508240001.8973665962020551984000000",
                   "-14.2500000000000000000000000",
                   "1000000000000000100000000.0000000000000000000000000",
                   "10.0000000000000000000000000", "2.0000000000000000000000008",
                   "9.3333333333333333333300000"}},
            {'i', {"3", "3", "3", "1", "1", "1"}}});
  // GROUP BY p*q*p*q*p: wide canonical keys, ordered by the wide order key.
  s.groups("wide_key", t, fifth,
           [](StageProgramBuilder& b, std::uint64_t r) {
             auto const c = b.field_in(r, kC);
             return std::vector<AggSpec>{{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)},
                                         {sb::AggKind::SUM, c, sb::decimal(38, 0, true)}};
           },
           nonzero_q,
           {{'n', {"-13.5000000000000000000000000", "0.0000000000000000000000000",
                   "0.0000000000000000000000008", "8.0000000000000000000000000",
                   "9.0000000000000000000000000",
                   "26999999997124704120000.0000000000000000000000000",
                   "1000000000000000000000000.0000000000000000000000000",
                   "100000000000000000000000000000.0000000000000000000000000", N}},
            {'i', {"1", "2", "1", "1", "1", "2", "1", "1", "1"}},
            {'n', {"-5", "-9223372036854775807", "4", "2", "3", "18446744073709551614",
                   "-9223372036854775808", "9223372036854775807", "7"}}});
}

// p = 9999999999.99999 twice: p^10 * 10000 has 154 digits, its sum 155
// (PostgreSQL answers SUM and AVG; the wide tier holds 154 digits).
void capacity(AggregateSuite& s, Context const& context) {
  Rows r;
  r.a = {1, 1};
  r.b = r.a;
  r.c = {0, 0};
  r.d = r.c;
  r.p = {999999999999999, 999999999999999};
  r.q = {1, 1};
  Table t(context, r);
  using sb::AggSpec;
  auto const tenth = [](StageProgramBuilder& b, std::uint64_t rows) {
    auto const p = b.field_in(rows, kP);
    auto value = p;
    for (int i = 1; i < 10; ++i) value = mul(b, value, p);
    return mul(b, value, decimal_literal(b, 5, 0, 10000));
  };
  s.error("sum_capacity", t,
          [tenth](StageProgramBuilder& b, std::uint64_t rows) {
            auto const w = tenth(b, rows);
            return std::vector<AggSpec>{{sb::AggKind::SUM, w, sum_of(b, w)}};
          },
          nullptr, "numeric value needs more than 154 digits", CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED);
  s.error("average_capacity", t,
          [tenth](StageProgramBuilder& b, std::uint64_t rows) {
            return std::vector<AggSpec>{{sb::AggKind::AVG, tenth(b, rows), sb::numeric(true)}};
          },
          nullptr, "numeric value needs more than 154 digits", CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED);
  // Implementation gap: a NUMERIC MIN/MAX state holds a 38-digit coefficient.
  s.error("extreme_capacity", t,
          [tenth](StageProgramBuilder& b, std::uint64_t rows) {
            return std::vector<AggSpec>{{sb::AggKind::MIN, tenth(b, rows), sb::numeric(true)}};
          },
          nullptr, "numeric MIN/MAX argument needs more than 38 digits",
          CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED);
}


constexpr std::uint32_t kText = 1507;

// Text with multi-byte UTF-8 (é C3 A9, € E2 82 AC, U+1F600 F0 9F 98 80), a
// prefix pair, empty and NULL, and repeated values.
std::vector<char const*> const kTexts{"ab", "a", "\xC3\xA9", "e", nullptr, "",
                                      "\xE2\x82\xAC", "\xF0\x9F\x98\x80", "z", "ab",
                                      nullptr, "a"};

cugeo_geometry_cudf_table* import_text(Context const& context, std::size_t begin, std::size_t end) {
  TableImport table(context, end - begin);
  std::vector<I64> ord;
  for (auto row = begin; row < end; ++row) ord.emplace_back(static_cast<std::int64_t>(row));
  table.fixed<std::int64_t>(kOrd, "ord", sb::int64(false), ord);
  table.text(kText, "t", sb::text(true), part(kTexts, begin, end));
  return table.import(kInput, kDomain);
}

// kTexts resident, in chunks [0,2) [2,2) [2,rows), and one row per chunk.
struct TextTable final {
  cugeo_geometry_cudf_table* whole{};
  Chunks chunks;
  Chunks single;
  explicit TextTable(Context const& context) {
    auto const rows = kTexts.size();
    whole = import_text(context, 0, rows);
    auto const fill = [&](Chunks& out, std::vector<std::size_t> const& bounds) {
      out.input_id = kInput;
      out.total_rows = rows;
      append_chunks(out, bounds, [&](std::size_t first, std::size_t last) {
        return import_text(context, first, last);
      });
    };
    fill(chunks, {0, 2, 2, rows});
    std::vector<std::size_t> each;
    for (std::size_t row = 0; row <= rows; ++row) each.push_back(row);
    fill(single, each);
  }
  TextTable(TextTable const&) = delete;
  TextTable& operator=(TextTable const&) = delete;
  ~TextTable() {
    for (auto* chunk : chunks.tables) cugeo_geometry_cudf_table_release(chunk);
    for (auto* chunk : single.tables) cugeo_geometry_cudf_table_release(chunk);
    cugeo_geometry_cudf_table_release(whole);
  }
};

// PostgreSQL's keyless COUNT(t), MIN(t COLLATE "C"), MAX(t COLLATE "C") over
// the rows of kTexts `keep` admits, as cells: NULLs are skipped, "C" orders
// bytes as unsigned (as std::string does), and MIN/MAX over no value is NULL.
std::vector<std::string> text_model(std::function<bool(std::int64_t)> const& keep) {
  std::int64_t count = 0;
  std::optional<std::string> least;
  std::optional<std::string> greatest;
  for (std::size_t row = 0; row < kTexts.size(); ++row) {
    if (kTexts[row] == nullptr || !keep(static_cast<std::int64_t>(row))) continue;
    std::string const value{kTexts[row]};
    ++count;
    if (!least || value < *least) least = value;
    if (!greatest || *greatest < value) greatest = value;
  }
  return {std::to_string(count), least.value_or(std::string{N}), greatest.value_or(std::string{N})};
}

// Keyless COUNT(t), MIN(t), MAX(t) over kTexts, of all rows and of rows the
// WHERE keeps: a prefix pair, empty with NULL and multi-byte values, all
// NULL, and none.
void text_extremes(AggregateSuite& s, Context const& context) {
  TextTable t(context);
  using sb::AggSpec;
  auto const ord_below = [](std::int64_t bound) {
    return [bound](StageProgramBuilder& b, std::uint64_t r) {
      return sb::compare(b, "core:less_than", "int64",
                         {b.field_in(r, kOrd), int_literal(b, sb::int64(false), bound)});
    };
  };
  struct Case final {
    char const* name;
    Predicate where;
    std::function<bool(std::int64_t)> keep;
  };
  std::vector<Case> const cases{
      {"text_all", nullptr, [](std::int64_t) { return true; }},
      {"text_prefix", ord_below(2), [](std::int64_t row) { return row < 2; }},
      {"text_empty_multibyte",
       [ord_below](StageProgramBuilder& b, std::uint64_t r) {
         return sb::and_(b, sb::not_(b, ord_below(4)(b, r)), ord_below(8)(b, r));
       },
       [](std::int64_t row) { return row >= 4 && row < 8; }},
      {"text_all_null",
       [](StageProgramBuilder& b, std::uint64_t r) {
         return sb::compare(b, "core:equal", "int64",
                            {b.field_in(r, kOrd), int_literal(b, sb::int64(false), 4)});
       },
       [](std::int64_t row) { return row == 4; }},
      {"text_none", ord_below(0), [](std::int64_t) { return false; }},
  };
  for (auto const& c : cases) {
    auto const expected = text_model(c.keep);
    s.modes(c.name, t,
            [&](StageProgramBuilder& b) {
              auto rows = b.read(kInput, kDomain,
                                 {{kOrd, "ord", sb::int64(false)}, {kText, "t", sb::text(true)}});
              if (c.where) {
                b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
                rows = b.filter(rows, c.where(b, rows));
              }
              b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
              auto const text = b.field_in(rows, kText);
              std::vector<sb::FieldSpec> const outputs{{kOutFirst + 1, "v0", sb::int64(false)},
                                                       {kOutFirst + 2, "v1", sb::text(true)},
                                                       {kOutFirst + 3, "v2", sb::text(true)}};
              b.result(b.aggregate(rows, {},
                                   {{sb::AggKind::COUNT_VALID, text, sb::int64(false)},
                                    {sb::AggKind::MIN, text, sb::text(true)},
                                    {sb::AggKind::MAX, text, sb::text(true)}},
                                   outputs),
                       outputs);
            },
            {{'i', {expected[0].c_str()}}, {'s', {expected[1].c_str()}},
             {'s', {expected[2].c_str()}}});
  }
}


// Grouped exact SUM and AVG over int8, int4, Decimal(18,5) and Decimal(19,0)
// (two coefficient parts) at their limits, by b: sums past Int64 either way,
// limbs of mixed signs, 2^32 boundaries, an all-NULL group, a NULL key, and a
// group of values and NULLs; every NULL row's payload is nonzero. SUMs
// against an exact host model; AVG of an integer equals AVG of its NUMERIC (a
// separate side-row sum) cell for cell, as PostgreSQL's int8_avg and
// numeric_avg divide the same exact sum, and the mixed group's AVGs are
// PostgreSQL's (integer_average's group 2). The same SUMs and AVGs keyless,
// over all rows. Every delivery mode.
void limb_sums(AggregateSuite& s, Context const& context) {
  constexpr std::int32_t kI32Max = std::numeric_limits<std::int32_t>::max();
  constexpr std::int32_t kI32Min = std::numeric_limits<std::int32_t>::min();
  constexpr std::int64_t kP15 = 999999999999999;  // numeric(15,5) at its limit
  constexpr std::int64_t kTwo32 = std::int64_t{1} << 32;
  Rows r;
  r.b = {1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, kNull, kNull, 5, 6, 6, 6, 6};
  r.a = {kI32Max, kI32Max, kI32Max, kI32Min, kI32Min, -1, kI32Max, kI32Min, 5, -7,
         kNull, kNull, 1, kNull, 0, kNull, 2, 2, kNull};
  r.c = {kI64Max, kI64Max, kI64Max, kI64Min, kI64Min, -1, kI64Max, kI64Min, 5, -7,
         kNull, kNull, kTwo32, -kTwo32, 0, kNull, -5, 7, kNull};
  r.p = {kP15, kP15, kP15, -kP15, -kP15, -1, kP15, -kP15, 5, -7, kNull, kNull, kTwo32 - 1, kNull, 0,
         kNull, -5, 7, kNull};
  r.d = std::vector<I64>(r.b.size(), 1);
  r.q = r.d;
  // Under NULL: high and low limbs both nonzero, in every column.
  r.under_null = 0x5555555555555555;
  Table t(context, r);
  constexpr std::int64_t kFactor = 999;  // p * 999: Decimal(18,5)

  // Groups in key order, NULL last.
  std::vector<std::optional<std::int32_t>> const keys{1, 2, 3, 4, 5, 6, kNull};
  constexpr std::size_t kMixed = 5;
  struct Model final {
    __int128_t c{}, a{}, p{};
    std::int64_t count{};
  };
  std::vector<Model> model(keys.size());
  for (std::size_t row = 0; row < r.size(); ++row) {
    auto const group = static_cast<std::size_t>(
        std::find(keys.begin(), keys.end(), r.b[row]) - keys.begin());
    if (r.c[row]) {
      model[group].c += *r.c[row];
      ++model[group].count;
    }
    if (r.a[row]) model[group].a += *r.a[row];
    if (r.p[row]) model[group].p += static_cast<__int128_t>(*r.p[row]) * kFactor;
  }
  // `value` * 10^-scale as PostgreSQL prints a NUMERIC of that scale.
  auto const scaled_text = [](__int128_t value, std::int32_t scale) {
    auto const bits = static_cast<__uint128_t>(value);
    return format_decimal(static_cast<std::uint64_t>(bits >> 64),
                          static_cast<std::uint64_t>(bits), scale);
  };
  Model total;
  for (auto const& group : model) {
    total.c += group.c;
    total.a += group.a;
    total.p += group.p;
    total.count += group.count;
  }
  // Each SUM's cells, one per group (grouped) or one (keyless).
  auto const sums = [&](std::vector<Model> const& groups) {
    std::vector<std::vector<std::string>> cells(5);
    for (auto const& group : groups) {
      auto const cell = [&](std::string text) { return group.count == 0 ? std::string{N} : text; };
      cells[0].push_back(cell(scaled_text(group.c, 0)));
      cells[1].push_back(cell(scaled_text(group.a, 0)));
      cells[2].push_back(cell(scaled_text(group.p, 5)));
      cells[3].push_back(cell(scaled_text(group.a, 0)));
      cells[4].push_back(cell(scaled_text(group.c, 0)));
    }
    return cells;
  };

  Key const by_b = [](StageProgramBuilder& b, std::uint64_t rows) { return b.field_in(rows, kB); };
  auto const build = [&](StageProgramBuilder& b, Key const& key) {
    build_aggregate(
        b, key,
        [&](StageProgramBuilder& b, std::uint64_t rows) {
          auto const a = [&] { return b.field_in(rows, kA); };
          auto const c = [&] { return b.field_in(rows, kC); };
          auto const p999 = mul(b, b.field_in(rows, kP), decimal_literal(b, 3, 0, kFactor));
          auto const narrow = b.occurrence_type(p999);
          CHECK(narrow.precision == 18 && narrow.scale == 5, "p * 999 is Decimal(%d,%d)",
                narrow.precision, narrow.scale);
          auto const wide = to_decimal(b, c());
          CHECK(b.occurrence_type(wide).precision > 18, "int8 to numeric is a wide Decimal");
          using sb::AggKind;
          return std::vector<sb::AggSpec>{
              {AggKind::SUM, c(), sb::decimal(38, 0, true)},
              {AggKind::SUM, a(), sb::int64(true)},
              {AggKind::SUM, p999, sb::decimal(38, 5, true)},
              {AggKind::SUM, to_decimal(b, a()), sb::decimal(38, 0, true)},
              {AggKind::SUM, wide, sum_of(b, wide)},
              {AggKind::AVG, c(), sb::numeric(true)},
              {AggKind::AVG, to_numeric(b, c()), sb::numeric(true)},
              {AggKind::AVG, a(), sb::numeric(true)},
              {AggKind::AVG, to_numeric(b, a()), sb::numeric(true)},
              {AggKind::AVG, p999, sb::numeric(true)},
              {AggKind::AVG, wide, sb::numeric(true)}};
        },
        nullptr);
  };
  auto const tags = std::string{"ninnn"};
  // Grouped (key column first, one row per group) or keyless (one row).
  auto const check = [&](std::string const& name, Run const& run, bool grouped) {
    auto const want = grouped ? sums(model) : sums({total});
    auto const first = grouped ? std::size_t{1} : std::size_t{0};
    auto const rows = want.front().size();
    ++g_checks;
    CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] status %d (%s)", name.c_str(),
          run.status, run.message.c_str());
    auto const& result = *run.result;
    CHECK(result.rows == rows && result.columns.size() == first + 11, "[%s] shape", name.c_str());
    for (std::size_t row = 0; row < rows; ++row) {
      if (grouped) {
        auto const key = native_cell(result.columns[0], row, 'i');
        CHECK(key == (keys[row] ? std::to_string(*keys[row]) : std::string{N}),
              "[%s] row %zu key", name.c_str(), row);
      }
      for (std::size_t c = 0; c < want.size(); ++c) {
        auto const got = native_cell(result.columns[first + c], row, tags[c]);
        CHECK(got == want[c][row], "[%s] row %zu SUM %zu: %s, want %s", name.c_str(), row, c,
              got.c_str(), want[c][row].c_str());
      }
      if (grouped && row == kMixed) {
        auto const avg_c = native_cell(result.columns[6], row, 'n');
        auto const avg_a = native_cell(result.columns[8], row, 'n');
        CHECK(avg_c == "1.00000000000000000000" && avg_a == "2.0000000000000000",
              "[%s] mixed group AVG(c) %s, AVG(a) %s", name.c_str(), avg_c.c_str(),
              avg_a.c_str());
      }
      for (std::size_t c : {first + 5, first + 7}) {
        auto const got = native_cell(result.columns[c], row, 'n');
        auto const numeric = native_cell(result.columns[c + 1], row, 'n');
        CHECK(got == numeric, "[%s] row %zu AVG column %zu: %s, NUMERIC %s", name.c_str(), row,
              c, got.c_str(), numeric.c_str());
      }
    }
  };
  // Grouped frames split values into limbs and sum no DECIMAL128 value in
  // their group-by; keyless frames reduce each exact SUM once, widened to
  // DECIMAL128, with no limbs (contracts/aggregate-state.md), counted by the
  // test hooks.
  for (auto const grouped : {true, false}) {
    auto const name = std::string{grouped ? "limb_sums" : "limb_sums_keyless"};
    auto const program = [&](StageProgramBuilder& b) { build(b, grouped ? by_b : Key{}); };
    check(name, s.run(t, program, nullptr, false), grouped);
    check(name + "_streamed", s.run(t, program, &t.chunks, false), grouped);
    check(name + "_chunk1", s.run(t, program, &t.single, false), grouped);
    check(name + "_spilled", s.run(t, program, &t.single, true), grouped);

    stage::StageRuntimeTestHooks hooks;
    stage::set_stage_runtime_test_hooks(&hooks);
    StageProgramBuilder b;
    program(b);
    auto const run = s.executor.run(b, {{kInput, t.whole}}, &t.chunks);
    t.chunks.next = 1;
    stage::set_stage_runtime_test_hooks(nullptr);
    check(name + "_counted", run, grouped);
    ++g_checks;
    if (grouped) {
      CHECK(hooks.aggregate_frame_sums != 0 && hooks.aggregate_limb_splits != 0,
            "no frame group-by SUM or limb split was counted");
      CHECK(hooks.aggregate_frame_decimal128_sums == 0,
            "%llu frame group-by SUMs over DECIMAL128 values",
            static_cast<unsigned long long>(hooks.aggregate_frame_decimal128_sums));
    } else {
      CHECK(hooks.aggregate_limb_splits == 0, "%llu keyless limb splits",
            static_cast<unsigned long long>(hooks.aggregate_limb_splits));
    }
  }
}
}

int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  {
    Executor executor{context};
    AggregateSuite suite{executor};
    sections("keyless_integers", [&] { keyless_integer_cases(suite, context); });
    sections("limb_sums", [&] { limb_sums(suite, context); });
    sections("main", [&] {
      cases(suite, context);
      capacity(suite, context);
      text_extremes(suite, context);
    });
    sections.named_only("numeric_text_nonnull", [&] { numeric_text_nonnull(executor, context); });
  }
  sections.finish();
  std::printf("exact aggregate stage programs (PostgreSQL values): %d checks PASS\n", g_checks);
  return 0;
}
