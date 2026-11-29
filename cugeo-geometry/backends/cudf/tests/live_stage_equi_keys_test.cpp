// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// EQUI_JOIN keys of every hash form on the GPU, through the public C ABI,
// against a host model of PostgreSQL equality.
#include "stage_program_builder.hpp"
#include "live_stage_exact_support.hpp"
#include "live_stage_sections.hpp"
#include "stage_plan/stage_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace stage = cugeo::geometry::cudf::detail::stage;

constexpr char const* kLk = "lk";
constexpr char const* kLkRows = "lk_rows";
constexpr char const* kRk = "rk";
constexpr char const* kRkRows = "rk_rows";
// lk fields, then rk fields, then outputs.
constexpr std::uint32_t kLId = 1600, kLF = 1601, kLD2 = 1602, kLD18 = 1603, kLTs = 1604,
                        kLB = 1605, kLI8 = 1606, kLDt = 1607;
constexpr std::uint32_t kRId = 1610, kRF = 1611, kRD3 = 1612, kRD18 = 1613, kRTs = 1614,
                        kRB = 1615, kRI8 = 1616, kRDt = 1617;
// SQL date: days since 1970-01-01 (TIMESTAMP_DAYS).
constexpr sb::Type date_type(bool nullable) { return {CUGEO_GEOMETRY_CUDF_TYPE_DATE, 0, 0, 0, 0, nullable}; }
constexpr std::uint32_t kOutL = 1620, kOutR = 1621;

using F = std::optional<double>;
using B = std::optional<bool>;
constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr std::int64_t kE17 = 100000000000000000;
constexpr std::int64_t kNines = 999999999999999999;

struct Left final {
  std::vector<F> f{0.0, -0.0, kNan, 1.5, kInf, -kInf, kNull, 2.0, -kNan, 2.0, 5.0, -0.0};
  // Decimal(12,2) coefficients.
  std::vector<I64> d2{150, 200, 0, -125, kNull, 300, 150, 200, 500, -50, 0, 100};
  std::vector<I64> d18{1, 2, 0, -1, kE17, kNull, kNines, -kNines, 2, 5, kE17, 3};
  // Microseconds.
  std::vector<I64> ts{0, 1000, 500, 2000, kNull, 3600000000, 3600001000, 0, 7, 1000, kNull, 2000};
  std::vector<B> b{true, false, kNull, true, false, true, kNull, false, true, true, false, kNull};
  std::vector<I64> i8{1, 2, 3, kNull, 5, 1, 4, 0, -1, 2, 6, 3};
  std::vector<I32> dt{18000, 18001, kNull, -1, 18000, 0, 18002, kNull, 18001, 7, -1, 18003};
  [[nodiscard]] std::size_t size() const { return f.size(); }
};

struct Right final {
  std::vector<F> f{-0.0, 0.0, kNan, 1.5, -kInf, kNull, 2.0, 7.0, kNan, 5.0};
  // Decimal(10,3) coefficients.
  std::vector<I64> d3{1500, 2000, 0, -1250, 3141, kNull, 4000, 1000, -500, 25000};
  std::vector<I64> d18{2, 0, kNines, kNull, kE17, -1, kE17 - 1, 5, -kNines, 1};
  // Milliseconds.
  std::vector<I64> ts{0, 1, 2, kNull, 3600000, 3600001, 7, 1, 0, kNull};
  std::vector<B> b{true, kNull, false, true, false, kNull, true, false, true, false};
  std::vector<I64> i8{2, 3, kNull, 0, 4, 7, 1, 2, 6, -1};
  std::vector<I32> dt{18001, kNull, 0, -1, 18000, 18001, 9, kNull, 18002, 18003};
  [[nodiscard]] std::size_t size() const { return f.size(); }
};

std::vector<std::optional<std::uint8_t>> bytes_of(std::vector<B> const& values) {
  std::vector<std::optional<std::uint8_t>> out;
  for (auto const& value : values) {
    out.push_back(value.has_value() ? std::optional<std::uint8_t>(*value ? 1 : 0) : kNull);
  }
  return out;
}

cugeo_geometry_cudf_table* import_lk(Context const& context, Left const& l, std::size_t begin, std::size_t end) {
  TableImport table(context, end - begin);
  std::vector<I64> ids;
  for (auto row = begin; row < end; ++row) ids.emplace_back(static_cast<std::int64_t>(row + 1));
  table.fixed<std::int64_t>(kLId, "id", sb::int64(false), ids);
  table.fixed<double>(kLF, "f", sb::float64(true), part(l.f, begin, end));
  table.fixed<std::int64_t>(kLD2, "d2", sb::decimal(12, 2, true), part(l.d2, begin, end));
  table.fixed<std::int64_t>(kLD18, "d18", sb::decimal(18, 0, true), part(l.d18, begin, end));
  table.fixed<std::int64_t>(kLTs, "ts", sb::timestamp_us(true), part(l.ts, begin, end));
  table.fixed<std::uint8_t>(kLB, "b", sb::boolean(true), part(bytes_of(l.b), begin, end));
  table.fixed<std::int64_t>(kLI8, "i8", sb::int64(true), part(l.i8, begin, end));
  table.fixed<std::int32_t>(kLDt, "dt", date_type(true), part(l.dt, begin, end));
  return table.import(kLk, kLkRows);
}

cugeo_geometry_cudf_table* import_rk(Context const& context, Right const& r) {
  TableImport table(context, r.size());
  std::vector<I64> ids;
  for (std::size_t row = 0; row < r.size(); ++row) {
    ids.emplace_back(static_cast<std::int64_t>(row + 101));
  }
  table.fixed<std::int64_t>(kRId, "id", sb::int64(false), ids);
  table.fixed<double>(kRF, "f", sb::float64(true), r.f);
  table.fixed<std::int64_t>(kRD3, "d3", sb::decimal(10, 3, true), r.d3);
  table.fixed<std::int64_t>(kRD18, "d18", sb::decimal(18, 0, true), r.d18);
  table.fixed<std::int64_t>(kRTs, "ts", sb::timestamp_ms(true), r.ts);
  table.fixed<std::uint8_t>(kRB, "b", sb::boolean(true), bytes_of(r.b));
  table.fixed<std::int64_t>(kRI8, "i8", sb::int64(true), r.i8);
  table.fixed<std::int32_t>(kRDt, "dt", date_type(true), r.dt);
  return table.import(kRk, kRkRows);
}

std::uint64_t lk_read(StageProgramBuilder& b) {
  return b.read(kLk, kLkRows,
                {{kLId, "id", sb::int64(false)},
                 {kLF, "f", sb::float64(true)},
                 {kLD2, "d2", sb::decimal(12, 2, true)},
                 {kLD18, "d18", sb::decimal(18, 0, true)},
                 {kLTs, "ts", sb::timestamp_us(true)},
                 {kLB, "b", sb::boolean(true)},
                 {kLI8, "i8", sb::int64(true)},
                 {kLDt, "dt", date_type(true)}});
}

std::uint64_t rk_read(StageProgramBuilder& b) {
  return b.read(kRk, kRkRows,
                {{kRId, "id", sb::int64(false)},
                 {kRF, "f", sb::float64(true)},
                 {kRD3, "d3", sb::decimal(10, 3, true)},
                 {kRD18, "d18", sb::decimal(18, 0, true)},
                 {kRTs, "ts", sb::timestamp_ms(true)},
                 {kRB, "b", sb::boolean(true)},
                 {kRI8, "i8", sb::int64(true)},
                 {kRDt, "dt", date_type(true)}});
}

// PostgreSQL float8 equality (NaN = NaN, -0 = +0).
bool float_equal(double a, double b) {
  if (std::isnan(a) || std::isnan(b)) return std::isnan(a) && std::isnan(b);
  return a == b;
}

// One key pair: its program conjunct and its host equality over (lk row, rk
// row), nullopt where `=` is NULL (either operand NULL).
struct Key final {
  std::string name;
  std::function<std::uint64_t(StageProgramBuilder&, std::uint64_t, std::uint64_t, bool)> on;
  std::function<std::optional<bool>(std::size_t, std::size_t)> equal;
  // Whether operand `side` (0 left, 1 right) of row `row` is NULL.
  std::function<bool(int, std::size_t)> null;
};

std::optional<bool> both(bool left_null, bool right_null, bool value) {
  if (left_null || right_null) return kNull;
  return value;
}

// `=` or IS NOT DISTINCT FROM between two operands of one overload.
std::uint64_t equality(StageProgramBuilder& b, char const* detail, std::uint64_t l,
                       std::uint64_t r, bool null_safe) {
  if (null_safe) return b.call("core:not_distinct", detail, {l, r}, sb::boolean(false));
  return sb::compare(b, "core:equal", detail, {l, r});
}

std::vector<Key> keys(Left const& lt, Right const& rt) {
  std::vector<Key> out;
  out.push_back(
      {"float64",
       [](StageProgramBuilder& b, std::uint64_t l, std::uint64_t r, bool safe) {
         return equality(b, "float64", b.field_in(l, kLF), b.field_in(r, kRF), safe);
       },
       [&](std::size_t i, std::size_t j) {
         return both(!lt.f[i], !rt.f[j], lt.f[i] && rt.f[j] && float_equal(*lt.f[i], *rt.f[j]));
       },
       [&](int side, std::size_t row) { return side == 0 ? !lt.f[row] : !rt.f[row]; }});
  out.push_back(
      {"decimal scales",
       [](StageProgramBuilder& b, std::uint64_t l, std::uint64_t r, bool safe) {
         return equality(b, "decimal", b.field_in(l, kLD2), b.field_in(r, kRD3), safe);
       },
       [&](std::size_t i, std::size_t j) {
         return both(!lt.d2[i], !rt.d3[j], lt.d2[i] && rt.d3[j] && *lt.d2[i] * 10 == *rt.d3[j]);
       },
       [&](int side, std::size_t row) { return side == 0 ? !lt.d2[row] : !rt.d3[row]; }});
  // Decimal(36,0) against Decimal(10,3): 36 + 3 digits at the common scale.
  out.push_back(
      {"decimal past 38 digits",
       [](StageProgramBuilder& b, std::uint64_t l, std::uint64_t r, bool safe) {
         auto const square = mul(b, b.field_in(l, kLD18), b.field_in(l, kLD18));
         return equality(b, "decimal", square, b.field_in(r, kRD3), safe);
       },
       [&](std::size_t i, std::size_t j) {
         if (!lt.d18[i] || !rt.d3[j]) return both(true, true, false);
         auto const square = static_cast<__int128_t>(*lt.d18[i]) * *lt.d18[i];
         return std::optional<bool>(*rt.d3[j] % 1000 == 0 && square == *rt.d3[j] / 1000);
       },
       [&](int side, std::size_t row) { return side == 0 ? !lt.d18[row] : !rt.d3[row]; }});
  out.push_back(
      {"integer as numeric",
       [](StageProgramBuilder& b, std::uint64_t l, std::uint64_t r, bool safe) {
         return equality(b, "numeric", to_numeric(b, b.field_in(l, kLI8)), b.field_in(r, kRD3),
                         safe);
       },
       [&](std::size_t i, std::size_t j) {
         return both(!lt.i8[i], !rt.d3[j],
                     lt.i8[i] && rt.d3[j] && *rt.d3[j] % 1000 == 0 &&
                         *rt.d3[j] / 1000 == *lt.i8[i]);
       },
       [&](int side, std::size_t row) { return side == 0 ? !lt.i8[row] : !rt.d3[row]; }});
  // Cubes of Decimal(18,0): up to 54 digits, the wide tier (equal exactly
  // when the integers are).
  out.push_back(
      {"wide numeric",
       [](StageProgramBuilder& b, std::uint64_t l, std::uint64_t r, bool safe) {
         auto const cube = [&](std::uint64_t field) { return mul(b, mul(b, field, field), field); };
         auto const left = cube(b.field_in(l, kLD18));
         auto const right = cube(b.field_in(r, kRD18));
         auto const detail = b.occurrence_type(left).logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC ? "numeric"
                                                                                   : "decimal";
         return equality(b, detail, left, right, safe);
       },
       [&](std::size_t i, std::size_t j) {
         return both(!lt.d18[i], !rt.d18[j], lt.d18[i] && rt.d18[j] && *lt.d18[i] == *rt.d18[j]);
       },
       [&](int side, std::size_t row) { return side == 0 ? !lt.d18[row] : !rt.d18[row]; }});
  out.push_back(
      {"timestamp units",
       [](StageProgramBuilder& b, std::uint64_t l, std::uint64_t r, bool safe) {
         return equality(b, "timestamp", b.field_in(l, kLTs), b.field_in(r, kRTs), safe);
       },
       [&](std::size_t i, std::size_t j) {
         return both(!lt.ts[i], !rt.ts[j], lt.ts[i] && rt.ts[j] && *lt.ts[i] == *rt.ts[j] * 1000);
       },
       [&](int side, std::size_t row) { return side == 0 ? !lt.ts[row] : !rt.ts[row]; }});
  out.push_back(
      {"boolean",
       [](StageProgramBuilder& b, std::uint64_t l, std::uint64_t r, bool safe) {
         return equality(b, "boolean", b.field_in(l, kLB), b.field_in(r, kRB), safe);
       },
       [&](std::size_t i, std::size_t j) {
         return both(!lt.b[i], !rt.b[j], lt.b[i] && rt.b[j] && *lt.b[i] == *rt.b[j]);
       },
       [&](int side, std::size_t row) { return side == 0 ? !lt.b[row] : !rt.b[row]; }});
  out.push_back(
      {"date",
       [](StageProgramBuilder& b, std::uint64_t l, std::uint64_t r, bool safe) {
         return equality(b, "date", b.field_in(l, kLDt), b.field_in(r, kRDt), safe);
       },
       [&](std::size_t i, std::size_t j) {
         return both(!lt.dt[i], !rt.dt[j], lt.dt[i] && rt.dt[j] && *lt.dt[i] == *rt.dt[j]);
       },
       [&](int side, std::size_t row) { return side == 0 ? !lt.dt[row] : !rt.dt[row]; }});
  out.push_back(
      {"expression",
       [](StageProgramBuilder& b, std::uint64_t l, std::uint64_t r, bool safe) {
         auto const one = int_literal(b, sb::int64(false), 1);
         return equality(b, "int64", arith(b, "core:add", b.field_in(l, kLI8), one),
                         b.field_in(r, kRI8), safe);
       },
       [&](std::size_t i, std::size_t j) {
         return both(!lt.i8[i], !rt.i8[j], lt.i8[i] && rt.i8[j] && *lt.i8[i] + 1 == *rt.i8[j]);
       },
       [&](int side, std::size_t row) { return side == 0 ? !lt.i8[row] : !rt.i8[row]; }});
  return out;
}

using Pair = std::pair<std::int64_t, std::optional<std::int64_t>>;

// The (lk id, rk id) pairs PostgreSQL returns for the conjunction of `on`
// (each key `=`, or IS NOT DISTINCT FROM where `safe`), LEFT preserving lk.
std::vector<Pair> expected(std::vector<Key const*> const& on, std::vector<bool> const& safe,
                           bool left, std::size_t lk_rows, std::size_t rk_rows) {
  std::vector<Pair> out;
  for (std::size_t i = 0; i < lk_rows; ++i) {
    bool matched = false;
    for (std::size_t j = 0; j < rk_rows; ++j) {
      bool all = true;
      for (std::size_t k = 0; k < on.size(); ++k) {
        auto const value = on[k]->equal(i, j);
        auto const truth =
            value.has_value() ? *value : (safe[k] && on[k]->null(0, i) && on[k]->null(1, j));
        all = all && truth;
      }
      if (all) {
        matched = true;
        out.emplace_back(static_cast<std::int64_t>(i + 1), static_cast<std::int64_t>(j + 101));
      }
    }
    if (left && !matched) out.emplace_back(static_cast<std::int64_t>(i + 1), kNull);
  }
  std::sort(out.begin(), out.end());
  return out;
}

std::vector<Pair> observed(Run const& run, std::string const& check) {
  CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] status %d: %s", check.c_str(), run.status,
        run.message.c_str());
  auto const& result = *run.result;
  std::vector<Pair> out;
  for (std::size_t row = 0; row < result.rows; ++row) {
    auto const& l = result.columns[0];
    auto const& r = result.columns[1];
    out.emplace_back(l.integer(row), r.valid(row) ? std::optional<std::int64_t>(r.integer(row))
                                                  : kNull);
  }
  std::sort(out.begin(), out.end());
  return out;
}

struct Tables final {
  Left l;
  Right r;
  cugeo_geometry_cudf_table* lk{};
  cugeo_geometry_cudf_table* rk{};
  Chunks chunks;
};

void expect(Executor& ex, Tables& t, std::string const& label, std::vector<Key const*> const& on,
            std::vector<bool> const& safe, bool left_join) {
  auto const want = expected(on, safe, left_join, t.l.size(), t.r.size());
  for (auto const lk_left : {true, false}) {
    // A LEFT join preserves lk, so it is always the left input.
    if (left_join && !lk_left) continue;
    for (auto const streamed : {false, true}) {
      for (auto const capacity : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{3}}) {
        stage::StageRuntimeTestHooks hooks;
        hooks.spatial_join_page_capacity = capacity;
        stage::set_stage_runtime_test_hooks(&hooks);
        StageProgramBuilder b;
        auto const lk = lk_read(b);
        auto const rk = rk_read(b);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
        std::uint64_t condition{};
        for (std::size_t k = 0; k < on.size(); ++k) {
          auto const conjunct = on[k]->on(b, lk, rk, safe[k]);
          condition = k == 0 ? conjunct : sb::and_(b, condition, conjunct);
        }
        auto const kind = left_join ? CUGEO_GEOMETRY_CUDF_JOIN_LEFT : CUGEO_GEOMETRY_CUDF_JOIN_INNER;
        auto const joined = lk_left ? b.join(lk, rk, condition, kind) : b.join(rk, lk, condition, kind);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        b.result(b.project(joined, {b.field_in(joined, kLId), b.field_in(joined, kRId)},
                           {{kOutL, "l", sb::int64(false)}, {kOutR, "r", sb::int64(left_join)}}));
        t.chunks.next = 1;
        auto const run = ex.run(b, {{kLk, t.lk}, {kRk, t.rk}}, streamed ? &t.chunks : nullptr);
        stage::set_stage_runtime_test_hooks(nullptr);
        auto const check = label + (lk_left ? " (lk left)" : " (rk left)") +
                           (streamed ? " streamed" : " resident") + " capacity " +
                           std::to_string(capacity);
        CHECK(observed(run, check) == want, "[%s] pairs differ from PostgreSQL equality",
              check.c_str());
        CHECK(hooks.equi_join_builds == 1, "[%s] %llu builds, want one per execution",
              check.c_str(), static_cast<unsigned long long>(hooks.equi_join_builds));
        ++g_checks;
      }
    }
  }
}

void every_key(Executor& ex, Tables& t) {
  auto const all = keys(t.l, t.r);
  for (auto const& key : all) {
    for (auto const safe : {false, true}) {
      for (auto const left_join : {false, true}) {
        auto const label = key.name + (safe ? " IS NOT DISTINCT FROM" : " =") +
                           (left_join ? " LEFT" : " INNER");
        expect(ex, t, label, {&key}, {safe}, left_join);
      }
    }
  }
  // Mixed forms and kinds in one join: the narrow probe selection drops a
  // NULL `=` key row of any form.
  expect(ex, t, "float NDF + decimal = + boolean =", {&all[0], &all[1], &all[6]},
         {true, false, false}, false);
  expect(ex, t, "wide numeric NDF + timestamp = LEFT", {&all[4], &all[5]}, {true, false}, true);
}

}

int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  Tables t;
  t.lk = import_lk(context, t.l, 0, t.l.size());
  t.rk = import_rk(context, t.r);
  std::vector<std::size_t> const bounds{0, 5, 5, t.l.size()};
  t.chunks.input_id = kLk;
  t.chunks.total_rows = t.l.size();
  append_chunks(t.chunks, bounds, [&](std::size_t first, std::size_t last) {
    return import_lk(context, t.l, first, last);
  });
  {
    Executor executor{context};
    sections("every_key", [&] { every_key(executor, t); });
  }
  sections.finish();
  for (auto* chunk : t.chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(t.rk);
  cugeo_geometry_cudf_table_release(t.lk);
  std::printf("EQUI_JOIN keys (PostgreSQL equality model): %d checks PASS\n", g_checks);
  return 0;
}
