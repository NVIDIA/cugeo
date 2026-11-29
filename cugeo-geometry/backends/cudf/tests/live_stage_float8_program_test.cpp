// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Float64 expression programs (src/stage_plan/stage_arithmetic.hpp) on the
// GPU, through the public C ABI, against a host model of PostgreSQL's float8
// semantics over a table of several thousand rows (many warps and blocks).

#include "live_stage_support.hpp"
#include "stage_program_builder.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace {

constexpr char const* kInput = "fp";
constexpr char const* kDomain = "fp_rows";
constexpr std::uint32_t kOrd = 1400;
constexpr std::uint32_t kX = 1401;
constexpr std::uint32_t kY = 1402;
constexpr std::uint32_t kFlag = 1403;
constexpr std::uint32_t kZ = 1404;
constexpr std::uint32_t kT = 1405;
constexpr std::uint32_t kOutOrd = 1450;
constexpr std::uint32_t kOutValue = 1451;
constexpr std::size_t kRows = 2600;
constexpr std::size_t kOverflowRow = 2401;   // z = 1e308
constexpr std::size_t kUnderflowRow = 2200;  // t = 1e-300

using Value = std::optional<double>;  // a Boolean is 0.0 / 1.0
constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

struct Table final {
  std::vector<std::optional<std::int64_t>> ord;
  std::vector<Value> x, y, z, t;
  std::vector<std::optional<bool>> flag;
};

Table make_table() {
  Value const palette[] = {kNan, -0.0, 0.0, 1.0, -1.0, 2.5, 1e-3, 7.0, kInf, -kInf, std::nullopt};
  constexpr std::size_t kPalette = sizeof(palette) / sizeof(palette[0]);
  Table table;
  for (std::size_t row = 0; row < kRows; ++row) {
    table.ord.emplace_back(static_cast<std::int64_t>(row));
    table.x.push_back(palette[(row * 7 + row / 13) % kPalette]);
    table.y.push_back(palette[(row * 3 + row / 5) % kPalette]);
    auto const f = (row * 5 + row / 17) % 3;
    table.flag.push_back(f == 2 ? std::nullopt : std::optional<bool>{f == 1});
    table.z.push_back(row == kOverflowRow ? Value{1e308} : Value{1.0});
    table.t.push_back(row == kUnderflowRow ? Value{1e-300} : Value{1.0});
  }
  return table;
}

cugeo_geometry_cudf_table* import(Context const& context, Table const& table, std::size_t begin,
                    std::size_t end) {
  auto const part = [&](auto const& column) {
    using Column = std::decay_t<decltype(column)>;
    return Column(column.begin() + static_cast<std::ptrdiff_t>(begin),
                  column.begin() + static_cast<std::ptrdiff_t>(end));
  };
  TableImport out(context, end - begin);
  out.fixed<std::int64_t>(kOrd, "ord", sb::int64(false), part(table.ord));
  out.fixed<double>(kX, "x", sb::float64(true), part(table.x));
  out.fixed<double>(kY, "y", sb::float64(true), part(table.y));
  out.fixed<bool>(kFlag, "flag", sb::boolean(true), part(table.flag));
  out.fixed<double>(kZ, "z", sb::float64(false), part(table.z));
  out.fixed<double>(kT, "t", sb::float64(false), part(table.t));
  return out.import(kInput, kDomain);
}

std::uint64_t read(StageProgramBuilder& b) {
  return b.read(kInput, kDomain,
                {{kOrd, "ord", sb::int64(false)},
                 {kX, "x", sb::float64(true)},
                 {kY, "y", sb::float64(true)},
                 {kFlag, "flag", sb::boolean(true)},
                 {kZ, "z", sb::float64(false)},
                 {kT, "t", sb::float64(false)}});
}

std::uint64_t f64(StageProgramBuilder& b, double value) {
  return b.literal(sb::float64(false), true, sb::float_bits(value));
}
std::uint64_t add(StageProgramBuilder& b, std::uint64_t l, std::uint64_t r) {
  return b.call("core:add", "float64", {l, r}, sb::float64(sb::any_nullable(b, {l, r})));
}
std::uint64_t mul(StageProgramBuilder& b, std::uint64_t l, std::uint64_t r) {
  return b.call("core:multiply", "float64", {l, r}, sb::float64(sb::any_nullable(b, {l, r})));
}
std::uint64_t sub(StageProgramBuilder& b, std::uint64_t l, std::uint64_t r) {
  return b.call("core:subtract", "float64", {l, r}, sb::float64(sb::any_nullable(b, {l, r})));
}
std::uint64_t div_literal(StageProgramBuilder& b, std::uint64_t l, double divisor) {
  return b.call("core:divide", "float64_nonzero_literal", {l, f64(b, divisor)},
                sb::float64(sb::any_nullable(b, {l})));
}
std::uint64_t nullif(StageProgramBuilder& b, std::uint64_t l, std::uint64_t r) {
  return b.call("core:null_if", "float64_equality", {l, r}, sb::float64(true));
}
std::uint64_t case_when(StageProgramBuilder& b, std::uint64_t c, std::uint64_t t,
                        std::uint64_t e) {
  return b.call("core:case_when", "searched_float64", {c, t, e},
                sb::float64(sb::any_nullable(b, {t, e})));
}
std::uint64_t eq(StageProgramBuilder& b, std::uint64_t l, std::uint64_t r) {
  return sb::compare(b, "core:equal", "float64", {l, r});
}
std::uint64_t lt(StageProgramBuilder& b, std::uint64_t l, std::uint64_t r) {
  return sb::compare(b, "core:less_than", "float64", {l, r});
}
std::uint64_t le(StageProgramBuilder& b, std::uint64_t l, std::uint64_t r) {
  return sb::compare(b, "core:less_equal", "float64", {l, r});
}

int order(double a, double b) {
  if (std::isnan(a) || std::isnan(b)) return std::isnan(a) == std::isnan(b) ? 0 : (std::isnan(a) ? 1 : -1);
  return a < b ? -1 : (a > b ? 1 : 0);
}
Value boolean(bool value) { return value ? 1.0 : 0.0; }
Value compare_model(Value a, Value b, std::function<bool(int)> const& holds) {
  if (!a || !b) return std::nullopt;
  return boolean(holds(order(*a, *b)));
}
Value and_model(Value a, Value b) {
  if ((a && *a == 0.0) || (b && *b == 0.0)) return 0.0;
  if (!a || !b) return std::nullopt;
  return 1.0;
}
Value or_model(Value a, Value b) {
  if ((a && *a != 0.0) || (b && *b != 0.0)) return 1.0;
  if (!a || !b) return std::nullopt;
  return 0.0;
}
bool is_true(Value v) { return v && *v != 0.0; }
Value flag_of(std::optional<bool> f) {
  return f ? Value{*f ? 1.0 : 0.0} : std::nullopt;
}

struct Case final {
  char const* name;
  bool boolean;
  std::function<std::uint64_t(StageProgramBuilder&, std::uint64_t)> build;
  std::function<Value(Table const&, std::size_t)> model;
};

std::vector<Case> cases() {
  auto x = [](StageProgramBuilder& b, std::uint64_t r) { return b.field_in(r, kX); };
  auto y = [](StageProgramBuilder& b, std::uint64_t r) { return b.field_in(r, kY); };
  auto flag = [](StageProgramBuilder& b, std::uint64_t r) { return b.field_in(r, kFlag); };
  return {
      {"column_product", false,
       [=](StageProgramBuilder& b, std::uint64_t r) { return mul(b, x(b, r), y(b, r)); },
       [](Table const& t, std::size_t i) -> Value {
         if (!t.x[i] || !t.y[i]) return std::nullopt;
         return *t.x[i] * *t.y[i];
       }},
      {"inset_association", false,
       [=](StageProgramBuilder& b, std::uint64_t r) {
         return add(b, x(b, r), mul(b, sub(b, y(b, r), x(b, r)), f64(b, 0.125)));
       },
       [](Table const& t, std::size_t i) -> Value {
         if (!t.x[i] || !t.y[i]) return std::nullopt;
         auto const width = *t.y[i] - *t.x[i];
         auto const inset = width * 0.125;
         return *t.x[i] + inset;
       }},
      {"lazy_product_values", false,
       [=](StageProgramBuilder& b, std::uint64_t r) {
         auto const z = b.field_in(r, kZ);
         return case_when(b, lt(b, z, f64(b, 2.0)), mul(b, z, z), x(b, r));
       },
       [](Table const& t, std::size_t i) -> Value {
         if (*t.z[i] < 2.0) return *t.z[i] * *t.z[i];
         return t.x[i];
       }},
      {"subnormal_product", false,
       [=](StageProgramBuilder& b, std::uint64_t r) {
         return mul(b, b.field_in(r, kT), f64(b, 1e-20));
       },
       [](Table const& t, std::size_t i) -> Value { return *t.t[i] * 1e-20; }},
      {"nested_case", false,
       [=](StageProgramBuilder& b, std::uint64_t r) {
         // CASE WHEN x IS NULL THEN -1 WHEN x < y THEN x - y
         //      WHEN x = y THEN NULLIF(x, 0) ELSE y END
         auto const third = case_when(b, eq(b, x(b, r), y(b, r)), nullif(b, x(b, r), f64(b, 0.0)),
                                      y(b, r));
         auto const second = case_when(b, lt(b, x(b, r), y(b, r)), sub(b, x(b, r), y(b, r)), third);
         return case_when(b, sb::is_null(b, x(b, r)), f64(b, -1.0), second);
       },
       [](Table const& t, std::size_t i) -> Value {
         auto const a = t.x[i];
         auto const c = t.y[i];
         if (!a) return -1.0;
         if (is_true(compare_model(a, c, [](int o) { return o < 0; }))) return *a - *c;
         if (is_true(compare_model(a, c, [](int o) { return o == 0; }))) {
           return order(*a, 0.0) == 0 ? std::nullopt : a;
         }
         return c;
       }},
      {"or_and_not", true,
       [=](StageProgramBuilder& b, std::uint64_t r) {
         return sb::or_(b, eq(b, x(b, r), y(b, r)),
                        sb::and_(b, flag(b, r), sb::not_(b, lt(b, x(b, r), f64(b, 2.5)))));
       },
       [](Table const& t, std::size_t i) {
         auto const less = compare_model(t.x[i], 2.5, [](int o) { return o < 0; });
         Value const negated = less ? Value{*less == 0.0 ? 1.0 : 0.0} : std::nullopt;
         return or_model(compare_model(t.x[i], t.y[i], [](int o) { return o == 0; }),
                         and_model(flag_of(t.flag[i]), negated));
       }},
      {"in_list", true,
       [=](StageProgramBuilder& b, std::uint64_t r) {
         return sb::compare(b, "core:in_list", "float64",
                            {x(b, r), f64(b, 0.0), f64(b, kNan), f64(b, 2.5)});
       },
       [](Table const& t, std::size_t i) -> Value {
         if (!t.x[i]) return std::nullopt;
         auto const v = *t.x[i];
         return boolean(order(v, 0.0) == 0 || order(v, kNan) == 0 || order(v, 2.5) == 0);
       }},
      // More constants than a program carries inline: its tables are uploaded.
      {"in_list_uploaded", true,
       [=](StageProgramBuilder& b, std::uint64_t r) {
         std::vector<std::uint64_t> args{y(b, r)};
         for (int i = 0; i < 80; ++i) args.push_back(f64(b, -1.0 + 0.125 * i));
         return sb::compare(b, "core:in_list", "float64", args);
       },
       [](Table const& t, std::size_t i) -> Value {
         if (!t.y[i]) return std::nullopt;
         for (int k = 0; k < 80; ++k) {
           if (order(*t.y[i], -1.0 + 0.125 * k) == 0) return 1.0;
         }
         return 0.0;
       }},
      // x IN (1, NULL): TRUE on a match, else NULL; NOT keeps NULL.
      {"in_list_null_item", true,
       [=](StageProgramBuilder& b, std::uint64_t r) {
         return sb::compare(b, "core:in_list", "float64",
                            {x(b, r), f64(b, 1.0), b.literal(sb::float64(true), false, 0)});
       },
       [](Table const& t, std::size_t i) -> Value {
         if (!t.x[i] || order(*t.x[i], 1.0) != 0) return std::nullopt;
         return 1.0;
       }},
      {"not_in_list_null_item", true,
       [=](StageProgramBuilder& b, std::uint64_t r) {
         return sb::not_(b, sb::compare(b, "core:in_list", "float64",
                                        {x(b, r), f64(b, kInf), b.literal(sb::float64(true), false, 0)}));
       },
       [](Table const& t, std::size_t i) -> Value {
         if (!t.x[i] || order(*t.x[i], kInf) != 0) return std::nullopt;
         return 0.0;
       }},
      {"less_equal_and_is_null", true,
       [=](StageProgramBuilder& b, std::uint64_t r) {
         return sb::and_(b, le(b, x(b, r), y(b, r)), sb::is_null(b, y(b, r)));
       },
       [](Table const& t, std::size_t i) {
         return and_model(compare_model(t.x[i], t.y[i], [](int o) { return o <= 0; }),
                          boolean(!t.y[i]));
       }},
      {"boolean_case_condition", false,
       [=](StageProgramBuilder& b, std::uint64_t r) {
         return case_when(b, flag(b, r), add(b, x(b, r), y(b, r)), div_literal(b, x(b, r), 2.0));
       },
       [](Table const& t, std::size_t i) -> Value {
         if (t.flag[i] && *t.flag[i]) {
           if (!t.x[i] || !t.y[i]) return std::nullopt;
           return *t.x[i] + *t.y[i];
         }
         if (!t.x[i]) return std::nullopt;
         return *t.x[i] / 2.0;
       }},
  };
}

bool same(Value got, Value want) {
  if (!got || !want) return !got && !want;
  if (std::isnan(*got) || std::isnan(*want)) return std::isnan(*got) && std::isnan(*want);
  return std::memcmp(&*got, &*want, sizeof(double)) == 0;
}

void check_projection(std::string const& label, Run const& run, Case const& c,
                      Table const& table) {
  ++g_checks;
  CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && run.result.has_value(), "[%s] status %d %s",
        label.c_str(), run.status, run.message.c_str());
  auto const& result = *run.result;
  CHECK(result.rows == kRows, "[%s] rows %llu", label.c_str(),
        static_cast<unsigned long long>(result.rows));
  auto const& ords = result.columns[0];
  auto const& values = result.columns[1];
  for (std::size_t row = 0; row < kRows; ++row) {
    auto const i = static_cast<std::size_t>(ords.fixed<std::int64_t>(row));
    Value got;
    if (values.valid(row)) {
      got = c.boolean ? (values.fixed<std::uint8_t>(row) != 0 ? 1.0 : 0.0)
                      : values.fixed<double>(row);
    }
    auto const want = c.model(table, i);
    CHECK(i == row && same(got, want), "[%s] row %zu (ord %zu): got %s%g want %s%g", label.c_str(),
          row, i, got ? "" : "NULL ", got.value_or(0.0), want ? "" : "NULL ",
          want.value_or(0.0));
  }
}

struct Suite final {
  Executor& executor;
  cugeo_geometry_cudf_table* whole;
  Chunks& chunks;
  Table const& table;

  Run project(std::function<std::uint64_t(StageProgramBuilder&, std::uint64_t)> const& item,
              bool chunked) {
    StageProgramBuilder b;
    auto const rows = read(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const value = item(b, rows);
    auto const projected =
        b.project(rows, {b.field_in(rows, kOrd), value},
                  {{kOutOrd, "ord", sb::int64(false)},
                   {kOutValue, "value", b.occurrence_type(value)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.sort(projected, {sb::KeySpec{b.field_in(projected, kOutOrd), false, false}}));
    auto run = executor.run(b, {{kInput, whole}}, chunked ? &chunks : nullptr);
    chunks.next = 1;
    return run;
  }
};

void projections(Suite& s) {
  for (auto const& c : cases()) {
    check_projection(std::string{c.name}, s.project(c.build, false), c, s.table);
    check_projection(std::string{c.name} + "_streamed", s.project(c.build, true), c, s.table);
  }
}

// WHERE 0 < x + y: a Boolean program root filters the rows.
void filter(Suite& s) {
  for (auto const chunked : {false, true}) {
    StageProgramBuilder b;
    auto const rows = read(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const kept = b.filter(
        rows, lt(b, f64(b, 0.0), add(b, b.field_in(rows, kX), b.field_in(rows, kY))));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.sort(kept, {sb::KeySpec{b.field_in(kept, kOrd), false, false}}));
    auto const run = s.executor.run(b, {{kInput, s.whole}}, chunked ? &s.chunks : nullptr);
    s.chunks.next = 1;
    std::vector<std::int64_t> want;
    for (std::size_t i = 0; i < kRows; ++i) {
      auto const& x = s.table.x[i];
      auto const& y = s.table.y[i];
      if (x && y && order(0.0, *x + *y) < 0) want.push_back(static_cast<std::int64_t>(i));
    }
    ++g_checks;
    CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && run.result->rows == want.size(),
          "[filter%s] status %d rows %llu want %zu", chunked ? "_streamed" : "", run.status,
          static_cast<unsigned long long>(run.result ? run.result->rows : 0), want.size());
    for (std::size_t row = 0; row < want.size(); ++row) {
      CHECK(run.result->columns[0].fixed<std::int64_t>(row) == want[row], "[filter] row %zu",
            row);
    }
  }
}

// A Float64 leaf that is a broadcast scalar: x of one chosen row, carried
// to every row by a CONSTANT_JOIN (a valid value, then NULL).
void scalar_leaf(Suite& s) {
  constexpr std::uint32_t kConstant = 1460;
  auto first_row = [&](auto const& matches) {
    for (std::size_t i = 0; i < kRows; ++i) {
      if (matches(s.table.x[i])) return i;
    }
    CHECK(false, "no row for the scalar leaf");
    return std::size_t{};
  };
  for (auto const chosen : {first_row([](Value v) { return v && *v == 2.5; }),
                            first_row([](Value v) { return !v; })}) {
    StageProgramBuilder b;
    auto const rows = read(b);
    auto const other = read(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const picked = b.filter(
        other, sb::compare(b, "core:equal", "int64",
                           {b.field_in(other, kOrd),
                            b.literal(sb::int64(false), true,
                                      sb::signed_bits(static_cast<std::int64_t>(chosen)))}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const constant =
        b.project(picked, {b.field_in(picked, kX)}, {{kConstant, "cx", sb::float64(true)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE);
    auto const first = b.limit(constant, 1);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const join = b.constant_join(rows, first);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const x = [&] { return b.field_in(join, kX); };
    auto const cx = [&] { return b.field_in(join, kConstant); };
    // CASE WHEN x < cx THEN x + cx ELSE cx - 1 END
    auto const value = case_when(b, lt(b, x(), cx()), add(b, x(), cx()), sub(b, cx(), f64(b, 1.0)));
    auto const projected =
        b.project(join, {b.field_in(join, kOrd), value},
                  {{kOutOrd, "ord", sb::int64(false)},
                   {kOutValue, "value", b.occurrence_type(value)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.sort(projected, {sb::KeySpec{b.field_in(projected, kOutOrd), false, false}}));
    auto const constant_value = s.table.x[chosen];
    Case const model{"scalar_leaf", false, nullptr, [&](Table const& t, std::size_t i) -> Value {
                       if (is_true(compare_model(t.x[i], constant_value,
                                                 [](int o) { return o < 0; }))) {
                         return *t.x[i] + *constant_value;
                       }
                       if (!constant_value) return std::nullopt;
                       return *constant_value - 1.0;
                     }};
    check_projection(constant_value ? "scalar_leaf_valid" : "scalar_leaf_null",
                     s.executor.run(b, {{kInput, s.whole}}), model, s.table);
  }
}

// Errors on rows far apart (different blocks): any required error may raise;
// an unselected arm raises nothing.
void errors(Suite& s) {
  auto z = [](StageProgramBuilder& b, std::uint64_t r) { return b.field_in(r, kZ); };
  auto t = [](StageProgramBuilder& b, std::uint64_t r) { return b.field_in(r, kT); };
  // An Int64 comparison: a Boolean leaf the program reads.
  auto ord_below = [](StageProgramBuilder& b, std::uint64_t r, std::int64_t bound) {
    return sb::compare(b, "core:less_than", "int64",
                       {b.field_in(r, kOrd),
                        b.literal(sb::int64(false), true, sb::signed_bits(bound))});
  };
  struct Expectation final {
    char const* label;
    std::function<std::uint64_t(StageProgramBuilder&, std::uint64_t)> build;
    cugeo_geometry_cudf_status status;
    char const* message;
    char const* alternative{};
  };
  std::vector<Expectation> const expectations{
      {"multiply_overflow",
       [=](StageProgramBuilder& b, std::uint64_t r) { return mul(b, z(b, r), f64(b, 2.0)); },
       CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE, "value out of range: overflow"},
      {"multiply_association_overflow",
       [=](StageProgramBuilder& b, std::uint64_t r) {
         return mul(b, mul(b, z(b, r), f64(b, 2.0)), f64(b, 0.0));
       },
       CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE, "value out of range: overflow"},
      {"multiply_association_zero",
       [=](StageProgramBuilder& b, std::uint64_t r) {
         return mul(b, z(b, r), mul(b, f64(b, 2.0), f64(b, 0.0)));
       },
       CUGEO_GEOMETRY_CUDF_SUCCESS, nullptr},
      {"multiply_underflow",
       [=](StageProgramBuilder& b, std::uint64_t r) { return mul(b, t(b, r), t(b, r)); },
       CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE, "value out of range: underflow"},
      {"multiply_lazy_case",
       [=](StageProgramBuilder& b, std::uint64_t r) {
         return case_when(b, ord_below(b, r, 2300), mul(b, z(b, r), f64(b, 2.0)), f64(b, 0.0));
       },
       CUGEO_GEOMETRY_CUDF_SUCCESS, nullptr},
      {"multiply_lazy_and",
       [=](StageProgramBuilder& b, std::uint64_t r) {
         return sb::and_(b, ord_below(b, r, 2300), lt(b, mul(b, z(b, r), f64(b, 2.0)), f64(b, 3.0)));
       },
       CUGEO_GEOMETRY_CUDF_SUCCESS, nullptr},
      {"multiply_lazy_or",
       [=](StageProgramBuilder& b, std::uint64_t r) {
         return sb::or_(b, ord_below(b, r, 2300), lt(b, mul(b, t(b, r), t(b, r)), f64(b, 3.0)));
       },
       CUGEO_GEOMETRY_CUDF_SUCCESS, nullptr},
      {"underflow_and_overflow",
       [=](StageProgramBuilder& b, std::uint64_t r) {
         return add(b, div_literal(b, t(b, r), 1e300), add(b, z(b, r), z(b, r)));
       },
       CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE, "value out of range: underflow",
       "value out of range: overflow"},
      {"overflow_and_underflow",
       [=](StageProgramBuilder& b, std::uint64_t r) {
         return add(b, add(b, z(b, r), z(b, r)), div_literal(b, t(b, r), 1e300));
       },
       CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE, "value out of range: overflow",
       "value out of range: underflow"},
      // The inner division underflows on one row; the outer sum overflows
      // on another. Both values are demanded, with no first-error guarantee.
      {"argument_and_outer_errors",
       [=](StageProgramBuilder& b, std::uint64_t r) {
         return add(b, add(b, div_literal(b, t(b, r), 1e300), z(b, r)), z(b, r));
       },
       CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE, "value out of range: underflow",
       "value out of range: overflow"},
      {"unselected_arm",
       [=](StageProgramBuilder& b, std::uint64_t r) {
         return case_when(b, ord_below(b, r, 2300), add(b, z(b, r), z(b, r)), f64(b, 0.0));
       },
       CUGEO_GEOMETRY_CUDF_SUCCESS, nullptr},
      {"selected_arm",
       [=](StageProgramBuilder& b, std::uint64_t r) {
         return case_when(b, ord_below(b, r, 2300), f64(b, 0.0), add(b, z(b, r), z(b, r)));
       },
       CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE, "value out of range: overflow"},
  };
  for (auto const& e : expectations) {
    for (auto const chunked : {false, true}) {
      auto const label = std::string{e.label} + (chunked ? "_streamed" : "");
      auto const run = s.project(e.build, chunked);
      expect_status(e.status, run, label);
      expect_names(label, run,
                   e.alternative != nullptr && run.message.find(e.message) == std::string::npos
                       ? e.alternative : e.message);
    }
  }
}

// t + (t + (... + seed)): `additions` right-nested sums over `seed`, which
// the program evaluates first; the stack reaches additions + the seed's own
// depth.
std::uint64_t deep_sum(StageProgramBuilder& b, std::uint64_t r, std::size_t additions,
                       std::uint64_t seed) {
  for (std::size_t i = 0; i < additions; ++i) seed = add(b, b.field_in(r, kT), seed);
  return seed;
}

// Stacks across every tier: one row per thread in local memory (depth <= 8,
// <= 32) and the spilled device stack beyond, up to the deepest nesting the
// plan admits (512); past the inline input table, the upload path.
void depth(Suite& s) {
  for (std::size_t const additions : {7, 8, 31, 32, 127, 128, 255, 511}) {
    auto const build = [=](StageProgramBuilder& b, std::uint64_t r) {
      return deep_sum(b, r, additions, b.field_in(r, kT));
    };
    Case const model{"depth", false, nullptr, [=](Table const& t, std::size_t i) -> Value {
                       auto value = *t.t[i];
                       for (std::size_t k = 0; k < additions; ++k) value = *t.t[i] + value;
                       return value;
                     }};
    auto const label = "depth_" + std::to_string(additions + 1);
    check_projection(label, s.project(build, false), model, s.table);
    check_projection(label + "_streamed", s.project(build, true), model, s.table);
  }
  auto const too_deep = s.project(
      [](StageProgramBuilder& b, std::uint64_t r) {
        return deep_sum(b, r, 512, b.field_in(r, kT));
      },
      false);
  expect_status(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, too_deep, "depth_513");
  expect_names("depth_513", too_deep, "expression nesting is deeper than 512");
}

// The spilled tier keeps CASE laziness, Boolean roots, nulls and the error
// order of the local tiers.
void deep(Suite& s) {
  constexpr std::size_t kDeep = 300;
  auto x = [](StageProgramBuilder& b, std::uint64_t r) { return b.field_in(r, kX); };
  auto y = [](StageProgramBuilder& b, std::uint64_t r) { return b.field_in(r, kY); };
  auto z = [](StageProgramBuilder& b, std::uint64_t r) { return b.field_in(r, kZ); };
  auto t = [](StageProgramBuilder& b, std::uint64_t r) { return b.field_in(r, kT); };
  auto ord_below = [](StageProgramBuilder& b, std::uint64_t r, std::int64_t bound) {
    return sb::compare(b, "core:less_than", "int64",
                       {b.field_in(r, kOrd),
                        b.literal(sb::int64(false), true, sb::signed_bits(bound))});
  };
  auto deep_model = [](Table const& table, std::size_t i, Value seed) -> Value {
    if (!seed) return std::nullopt;
    auto value = *seed;
    for (std::size_t k = 0; k < kDeep; ++k) value = *table.t[i] + value;
    return value;
  };
  // CASE WHEN x < y THEN deep(x) ELSE deep(y) END: each arm spills.
  Case const lazy{"deep_case", false,
                  [=](StageProgramBuilder& b, std::uint64_t r) {
                    return case_when(b, lt(b, x(b, r), y(b, r)), deep_sum(b, r, kDeep, x(b, r)),
                                     deep_sum(b, r, kDeep, y(b, r)));
                  },
                  [=](Table const& table, std::size_t i) -> Value {
                    if (is_true(compare_model(table.x[i], table.y[i],
                                              [](int o) { return o < 0; }))) {
                      return deep_model(table, i, table.x[i]);
                    }
                    return deep_model(table, i, table.y[i]);
                  }};
  // deep(x) <= deep(y): a Boolean root whose two operands each spill.
  Case const compared{"deep_compare", true,
                      [=](StageProgramBuilder& b, std::uint64_t r) {
                        return le(b, deep_sum(b, r, kDeep, x(b, r)),
                                  deep_sum(b, r, kDeep, y(b, r)));
                      },
                      [=](Table const& table, std::size_t i) -> Value {
                        return compare_model(deep_model(table, i, table.x[i]),
                                             deep_model(table, i, table.y[i]),
                                             [](int o) { return o <= 0; });
                      }};
  for (auto const& c : {lazy, compared}) {
    for (auto const chunked : {false, true}) {
      auto const label = std::string{c.name} + (chunked ? "_streamed" : "");
      check_projection(label, s.project(c.build, chunked), c, s.table);
    }
  }
  struct Expectation final {
    char const* label;
    std::function<std::uint64_t(StageProgramBuilder&, std::uint64_t)> build;
    cugeo_geometry_cudf_status status;
    char const* message;
    char const* alternative{};
  };
  std::vector<Expectation> const expectations{
      {"deep_underflow_and_overflow",
       [=](StageProgramBuilder& b, std::uint64_t r) {
         return add(b, deep_sum(b, r, kDeep, div_literal(b, t(b, r), 1e300)),
                    add(b, z(b, r), z(b, r)));
       },
       CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE, "value out of range: underflow",
       "value out of range: overflow"},
      {"deep_overflow_and_underflow",
       [=](StageProgramBuilder& b, std::uint64_t r) {
         return add(b, add(b, z(b, r), z(b, r)),
                    deep_sum(b, r, kDeep, div_literal(b, t(b, r), 1e300)));
       },
       CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE, "value out of range: overflow",
       "value out of range: underflow"},
      // The overflow row (2401) takes the ELSE arm: the deep THEN arm that
      // would overflow there never runs.
      {"deep_unselected_arm",
       [=](StageProgramBuilder& b, std::uint64_t r) {
         return case_when(b, ord_below(b, r, 2300), deep_sum(b, r, kDeep, add(b, z(b, r), z(b, r))),
                          f64(b, 0.0));
       },
       CUGEO_GEOMETRY_CUDF_SUCCESS, nullptr},
      {"deep_selected_arm",
       [=](StageProgramBuilder& b, std::uint64_t r) {
         return case_when(b, ord_below(b, r, 2300), f64(b, 0.0),
                          deep_sum(b, r, kDeep, add(b, z(b, r), z(b, r))));
       },
       CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE, "value out of range: overflow"},
  };
  for (auto const& e : expectations) {
    for (auto const chunked : {false, true}) {
      auto const label = std::string{e.label} + (chunked ? "_streamed" : "");
      auto const run = s.project(e.build, chunked);
      expect_status(e.status, run, label);
      expect_names(label, run,
                   e.alternative != nullptr && run.message.find(e.message) == std::string::npos
                       ? e.alternative : e.message);
    }
  }
}

// A program over a relation a FILTER emptied.
void empty_input(Suite& s) {
  StageProgramBuilder b;
  auto const rows = read(b);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const none = b.filter(rows, sb::compare(b, "core:less_than", "int64",
                                               {b.field_in(rows, kOrd),
                                                b.literal(sb::int64(false), true,
                                                          sb::signed_bits(0))}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const value =
      case_when(b, lt(b, b.field_in(none, kX), b.field_in(none, kY)),
                add(b, b.field_in(none, kZ), b.field_in(none, kZ)), f64(b, 0.0));
  b.result(b.project(none, {value}, {{kOutValue, "value", b.occurrence_type(value)}}));
  auto const run = s.executor.run(b, {{kInput, s.whole}});
  ++g_checks;
  CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && run.result.has_value() && run.result->rows == 0,
        "[empty_input] status %d %s", run.status, run.message.c_str());
}

// The SDK's unsupported_numeric_is_terminal triangle/square exceed the
// exact topology envelope despite finite coordinates and equal SRIDs.
void topology_refusal_guards() {
  Context context;
  Executor executor{context};
  auto const import_pair = [&](bool keep) {
    TableImport table(context, 1);
    table.geometry(1, "left", false, decode_wkb(context, {
        "01030000000100000004000000a0c8eb85f3cce1ffa0c8eb85f3cce1ff"
        "a0c8eb85f3cce17fa0c8eb85f3cce17fa0c8eb85f3cce17fa0c8eb85f3cce1ff"
        "a0c8eb85f3cce1ffa0c8eb85f3cce1ff"}, CUGEO_GEOMETRY_CUDA_ANY));
    table.geometry(2, "right", false, decode_wkb(context, {
        "01030000000100000005000000000000000000f0bf000000000000f0bf"
        "000000000000f03f000000000000f0bf000000000000f03f000000000000f03f"
        "000000000000f0bf000000000000f03f000000000000f0bf000000000000f0bf"}, CUGEO_GEOMETRY_CUDA_ANY));
    table.fixed<bool>(3, "keep", sb::boolean(false), {keep});
    return table.import("topology_guard", "topology_guard_rows");
  };
  auto* rejected = import_pair(false);
  Chunks chunks;
  chunks.input_id = "topology_guard";
  chunks.total_rows = 1;
  chunks.tables = {rejected};
  chunks.firsts = {0};
  for (bool streamed : {false, true}) {
    StageProgramBuilder b;
    (void)sb::build_topology_guards(b);
    auto const run = executor.run(b, {{"topology_guard", rejected}}, streamed ? &chunks : nullptr);
    ++g_checks;
    expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, run, "unselected finite polygon refinement");
    CHECK(run.result.has_value() && run.result->rows == 1 && run.result->columns.size() == 18,
          "guarded topology result shape");
    for (std::size_t i = 0; i < run.result->columns.size(); ++i) {
      auto const& column = run.result->columns[i];
      CHECK(column.logical == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN && column.valid(0) &&
                (column.fixed<std::uint8_t>(0) != 0) == (i % 3 == 2),
            "CASE/AND/OR topology demand column %zu", i);
    }
  }
  auto* selected = import_pair(true);
  StageProgramBuilder b;
  (void)sb::build_topology_guards(b);
  expect_status(CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH, executor.run(b, {{"topology_guard", selected}}),
                "selected finite polygon refinement");
  cugeo_geometry_cudf_table_release(selected);
  cugeo_geometry_cudf_table_release(rejected);
}

// Imports the table whole and in uneven chunks into a context with
// `resources`, then runs `suites` over it.
void with_suite(ContextResources const& resources,
                std::vector<std::function<void(Suite&)>> const& suites) {
  Context context{resources};
  auto const table = make_table();
  auto* whole = import(context, table, 0, kRows);
  Chunks chunks;
  chunks.input_id = kInput;
  chunks.total_rows = kRows;
  std::vector<std::size_t> const bounds{0, 1, 33, 300, 300, 1100, kRows};
  append_chunks(chunks, bounds, [&](std::size_t first, std::size_t last) {
    return import(context, table, first, last);
  });
  {
    Executor executor{context};
    Suite suite{executor, whole, chunks, table};
    for (auto const& run : suites) run(suite);
  }
  for (auto* chunk : chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(whole);
}

}

int main() {
  cuda_check(cuInit(0));
  topology_refusal_guards();
  ContextResources resources;
  resources.maximum_rows = kRows;
  with_suite(resources, {projections, filter, scalar_leaf, errors, depth, deep, empty_input});
  // A relational budget too small for a spilled stack per row: the grid
  // shrinks until its stack fits, and fewer threads than rows stride over
  // the table.
  resources.relational_device_bytes = 4 * kMiB;
  resources.composite_device_bytes = resources.input_device_bytes +
                                     resources.spatial_device_bytes +
                                     resources.relational_device_bytes +
                                     resources.export_device_bytes + 16;
  with_suite(resources, {depth, deep});
  std::printf("Float64 expression programs (host model): %d checks PASS\n", g_checks);
  return 0;
}
