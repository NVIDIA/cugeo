// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Exact integer and numeric arithmetic stage programs on the GPU, through the
// public C ABI, against PostgreSQL 17 values written out below (int4div,
// int8div, int4mod, int8mod, numeric_mod, int8_numeric, numeric_float8).
#include "live_stage_exact_support.hpp"

#include <climits>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace {

Rows values_rows() {
  Rows r;
  r.a = {7, -7, 7, -7, INT_MIN, INT_MAX, kNull, 0};
  r.b = {2, 2, -2, -2, 1, -1, 0, 5};
  r.c = {kI64Max, kI64Min, -kI64Max, 100, 0, kNull, 5, -1};
  r.d = {2, 3, -1, -7, 5, 0, kNull, kI64Max};
  r.p = {750000, -750000, 750000, 1, 999999999999999, kNull, 100000, -1};
  r.q = {200000, 200000, -200000, 3, 7, 0, kNull, 999999999999999};
  return r;
}

void values(Suite& s, Context const& context) {
  Table t(context, values_rows());
  std::vector<std::int64_t> const all{0, 1, 2, 3, 4, 5, 6, 7};
  s.rows("int4", t,
         [](StageProgramBuilder& b, std::uint64_t r) {
           auto const a = b.field_in(r, kA);
           auto const d = b.field_in(r, kB);
           return std::vector{div(b, a, d), mod(b, a, d)};
         },
         nullptr, all,
         {{'i', {"3", "-3", "-3", "3", "-2147483648", "-2147483647", N, "0"}},
          {'i', {"1", "-1", "1", "-1", "0", "0", N, "0"}}});
  s.rows("int8", t,
         [](StageProgramBuilder& b, std::uint64_t r) {
           auto const c = b.field_in(r, kC);
           auto const d = b.field_in(r, kD);
           return std::vector{div(b, c, d), mod(b, c, d)};
         },
         nullptr, all,
         {{'i', {"4611686018427387903", "-3074457345618258602", "9223372036854775807", "-14",
                 "0", N, N, "0"}},
          {'i', {"1", "-2", "0", "2", "0", N, N, "-1"}}});
  // An int4 operand widened beside an int8 one, and literal divisors.
  s.rows("int48_literal", t,
         [](StageProgramBuilder& b, std::uint64_t r) {
           auto const three = int_literal(b, sb::int32(false), 3);
           return std::vector{div(b, sb::to_int64(b, b.field_in(r, kA)), sb::to_int64(b, three)),
                              mod(b, b.field_in(r, kC), sb::to_int64(b, three)),
                              mod(b, b.field_in(r, kA), three)};
         },
         nullptr, all,
         {{'i', {"2", "-2", "2", "-2", "-715827882", "715827882", N, "0"}},
          {'i', {"1", "-2", "-1", "1", "0", N, "2", "-1"}},
          {'i', {"1", "-1", "1", "-1", "-2", "1", N, "0"}}});
  s.rows("numeric_mod", t,
         [](StageProgramBuilder& b, std::uint64_t r) {
           auto const p = b.field_in(r, kP);
           auto const two_and_a_half = b.literal(sb::decimal(2, 1, false), true, 25);
           return std::vector{decimal_mod(b, p, b.field_in(r, kQ)),
                              decimal_mod(b, p, two_and_a_half)};
         },
         nullptr, all,
         {{'d', {"1.50000", "-1.50000", "1.50000", "0.00001", "0.00005", N, N, "-0.00001"}},
          {'d', {"0.00000", "0.00000", "0.00000", "0.00001", "2.49999", N, "1.00000",
                 "-0.00001"}}});
  s.rows("to_numeric_and_float8", t,
         [](StageProgramBuilder& b, std::uint64_t r) {
           auto const c = to_numeric(b, b.field_in(r, kC));
           return std::vector{c, sb::to_float64(b, c)};
         },
         nullptr, all,
         {{'n', {"9223372036854775807", "-9223372036854775808", "-9223372036854775807", "100",
                 "0", N, "5", "-1"}},
          {'f', {"9.2233720368547758e+18", "-9.2233720368547758e+18", "-9.2233720368547758e+18",
                 "100", "0", N, "5", "-1"}}});
}

// SELECT a, float8(AVG(c)), float8(AVG(p)) FROM xa GROUP BY a ORDER BY a:
// NUMERIC averages to the nearest binary64, ties to even (2^53 + 1, 2^53 + 3)
// and above a tie (2^53 + 1.5).
void numeric_float8(Suite& s, Context const& context) {
  Rows r;
  constexpr std::int64_t k53 = std::int64_t{1} << 53;
  r.a = {1, 2, 3, 3, 4, 4, 5, 6, 6, 6, 7, 7, 8};
  r.c = {k53 + 1, k53 + 3, k53 + 1, k53 + 2, kI64Max, kI64Max, kNull, 1, 2, 2,
         kI64Min, kI64Min, -(k53 + 1)};
  r.p = {10000, -250000, 1, 2, 999999999999999, 999999999999998, kNull, 100000, 200000, 200000,
         -999999999999999, -999999999999999, -1};
  r.b = std::vector<I32>(r.a.size(), 0);
  r.d = std::vector<I64>(r.a.size(), 0);
  r.q = r.d;
  Table t(context, r);
  auto const build_average = [](StageProgramBuilder& b) {
    auto const rows = read(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    auto const grouped = b.aggregate(
        rows, {b.field_in(rows, kA)},
        {{AggKind::AVG, b.field_in(rows, kC), sb::numeric(true)},
         {AggKind::AVG, b.field_in(rows, kP), sb::numeric(true)}},
        {{kOutFirst, "a", sb::int32(true)},
         {kOutFirst + 1, "avg_c", sb::numeric(true)},
         {kOutFirst + 2, "avg_p", sb::numeric(true)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const key = b.field_in(grouped, kOutFirst);
    auto const c = sb::to_float64(b, b.field_in(grouped, kOutFirst + 1));
    auto const p = sb::to_float64(b, b.field_in(grouped, kOutFirst + 2));
    auto const projected =
        b.project(grouped, {key, c, p},
                  {{kOutFirst + 3, "a", sb::int32(true)},
                   {kOutFirst + 4, "c", b.occurrence_type(c)},
                   {kOutFirst + 5, "p", b.occurrence_type(p)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.sort(projected, {{b.field_in(projected, kOutFirst + 3), false, false}}));
  };
  for (auto* chunks : {static_cast<Chunks*>(nullptr), &t.chunks, &t.single}) {
    StageProgramBuilder b;
    build_average(b);
    auto const run = s.executor.run(b, {{kInput, t.whole}}, chunks);
    if (chunks != nullptr) chunks->next = 1;
    expect_rows("numeric_float8", run, {1, 2, 3, 4, 5, 6, 7, 8},
                {{'f', {"9007199254740992", "9007199254740996", "9007199254740994",
                        "9.2233720368547758e+18", N, "1.6666666666666667",
                        "-9.2233720368547758e+18", "-9007199254740992"}},
                 {'f', {"0.10000000000000001", "-2.5", "1.5e-05", "9999999999.9999847", N,
                        "1.6666666666666667", "-9999999999.9999905",
                        "-1.0000000000000001e-05"}}});
  }
}

// MIN % -1 is 0, and MIN / -1 is out of range.
Rows limit_rows() {
  Rows r;
  r.a = {1, INT_MIN, 1, 5, 1};
  r.b = {1, -1, 1, 0, 1};
  r.c = {1, kI64Min, 1, 5, 1};
  r.d = {1, -1, 1, 0, 1};
  r.p = {1, 1, 1, 1, 1};
  r.q = {1, 0, 1, 1, 1};
  return r;
}

void errors(Suite& s, Context const& context) {
  auto const field_op = [](std::uint32_t l, std::uint32_t r, bool modulo) {
    return [=](StageProgramBuilder& b, std::uint64_t rows) {
      auto const x = b.field_in(rows, l);
      auto const y = b.field_in(rows, r);
      return std::vector{modulo ? mod(b, x, y) : div(b, x, y)};
    };
  };
  // Row 1 raises out of range and row 3 division by zero: the first wins.
  {
    Table t(context, limit_rows());
    s.error("int4_first_out_of_range", t, field_op(kA, kB, false), nullptr,
            "integer out of range");
    s.error("int8_first_out_of_range", t, field_op(kC, kD, false), nullptr,
            "bigint out of range");
    s.error("int4_mod_zero", t, field_op(kA, kB, true), nullptr, "division by zero",
            CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO);
    s.error("int8_mod_zero", t, field_op(kC, kD, true), nullptr, "division by zero",
            CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO);
    s.error("numeric_mod_zero", t,
            [](StageProgramBuilder& b, std::uint64_t r) {
              return std::vector{decimal_mod(b, b.field_in(r, kP), b.field_in(r, kQ))};
            },
            nullptr, "division by zero", CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO);
    // Without the zero row, MIN % -1 is 0.
    auto const nonzero = [](StageProgramBuilder& b, std::uint64_t r) {
      return sb::not_(b, equal(b, b.field_in(r, kB), int_literal(b, sb::int32(false), 0)));
    };
    s.rows("min_mod_minus_one", t,
           [](StageProgramBuilder& b, std::uint64_t r) {
             return std::vector{mod(b, b.field_in(r, kA), b.field_in(r, kB)),
                                mod(b, b.field_in(r, kC), b.field_in(r, kD))};
           },
           nonzero, {0, 1, 2, 4}, {{'i', {"0", "0", "0", "0"}}, {'i', {"0", "0", "0", "0"}}});
  }
  // The same rows with the zero divisor first.
  {
    auto rows = limit_rows();
    std::swap(rows.a[1], rows.a[3]);
    std::swap(rows.b[1], rows.b[3]);
    std::swap(rows.c[1], rows.c[3]);
    std::swap(rows.d[1], rows.d[3]);
    Table t(context, rows);
    s.error("int4_first_zero", t, field_op(kA, kB, false), nullptr, "division by zero",
            CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO);
    s.error("int8_first_zero", t, field_op(kC, kD, false), nullptr, "division by zero",
            CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO);
  }
}

// a % b = 0 guarded by c (b's zero rows have c = 0 or are decided by it).
Rows guard_rows() {
  Rows r;
  r.a = {6, 7, 7, 7, 6, kNull, 7, 6};
  r.b = {3, 3, 0, 3, 3, 3, kNull, 0};
  r.c = {1, 1, 0, kNull, kNull, 1, 0, 0};
  r.d = {0, 0, 0, 0, 0, 0, 0, 0};
  r.p = r.d;
  r.q = r.d;
  return r;
}

std::uint64_t c_nonzero(StageProgramBuilder& b, std::uint64_t r) {
  return sb::not_(b, equal(b, b.field_in(r, kC), int_literal(b, sb::int64(false), 0)));
}
std::uint64_t c_zero(StageProgramBuilder& b, std::uint64_t r) {
  return equal(b, b.field_in(r, kC), int_literal(b, sb::int64(false), 0));
}
std::uint64_t divides(StageProgramBuilder& b, std::uint64_t r) {
  return equal(b, mod(b, b.field_in(r, kA), b.field_in(r, kB)),
               int_literal(b, sb::int32(false), 0));
}

void guards(Suite& s, Context const& context) {
  Table t(context, guard_rows());
  std::vector<std::int64_t> const all{0, 1, 2, 3, 4, 5, 6, 7};
  // c <> 0 AND a % b = 0; c = 0 OR a % b = 0.
  s.rows("guarded_and_or", t,
         [](StageProgramBuilder& b, std::uint64_t r) {
           return std::vector{sb::and_(b, c_nonzero(b, r), divides(b, r)),
                              sb::or_(b, c_zero(b, r), divides(b, r))};
         },
         nullptr, all,
         {{'b', {"t", "f", "f", "f", N, N, "f", "f"}},
          {'b', {"t", "f", "t", N, "t", N, "t", "t"}}});
  s.rows("guarded_filter", t, [](StageProgramBuilder&, std::uint64_t) {
           return std::vector<std::uint64_t>{};
         },
         [](StageProgramBuilder& b, std::uint64_t r) {
           return sb::and_(b, c_nonzero(b, r), divides(b, r));
         },
         {0}, {});
  // A nested guard: c <> 0 AND (b <> 0 AND a % b = 0).
  s.rows("guarded_nested", t,
         [](StageProgramBuilder& b, std::uint64_t r) {
           auto const b_nonzero =
               sb::not_(b, equal(b, b.field_in(r, kB), int_literal(b, sb::int32(false), 0)));
           return std::vector{
               sb::and_(b, c_nonzero(b, r), sb::and_(b, b_nonzero, divides(b, r)))};
         },
         nullptr, all, {{'b', {"t", "f", "f", "f", N, N, "f", "f"}}});
  // Boolean-value NULL cannot determine a connective with an error.
  auto rows = guard_rows();
  rows.c[2] = kNull;
  Table null_guard(context, rows);
  // Filtering NULL settles rejection, including inside a nested AND chain.
  auto const filter_only = [](StageProgramBuilder&, std::uint64_t) {
    return std::vector<std::uint64_t>{};
  };
  s.rows("qual_null_left", null_guard, filter_only,
         [](StageProgramBuilder& b, std::uint64_t r) {
           return sb::and_(b, c_nonzero(b, r), divides(b, r));
         },
         {0}, {});
  s.rows("qual_nested_null_left", null_guard, filter_only,
         [](StageProgramBuilder& b, std::uint64_t r) {
           auto const a_known = sb::not_(b, sb::is_null(b, b.field_in(r, kA)));
           return sb::and_(b, sb::and_(b, c_nonzero(b, r), divides(b, r)), a_known);
         },
         {0}, {});
  s.error("and_null_left_raises", null_guard,
          [](StageProgramBuilder& b, std::uint64_t r) {
            return std::vector{sb::and_(b, c_nonzero(b, r), divides(b, r))};
          },
          nullptr, "division by zero", CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO);
  s.error("or_false_left_raises", t,
          [](StageProgramBuilder& b, std::uint64_t r) {
            return std::vector{sb::or_(b, c_nonzero(b, r), divides(b, r))};
          },
          nullptr, "division by zero", CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO);
  // Input model: c = 0 on both zero-divisor rows, so FALSE absorbs the error.
  s.rows("guard_after_absorbs", t,
          [](StageProgramBuilder& b, std::uint64_t r) {
            return std::vector{sb::and_(b, divides(b, r), c_nonzero(b, r))};
          },
          nullptr, all, {{'b', {"t", "f", "f", "f", N, N, "f", "f"}}});
}

// SELECT b FROM xa [WHERE ord < limit] GROUP BY b ORDER BY b.
void keys_only(Suite& s, Context const& context) {
  Table t(context, guard_rows());
  for (std::int64_t const limit : {std::int64_t{100}, std::int64_t{-1}}) {
    auto const build_group = [limit](StageProgramBuilder& b) {
      auto rows = read(b);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      rows = b.filter(rows, sb::compare(b, "core:less_than", "int64",
                                        {b.field_in(rows, kOrd),
                                         int_literal(b, sb::int64(false), limit)}));
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
      auto const grouped =
          b.aggregate(rows, {b.field_in(rows, kB)}, {}, {{kOutFirst, "b", sb::int32(true)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      b.result(b.sort(grouped, {{b.field_in(grouped, kOutFirst), false, false}}));
    };
    auto const name = std::string{limit < 0 ? "keys_only_empty" : "keys_only"};
    for (auto* chunks : {static_cast<Chunks*>(nullptr), &t.chunks, &t.single}) {
      StageProgramBuilder b;
      build_group(b);
      auto const run = s.executor.run(b, {{kInput, t.whole}}, chunks);
      if (chunks != nullptr) chunks->next = 1;
      ++g_checks;
      CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] status %d (%s)", name.c_str(), run.status,
            run.message.c_str());
      auto const& result = *run.result;
      if (limit < 0) {
        CHECK(result.rows == 0, "[%s] rows %llu", name.c_str(),
              static_cast<unsigned long long>(result.rows));
        continue;
      }
      // Keys 0, 3 and one NULL group (ascending, NULLS LAST).
      std::vector<std::string> const want{"0", "3", "\x1e"};
      CHECK(result.rows == want.size(), "[%s] rows %llu", name.c_str(),
            static_cast<unsigned long long>(result.rows));
      for (std::size_t row = 0; row < want.size(); ++row) {
        CHECK(native_cell(result.columns[0], row, 'i') == want[row], "[%s] row %zu",
              name.c_str(), row);
      }
    }
  }
}

}

int main() {
  cuda_check(cuInit(0));
  Context context;
  {
    Executor executor{context};
    Suite suite{executor};
    values(suite, context);
    numeric_float8(suite, context);
    errors(suite, context);
    guards(suite, context);
    keys_only(suite, context);
  }
  std::printf("exact arithmetic stage programs (PostgreSQL values): %d checks PASS\n", g_checks);
  return 0;
}
