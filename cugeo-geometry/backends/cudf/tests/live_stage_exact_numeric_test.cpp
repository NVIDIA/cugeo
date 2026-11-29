// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Exact integer and numeric `+ - * /` stage programs on the GPU, through the
// public C ABI, against PostgreSQL 17 values written out below (int4pl,
// int8mul, numeric_add/sub/mul/div/mod, numeric_float8 and comparisons).
#include "live_stage_exact_support.hpp"
#include "live_stage_sections.hpp"

#include <climits>
#include <cstdint>
#include <string>
#include <vector>

namespace {

Rows value_rows() {
  Rows r;
  r.a = {2147483646, -7, 46340, kNull, 0, 1, -2147483647, 3};
  r.b = {1, 2, 46340, 5, -2147483647, -1, -1, 3};
  r.c = {kI64Max - 1, -5, 3037000499, 100, -kI64Max, 0, 12, 1};
  r.d = {1, 3, 3037000499, kNull, -1, 7, -12, 1};
  r.p = {999999999999999, -750000, 100000, kNull, 0, 250000, -1, 12345678};
  r.q = {1, 200000, 300000, 700000, -3, 40000, 999999999999999, -12345678};
  return r;
}

void numeric_text_nonnull(Suite& s, Context const& context) {
  auto const original = value_rows();
  auto const present = [](auto const& source) {
    auto rows = source;
    rows.erase(rows.begin() + 3);
    return rows;
  };
  Rows rows;
  rows.a = present(original.a);
  rows.b = present(original.b);
  rows.c = present(original.c);
  rows.d = present(original.d);
  rows.p = present(original.p);
  rows.q = present(original.q);
  Table t(context, rows);
  s.rows("numeric_text_nonnull", t,
         [](StageProgramBuilder& b, std::uint64_t r) {
           return std::vector{quo(b, b.field_in(r, kP), b.field_in(r, kQ))};
         },
         nullptr, {0, 1, 2, 3, 4, 5, 6},
         {{'n', {"999999999999999.00000", "-3.7500000000000000",
                 "0.33333333333333333333", "0.000000000000", "6.2500000000000000",
                 "-0.00000000000000100000000000000100", "-1.00000000000000000000"}}});
}

void values(Suite& s, Context const& context) {
  Table t(context, value_rows());
  std::vector<std::int64_t> const all{0, 1, 2, 3, 4, 5, 6, 7};
  s.rows("int4", t,
         [](StageProgramBuilder& b, std::uint64_t r) {
           auto const a = b.field_in(r, kA);
           auto const d = b.field_in(r, kB);
           return std::vector{add(b, a, d), sub(b, a, d), mul(b, a, d)};
         },
         nullptr, all,
         {{'i', {"2147483647", "-5", "92680", N, "-2147483647", "0", "-2147483648", "6"}},
          {'i', {"2147483645", "-9", "0", N, "2147483647", "2", "-2147483646", "0"}},
          {'i', {"2147483646", "-14", "2147395600", N, "0", "-1", "2147483647", "9"}}});
  s.rows("int8", t,
         [](StageProgramBuilder& b, std::uint64_t r) {
           auto const c = b.field_in(r, kC);
           auto const d = b.field_in(r, kD);
           return std::vector{add(b, c, d), sub(b, c, d), mul(b, c, d)};
         },
         nullptr, all,
         {{'i', {"9223372036854775807", "-2", "6074000998", N, "-9223372036854775808", "7",
                 "0", "2"}},
          {'i', {"9223372036854775805", "-8", "0", N, "-9223372036854775806", "-7", "24",
                 "0"}},
          {'i', {"9223372036854775806", "-15", "9223372030926249001", N,
                 "9223372036854775807", "0", "-144", "1"}}});
  // numeric(15,5) +, - (numeric(16,5)), * (numeric(30,10)) and * int4.
  s.rows("decimal", t,
         [](StageProgramBuilder& b, std::uint64_t r) {
           auto const p = b.field_in(r, kP);
           auto const q = b.field_in(r, kQ);
           return std::vector{add(b, p, q), sub(b, p, q), mul(b, p, q),
                              mul(b, p, to_decimal(b, b.field_in(r, kA)))};
         },
         nullptr, all,
         {{'d', {"10000000000.00000", "-5.50000", "4.00000", N, "-0.00003", "2.90000",
                 "9999999999.99998", "0.00000"}},
          {'d', {"9999999999.99998", "-9.50000", "-2.00000", N, "0.00003", "2.10000",
                 "-10000000000.00000", "246.91356"}},
          {'n', {"99999.9999999999", "-15.0000000000", "3.0000000000", N, "0.0000000000",
                 "1.0000000000", "-99999.9999999999", "-15241.5765279684"}},
          {'n', {"21474836459999978525.16354", "52.50000", "46340.00000", N, "0.00000",
                 "2.50000", "21474.83647", "370.37034"}}});
  // numeric / numeric, int8::numeric / int8::numeric, numeric / int4 and
  // int4::numeric / int4::numeric at select_div_scale.
  s.rows("divide", t,
         [](StageProgramBuilder& b, std::uint64_t r) {
           auto const p = b.field_in(r, kP);
           auto const a = to_decimal(b, b.field_in(r, kA));
           auto const d = to_decimal(b, b.field_in(r, kB));
           return std::vector{quo(b, p, b.field_in(r, kQ)),
                              quo(b, to_decimal(b, b.field_in(r, kC)),
                                  to_decimal(b, b.field_in(r, kD))),
                              quo(b, p, d), quo(b, a, d)};
         },
         nullptr, all,
         {{'n', {"999999999999999.00000", "-3.7500000000000000", "0.33333333333333333333", N,
                 "0.000000000000", "6.2500000000000000", "-0.00000000000000100000000000000100",
                 "-1.00000000000000000000"}},
          {'n', {"9223372036854775806", "-1.6666666666666667", "1.00000000000000000000", N,
                 "9223372036854775807", "0.00000000000000000000", "-1.00000000000000000000",
                 "1.00000000000000000000"}},
          {'n', {"9999999999.99999000", "-3.7500000000000000", "0.000021579628830384117393", N,
                 "0.0000000000000000000000000000", "-2.5000000000000000", "0.000010000000000000000000",
                 "41.1522600000000000"}},
          {'n', {"2147483646.00000000", "-3.5000000000000000", "1.00000000000000000000", N,
                 "0.0000000000000000000000000000", "-1.00000000000000000000", "2147483647.00000000",
                 "1.00000000000000000000"}}});
  // A NUMERIC operand (per-row display scales) of +, *, % and /.
  s.rows("numeric_operands", t,
         [](StageProgramBuilder& b, std::uint64_t r) {
           auto const p = b.field_in(r, kP);
           auto const q = b.field_in(r, kQ);
           auto const ratio = quo(b, p, q);
           return std::vector{add(b, ratio, p), mul(b, ratio, q), rem(b, ratio, q),
                              quo(b, ratio, q)};
         },
         nullptr, all,
         {{'n', {"1000009999999998.99999", "-11.2500000000000000", "1.33333333333333333333", N,
                 "0.000000000000", "8.7500000000000000", "-0.00001000000000100000000000000100",
                 "122.45678000000000000000"}},
          {'n', {"9999999999.9999900000", "-7.500000000000000000000",
                 "0.9999999999999999999900000", N, "0.00000000000000000",
                 "2.500000000000000000000", "-0.0000099999999999999999999999999999900",
                 "123.4567800000000000000000000"}},
          {'n', {"0.00000", "-1.7500000000000000", "0.33333333333333333333", N, "0.000000000000",
                 "0.2500000000000000", "-0.00000000000000100000000000000100",
                 "-1.00000000000000000000"}},
          {'n', {"99999999999999900000.00000", "-1.8750000000000000", "0.11111111111111111111", N,
                 "0.000000000000", "15.6250000000000000",
                 "-0.00000000000000000000000010000000000000020000",
                 "0.00810000066420005446"}}});
  // float8 of NUMERIC values (one beyond scale 38), and comparisons of
  // NUMERIC values at other scales.
  s.rows("numeric_float8_compare", t,
         [](StageProgramBuilder& b, std::uint64_t r) {
           auto const p = b.field_in(r, kP);
           auto const q = b.field_in(r, kQ);
           auto const ratio = quo(b, p, q);
           return std::vector{sb::to_float64(b, quo(b, ratio, q)), sb::to_float64(b, ratio),
                              numeric_compare(b, "core:less_than", ratio, p),
                              numeric_compare(b, "core:equal", ratio,
                                              mul(b, ratio, decimal_literal(b, 2, 1, 10)))};
         },
         nullptr, all,
         {{'f', {"9.99999999999999e+19", "-1.875", "0.1111111111111111", N, "0", "15.625",
                 "-1.000000000000002e-25", "0.008100000664200054"}},
          {'f', {"999999999999999", "-3.75", "0.3333333333333333", N, "0", "6.25",
                 "-1.000000000000001e-15", "-1"}},
          {'b', {"f", "f", "t", N, "f", "f", "f", "t"}},
          {'b', {"t", "t", "t", N, "t", "t", "t", "t"}}});
}

// SELECT ord, p / q FROM xa ORDER BY p / q, ord: values of per-row scales.
void numeric_order(Suite& s, Context const& context) {
  Table t(context, value_rows());
  auto const build_order = [](StageProgramBuilder& b) {
    auto const rows = read(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const ratio = quo(b, b.field_in(rows, kP), b.field_in(rows, kQ));
    auto const projected =
        b.project(rows, {b.field_in(rows, kOrd), ratio},
                  {{kOutFirst, "ord", sb::int64(false)}, {kOutFirst + 1, "r", sb::numeric(true)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.sort(projected, {{b.field_in(projected, kOutFirst + 1), false, false},
                                {b.field_in(projected, kOutFirst), false, false}}));
  };
  for (auto* chunks : {static_cast<Chunks*>(nullptr), &t.chunks, &t.single}) {
    StageProgramBuilder b;
    build_order(b);
    auto const run = s.executor.run(b, {{kInput, t.whole}}, chunks);
    if (chunks != nullptr) chunks->next = 1;
    expect_rows("numeric_order", run, {1, 7, 6, 4, 2, 5, 0, 3},
                {{'n', {"-3.7500000000000000", "-1.00000000000000000000",
                        "-0.00000000000000100000000000000100", "0.000000000000",
                        "0.33333333333333333333", "6.2500000000000000",
                        "999999999999999.00000", N}}});
  }
}

// ORDER BY p / q DESC NULLS FIRST, ord and ASC NULLS LAST, ord DESC, over
// equal values at different display scales (1.5 / 1 prints at scale 20,
// 3 / 2 and 0.00003 / 0.00002 at scale 16): they tie, so ord decides.
void numeric_order_ties(Suite& s, Context const& context) {
  Rows r;
  r.a = {0, 0, 0, 0, 0, 0};
  r.b = r.a;
  r.c = {0, 0, 0, 0, 0, 0};
  r.d = r.c;
  r.p = {150000, 300000, kNull, 50000, -300000, 3};
  r.q = {100000, 200000, 100000, 100000, 200000, 2};
  Table t(context, r);
  auto const build_order = [](StageProgramBuilder& b, bool descending) {
    auto const rows = read(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const ratio = quo(b, b.field_in(rows, kP), b.field_in(rows, kQ));
    auto const projected =
        b.project(rows, {b.field_in(rows, kOrd), ratio},
                  {{kOutFirst, "ord", sb::int64(false)}, {kOutFirst + 1, "r", sb::numeric(true)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.sort(projected, {{b.field_in(projected, kOutFirst + 1), descending, descending},
                                {b.field_in(projected, kOutFirst), !descending, false}}));
  };
  auto const one_five = "1.50000000000000000000";
  auto const one_five_16 = "1.5000000000000000";
  for (auto* chunks : {static_cast<Chunks*>(nullptr), &t.chunks, &t.single}) {
    for (auto const descending : {true, false}) {
      StageProgramBuilder b;
      build_order(b, descending);
      auto const run = s.executor.run(b, {{kInput, t.whole}}, chunks);
      if (chunks != nullptr) chunks->next = 1;
      if (descending) {
        expect_rows("numeric_order_desc_nulls_first", run, {2, 0, 1, 5, 3, 4},
                    {{'n', {N, one_five, one_five_16, one_five_16, "0.50000000000000000000",
                            "-1.5000000000000000"}}});
      } else {
        expect_rows("numeric_order_ties_ord_desc", run, {4, 3, 5, 1, 0, 2},
                    {{'n', {"-1.5000000000000000", "0.50000000000000000000", one_five_16,
                            one_five_16, one_five, N}}});
      }
    }
  }
}

// Row 1 raises; row 3 divides by zero.
Rows error_rows() {
  Rows r;
  r.a = {1, INT_MAX, 1, 5, 1};
  r.b = {1, 1, 1, 0, 1};
  r.c = {1, kI64Max, 1, 5, 1};
  r.d = {1, -1, 1, 0, 1};
  r.p = {100000, 999999999999999, 100000, 100000, 100000};
  r.q = {100000, 1, 100000, 0, 100000};
  return r;
}

void errors(Suite& s, Context const& context) {
  Table t(context, error_rows());
  auto const item = [](std::function<std::uint64_t(StageProgramBuilder&, std::uint64_t)> f) {
    return [f](StageProgramBuilder& b, std::uint64_t r) { return std::vector{f(b, r)}; };
  };
  s.error("int4_add", t,
          item([](auto& b, auto r) { return add(b, b.field_in(r, kA), b.field_in(r, kB)); }),
          nullptr, "integer out of range");
  s.error("int4_mul", t,
          item([](auto& b, auto r) {
            return mul(b, b.field_in(r, kA), int_literal(b, sb::int32(false), 2));
          }),
          nullptr, "integer out of range");
  s.error("int8_sub", t,
          item([](auto& b, auto r) { return sub(b, b.field_in(r, kC), b.field_in(r, kD)); }),
          nullptr, "bigint out of range");
  s.error("int8_mul", t,
          item([](auto& b, auto r) { return mul(b, b.field_in(r, kC), b.field_in(r, kC)); }),
          nullptr, "bigint out of range");
  s.error("numeric_divide_zero", t,
          item([](auto& b, auto r) { return quo(b, b.field_in(r, kP), b.field_in(r, kQ)); }),
          nullptr, "division by zero", CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO);
}

// Guards: q <> 0 AND p / q < 1e10 and a < 100 AND a + b > 0 skip the raising
// rows, as a projection and as a WHERE qual.
void guards(Suite& s, Context const& context) {
  Table t(context, error_rows());
  auto const zero = [](StageProgramBuilder& b) { return decimal_literal(b, 1, 0, 0); };
  auto const ratio_guard = [zero](StageProgramBuilder& b, std::uint64_t r) {
    auto const q = b.field_in(r, kQ);
    auto const nonzero = sb::not_(b, sb::compare(b, "core:equal", "decimal", {q, zero(b)}));
    auto const small = numeric_compare(b, "core:less_than", quo(b, b.field_in(r, kP), q),
                                       decimal_literal(b, 11, 0, 10000000000));
    return sb::and_(b, nonzero, small);
  };
  auto const sum_guard = [](StageProgramBuilder& b, std::uint64_t r) {
    auto const a = b.field_in(r, kA);
    auto const low = sb::compare(b, "core:less_than", "int32",
                                 {a, int_literal(b, sb::int32(false), 100)});
    auto const positive =
        sb::compare(b, "core:less_than", "int32",
                    {int_literal(b, sb::int32(false), 0), add(b, a, b.field_in(r, kB))});
    return sb::and_(b, low, positive);
  };
  s.rows("guarded_divide", t,
         [ratio_guard, sum_guard](StageProgramBuilder& b, std::uint64_t r) {
           return std::vector{ratio_guard(b, r), sum_guard(b, r)};
         },
         nullptr, {0, 1, 2, 3, 4},
         {{'b', {"t", "f", "t", "f", "t"}}, {'b', {"t", "f", "t", "t", "t"}}});
  s.rows("guarded_qual", t, [](StageProgramBuilder&, std::uint64_t) {
           return std::vector<std::uint64_t>{};
         },
         [ratio_guard, sum_guard](StageProgramBuilder& b, std::uint64_t r) {
           return sb::and_(b, sum_guard(b, r), ratio_guard(b, r));
         },
         {0, 2, 4}, {});
}

}

int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  {
    Executor executor{context};
    Suite suite{executor};
    sections("numeric_text_nonnull", [&] { numeric_text_nonnull(suite, context); });
    sections("main", [&] {
      values(suite, context);
      numeric_order(suite, context);
      numeric_order_ties(suite, context);
      errors(suite, context);
      guards(suite, context);
    });
  }
  sections.finish();
  std::printf("exact numeric stage programs (PostgreSQL values): %d checks PASS\n", g_checks);
  return 0;
}
