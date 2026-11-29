// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Exact numeric stage programs whose values need more than 38 digits (the
// wide tier, up to 154), on the GPU through the public C ABI, against
// PostgreSQL 17 values written out below.
#include "live_stage_exact_support.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace {

// numeric(15,5) p: 9999999999.99999, -7.5, 1, NULL, 0, 2.5, -0.00001,
// 123.45678; q: 0.00001, 2, 3, 7, -0.00003, 0.4, 9999999999.99999,
// -123.45678.
Rows value_rows() {
  Rows r;
  r.a = {0, 0, 0, 0, 0, 0, 0, 0};
  r.b = r.a;
  r.c = {kI64Max - 1, -5, 3037000499, 100, -kI64Max, 0, 12, 1};
  r.d = {0, 0, 0, 0, 0, 0, 0, 0};
  r.p = {999999999999999, -750000, 100000, kNull, 0, 250000, -1, 12345678};
  r.q = {1, 200000, 300000, 700000, -3, 40000, 999999999999999, -12345678};
  return r;
}

std::uint64_t cube(StageProgramBuilder& b, std::uint64_t x) { return mul(b, mul(b, x, x), x); }

void arithmetic(Suite& s, Context const& context) {
  Table t(context, value_rows());
  std::vector<std::int64_t> const all{0, 1, 2, 3, 4, 5, 6, 7};
  // p*p*p, p*q*p*q, (p*p*p) + q, (p*p*p*p) / q.
  s.rows("wide_arithmetic", t,
         [](StageProgramBuilder& b, std::uint64_t r) {
           auto const p = b.field_in(r, kP);
           auto const q = b.field_in(r, kQ);
           return std::vector{cube(b, p), mul(b, mul(b, mul(b, p, q), p), q),
                              add(b, cube(b, p), q), quo(b, mul(b, cube(b, p), p), q)};
         },
         nullptr, all,
         {{'n', {"999999999999997000000000000002.999999999999999", "-421.875000000000000",
                 "1.000000000000000", N, "0.000000000000000", "15.625000000000000",
                 "-0.000000000000001", "1881675.960266558605752"}},
          {'n', {"9999999999.99998000000000000001", "225.00000000000000000000",
                 "9.00000000000000000000", N, "0.00000000000000000000", "1.00000000000000000000",
                 "9999999999.99998000000000000001", "232305655.05791726714743139856"}},
          {'n', {"999999999999997000000000000003.000009999999999", "-419.875000000000000",
                 "4.000000000000000", N, "-0.000030000000000", "16.025000000000000",
                 "9999999999.999989999999999", "1881552.503486558605752"}},
          {'n', {"999999999999996000000000000005999999999999996.00000000000000100000",
                 "1582.03125000000000000000", "0.33333333333333333333", N,
                 "0.00000000000000000000", "97.65625000000000000000",
                 "0.000000000000000000000000000001000000000000001000",
                 "-1881675.96026655860575200000"}}});
  // (p*p*p) % (q*q), (p*p*p*p) - (q*q*q*q), float8(p*p*p*p),
  // (p*p*p) < (q*q*q*q), (p*p*p*p) = ((p*p)*(p*p)), and int8 c*c < p
  // (Decimal(38,0) against numeric(15,5): a common scale of 43 digits).
  s.rows("wide_mod_compare", t,
         [](StageProgramBuilder& b, std::uint64_t r) {
           auto const p = b.field_in(r, kP);
           auto const q = b.field_in(r, kQ);
           auto const p4 = mul(b, cube(b, p), p);
           auto const q4 = mul(b, cube(b, q), q);
           auto const c = to_decimal(b, b.field_in(r, kC));
           return std::vector{rem(b, cube(b, p), mul(b, q, q)), sub(b, p4, q4),
                              sb::to_float64(b, p4),
                              numeric_compare(b, "core:less_than", cube(b, p), q4),
                              numeric_compare(b, "core:equal", p4,
                                              mul(b, mul(b, p, p), mul(b, p, p))),
                              sb::compare(b, "core:less_than", "decimal", {mul(b, c, c), p})};
         },
         nullptr, all,
         {{'n', {"0.000000000099999", "-1.875000000000000", "1.000000000000000", N,
                 "0.000000000000000", "0.105000000000000", "-0.000000000000001",
                 "6962.047326445405752"}},
          {'n', {"9999999999999960000000000000059999999999.99996000000000000000",
                 "3148.06250000000000000000", "-80.00000000000000000000", N,
                 "-0.00000000000000000081", "39.03690000000000000000",
                 "-9999999999999960000000000000059999999999.99996000000000000000",
                 "0.00000000000000000000"}},
          {'f', {"9.99999999999996e+39", "3164.0625", "1", N, "0", "39.0625", "1e-20",
                 "232305655.05791727"}},
          {'b', {"f", "t", "t", N, "t", "f", "t", "t"}},
          {'b', {"t", "t", "t", N, "t", "t", "t", "t"}},
          {'b', {"f", "f", "f", N, "f", "t", "f", "t"}}});
}

// SELECT ord, <value> FROM xa ORDER BY <value> [DESC NULLS FIRST], ord.
void expect_order(Suite& s, Table& t, std::string const& name,
                  std::function<std::uint64_t(StageProgramBuilder&, std::uint64_t)> const& value,
                  bool descending, bool ord_descending, std::vector<std::int64_t> const& ords,
                  std::vector<char const*> const& cells) {
  for (auto* chunks : {static_cast<Chunks*>(nullptr), &t.chunks, &t.single}) {
    StageProgramBuilder b;
    auto const rows = read(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const projected = b.project(
        rows, {b.field_in(rows, kOrd), value(b, rows)},
        {{kOutFirst, "ord", sb::int64(false)}, {kOutFirst + 1, "v", sb::numeric(true)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.sort(projected, {{b.field_in(projected, kOutFirst + 1), descending, descending},
                                {b.field_in(projected, kOutFirst), ord_descending, false}}));
    auto const run = s.executor.run(b, {{kInput, t.whole}}, chunks);
    if (chunks != nullptr) chunks->next = 1;
    expect_rows(name, run, ords, {{'n', cells}});
  }
}

// ORDER BY p*p*p*p*q: narrow and wide values in one key.
void mixed_order(Suite& s, Context const& context) {
  Table t(context, value_rows());
  auto const value = [](StageProgramBuilder& b, std::uint64_t r) {
    auto const p = b.field_in(r, kP);
    return mul(b, mul(b, cube(b, p), p), b.field_in(r, kQ));
  };
  std::vector<char const*> const cells{
      "-28679708149.2411793084216657371142368", "0.0000000000000000000000000",
      "0.0000000000999999999999999", "3.0000000000000000000000000",
      "15.6250000000000000000000000", "6328.1250000000000000000000000",
      "99999999999999600000000000000599999.9999999996000000000000001", N};
  expect_order(s, t, "wide_order", value, false, false, {7, 4, 6, 2, 5, 1, 0, 3}, cells);
  expect_order(s, t, "wide_order_desc", value, true, false, {3, 0, 1, 5, 2, 6, 4, 7},
               {N, cells[6], cells[5], cells[4], cells[3], cells[2], cells[1], cells[0]});
}

// ORDER BY (p*p*p) + q*q*q: 45-digit values equal in their leading 38 digits
// differ in the order key's third column (positive and negative).
void tail_order(Suite& s, Context const& context) {
  Rows r;
  r.a = {0, 0, 0, 0, 0, 0, 0, 0};
  r.b = r.a;
  r.c = {0, 0, 0, 0, 0, 0, 0, 0};
  r.d = r.c;
  r.p = {999999999999999, 999999999999999, -999999999999999, -999999999999999,
         999999999999999, kNull, -999999999999999, 1};
  r.q = {2, 1, 1, 2, 0, 100000, -1, 0};
  Table t(context, r);
  auto const value = [](StageProgramBuilder& b, std::uint64_t rows) {
    return add(b, cube(b, b.field_in(rows, kP)), cube(b, b.field_in(rows, kQ)));
  };
  char const* const v6 = "-999999999999997000000000000003.000000000000000";
  char const* const v2 = "-999999999999997000000000000002.999999999999998";
  char const* const v3 = "-999999999999997000000000000002.999999999999991";
  char const* const v7 = "0.000000000000001";
  char const* const v4 = "999999999999997000000000000002.999999999999999";
  char const* const v1 = "999999999999997000000000000003.000000000000000";
  char const* const v0 = "999999999999997000000000000003.000000000000007";
  expect_order(s, t, "tail_order", value, false, false, {6, 2, 3, 7, 4, 1, 0, 5},
               {v6, v2, v3, v7, v4, v1, v0, N});
  expect_order(s, t, "tail_order_desc", value, true, true, {5, 0, 1, 4, 7, 3, 2, 6},
               {N, v0, v1, v4, v7, v3, v2, v6});
}

void capacity(Suite& s, Context const& context) {
  Table t(context, value_rows());
  auto const power = [](StageProgramBuilder& b, std::uint64_t p, int exponent) {
    auto value = p;
    for (int i = 1; i < exponent; ++i) value = mul(b, value, p);
    return value;
  };
  // p^11: PostgreSQL answers row 0 with 165 digits; the wide tier holds 154.
  s.error("wide_capacity", t,
          [power](StageProgramBuilder& b, std::uint64_t r) {
            return std::vector{power(b, b.field_in(r, kP), 11)};
          },
          nullptr, "numeric value needs more than 154 digits", CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED);
  // p^10 / (q^3 * (q - 2)): row 0's quotient needs 165 digits (PostgreSQL
  // answers), row 1 divides by zero (PostgreSQL raises). Either failure is
  // required; single-row chunks reach the capacity failure in row 0.
  Items const both = [power](StageProgramBuilder& b, std::uint64_t r) {
    auto const q = b.field_in(r, kQ);
    auto const divisor = mul(b, power(b, q, 3), sub(b, q, decimal_literal(b, 2, 0, 2)));
    return std::vector{quo(b, power(b, b.field_in(r, kP), 10), divisor)};
  };
  auto const resident = s.run(t, both, nullptr, nullptr);
  auto const streamed = s.run(t, both, nullptr, &t.chunks);
  for (auto const* result : {&resident, &streamed}) {
    auto const capacity = result->status == CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED;
    expect_status(capacity ? CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED : CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO,
                  *result, "both_classes");
    expect_names("both_classes", *result, capacity ? "154 digits" : "division by zero");
  }
  auto const chunk1 = s.run(t, both, nullptr, &t.single);
  expect_status(CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED, chunk1, "both_classes_chunk1");
  expect_names("both_classes_chunk1", chunk1, "154 digits");
}

}

int main() {
  cuda_check(cuInit(0));
  Context context;
  {
    Executor executor{context};
    Suite suite{executor};
    arithmetic(suite, context);
    mixed_order(suite, context);
    tail_order(suite, context);
    capacity(suite, context);
  }
  std::printf("wide exact numeric stage programs (PostgreSQL values): %d checks PASS\n",
              g_checks);
  return 0;
}
