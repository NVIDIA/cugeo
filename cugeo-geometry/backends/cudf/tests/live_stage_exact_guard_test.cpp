// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Lazy evaluation of raising calls on the GPU, through the public C ABI,
// against PostgreSQL 17 answers: a searched CASE evaluates only the arm each
// row selects, and an AND / OR skips its right operand once the left decides
// the result, both inside Float64 programs and as their leaves.
#include "live_stage_exact_support.hpp"

#include <bit>
#include <climits>
#include <cstdint>
#include <vector>

namespace {

std::uint64_t f64(StageProgramBuilder& b, double value) {
  return b.literal(sb::float64(false), true, std::bit_cast<std::uint64_t>(value));
}
std::uint64_t float8(StageProgramBuilder& b, std::uint64_t value) {
  return sb::to_float64(b, value);
}
std::uint64_t fadd(StageProgramBuilder& b, std::uint64_t l, std::uint64_t r) {
  return b.call("core:add", "float64", {l, r}, sb::float64(sb::any_nullable(b, {l, r})));
}
// float8div over a divisor not proven nonzero: raises division by zero.
std::uint64_t checked_divide(StageProgramBuilder& b, std::uint64_t l, std::uint64_t r) {
  return b.call("core:divide", "float64_checked", {l, r},
                sb::float64(sb::any_nullable(b, {l, r})));
}
std::uint64_t case_when(StageProgramBuilder& b, std::uint64_t c, std::uint64_t t,
                        std::uint64_t e) {
  return b.call("core:case_when", "searched_float64", {c, t, e},
                sb::float64(sb::any_nullable(b, {t, e})));
}
// `x < y` over int4, int8 or float8 operands.
std::uint64_t less(StageProgramBuilder& b, std::uint64_t x, std::uint64_t y) {
  auto const logical = b.occurrence_type(x).logical;
  return sb::compare(b, "core:less_than",
                     logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32   ? "int32"
                     : logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 ? "int64"
                                                   : "float64",
                     {x, y});
}
std::uint64_t i4(StageProgramBuilder& b, std::int32_t value) {
  return int_literal(b, sb::int32(false), value);
}
std::uint64_t i8(StageProgramBuilder& b, std::int64_t value) {
  return int_literal(b, sb::int64(false), value);
}

// Row 1 overflows int4 `a + b` and int8 `c + c`; row 2 divides by zero;
// row 3 is NULL throughout.
Rows guard_rows() {
  Rows r;
  r.a = {1, INT_MAX, 7, kNull, -6};
  r.b = {1, 1, 0, kNull, 3};
  r.c = {1, kI64Max, 7, kNull, -6};
  r.d = {1, -1, 0, kNull, 3};
  r.p = {100000, 999999999999999, 700000, kNull, -650000};
  r.q = {100000, 100000, 0, kNull, 50000};
  return r;
}

using Item = std::uint64_t (*)(StageProgramBuilder&, std::uint64_t);

Items one(Item item) {
  return [item](StageProgramBuilder& b, std::uint64_t r) { return std::vector{item(b, r)}; };
}

void case_arms(Suite& s, Context const& context) {
  Table t(context, guard_rows());
  std::vector<std::int64_t> const all{0, 1, 2, 3, 4};
  // CASE WHEN q <> 0 THEN CAST(p / q AS float8) ELSE -1 END
  s.rows("case_then_divide", t, one([](StageProgramBuilder& b, std::uint64_t r) {
           auto const q = b.field_in(r, kQ);
           auto const nonzero =
               sb::not_(b, sb::compare(b, "core:equal", "decimal", {q, decimal_literal(b, 1, 0, 0)}));
           return case_when(b, nonzero, float8(b, quo(b, b.field_in(r, kP), q)), f64(b, -1.0));
         }),
         nullptr, all, {{'f', {"1", "9999999999.99999", "-1", "-1", "-13"}}});
  // CASE WHEN a < 100 THEN CAST(a + b AS float8) ELSE 0 END
  s.rows("case_then_int4_add", t, one([](StageProgramBuilder& b, std::uint64_t r) {
           auto const a = b.field_in(r, kA);
           return case_when(b, less(b, a, i4(b, 100)), float8(b, add(b, a, b.field_in(r, kB))),
                            f64(b, 0.0));
         }),
         nullptr, all, {{'f', {"2", "0", "7", "0", "-3"}}});
  // CASE WHEN c > 100 THEN 0 ELSE CAST(c + c AS float8) END: the raising
  // row selects THEN; the NULL condition selects ELSE (NULL + NULL).
  s.rows("case_else_int8_add", t, one([](StageProgramBuilder& b, std::uint64_t r) {
           auto const c = b.field_in(r, kC);
           return case_when(b, less(b, i8(b, 100), c), f64(b, 0.0), float8(b, add(b, c, c)));
         }),
         nullptr, all, {{'f', {"2", "0", "14", N, "-12"}}});
  // 0.5 + CASE WHEN d > 0 THEN CASE WHEN c < 100 THEN CAST(c * d AS float8)
  // ELSE 1 END ELSE CASE WHEN d = 0 THEN -100 ELSE CAST(c % d AS float8) END
  // END: nested CASEs inside Float64 arithmetic; row 2's c % 0 is never
  // evaluated.
  s.rows("case_nested", t, one([](StageProgramBuilder& b, std::uint64_t r) {
           auto const c = b.field_in(r, kC);
           auto const d = b.field_in(r, kD);
           auto const positive = less(b, i8(b, 0), d);
           auto const small = case_when(b, less(b, c, i8(b, 100)), float8(b, mul(b, c, d)),
                                        f64(b, 1.0));
           auto const zero = sb::compare(b, "core:equal", "int64", {d, i8(b, 0)});
           auto const rest = case_when(b, zero, f64(b, -100.0), float8(b, rem(b, c, d)));
           return fadd(b, f64(b, 0.5), case_when(b, positive, small, rest));
         }),
         nullptr, all, {{'f', {"1.5", "0.5", "-99.5", N, "-17.5"}}});
  // CASE WHEN b <> 0 AND CAST(a / b AS float8) > 1 THEN 1 ELSE 0 END: a
  // guarded AND as the condition of a Float64 program.
  s.rows("case_condition_and", t, one([](StageProgramBuilder& b, std::uint64_t r) {
           auto const a = b.field_in(r, kA);
           auto const d = b.field_in(r, kB);
           auto const nonzero = sb::not_(b, equal(b, d, i4(b, 0)));
           auto const big = less(b, f64(b, 1.0), float8(b, div(b, a, d)));
           return case_when(b, sb::and_(b, nonzero, big), f64(b, 1.0), f64(b, 0.0));
         }),
         nullptr, all, {{'f', {"0", "1", "0", "0", "0"}}});
  // CASE WHEN b = 0 OR CAST(a % b AS float8) = 0 THEN 1 ELSE 0 END
  s.rows("case_condition_or", t, one([](StageProgramBuilder& b, std::uint64_t r) {
           auto const a = b.field_in(r, kA);
           auto const d = b.field_in(r, kB);
           auto const zero = equal(b, d, i4(b, 0));
           auto const even = sb::compare(b, "core:equal", "float64",
                                         {float8(b, mod(b, a, d)), f64(b, 0.0)});
           return case_when(b, sb::or_(b, zero, even), f64(b, 1.0), f64(b, 0.0));
         }),
         nullptr, all, {{'f', {"1", "1", "1", "0", "1"}}});
  // The selected arm raises: CASE WHEN a > 100 THEN CAST(a + b AS float8)
  // ELSE 0 END.
  s.error("case_selected_raises", t, one([](StageProgramBuilder& b, std::uint64_t r) {
            auto const a = b.field_in(r, kA);
            return case_when(b, less(b, i4(b, 100), a), float8(b, add(b, a, b.field_in(r, kB))),
                             f64(b, 0.0));
          }),
          nullptr, "integer out of range");
  // As a WHERE qual: CASE WHEN q <> 0 THEN CAST(p % q AS float8) ELSE 1 END = 0.
  s.rows("case_in_qual", t, [](StageProgramBuilder&, std::uint64_t) {
           return std::vector<std::uint64_t>{};
         },
         [](StageProgramBuilder& b, std::uint64_t r) {
           auto const q = b.field_in(r, kQ);
           auto const nonzero =
               sb::not_(b, sb::compare(b, "core:equal", "decimal", {q, decimal_literal(b, 1, 0, 0)}));
           auto const value =
               case_when(b, nonzero, float8(b, rem(b, b.field_in(r, kP), q)), f64(b, 1.0));
           return sb::compare(b, "core:equal", "float64", {value, f64(b, 0.0)});
         },
         {0, 4}, {});
}

// A Float64 overflow under AND is evaluated only where the left operand is
// not FALSE: a IS NOT NULL AND a < -100 AND 1e308 + 1e308 > 0 raises nothing.
void float64_connectives(Suite& s, Context const& context) {
  Table t(context, guard_rows());
  auto const overflow = [](StageProgramBuilder& b) {
    return less(b, f64(b, 0.0), fadd(b, f64(b, 1e308), f64(b, 1e308)));
  };
  s.rows("and_skips_overflow", t, [overflow](StageProgramBuilder& b, std::uint64_t r) {
           auto const a = b.field_in(r, kA);
           auto const left = sb::and_(b, sb::not_(b, sb::is_null(b, a)), less(b, a, i4(b, -100)));
           return std::vector{sb::and_(b, left, overflow(b))};
         },
         nullptr, {0, 1, 2, 3, 4}, {{'b', {"f", "f", "f", "f", "f"}}});
  s.rows("or_skips_overflow", t, [overflow](StageProgramBuilder& b, std::uint64_t r) {
           auto const a = b.field_in(r, kA);
           auto const left = sb::or_(b, sb::is_null(b, a), less(b, i4(b, -100), a));
           return std::vector{sb::or_(b, left, overflow(b))};
         },
         nullptr, {0, 1, 2, 3, 4}, {{'b', {"t", "t", "t", "t", "t"}}});
  s.error("and_reaches_overflow", t, [overflow](StageProgramBuilder& b, std::uint64_t r) {
            auto const a = b.field_in(r, kA);
            return std::vector{sb::and_(b, less(b, a, i4(b, 5)), overflow(b))};
          },
          nullptr, "value out of range: overflow");
}

// CAST(a AS float8) / CAST(b AS float8), raising division by zero on row 2
// (b = 0) wherever that row evaluates it.
std::uint64_t ratio(StageProgramBuilder& b, std::uint64_t r) {
  return checked_divide(b, float8(b, b.field_in(r, kA)), float8(b, b.field_in(r, kB)));
}

void checked_division(Suite& s, Context const& context) {
  Table t(context, guard_rows());
  std::vector<std::int64_t> const all{0, 1, 2, 3, 4};
  // CASE WHEN b <> 0 THEN a / b ELSE -1 END
  s.rows("case_then_checked_divide", t, one([](StageProgramBuilder& b, std::uint64_t r) {
           auto const nonzero = sb::not_(b, equal(b, b.field_in(r, kB), i4(b, 0)));
           return case_when(b, nonzero, ratio(b, r), f64(b, -1.0));
         }),
         nullptr, all, {{'f', {"1", "2147483647", "-1", "-1", "-2"}}});
  // CASE WHEN b = 0 THEN 0 ELSE a / b END: the NULL condition selects ELSE,
  // whose NULL operands are never divided.
  s.rows("case_else_checked_divide", t, one([](StageProgramBuilder& b, std::uint64_t r) {
           auto const zero = equal(b, b.field_in(r, kB), i4(b, 0));
           return case_when(b, zero, f64(b, 0.0), ratio(b, r));
         }),
         nullptr, all, {{'f', {"1", "2147483647", "0", N, "-2"}}});
  // b <> 0 AND a / b > 1
  s.rows("and_skips_checked_divide", t, [](StageProgramBuilder& b, std::uint64_t r) {
           auto const nonzero = sb::not_(b, equal(b, b.field_in(r, kB), i4(b, 0)));
           return std::vector{sb::and_(b, nonzero, less(b, f64(b, 1.0), ratio(b, r)))};
         },
         nullptr, all, {{'b', {"f", "t", "f", N, "f"}}});
  // b = 0 OR a / b < 0
  s.rows("or_skips_checked_divide", t, [](StageProgramBuilder& b, std::uint64_t r) {
           auto const zero = equal(b, b.field_in(r, kB), i4(b, 0));
           return std::vector{sb::or_(b, zero, less(b, ratio(b, r), f64(b, 0.0)))};
         },
         nullptr, all, {{'b', {"f", "f", "t", N, "t"}}});
  // As a WHERE qual: b <> 0 AND a / b > 1.
  s.rows("qual_checked_divide", t, [](StageProgramBuilder&, std::uint64_t) {
           return std::vector<std::uint64_t>{};
         },
         [](StageProgramBuilder& b, std::uint64_t r) {
           auto const nonzero = sb::not_(b, equal(b, b.field_in(r, kB), i4(b, 0)));
           return sb::and_(b, nonzero, less(b, f64(b, 1.0), ratio(b, r)));
         },
         {1}, {});
  // The selected arm divides by zero: CASE WHEN a > 5 THEN a / b ELSE 0 END.
  s.error("case_selected_checked_divide", t, one([](StageProgramBuilder& b, std::uint64_t r) {
            return case_when(b, less(b, i4(b, 5), b.field_in(r, kA)), ratio(b, r), f64(b, 0.0));
          }),
          nullptr, "division by zero", CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO);
}

}

int main() {
  cuda_check(cuInit(0));
  Context context;
  {
    Executor executor{context};
    Suite suite{executor};
    case_arms(suite, context);
    float64_connectives(suite, context);
    checked_division(suite, context);
  }
  std::printf("lazy exact stage programs (PostgreSQL values): %d checks PASS\n", g_checks);
  return 0;
}
