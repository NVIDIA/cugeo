// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Generic Float64 arithmetic stage programs on the GPU, through the public C
// ABI, against the pinned PostgreSQL oracle (the pp_f8_* cases of
// fixtures/stage_oracle/oracle_pair_cases.py).
#include "live_stage_pair_support.hpp"

#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace pair_tables;

constexpr std::uint32_t kOutOrd = 1250;
constexpr std::uint32_t kOutFirst = 1251;

using Exprs = std::function<std::vector<std::uint64_t>(StageProgramBuilder&, std::uint64_t)>;

std::uint64_t f64(StageProgramBuilder& b, double value) {
  return b.literal(sb::float64(false), true, sb::float_bits(value));
}
bool nullable(StageProgramBuilder& b, std::initializer_list<std::uint64_t> args) {
  return sb::any_nullable(b, args);
}
std::uint64_t add(StageProgramBuilder& b, std::uint64_t l, std::uint64_t r) {
  return b.call("core:add", "float64", {l, r}, sb::float64(nullable(b, {l, r})));
}
std::uint64_t mul(StageProgramBuilder& b, std::uint64_t l, double factor) {
  return b.call("core:multiply", "float64", {l, f64(b, factor)},
                sb::float64(nullable(b, {l})));
}
std::uint64_t sub(StageProgramBuilder& b, std::uint64_t l, std::uint64_t r) {
  return b.call("core:subtract", "float64", {l, r}, sb::float64(nullable(b, {l, r})));
}
std::uint64_t nullif(StageProgramBuilder& b, std::uint64_t l, std::uint64_t r) {
  return b.call("core:null_if", "float64_equality", {l, r}, sb::float64(true));
}
// `l / literal` or `l / NULLIF(v, 0)` (the frontend's two divisor forms).
std::uint64_t div_literal(StageProgramBuilder& b, std::uint64_t l, double divisor) {
  auto const d = f64(b, divisor);
  return b.call("core:divide", "float64_nonzero_literal", {l, d},
                sb::float64(nullable(b, {l})));
}
std::uint64_t div_guarded(StageProgramBuilder& b, std::uint64_t l, std::uint64_t v) {
  auto const d = nullif(b, v, f64(b, 0.0));
  return b.call("core:divide", "float64_nullif_zero", {l, d}, sb::float64(true));
}
std::uint64_t case_when(StageProgramBuilder& b, std::uint64_t c, std::uint64_t t,
                        std::uint64_t e, char const* detail = "searched_float64") {
  auto const guarded = std::string_view{detail} == "searched_float64_guarded_nonnull";
  return b.call("core:case_when", detail, {c, t, e},
                sb::float64(!guarded && nullable(b, {t, e})));
}
std::uint64_t eq(StageProgramBuilder& b, std::uint64_t l, std::uint64_t r) {
  return sb::compare(b, "core:equal", "float64", {l, r});
}
// `x > y` arrives from the frontend as less_than(y, x).
std::uint64_t gt(StageProgramBuilder& b, std::uint64_t x, std::uint64_t y) {
  return sb::compare(b, "core:less_than", "float64", {y, x});
}

struct Order final {
  bool by_first{};  // the first projected value leads the ORDER BY
  bool first_descending{};
  bool ord_descending{};
};

// SELECT ord, <exprs> FROM pp_f8 WHERE grp IN (<groups>) ORDER BY <order>.
void build(StageProgramBuilder& b, std::vector<char const*> const& groups, Exprs const& exprs,
           Order order = {}) {
  auto const read = f8_read(b);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  std::vector<std::uint64_t> in{b.field_in(read, kF8Grp)};
  for (auto const* group : groups) in.push_back(b.literal_text(group));
  auto const rows = b.filter(read, sb::compare(b, in.size() == 2 ? "core:equal" : "core:in_list",
                                               "text_binary", in));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto items = exprs(b, rows);
  items.insert(items.begin(), b.field_in(rows, kF8Ord));
  std::vector<sb::FieldSpec> outputs{{kOutOrd, "ord", sb::int64(false)}};
  for (std::size_t i = 1; i < items.size(); ++i) {
    outputs.push_back({static_cast<std::uint32_t>(kOutFirst + i - 1),
                       "v" + std::to_string(i), b.occurrence_type(items[i])});
  }
  auto const projected = b.project(rows, items, outputs);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  // PostgreSQL: DESC defaults to NULLS FIRST, ASC to NULLS LAST.
  if (order.by_first) {
    sb::KeySpec const first{b.field_in(projected, kOutFirst), order.first_descending,
                            order.first_descending};
    sb::KeySpec const by_ord{b.field_in(projected, kOutOrd), order.ord_descending, false};
    b.result(b.sort(projected, std::vector<sb::KeySpec>{first, by_ord}));
    return;
  }
  sb::KeySpec const by_ord{b.field_in(projected, kOutOrd), order.ord_descending, false};
  b.result(b.sort(projected, std::vector<sb::KeySpec>{by_ord}));
}

struct Suite final {
  Executor& executor;
  Chunked& f8;       // chunks [0,5) [5,5) [5,13) [13,rows)
  Chunked& single;   // one row per chunk

  Run run(std::vector<char const*> const& groups, Exprs const& exprs, Order order,
          Chunks* chunks) {
    StageProgramBuilder b;
    build(b, groups, exprs, order);
    return executor.run(b, {{kF8, f8.whole}}, chunks);
  }

  // The oracle case resident, over chunks and one row per chunk; the three
  // runs of a successful case are bit-identical.
  void check(char const* name, std::vector<char const*> const& groups, Exprs const& exprs,
             Order order = {}, char const* label = nullptr) {
    auto const& expected = find_case(name);
    if (label == nullptr) label = name;
    auto const resident = run(groups, exprs, order, nullptr);
    compare_or_status(label, resident, expected);
    auto const chunked = run(groups, exprs, order, &f8.chunks);
    compare_or_status(std::string{label} + "_streamed", chunked, expected);
    f8.chunks.next = 1;
    auto const rows = run(groups, exprs, order, &single.chunks);
    compare_or_status(std::string{label} + "_chunk1", rows, expected);
    single.chunks.next = 1;
    if (resident.status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
      same_result(std::string{label} + "_chunk1_bits", rows, resident);
    }
  }
};

void oracle_cases(Suite& s) {
  auto a = [](StageProgramBuilder& b, std::uint64_t r) { return b.field_in(r, kF8A); };
  auto bb = [](StageProgramBuilder& b, std::uint64_t r) { return b.field_in(r, kF8B); };
  auto c = [](StageProgramBuilder& b, std::uint64_t r) { return b.field_in(r, kF8C); };
  s.check("pp_f8_add_sub", {"ok"}, [&](StageProgramBuilder& b, std::uint64_t r) {
    return std::vector{add(b, a(b, r), bb(b, r)), sub(b, a(b, r), bb(b, r)),
                       sub(b, bb(b, r), a(b, r))};
  });
  s.check("pp_f8_nullif", {"ok"}, [&](StageProgramBuilder& b, std::uint64_t r) {
    return std::vector{div_guarded(b, a(b, r), bb(b, r)), nullif(b, a(b, r), f64(b, 0.0)),
                       nullif(b, a(b, r), bb(b, r)), nullif(b, c(b, r), f64(b, 0.0)),
                       div_guarded(b, bb(b, r), c(b, r))};
  });
  s.check("pp_f8_literal_divisor", {"ok"}, [&](StageProgramBuilder& b, std::uint64_t r) {
    return std::vector{div_literal(b, a(b, r), 2.5), div_literal(b, a(b, r), -0.000009),
                       div_literal(b, c(b, r), 1e-5), div_literal(b, bb(b, r), 4.0)};
  });
  // Binary64 division by 2^n and multiplication by 2^-n round identically.
  // The retained rows therefore specify these products, including signed zero,
  // NaN, infinity, NULL and the minimum-subnormal underflow. On e_add, a = b,
  // so a + b and a * 2 also have identical rounding and overflow.
  s.check("pp_f8_literal_divisor", {"ok"}, [&](StageProgramBuilder& b, std::uint64_t r) {
    return std::vector{div_literal(b, a(b, r), 2.5), div_literal(b, a(b, r), -0.000009),
                       div_literal(b, c(b, r), 1e-5), mul(b, bb(b, r), 0.25)};
  }, {}, "multiply_by_quarter");
  s.check("pp_f8_e_lit_unf", {"e_lit_unf"}, [&](StageProgramBuilder& b, std::uint64_t r) {
    return std::vector{mul(b, a(b, r), 0.5)};
  }, {}, "multiply_underflow");
  s.check("pp_f8_e_add", {"e_add"}, [&](StageProgramBuilder& b, std::uint64_t r) {
    return std::vector{mul(b, a(b, r), 2.0)};
  }, {}, "multiply_overflow");
  // CASE WHEN c = 0 THEN 0.0 WHEN a + b - c = 0 THEN 1.0
  //      ELSE c / NULLIF(a + b - c, 0) END: row 23's second WHEN overflows
  // but is never evaluated (its first WHEN fires).
  auto iou = [&](StageProgramBuilder& b, std::uint64_t r) {
    auto const denominator = [&] { return sub(b, add(b, a(b, r), bb(b, r)), c(b, r)); };
    auto const inner = case_when(b, eq(b, denominator(), f64(b, 0.0)), f64(b, 1.0),
                                 div_guarded(b, c(b, r), denominator()));
    return std::vector{case_when(b, eq(b, c(b, r), f64(b, 0.0)), f64(b, 0.0), inner)};
  };
  s.check("pp_f8_iou_case", {"ok", "lazy_iou"}, iou);
  s.check("pp_f8_guard_case", {"ok"}, [&](StageProgramBuilder& b, std::uint64_t r) {
    return std::vector{case_when(b, eq(b, bb(b, r), f64(b, 0.0)), f64(b, -1.0),
                                 div_guarded(b, a(b, r), bb(b, r)))};
  });
  s.check("pp_f8_lazy_add", {"ok", "lazy"}, [&](StageProgramBuilder& b, std::uint64_t r) {
    return std::vector{case_when(b, gt(b, a(b, r), f64(b, 1e300)), f64(b, 0.0),
                                 add(b, a(b, r), bb(b, r)))};
  });
  s.check("pp_f8_lazy_div", {"ok", "lazy"}, [&](StageProgramBuilder& b, std::uint64_t r) {
    auto const when = sb::or_(b, gt(b, a(b, r), f64(b, 1e300)), gt(b, bb(b, r), f64(b, 1e299)));
    return std::vector{case_when(b, when, f64(b, 1.0), div_guarded(b, a(b, r), bb(b, r)))};
  });
  s.check("pp_f8_lazy_rows_live", {"lazy"}, [&](StageProgramBuilder& b, std::uint64_t r) {
    return std::vector{add(b, a(b, r), bb(b, r))};
  });
  s.check("pp_f8_order_desc", {"ok"},
          [&](StageProgramBuilder& b, std::uint64_t r) {
            return std::vector{add(b, a(b, r), bb(b, r))};
          },
          Order{true, true, false});
  s.check("pp_f8_order_asc", {"ok"},
          [&](StageProgramBuilder& b, std::uint64_t r) {
            return std::vector{div_guarded(b, a(b, r), bb(b, r))};
          },
          Order{true, false, true});
  using Op = std::function<std::uint64_t(StageProgramBuilder&, std::uint64_t)>;
  std::vector<std::pair<char const*, Op>> const errors{
      {"e_add", [&](StageProgramBuilder& b, std::uint64_t r) { return add(b, a(b, r), bb(b, r)); }},
      {"e_sub", [&](StageProgramBuilder& b, std::uint64_t r) { return sub(b, a(b, r), bb(b, r)); }},
      {"e_div_ovf",
       [&](StageProgramBuilder& b, std::uint64_t r) { return div_guarded(b, a(b, r), bb(b, r)); }},
      {"e_div_unf",
       [&](StageProgramBuilder& b, std::uint64_t r) { return div_guarded(b, a(b, r), bb(b, r)); }},
      {"e_lit_unf", [&](StageProgramBuilder& b, std::uint64_t r) { return div_literal(b, a(b, r), 2.0); }},
      {"e_lit_ovf",
       [&](StageProgramBuilder& b, std::uint64_t r) { return div_literal(b, a(b, r), 1e-10); }},
  };
  for (auto const& [group, op] : errors) {
    auto const name = std::string{"pp_f8_"} + group;
    s.check(name.c_str(), {group}, [&](StageProgramBuilder& b, std::uint64_t r) {
      return std::vector{op(b, r)};
    });
  }
}

void lazy_iou_live(Suite& s) {
  auto const& expected = find_case("pp_f8_lazy_iou_live");
  StageProgramBuilder b;
  auto const read = f8_read(b);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const rows = b.filter(read, sb::compare(b, "core:equal", "text_binary",
                                               {b.field_in(read, kF8Grp),
                                                b.literal_text("lazy_iou")}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const value =
      eq(b, sub(b, add(b, b.field_in(rows, kF8A), b.field_in(rows, kF8B)), b.field_in(rows, kF8C)),
         f64(b, 0.0));
  b.result(b.project(rows, {b.field_in(rows, kF8Ord), value},
                     {{kOutOrd, "ord", sb::int64(false)},
                      {kOutFirst, "zero", b.occurrence_type(value)}}));
  compare_or_status("pp_f8_lazy_iou_live", s.executor.run(b, {{kF8, s.f8.whole}}), expected);
}

// A projection whose single item is `exprs` over the `lazy` group (rows 20,
// 21, 22: a = 1e308 / 1e-300 / 1e308, b = 1e308 / 1e300 / 0.5).
Run lazy_run(Suite& s, Exprs const& exprs) {
  StageProgramBuilder b;
  build(b, {"lazy"}, exprs);
  return s.executor.run(b, {{kF8, s.f8.whole}});
}

// Adversarial laziness and error order beyond the oracle's rows.
void adversarial(Suite& s) {
  auto a = [](StageProgramBuilder& b, std::uint64_t r) { return b.field_in(r, kF8A); };
  auto bb = [](StageProgramBuilder& b, std::uint64_t r) { return b.field_in(r, kF8B); };
  auto ord = [](StageProgramBuilder& b, std::uint64_t r) {
    return b.call("core:to_float64", "numeric_to_float64", {b.field_in(r, kF8Ord)},
                  sb::float64(false));
  };
  // Nested arms: the overflowing a + b sits in the ELSE of an inner CASE in
  // the THEN of an outer one. Row 20 selects the inner THEN, rows 21/22 the
  // outer ELSE: nothing is evaluated that raises.
  auto nested = [&](StageProgramBuilder& b, std::uint64_t r) {
    auto const inner = case_when(b, gt(b, a(b, r), f64(b, 1e300)), f64(b, 7.0),
                                 add(b, a(b, r), bb(b, r)));
    return std::vector{case_when(b, gt(b, f64(b, 20.5), ord(b, r)), inner, f64(b, 3.0))};
  };
  auto const ok = lazy_run(s, nested);
  ++g_checks;
  CHECK(ok.status == CUGEO_GEOMETRY_CUDF_SUCCESS && ok.result->rows == 3, "nested lazy arms: status %d %s",
        ok.status, ok.message.c_str());
  // The same shape with the outer arm selecting row 20's inner ELSE (a + b
  // = 2e308): the error surfaces through both arms.
  auto raises = [&](StageProgramBuilder& b, std::uint64_t r) {
    auto const inner = case_when(b, gt(b, a(b, r), f64(b, std::numeric_limits<double>::infinity())), f64(b, 7.0),
                                 add(b, a(b, r), bb(b, r)));
    return std::vector{case_when(b, gt(b, f64(b, 20.5), ord(b, r)), inner, f64(b, 3.0))};
  };
  auto const nested_run = lazy_run(s, raises);
  expect_status(CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE, nested_run, "nested_arm_raises");
  expect_names("nested_arm_raises", nested_run, "value out of range: overflow");
  // Evaluation order: the underflow of the first item (row 21: 1e-300 /
  // 1e300) raises before the overflow of the second (row 20: 1e308 + 1e308).
  auto order = [&](StageProgramBuilder& b, std::uint64_t r) {
    return std::vector{div_literal(b, a(b, r), 1e300), add(b, a(b, r), bb(b, r))};
  };
  auto const ordered = lazy_run(s, order);
  expect_status(CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE, ordered, "first_error_in_order");
  expect_names("first_error_in_order", ordered, "value out of range: underflow");
  // A CASE condition is evaluated wherever the CASE is: its overflow raises.
  auto condition = [&](StageProgramBuilder& b, std::uint64_t r) {
    return std::vector{case_when(b, eq(b, add(b, a(b, r), bb(b, r)), f64(b, 0.0)),
                                 f64(b, 1.0), f64(b, 2.0))};
  };
  auto const conditioned = lazy_run(s, condition);
  expect_status(CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE, conditioned, "condition_raises");
  expect_names("condition_raises", conditioned, "value out of range: overflow");
  // An aggregate argument that overflows past the first row of its frame:
  // the frame is folded in halves before the error surfaces, which stays
  // PostgreSQL's 22003, resident and streamed.
  for (auto* chunks : {static_cast<Chunks*>(nullptr), &s.f8.chunks}) {
    StageProgramBuilder g;
    auto const read = f8_read(g);
    g.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    auto const sum = add(g, a(g, read), bb(g, read));
    g.result(g.aggregate(read, {g.field_in(read, kF8Grp)},
                         {{AggKind::MAX, sum, sb::float64(true)}},
                         {{kOutOrd, "grp", sb::text(true)}, {kOutFirst, "v", sb::float64(true)}}));
    auto const run = s.executor.run(g, {{kF8, s.f8.whole}}, chunks);
    if (chunks != nullptr) chunks->next = 1;
    auto const* check = chunks == nullptr ? "aggregate_argument_overflow"
                                          : "aggregate_argument_overflow_streamed";
    expect_status(CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE, run, check);
    expect_names(check, run, "value out of range: overflow");
  }
  // A guarded CASE whose ELSE yields NULL broke the planner's proof.
  StageProgramBuilder b;
  build(b, {"ok"}, [&](StageProgramBuilder& p, std::uint64_t r) {
    auto const when = sb::compare(p, "core:less_than", "int64",
                                  {p.field_in(r, kF8Ord),
                                   p.literal(sb::int64(false), true, sb::signed_bits(3))});
    return std::vector{case_when(p, when, f64(p, 1.0), a(p, r),
                                 "searched_float64_guarded_nonnull")};
  });
  auto const guarded = s.executor.run(b, {{kF8, s.f8.whole}});
  expect_status(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, guarded, "guarded_case_null");
  expect_names("guarded_case_null", guarded, "proved non-NULL");
}

// The lazy inputs contain demanded overflow and underflow values. Both have
// SQLSTATE 22003; choosing among their diagnostics is unspecified.
void chunked_error_order(Suite& s) {
  auto a = [](StageProgramBuilder& b, std::uint64_t r) { return b.field_in(r, kF8A); };
  auto bb = [](StageProgramBuilder& b, std::uint64_t r) { return b.field_in(r, kF8B); };
  auto run = [&](Exprs const& exprs, Chunks* chunks) {
    StageProgramBuilder b;
    build(b, {"lazy"}, exprs);
    auto result = s.executor.run(b, {{kF8, s.f8.whole}}, chunks);
    if (chunks != nullptr) chunks->next = 1;
    return result;
  };
  // Two nodes: item 1 underflows on row 21, item 2 overflows on row 20.
  Exprs const nodes = [&](StageProgramBuilder& b, std::uint64_t r) {
    return std::vector{div_literal(b, a(b, r), 1e300), add(b, a(b, r), bb(b, r))};
  };
  // One node: a / NULLIF(b, 0) underflows on row 21 and overflows on row 22.
  Exprs const node = [&](StageProgramBuilder& b, std::uint64_t r) {
    return std::vector{div_guarded(b, a(b, r), bb(b, r))};
  };
  for (auto const& [label, expressions] :
       std::vector<std::pair<std::string, Exprs>>{{"two_nodes", nodes}, {"one_node", node}}) {
    for (auto* chunks : {static_cast<Chunks*>(nullptr), &s.f8.chunks, &s.single.chunks}) {
      auto const result = run(expressions, chunks);
      expect_status(CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE, result, label);
      CHECK(result.message == "value out of range: underflow" ||
                result.message == "value out of range: overflow",
            "[%s] demanded numeric diagnostic: %s", label.c_str(), result.message.c_str());
    }
  }
}

// Divisors the StagePlan cannot prove nonzero are refused before any work.
void refusals(Suite& s) {
  struct Refusal final {
    char const* label;
    Exprs exprs;
  };
  std::vector<Refusal> const refusals{
      {"divide_by_column", [](StageProgramBuilder& b, std::uint64_t r) {
         return std::vector{b.call("core:divide", "float64_nonzero_literal",
                                   {b.field_in(r, kF8A), b.field_in(r, kF8B)},
                                   sb::float64(true))};
       }},
      {"divide_by_zero_literal", [](StageProgramBuilder& b, std::uint64_t r) {
         return std::vector{b.call("core:divide", "float64_nonzero_literal",
                                   {b.field_in(r, kF8A), f64(b, -0.0)}, sb::float64(true))};
       }},
      {"nullif_nonzero_divisor", [](StageProgramBuilder& b, std::uint64_t r) {
         auto const d = nullif(b, b.field_in(r, kF8B), f64(b, 1.0));
         return std::vector{b.call("core:divide", "float64_nullif_zero",
                                   {b.field_in(r, kF8A), d}, sb::float64(true))};
       }},
  };
  for (auto const& refusal : refusals) {
    StageProgramBuilder b;
    build(b, {"ok"}, refusal.exprs);
    auto const refused = s.executor.run(b, {{kF8, s.f8.whole}});
    expect_status(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, refused, refusal.label);
    expect_names(refusal.label, refused,
                 "division needs a nonzero literal or NULLIF(v, 0) divisor");
  }
}

}

int main() {
  cuda_check(cuInit(0));
  Context context;
  {
    Chunked f8;
    Chunked single;
    chunk(f8, context, kF8, oracle::kPpF8Rows, {0, 5, 5, 13, oracle::kPpF8Rows}, import_f8);
    chunk(single, context, kF8, oracle::kPpF8Rows, {}, import_f8);
    Executor executor{context};
    Suite suite{executor, f8, single};
    oracle_cases(suite);
    lazy_iou_live(suite);
    adversarial(suite);
    chunked_error_order(suite);
    refusals(suite);
  }
  std::printf("Float64 arithmetic stage programs (PostgreSQL oracle): %d checks PASS\n",
              g_checks);
  return 0;
}
