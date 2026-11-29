// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Fused chains (src/stage_plan/stage_segments.hpp) on the GPU,
// through the public C ABI, over resident and streamed inputs:
// - a row-local chain ending in a keyless AGGREGATE's reduction returns
//   DEFAULT's full result rows, NULLs and row errors, with the AND, OR and
//   CASE skip rules, over the pp_f8 oracle table
//   (fixtures/stage_oracle/oracle_pair_cases.py);
// - one ending in a TOP_K returns the pinned PostgreSQL rows of the pp_f8
//   arithmetic cases and of q1_generic, under limits that cut them, with
//   the payload's row errors raised only on the final winners: a candidate a
//   later frame displaces drops its error;
// - FILTER -> PROJECT -> TOP_K over Points selects from the keys over the
//   kept rows: no FILTER or PROJECT stage runs over the frame, and ST_X /
//   ST_Y, which no key reads, gather at most the limit's rows per frame;
//   the TOP_K keeps at most the limit's candidates of a frame and holds
//   at most twice the limit, however many rows the ST_DWithin keeps.
// DEFAULT is the same program with StageRuntimeTestHooks::default_segments
// set; the hooks' counters show which ran.

#include "stage_program_queries.hpp"
#include "live_stage_pair_support.hpp"
#include "live_stage_executor_support.hpp"
#include "exact_arithmetic_contract.hpp"
#include "stage_plan/stage_runtime.hpp"

#include <functional>
#include <string>
#include <vector>

namespace {

using namespace pair_tables;
namespace runtime = cugeo::geometry::cudf::detail::stage;

constexpr std::uint32_t kOutCount = 1260;

using Condition = std::function<std::uint64_t(StageProgramBuilder&, std::uint64_t)>;

std::uint64_t add(StageProgramBuilder& b, std::uint64_t l, std::uint64_t r) {
  return b.call("core:add", "float64", {l, r}, sb::float64(sb::any_nullable(b, {l, r})));
}
std::uint64_t less(StageProgramBuilder& b, std::uint64_t l, std::uint64_t r) {
  return sb::compare(b, "core:less_than", "float64", {l, r});
}
std::uint64_t group_is(StageProgramBuilder& b, std::uint64_t r, char const* group) {
  return sb::compare(b, "core:equal", "text_binary", {b.field_in(r, kF8Grp), b.literal_text(group)});
}
// The groups whose a + b overflows (rows 20, 23 and 30).
std::uint64_t overflowing(StageProgramBuilder& b, std::uint64_t r) {
  return sb::compare(b, "core:in_list", "text_binary",
                     {b.field_in(r, kF8Grp), b.literal_text("e_add"), b.literal_text("lazy"),
                      b.literal_text("lazy_iou")});
}
// ord * 3e17 > 0: an exact Int64 product that overflows (22003) from ord 31
// on, the e_* groups' rows.
std::uint64_t scaled_ord_positive(StageProgramBuilder& b, std::uint64_t r) {
  namespace sd = cugeo::geometry::cudf::detail;
  auto const ord = b.field_in(r, kF8Ord);
  auto const factor = b.literal(sb::int64(false), true, sb::signed_bits(300000000000000000));
  auto const overload = sd::exact_overload(*sd::exact_op("core:multiply"),
                                           {CUGEO_GEOMETRY_CUDF_TYPE_INT64, 0, 0}, {CUGEO_GEOMETRY_CUDF_TYPE_INT64, 0, 0});
  if (!overload.has_value()) throw std::logic_error("no exact overload");
  auto const product = b.call("core:multiply", std::string(overload->detail), {ord, factor},
                              sb::Type{overload->result.logical, overload->result.precision,
                                       overload->result.scale, 0, 0, false});
  return sb::compare(b, "core:less_than", "int64",
                     {b.literal(sb::int64(false), true, sb::signed_bits(0)), product});
}
std::uint64_t a(StageProgramBuilder& b, std::uint64_t r) { return b.field_in(r, kF8A); }
std::uint64_t bb(StageProgramBuilder& b, std::uint64_t r) { return b.field_in(r, kF8B); }
std::uint64_t c(StageProgramBuilder& b, std::uint64_t r) { return b.field_in(r, kF8C); }

// SELECT COUNT(*), SUM(ord), MIN(a), MAX(c), AVG(ord), COUNT(b) FROM pp_f8
// WHERE <condition>, as two keyless AGGREGATEs' worth of slots: the first
// four aggregates, or the last two with `second`, read by a PROJECT.
void reduce_program(StageProgramBuilder& b, Condition const& condition, bool second) {
  auto const read = f8_read(b);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const kept = b.filter(read, condition(b, read));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
  if (second) {
    // A PROJECT reads the AGGREGATE as its finish parts (finish_through).
    auto const grouped = b.aggregate(kept, {},
                                     {{AggKind::AVG, b.field_in(kept, kF8Ord), sb::numeric(true)},
                                      {AggKind::COUNT_VALID, bb(b, kept), sb::int64(false)}},
                                     {{kOutCount, "avg_ord", sb::numeric(true)},
                                      {kOutCount + 1, "count_b", sb::int64(false)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
    b.result(b.project(grouped,
                       {b.field_in(grouped, kOutCount + 1), b.field_in(grouped, kOutCount)},
                       {{kOutCount + 2, "count_b", sb::int64(false)},
                        {kOutCount + 3, "avg_ord", sb::numeric(true)}}));
    return;
  }
  b.result(b.aggregate(kept, {},
                       {{AggKind::COUNT_ROWS, 0, sb::int64(false)},
                        {AggKind::SUM, b.field_in(kept, kF8Ord), sb::decimal(38, 0, true)},
                        {AggKind::MIN, a(b, kept), sb::float64(true)},
                        {AggKind::MAX, c(b, kept), sb::float64(true)}},
                       {{kOutCount, "n", sb::int64(false)},
                        {kOutCount + 1, "sum_ord", sb::decimal(38, 0, true)},
                        {kOutCount + 2, "min_a", sb::float64(true)},
                        {kOutCount + 3, "max_c", sb::float64(true)}}));
}

struct Suite final {
  Executor& executor;
  Chunked& f8;      // chunks [0,5) [5,5) [5,13) [13,rows)
  Chunked& single;  // one row per chunk

  struct Outcome final {
    Run run;
    runtime::StageRuntimeTestHooks hooks;
  };

  Outcome run(std::function<void(StageProgramBuilder&)> const& build, Chunks* chunks,
              bool default_segments) {
    Outcome outcome;
    outcome.hooks.default_segments = default_segments;
    runtime::set_stage_runtime_test_hooks(&outcome.hooks);
    StageProgramBuilder b;
    build(b);
    outcome.run = executor.run(b, {{kF8, f8.whole}}, chunks);
    runtime::set_stage_runtime_test_hooks(nullptr);
    if (chunks != nullptr) chunks->next = 1;
    return outcome;
  }

  // The fused run and DEFAULT over both chunkings: the same result bit for
  // bit, or the same error status; the fused run reached its chain and never
  // evaluated the chain's first stage (1) on its own.
  // `check` asserts on the fused run's hooks of each chunking.
  using HooksCheck =
      std::function<void(std::string const&, runtime::StageRuntimeTestHooks const&)>;
  void differential(std::string const& label, std::function<void(StageProgramBuilder&)> const& build,
                    cugeo_geometry_cudf_status status = CUGEO_GEOMETRY_CUDF_SUCCESS, HooksCheck const& check = {}) {
    for (auto* chunks : {static_cast<Chunks*>(nullptr), &f8.chunks, &single.chunks}) {
      auto const name =
          label + (chunks == nullptr ? "_resident" : chunks == &f8.chunks ? "_streamed" : "_chunk1");
      auto const fused = run(build, chunks, false);
      auto const generic = run(build, chunks, true);
      ++g_checks;
      CHECK(generic.hooks.segment_frames == 0, "[%s] DEFAULT ran segments", name.c_str());
      if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
        expect_status(status, generic.run, name + "_default");
        expect_status(status, fused.run, name);
        continue;
      }
      ++g_checks;
      CHECK(fused.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && generic.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS,
            "[%s] %s / %s", name.c_str(), fused.run.message.c_str(), generic.run.message.c_str());
      same_result(name, fused.run, generic.run);
      ++g_checks;
      CHECK(fused.hooks.segment_frames != 0 && fused.hooks.segment_declined_frames == 0,
            "[%s] segment frames %llu, declined %llu", name.c_str(),
            static_cast<unsigned long long>(fused.hooks.segment_frames),
            static_cast<unsigned long long>(fused.hooks.segment_declined_frames));
      ++g_checks;
      CHECK(fused.hooks.evaluations.size() > 1 && fused.hooks.evaluations[1] == 0 &&
                generic.hooks.evaluations[1] != 0,
            "[%s] stage 1 ran on its own", name.c_str());
      if (check) check(name, fused.hooks);
    }
  }
};

unsigned long long count(std::uint64_t value) { return static_cast<unsigned long long>(value); }

// A streamed TOP_K's retention: at most `limit` candidates per frame, and
// at most 2 * limit held at once (parts merge once they hold `limit` rows).
void bounded_top_k(std::string const& label, runtime::StageRuntimeTestHooks const& hooks,
                   std::uint64_t limit) {
  ++g_checks;
  CHECK(hooks.top_k_frame_candidates != 0 && hooks.top_k_frame_candidates <= limit &&
            hooks.top_k_kept_rows <= 2 * limit,
        "[%s] %llu candidates from one frame, %llu held, limit %llu", label.c_str(),
        count(hooks.top_k_frame_candidates), count(hooks.top_k_kept_rows), count(limit));
}

void reductions(Suite& s) {
  struct Case final {
    char const* label;
    Condition condition;
    cugeo_geometry_cudf_status status;
  };
  std::vector<Case> const cases{
      {"text_only", [](StageProgramBuilder& b, std::uint64_t r) {
         return sb::compare(b, "core:in_list", "text_binary",
                            {b.field_in(r, kF8Grp), b.literal_text("ok"), b.literal_text("lazy")});
       }, CUGEO_GEOMETRY_CUDF_SUCCESS},
      {"text_and_float", [](StageProgramBuilder& b, std::uint64_t r) {
         return sb::and_(b, group_is(b, r, "ok"), less(b, a(b, r), bb(b, r)));
       }, CUGEO_GEOMETRY_CUDF_SUCCESS},
      // a + b overflows on rows 20, 23 and 30: a conjunct no other conjunct
      // rejects raises.
      {"overflow_raises", [](StageProgramBuilder& b, std::uint64_t r) {
         return less(b, f64(b, 0.0), add(b, a(b, r), bb(b, r)));
       }, CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE},
      // A FALSE conjunct absorbs the overflow, written first or last.
      {"and_absorbs_after", [](StageProgramBuilder& b, std::uint64_t r) {
         return sb::and_(b, group_is(b, r, "ok"), less(b, f64(b, 0.0), add(b, a(b, r), bb(b, r))));
       }, CUGEO_GEOMETRY_CUDF_SUCCESS},
      {"and_absorbs_before", [](StageProgramBuilder& b, std::uint64_t r) {
         return sb::and_(b, less(b, f64(b, 0.0), add(b, a(b, r), bb(b, r))), group_is(b, r, "ok"));
       }, CUGEO_GEOMETRY_CUDF_SUCCESS},
      // A TRUE disjunct absorbs it.
      {"or_absorbs", [](StageProgramBuilder& b, std::uint64_t r) {
         return sb::or_(b, less(b, f64(b, 0.0), add(b, a(b, r), bb(b, r))), overflowing(b, r));
       }, CUGEO_GEOMETRY_CUDF_SUCCESS},
      // CASE evaluates only the arm a row selects.
      {"case_skips", [](StageProgramBuilder& b, std::uint64_t r) {
         auto const value = b.call("core:case_when", "searched_float64",
                                   {overflowing(b, r), f64(b, 0.0), add(b, a(b, r), bb(b, r))},
                                   sb::float64(true));
         return less(b, f64(b, 0.0), value);
       }, CUGEO_GEOMETRY_CUDF_SUCCESS},
      {"case_selects_raising_arm", [](StageProgramBuilder& b, std::uint64_t r) {
         auto const value = b.call("core:case_when", "searched_float64",
                                   {group_is(b, r, "e_add"), add(b, a(b, r), bb(b, r)), f64(b, 0.0)},
                                   sb::float64(true));
         return less(b, f64(b, 0.0), value);
       }, CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE},
      // A conjunct's row error: absorbed by a rejecting conjunct (the frame
      // runs the chain), else raised (the frame runs DEFAULT, which raises).
      {"product_error_absorbed", [](StageProgramBuilder& b, std::uint64_t r) {
         return sb::and_(b, scaled_ord_positive(b, r), group_is(b, r, "ok"));
       }, CUGEO_GEOMETRY_CUDF_SUCCESS},
      {"product_error_raises", [](StageProgramBuilder& b, std::uint64_t r) {
         return scaled_ord_positive(b, r);
       }, CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE},
      // NULL comparisons reject; IS NULL keeps.
      {"is_null", [](StageProgramBuilder& b, std::uint64_t r) {
         return sb::is_null(b, c(b, r));
       }, CUGEO_GEOMETRY_CUDF_SUCCESS},
  };
  for (auto const& test : cases) {
    for (bool const second : {false, true}) {
      auto const label = std::string{"reduce_"} + test.label + (second ? "_avg" : "");
      s.differential(label,
                     [&](StageProgramBuilder& b) { reduce_program(b, test.condition, second); },
                     test.status);
    }
  }
  // The host reads of a fused run's row counts: its selections and its
  // guarded evaluations' subsets.
  auto const reads = [](runtime::StageRuntimeTestHooks const& hooks) {
    return hooks.segment_selections + hooks.guarded_reads;
  };
  auto const aggregates = [](StageProgramBuilder& b, std::uint64_t rows) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
    b.result(b.aggregate(rows, {},
                         {{AggKind::COUNT_ROWS, 0, sb::int64(false)},
                          {AggKind::SUM, b.field_in(rows, kF8Ord), sb::decimal(38, 0, true)},
                          {AggKind::MIN, a(b, rows), sb::float64(true)},
                          {AggKind::MAX, c(b, rows), sb::float64(true)}},
                         {{kOutCount, "n", sb::int64(false)},
                          {kOutCount + 1, "sum_ord", sb::decimal(38, 0, true)},
                          {kOutCount + 2, "min_a", sb::float64(true)},
                          {kOutCount + 3, "max_c", sb::float64(true)}}));
  };
  auto const filter = [](StageProgramBuilder& b, std::uint64_t input, auto condition) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    return b.filter(input, condition(input));
  };
  auto const in_ok_or_lazy = [](StageProgramBuilder& b, std::uint64_t r) {
    return sb::compare(b, "core:in_list", "text_binary",
                       {b.field_in(r, kF8Grp), b.literal_text("ok"), b.literal_text("lazy")});
  };
  // Three FILTERs whose conditions cannot raise select once per frame: their
  // masks are ANDed on the device, so a frame costs one host read.
  s.differential("reduce_three_filters", [&](StageProgramBuilder& b) {
    auto rows = f8_read(b);
    rows = filter(b, rows, [&](std::uint64_t r) { return less(b, a(b, r), bb(b, r)); });
    rows = filter(b, rows, [&](std::uint64_t r) { return in_ok_or_lazy(b, r); });
    rows = filter(b, rows, [&](std::uint64_t r) { return less(b, f64(b, -10.0), c(b, r)); });
    aggregates(b, rows);
  }, CUGEO_GEOMETRY_CUDF_SUCCESS,
  [&](std::string const& name, runtime::StageRuntimeTestHooks const& hooks) {
    ++g_checks;
    CHECK(reads(hooks) <= hooks.segment_frames, "[%s] %llu host reads over %llu frames",
          name.c_str(), count(reads(hooks)), count(hooks.segment_frames));
  });
  // a < b, then a FILTER that can raise (ord * 3e17 overflows on the e_* rows
  // its group test rejects), then -10 < c. The raising FILTER starts a
  // selection over the rows a < b kept, scattered ones, and the last FILTER
  // joins it: per frame one read for a < b, one for the raising condition's
  // guarded AND, one for the joint selection. Its narrowing composes the
  // lazy maps once for every column that shares them: at most the row ids
  // and the shared map per narrowing, 3 per frame.
  s.differential("reduce_raising_between_filters", [&](StageProgramBuilder& b) {
    auto rows = f8_read(b);
    rows = filter(b, rows, [&](std::uint64_t r) { return less(b, a(b, r), bb(b, r)); });
    rows = filter(b, rows, [&](std::uint64_t r) {
      return sb::and_(b, in_ok_or_lazy(b, r), scaled_ord_positive(b, r));
    });
    rows = filter(b, rows, [&](std::uint64_t r) { return less(b, f64(b, -10.0), c(b, r)); });
    aggregates(b, rows);
  }, CUGEO_GEOMETRY_CUDF_SUCCESS,
  [&](std::string const& name, runtime::StageRuntimeTestHooks const& hooks) {
    ++g_checks;
    CHECK(hooks.segment_maps_composed <= 3 * hooks.segment_frames,
          "[%s] %llu maps composed over %llu frames", name.c_str(),
          count(hooks.segment_maps_composed), count(hooks.segment_frames));
    ++g_checks;
    CHECK(reads(hooks) <= 3 * hooks.segment_frames &&
              (name.ends_with("_resident") ? reads(hooks) == 3 : true),
          "[%s] %llu host reads over %llu frames", name.c_str(), count(reads(hooks)),
          count(hooks.segment_frames));
  });
}


using Exprs = std::function<std::vector<std::uint64_t>(StageProgramBuilder&, std::uint64_t)>;

constexpr std::uint32_t kOutOrd = 1280;
constexpr std::uint32_t kOutFirst = 1281;

std::uint64_t sub(StageProgramBuilder& b, std::uint64_t l, std::uint64_t r) {
  return b.call("core:subtract", "float64", {l, r}, sb::float64(sb::any_nullable(b, {l, r})));
}
std::uint64_t nullif(StageProgramBuilder& b, std::uint64_t l, std::uint64_t r) {
  return b.call("core:null_if", "float64_equality", {l, r}, sb::float64(true));
}
std::uint64_t div_guarded(StageProgramBuilder& b, std::uint64_t l, std::uint64_t v) {
  return b.call("core:divide", "float64_nullif_zero", {l, nullif(b, v, f64(b, 0.0))},
                sb::float64(true));
}
std::uint64_t case_when(StageProgramBuilder& b, std::uint64_t condition, std::uint64_t then,
                        std::uint64_t otherwise) {
  return b.call("core:case_when", "searched_float64", {condition, then, otherwise},
                sb::float64(sb::any_nullable(b, {then, otherwise})));
}
std::uint64_t equal(StageProgramBuilder& b, std::uint64_t l, std::uint64_t r) {
  return sb::compare(b, "core:equal", "float64", {l, r});
}

struct Order final {
  bool by_first{};  // the first projected value leads the ORDER BY
  bool first_descending{};
  bool ord_descending{};
};

// SELECT ord, <exprs> FROM pp_f8 WHERE grp IN (<groups>) ORDER BY <order>
// LIMIT <limit>: the arithmetic oracle cases' programs with a TOP_K in
// place of their SORT.
void top_k_program(StageProgramBuilder& b, std::vector<char const*> const& groups,
                   Exprs const& exprs, Order order, std::uint64_t limit) {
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
    outputs.push_back({static_cast<std::uint32_t>(kOutFirst + i - 1), "v" + std::to_string(i),
                       b.occurrence_type(items[i])});
  }
  auto const projected = b.project(rows, items, outputs);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
  // PostgreSQL: DESC defaults to NULLS FIRST, ASC to NULLS LAST.
  sb::KeySpec const by_ord{b.field_in(projected, kOutOrd), order.ord_descending, false};
  if (!order.by_first) {
    b.result(b.top_k(projected, std::vector<sb::KeySpec>{by_ord}, limit));
    return;
  }
  sb::KeySpec const first{b.field_in(projected, kOutFirst), order.first_descending,
                          order.first_descending};
  b.result(b.top_k(projected, std::vector<sb::KeySpec>{first, by_ord}, limit));
}

// The arithmetic oracle cases (live_stage_arithmetic_test.cpp) as TOP_Ks:
// every row as the limit, and limits that cut the ordered rows, whose
// expected rows are the stored answer's prefix (ord breaks every tie). Each
// streamed run matches the oracle and DEFAULT and runs its segments.
void top_k_oracle(Suite& s) {
  struct Case final {
    char const* name;
    std::vector<char const*> groups;
    Exprs exprs;
    Order order{};
  };
  auto const add_items = [](StageProgramBuilder& b, std::uint64_t r) {
    return std::vector{add(b, a(b, r), bb(b, r)), sub(b, a(b, r), bb(b, r)),
                       sub(b, bb(b, r), a(b, r))};
  };
  auto const nullif_items = [](StageProgramBuilder& b, std::uint64_t r) {
    return std::vector{div_guarded(b, a(b, r), bb(b, r)), nullif(b, a(b, r), f64(b, 0.0)),
                       nullif(b, a(b, r), bb(b, r)), nullif(b, c(b, r), f64(b, 0.0)),
                       div_guarded(b, bb(b, r), c(b, r))};
  };
  auto const guard_case = [](StageProgramBuilder& b, std::uint64_t r) {
    return std::vector{case_when(b, equal(b, bb(b, r), f64(b, 0.0)), f64(b, -1.0),
                                 div_guarded(b, a(b, r), bb(b, r)))};
  };
  auto const lazy_add = [](StageProgramBuilder& b, std::uint64_t r) {
    return std::vector{case_when(b, less(b, f64(b, 1e300), a(b, r)), f64(b, 0.0),
                                 add(b, a(b, r), bb(b, r)))};
  };
  auto const sum = [](StageProgramBuilder& b, std::uint64_t r) {
    return std::vector{add(b, a(b, r), bb(b, r))};
  };
  auto const quotient = [](StageProgramBuilder& b, std::uint64_t r) {
    return std::vector{div_guarded(b, a(b, r), bb(b, r))};
  };
  std::vector<Case> const cases{
      {"pp_f8_add_sub", {"ok"}, add_items},
      {"pp_f8_nullif", {"ok"}, nullif_items},
      {"pp_f8_guard_case", {"ok"}, guard_case},
      {"pp_f8_lazy_add", {"ok", "lazy"}, lazy_add},
      // A computed key, evaluated over the kept rows.
      {"pp_f8_order_desc", {"ok"}, sum, Order{true, true, false}},
      {"pp_f8_order_asc", {"ok"}, quotient, Order{true, false, true}},
      // Payload errors on rows the TOP_K keeps.
      {"pp_f8_lazy_rows_live", {"lazy"}, sum},
      {"pp_f8_e_add", {"e_add"}, sum},
      {"pp_f8_e_div_ovf", {"e_div_ovf"}, quotient},
  };
  for (auto const& test : cases) {
    auto const& stored = find_case(test.name);
    auto const success = oracle_status(stored.status) == CUGEO_GEOMETRY_CUDF_SUCCESS;
    std::vector<std::uint64_t> limits{oracle::kPpF8Rows};
    if (success) limits.insert(limits.end(), {1, 2, 5, stored.rows - 1});
    for (auto const limit : limits) {
      auto expected = stored;
      if (success && limit < expected.rows) expected.rows = limit;
      auto const build = [&](StageProgramBuilder& b) {
        top_k_program(b, test.groups, test.exprs, test.order, limit);
      };
      for (auto* chunks : {static_cast<Chunks*>(nullptr), &s.f8.chunks, &s.single.chunks}) {
        auto const label = std::string{test.name} + "_top_" + std::to_string(limit) +
                           (chunks == nullptr       ? "_resident"
                            : chunks == &s.f8.chunks ? "_streamed"
                                                     : "_chunk1");
        auto const fused = s.run(build, chunks, false);
        auto const generic = s.run(build, chunks, true);
        compare_or_status(label, fused.run, expected);
        compare_or_status(label + "_default", generic.run, expected);
        if (!success) continue;
        same_result(label + "_bits", fused.run, generic.run);
        ++g_checks;
        CHECK(fused.hooks.segment_frames != 0 && generic.hooks.segment_frames == 0,
              "[%s] segment frames %llu / %llu", label.c_str(),
              static_cast<unsigned long long>(fused.hooks.segment_frames),
              static_cast<unsigned long long>(generic.hooks.segment_frames));
      }
    }
  }
}

// SELECT ord, c FROM pp_f8 WHERE a < b ORDER BY ord DESC LIMIT 3, with the
// FILTER below the PROJECT and above it: a < b keeps scattered rows. Above
// it, the TOP_K's key ord is a lazy gather of the PROJECT's output, so the
// candidates' reused key composes its map with their positions.
void top_k_scattered(Suite& s) {
  s.differential("top_k_scattered", [](StageProgramBuilder& b) {
    auto const read = f8_read(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const rows = b.filter(read, less(b, a(b, read), bb(b, read)));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const projected =
        b.project(rows, {b.field_in(rows, kF8Ord), c(b, rows)},
                  {{kOutOrd, "ord", sb::int64(false)}, {kOutFirst, "c", sb::float64(true)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
    b.result(b.top_k(projected,
                     std::vector<sb::KeySpec>{{b.field_in(projected, kOutOrd), true, false}}, 3));
  });
  s.differential("top_k_scattered_after_project", [](StageProgramBuilder& b) {
    auto const read = f8_read(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const projected = b.project(
        read, {b.field_in(read, kF8Ord), c(b, read), a(b, read), bb(b, read)},
        {{kOutOrd, "ord", sb::int64(false)},
         {kOutFirst, "c", sb::float64(true)},
         {kOutFirst + 1, "a", sb::float64(true)},
         {kOutFirst + 2, "b", sb::float64(true)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const rows = b.filter(projected, less(b, b.field_in(projected, kOutFirst + 1),
                                               b.field_in(projected, kOutFirst + 2)));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
    b.result(
        b.top_k(rows, std::vector<sb::KeySpec>{{b.field_in(rows, kOutOrd), true, false}}, 3));
  });
}

// SELECT ord, s, NULLIF(<t>, 0) FROM (SELECT ord, NULLIF(a, b) AS s, c FROM
// pp_f8) WHERE 0 < s ORDER BY ord DESC LIMIT n. With t = s, the last
// PROJECT's items no key reads read only s, which the FILTER demands of the
// first PROJECT, so they are evaluated over the last PROJECT's input at the
// candidates and no PROJECT runs again, whether the limit cuts the rows or
// holds them all. With t = c, which nothing demands, both PROJECTs run
// again over the candidates' frame rows.
void top_k_two_projects(Suite& s) {
  for (std::uint64_t const limit : {std::uint64_t{3}, std::uint64_t{1000}})
  for (bool const reads_c : {false, true}) {
    auto const label = std::string{"top_k_two_projects_"} + (reads_c ? "c_" : "s_") +
                       std::to_string(limit);
    s.differential(label, [limit, reads_c](StageProgramBuilder& b) {
      auto const read = f8_read(b);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const first = b.project(
          read, {b.field_in(read, kF8Ord), nullif(b, a(b, read), bb(b, read)), c(b, read)},
          {{kOutOrd, "ord", sb::int64(false)},
           {kOutFirst, "s", sb::float64(true)},
           {kOutFirst + 1, "c", sb::float64(true)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const rows = b.filter(first, less(b, f64(b, 0.0), b.field_in(first, kOutFirst)));
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const second = b.project(
          rows,
          {b.field_in(rows, kOutOrd), b.field_in(rows, kOutFirst),
           nullif(b, b.field_in(rows, reads_c ? kOutFirst + 1 : kOutFirst), f64(b, 0.0))},
          {{kOutOrd + 10, "ord", sb::int64(false)},
           {kOutFirst + 10, "s", sb::float64(true)},
           {kOutFirst + 11, "t", sb::float64(true)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
      b.result(b.top_k(
          second, std::vector<sb::KeySpec>{{b.field_in(second, kOutOrd + 10), true, false}},
          limit));
    }, CUGEO_GEOMETRY_CUDF_SUCCESS,
    [reads_c](std::string const& name, runtime::StageRuntimeTestHooks const& hooks) {
      ++g_checks;
      CHECK((hooks.segment_replayed_projects != 0) == reads_c,
            "[%s] %llu PROJECTs evaluated again", name.c_str(),
            count(hooks.segment_replayed_projects));
    });
  }
}

// ORDER BY k LIMIT 1 with payload 1 / v over two frames, (k 2, v 0) then
// (k 1, v 1): frame 1's candidate carries its division by zero through the
// merge and drops with it, so the result is (1, 1). The reverse order of
// keys keeps the erroring row and raises. With a FILTER below the PROJECT
// the FILTER selects first.
constexpr char const* kKv = "segment_kv";
constexpr char const* kKvDomain = "segment_kv_rows";
constexpr std::uint32_t kKvKey = 1290;
constexpr std::uint32_t kKvValue = 1291;
constexpr std::uint32_t kKvOutKey = 1292;
constexpr std::uint32_t kKvOutPayload = 1293;

void losing_candidate(Executor& executor, Context const& context) {
  for (bool const winner_raises : {false, true}) {
    std::vector<std::optional<std::int64_t>> const keys =
        winner_raises ? std::vector<std::optional<std::int64_t>>{1, 2}
                      : std::vector<std::optional<std::int64_t>>{2, 1};
    std::vector<std::optional<double>> const values{0.0, 1.0};
    auto const import = [&](Context const& ctx, std::size_t begin, std::size_t end) {
      TableImport table(ctx, end - begin);
      table.fixed<std::int64_t>(kKvKey, "k", sb::int64(false),
                                {keys.begin() + static_cast<std::ptrdiff_t>(begin),
                                 keys.begin() + static_cast<std::ptrdiff_t>(end)});
      table.fixed<double>(kKvValue, "v", sb::float64(false),
                          {values.begin() + static_cast<std::ptrdiff_t>(begin),
                           values.begin() + static_cast<std::ptrdiff_t>(end)});
      return table.import(kKv, kKvDomain);
    };
    Chunked frames;
    chunk(frames, context, kKv, 2, {0, 1, 2}, import);
    for (bool const filtered : {false, true}) {
      auto const build = [&](StageProgramBuilder& b) {
        auto rows = b.read(kKv, kKvDomain,
                           {{kKvKey, "k", sb::int64(false)}, {kKvValue, "v", sb::float64(false)}});
        if (filtered) {
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          rows = b.filter(rows, less(b, f64(b, -1.0), b.field_in(rows, kKvValue)));
        }
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const payload = b.call("core:divide", "float64_checked",
                                    {f64(b, 1.0), b.field_in(rows, kKvValue)}, sb::float64(false));
        auto const projected = b.project(rows, {b.field_in(rows, kKvKey), payload},
                                         {{kKvOutKey, "k", sb::int64(false)},
                                          {kKvOutPayload, "p", sb::float64(false)}});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
        b.result(b.top_k(projected, {{b.field_in(projected, kKvOutKey), false, false}}, 1));
      };
      for (bool const default_segments : {false, true}) {
        runtime::StageRuntimeTestHooks hooks;
        hooks.default_segments = default_segments;
        runtime::set_stage_runtime_test_hooks(&hooks);
        auto const run = execute(executor, build, {{kKv, frames.whole}}, &frames.chunks);
        runtime::set_stage_runtime_test_hooks(nullptr);
        frames.chunks.next = 1;
        auto const label = std::string{"losing_candidate"} + (winner_raises ? "_winner_raises" : "") +
                           (filtered ? "_filtered" : "") + (default_segments ? "_default" : "");
        if (winner_raises) {
          expect_status(CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO, run, label);
          continue;
        }
        ++g_checks;
        CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && run.result->rows == 1 &&
                  run.result->columns[0].integer(0) == 1 &&
                  run.result->columns[1].fixed<double>(0) == 1.0,
              "[%s] status %d %s", label.c_str(), run.status, run.message.c_str());
        // The hooks take the execution's counters when it succeeds.
        ++g_checks;
        CHECK(default_segments == (hooks.segment_frames == 0), "[%s] segment frames %llu",
              label.c_str(), static_cast<unsigned long long>(hooks.segment_frames));
      }
    }
  }
}

// FILTER ST_DWithin(pickup, POINT (5 5), 3) [AND tip > 0] -> PROJECT
// [id, ST_X, ST_Y, tip, ST_Distance] -> TOP_K, over the trip chunks: the
// stored q1_generic answer through the chain, and, with the residual,
// the same rows as DEFAULT ordered by the distance (q1-x-extra-filter's
// shape) or by tip (nv-mix-high-tip-near-sedona's). The fused runs build no
// FILTER or PROJECT output over a frame (neither stage is evaluated on its
// own), and ST_X / ST_Y read at most the limit's rows at once; DEFAULT reads
// them over every kept row. Both keep at most the limit's candidates of a
// chunk and hold at most twice the limit across chunks.
constexpr std::uint32_t kPtId = 1300;
constexpr std::uint32_t kPtX = 1301;
constexpr std::uint32_t kPtY = 1302;
constexpr std::uint32_t kPtTip = 1303;
constexpr std::uint32_t kPtDistance = 1304;

void point_chains(Executor& executor, Tables& t) {
  for (bool const streamed_oracle : {true}) {
    (void)streamed_oracle;
    runtime::StageRuntimeTestHooks hooks;
    runtime::set_stage_runtime_test_hooks(&hooks);
    auto const run = execute(executor,
                             [](auto& b) { sb::build_q1_generic(b, {"POINT (5 5)", 3.0, 5}); },
                             trip_only(t), &t.chunks);
    runtime::set_stage_runtime_test_hooks(nullptr);
    t.chunks.next = 1;
    compare_case("q1_generic_segments", run, find_case("q1_generic"));
    ++g_checks;
    CHECK(hooks.segment_frames != 0, "[q1_generic_segments] no segment frame");
  }
  constexpr std::uint64_t kLimit = 3;
  for (bool const by_tip : {false, true}) {
    auto const build = [&](StageProgramBuilder& b) {
      auto const read = b.read(sb::kTrip, sb::kTripRows,
                               sb::trip_fields({trip::kId, trip::kPickupWkb, trip::kTip}));
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const point = [&](std::uint64_t relation) {
        return sb::geom_from_wkb(b, b.field_in(relation, trip::kPickupWkb), sb::kPointFamily);
      };
      auto const near = sb::dwithin(b, point(read), b.literal_geometry("POINT (5 5)"), f64(b, 3.0));
      auto const kept = b.filter(
          read, sb::and_(b, near, less(b, f64(b, 0.0), b.field_in(read, trip::kTip))));
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const projected = b.project(
          kept,
          {b.field_in(kept, trip::kId), sb::st_x(b, point(kept)), sb::st_y(b, point(kept)),
           b.field_in(kept, trip::kTip),
           sb::distance(b, point(kept), b.literal_geometry("POINT (5 5)"))},
          {{kPtId, "id", sb::int64(false)}, {kPtX, "x", sb::float64(true)},
           {kPtY, "y", sb::float64(true)}, {kPtTip, "tip", sb::float64(true)},
           {kPtDistance, "distance", sb::float64(true)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
      sb::KeySpec const lead{b.field_in(projected, by_tip ? kPtTip : kPtDistance), by_tip, by_tip};
      sb::KeySpec const by_id{b.field_in(projected, kPtId), false, false};
      b.result(b.top_k(projected, std::vector<sb::KeySpec>{lead, by_id}, kLimit));
    };
    std::vector<Run> runs;
    std::vector<runtime::StageRuntimeTestHooks> observed;
    for (bool const default_segments : {false, true}) {
      runtime::StageRuntimeTestHooks hooks;
      hooks.default_segments = default_segments;
      runtime::set_stage_runtime_test_hooks(&hooks);
      runs.push_back(execute(executor, build, trip_only(t), &t.chunks));
      runtime::set_stage_runtime_test_hooks(nullptr);
      t.chunks.next = 1;
      observed.push_back(hooks);
    }
    auto const label = std::string{"point_chain"} + (by_tip ? "_by_tip" : "_by_distance");
    same_result(label, runs[0], runs[1]);
    auto const& fused = observed[0];
    auto const& generic = observed[1];
    ++g_checks;
    CHECK(runs[0].result->rows == kLimit, "[%s] %llu rows", label.c_str(),
          static_cast<unsigned long long>(runs[0].result->rows));
    ++g_checks;
    CHECK(fused.segment_frames != 0 && fused.segment_declined_frames == 0 &&
              generic.segment_frames == 0,
          "[%s] segment frames %llu (declined %llu) / %llu", label.c_str(),
          static_cast<unsigned long long>(fused.segment_frames),
          static_cast<unsigned long long>(fused.segment_declined_frames),
          static_cast<unsigned long long>(generic.segment_frames));
    ++g_checks;
    CHECK(fused.evaluations.at(1) == 0 && fused.evaluations.at(2) == 0 &&
              generic.evaluations.at(1) != 0 && generic.evaluations.at(2) != 0,
          "[%s] FILTER / PROJECT evaluations %llu %llu (DEFAULT %llu %llu)", label.c_str(),
          static_cast<unsigned long long>(fused.evaluations.at(1)),
          static_cast<unsigned long long>(fused.evaluations.at(2)),
          static_cast<unsigned long long>(generic.evaluations.at(1)),
          static_cast<unsigned long long>(generic.evaluations.at(2)));
    bounded_top_k(label, fused, kLimit);
    bounded_top_k(label + "_default", generic, kLimit);
    ++g_checks;
    CHECK(fused.point_coordinate_rows <= kLimit && generic.point_coordinate_rows > kLimit,
          "[%s] coordinate rows %llu (DEFAULT %llu)", label.c_str(),
          static_cast<unsigned long long>(fused.point_coordinate_rows),
          static_cast<unsigned long long>(generic.point_coordinate_rows));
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
    reductions(suite);
    top_k_oracle(suite);
    top_k_scattered(suite);
    top_k_two_projects(suite);
    losing_candidate(executor, context);
    auto tables = import_tables(context);
    point_chains(executor, tables);
    release_tables(tables);
  }
  std::printf("fused expression segments: %d checks PASS\n", g_checks);
  return 0;
}
