// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The generic AGGREGATE's NUMERIC and wide-Decimal partial states, merged
// from caller-supplied partial rows (AggregateState::merge_partials), on the
// GPU: they must finalize to the same groups as the rows accumulated.
#include "live_stage_aggregate_fixture.hpp"

#include "exact_arithmetic_contract.hpp"
#include "stage_plan/stage_exact_sums.hpp"
#include "stage_plan/stage_runtime.hpp"
#include <cugeo/geometry/cudf_interop/runtime/session.hpp>

#include <cudf/concatenate.hpp>

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace {

using Partial = stage::AggregateState::PartialRole;
using I64 = std::optional<std::int64_t>;

constexpr char const* kInput = "xp";
constexpr char const* kDomain = "xp_rows";
constexpr std::uint32_t kP = 1600;  // numeric(15,5)
constexpr std::uint32_t kQ = 1601;  // numeric(15,5)
constexpr std::uint32_t kOut = 1650;

// p and q coefficients (scale 5). The keys p / q: 0 at display scales 20
// and 24, 2 at one scale from two spellings, -1.5, 1/3, 1 and -1 from
// 15-digit operands (products of 30 digits), and NULL from either side.
struct Row final {
  I64 p, q;
};
std::vector<Row> const kRows{
    {0, 700000},           {0, 7000000000},        {200000, 100000},
    {2, 1},                {-150000, 100000},      {-300000, 200000},
    {100000, 300000},      {999999999999999, 999999999999999},
    {-999999999999999, 999999999999999},          {999999999999998, 999999999999998},
    {std::nullopt, 100000}, {500000, std::nullopt}, {3162277660, 3162277660},
    {0, 700000},           {-450000, 300000},      {123456789012345, 123456789012345},
    {-1, 1},               {7, 7},                 {std::nullopt, std::nullopt},
};

std::uint64_t exact_call(StageProgramBuilder& b, char const* name, std::uint64_t l,
                         std::uint64_t r) {
  namespace sd = cugeo::geometry::cudf::detail;
  auto const x = b.occurrence_type(l);
  auto const y = b.occurrence_type(r);
  auto const overload = sd::exact_overload(*sd::exact_op(name), {x.logical, x.precision, x.scale},
                                           {y.logical, y.precision, y.scale});
  CHECK(overload.has_value(), "no exact overload for %s", name);
  sb::Type result{overload->result.logical, overload->result.precision, overload->result.scale,
                  0, 0, sb::any_nullable(b, {l, r})};
  return b.call(name, std::string(overload->detail), {l, r}, result);
}

// READ xp (p, q) -> AGGREGATE by p / q: SUM, AVG, MIN, MAX of p / q, SUM and
// AVG of p * q, COUNT(*).
void build_partials(StageProgramBuilder& b) {
  auto const rows = b.read(kInput, kDomain,
                           {{kP, "p", sb::decimal(15, 5, true)}, {kQ, "q", sb::decimal(15, 5, true)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
  auto const ratio = [&] {
    return exact_call(b, "core:divide", b.field_in(rows, kP), b.field_in(rows, kQ));
  };
  auto const product = [&] {
    return exact_call(b, "core:multiply", b.field_in(rows, kP), b.field_in(rows, kQ));
  };
  auto const key = ratio();
  std::vector<sb::AggSpec> aggregates{{AggKind::SUM, ratio(), sb::numeric(true)},
                                      {AggKind::AVG, ratio(), sb::numeric(true)},
                                      {AggKind::MIN, ratio(), sb::numeric(true)},
                                      {AggKind::MAX, ratio(), sb::numeric(true)},
                                      {AggKind::SUM, product(), sb::numeric(true)},
                                      {AggKind::AVG, product(), sb::numeric(true)},
                                      {AggKind::COUNT_ROWS, 0, sb::int64(false)}};
  std::vector<sb::FieldSpec> outputs{{kOut, "k", sb::numeric(true)}};
  for (std::size_t i = 0; i < aggregates.size(); ++i) {
    outputs.push_back({static_cast<std::uint32_t>(kOut + 1 + i), "v" + std::to_string(i),
                       aggregates[i].result});
  }
  b.result(b.aggregate(rows, {key}, aggregates, outputs));
}

std::uint64_t cube(StageProgramBuilder& b, std::uint64_t rows) {
  auto const p = [&] { return b.field_in(rows, kP); };
  return exact_call(b, "core:multiply", exact_call(b, "core:multiply", p(), p()), p());
}

// READ xp (p, q) -> AGGREGATE by q: SUM and AVG of p * p * p (NUMERIC,
// precision 45), COUNT(*).
void build_wide(StageProgramBuilder& b) {
  auto const rows = b.read(kInput, kDomain,
                           {{kP, "p", sb::decimal(15, 5, true)}, {kQ, "q", sb::decimal(15, 5, true)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
  std::vector<sb::AggSpec> aggregates{{AggKind::SUM, cube(b, rows), sb::numeric(true)},
                                      {AggKind::AVG, cube(b, rows), sb::numeric(true)},
                                      {AggKind::COUNT_ROWS, 0, sb::int64(false)}};
  std::vector<sb::FieldSpec> outputs{{kOut, "k", sb::decimal(15, 5, true)}};
  for (std::size_t i = 0; i < aggregates.size(); ++i) {
    outputs.push_back({static_cast<std::uint32_t>(kOut + 1 + i), "v" + std::to_string(i),
                       aggregates[i].result});
  }
  b.result(b.aggregate(rows, {b.field_in(rows, kQ)}, aggregates, outputs));
}

// READ xp (p, q) -> AGGREGATE by p * p * p: its key values are the cubes.
void build_cubes(StageProgramBuilder& b) {
  auto const rows = b.read(kInput, kDomain,
                           {{kP, "p", sb::decimal(15, 5, true)}, {kQ, "q", sb::decimal(15, 5, true)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
  b.result(b.aggregate(rows, {cube(b, rows)}, {{AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                       {{kOut, "k", sb::numeric(true)}, {kOut + 1, "n", sb::int64(false)}}));
}

struct PartialsFixture final {
  StageProgramBuilder builder;
  cugeo_geometry_cudf_program_desc const& descriptor;
  stage::StagePlan plan;
  cugeo::geometry::cudf::detail::ProgramExecutionSchema schema;
  stage::Env env;
  std::size_t aggregate{};

  static cugeo_geometry_cudf_program_desc const& program(StageProgramBuilder& b,
                                           void (*build)(StageProgramBuilder&)) {
    build(b);
    return b.finish();
  }
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
  explicit PartialsFixture(Device& d, void (*build)(StageProgramBuilder&) = build_partials)
      : descriptor{program(builder, build)},
        plan{descriptor},
        schema{std::pmr::new_delete_resource(), descriptor},
        env{plan, schema, d.stream(), d.mr(),
            {}, cugeo::geometry::cudf::detail::RetainedLeases{cugeo::geometry::cudf_interop::retained_device_leases().quarantine()}} {
    for (std::size_t r = 0; r < plan.relations().size(); ++r) {
      if (plan.relations()[r].kind == stage::RelKind::kAggregate) aggregate = r;
    }
  }
#pragma GCC diagnostic pop
};

stage::Frame frame_of(Device& d, stage::Env& env, std::vector<Row> const& rows) {
  std::vector<I64> p;
  std::vector<I64> q;
  for (auto const& row : rows) {
    p.push_back(row.p);
    q.push_back(row.q);
  }
  ::cudf::data_type const decimal{::cudf::type_id::DECIMAL64, -5};
  stage::Frame frame;
  frame.rows = static_cast<::cudf::size_type>(rows.size());
  frame.columns.push_back(value(fixed<std::int64_t>(d, decimal, p)));
  frame.columns.push_back(value(fixed<std::int64_t>(d, decimal, q)));
  frame.row_ids = stage::dense_row_ids(env, 0, frame.rows);
  frame.dense_first = 0;
  return frame;
}

// Each row of `rows` as one partial row: its key text, then the
// partial_layout() columns.
void merge_rows(Device& d, PartialsFixture& f, stage::AggregateState& state,
                std::vector<Row> const& rows) {
  auto& env = f.env;
  auto const frame = frame_of(d, env, rows);
  auto const keys = state.key_values(env, frame);
  CHECK(keys.size() == 1, "one key");
  auto const text = keys.front()->view();
  auto const sums = stage::numeric_sum_rows(text, d.stream(), d.mr());
  auto const extremes = stage::numeric_extreme_rows(text, d.stream(), d.mr());
  // The wide Decimal p * q (scale 10): c = high * 10^19 + low, 0 for NULL.
  constexpr __int128_t kPart = static_cast<__int128_t>(10'000'000'000'000'000'000ull);
  std::vector<std::optional<__int128_t>> low;
  std::vector<std::optional<__int128_t>> high;
  std::vector<I64> present;
  for (auto const& row : rows) {
    auto const valid = row.p.has_value() && row.q.has_value();
    auto const c = valid ? static_cast<__int128_t>(*row.p) * *row.q : 0;
    low.push_back(c % kPart);
    high.push_back(c / kPart);
    present.push_back(valid ? 1 : 0);
  }
  std::vector<ColumnPtr> owned;
  std::vector<::cudf::column_view> states;
  std::size_t numeric_column = 0;
  for (auto const& column : state.partial_layout()) {
    auto const numeric = column.aggregate < 4;
    switch (column.role) {
      case Partial::kCount:
        owned.push_back(fixed<std::int64_t>(d, column.type, std::vector<I64>(rows.size(), 1)));
        states.push_back(owned.back()->view());
        continue;
      case Partial::kSumCount:
        owned.push_back(fixed<std::int64_t>(d, column.type, present));
        states.push_back(owned.back()->view());
        continue;
      case Partial::kSum:
        CHECK(!numeric, "kSum of a NUMERIC aggregate");
        owned.push_back(fixed<__int128_t>(d, column.type, low));
        states.push_back(owned.back()->view());
        continue;
      case Partial::kSumHigh:
        CHECK(!numeric, "kSumHigh of a NUMERIC aggregate");
        owned.push_back(fixed<__int128_t>(d, column.type, high));
        states.push_back(owned.back()->view());
        continue;
      case Partial::kNumericScale:
        numeric_column = 0;
        [[fallthrough]];
      case Partial::kNumericLow:
      case Partial::kNumericHigh:
      case Partial::kNumericExtreme: {
        CHECK(numeric, "a NUMERIC role of a Decimal aggregate");
        auto const& side = column.aggregate < 2 ? *sums : *extremes;
        auto const source = side.view().column(static_cast<::cudf::size_type>(numeric_column++));
        CHECK(source.type() == column.type, "NUMERIC partial column type");
        states.push_back(source);
        continue;
      }
      default:
        CHECK(false, "unexpected partial role %d", static_cast<int>(column.role));
    }
  }
  state.merge_partials(env, {text}, ::cudf::table_view{states});
}

int g_wide_merges = 0;  // merge_wide_rows calls whose cubes passed 38 digits

// Each row of `rows` as partial rows of the q-keyed SUM/AVG(p * p * p): plane
// k of its side rows (numeric_sum_rows of the cubes) as the k-th partial row
// of that row, with the counts on plane 0's and zero on the others.
void merge_wide_rows(Device& d, PartialsFixture& f, PartialsFixture& cubes,
                     stage::AggregateState& state, std::vector<Row> const& rows) {
  auto& env = f.env;
  auto const frame = frame_of(d, env, rows);
  auto const keys = state.key_values(env, frame);
  stage::AggregateState cube_state{cubes.plan, cubes.aggregate};
  auto const cube_keys = cube_state.key_values(cubes.env, frame_of(d, cubes.env, rows));
  CHECK(keys.size() == 1 && cube_keys.size() == 1, "one key");
  auto const sums = stage::numeric_sum_rows(cube_keys.front()->view(), d.stream(), d.mr());
  auto const n = rows.size();
  auto const partial_rows = static_cast<std::size_t>(sums->num_rows());
  CHECK(n != 0 && partial_rows % n == 0, "side rows per plane");
  if (partial_rows > n) ++g_wide_merges;
  std::vector<::cudf::column_view> copies(partial_rows / n, keys.front()->view());
  auto const key = ::cudf::concatenate(copies, d.stream(), d.mr());
  std::vector<I64> counts(partial_rows, 0);
  std::vector<I64> present(partial_rows, 0);
  for (std::size_t r = 0; r < n; ++r) {
    counts[r] = 1;
    present[r] = rows[r].p.has_value() ? 1 : 0;
  }
  std::vector<ColumnPtr> owned;
  std::vector<::cudf::column_view> states;
  std::size_t numeric_column = 0;
  for (auto const& column : state.partial_layout()) {
    switch (column.role) {
      case Partial::kCount:
        owned.push_back(fixed<std::int64_t>(d, column.type, counts));
        states.push_back(owned.back()->view());
        continue;
      case Partial::kSumCount:
        owned.push_back(fixed<std::int64_t>(d, column.type, present));
        states.push_back(owned.back()->view());
        continue;
      case Partial::kNumericScale:
        numeric_column = 0;
        [[fallthrough]];
      case Partial::kNumericLow:
      case Partial::kNumericHigh: {
        auto const source = sums->view().column(static_cast<::cudf::size_type>(numeric_column++));
        CHECK(source.type() == column.type, "NUMERIC partial column type");
        states.push_back(source);
        continue;
      }
      default:
        CHECK(false, "unexpected partial role %d", static_cast<int>(column.role));
    }
  }
  state.merge_partials(env, {key->view()}, ::cudf::table_view{states});
}

std::vector<Row> part(std::size_t begin, std::size_t end) {
  return {kRows.begin() + static_cast<std::ptrdiff_t>(begin),
          kRows.begin() + static_cast<std::ptrdiff_t>(end)};
}

void check(Device& d, std::string const& label, stage::Frame const& want,
           stage::Frame const& got, ::cudf::size_type groups = 7) {
  ++g_checks;
  CHECK(want.rows == groups && got.rows == want.rows, "[%s] groups %d, want %d", label.c_str(),
        got.rows, want.rows);
  ++g_checks;
  CHECK(same_groups(d, want, got), "[%s] merged partials differ from the accumulated rows",
        label.c_str());
}

void differential(Device& d, bool spill) {
  stage::StageRuntimeTestHooks hooks;
  if (spill) {
    hooks.hull_partition_bits = 3;
    hooks.hull_spill_ranges = std::numeric_limits<std::uint64_t>::max();
    hooks.hull_finish_ranges = 1;
    hooks.hull_finish_batch_rows = 2;
    hooks.merge_rows = 2;
  }
  auto const tag = std::string{spill ? " (spilled)" : ""};
  auto const rows = kRows.size();
  PartialsFixture f{d};
  stage::AggregateState generic{f.plan, f.aggregate};
  generic.accumulate(f.env, frame_of(d, f.env, kRows));
  auto const want = generic.finish(f.env);

  if (spill) stage::set_stage_runtime_test_hooks(&hooks);
  stage::AggregateState merged{f.plan, f.aggregate};
  merge_rows(d, f, merged, part(0, rows / 3));
  merge_rows(d, f, merged, part(rows / 3, 2 * rows / 3));
  merge_rows(d, f, merged, part(2 * rows / 3, rows));
  auto const got = merged.finish(f.env);
  stage::set_stage_runtime_test_hooks(nullptr);
  check(d, "every row a partial" + tag, want, got);

  if (spill) stage::set_stage_runtime_test_hooks(&hooks);
  stage::AggregateState mixed{f.plan, f.aggregate};
  mixed.accumulate(f.env, frame_of(d, f.env, part(0, rows / 2)));
  merge_rows(d, f, mixed, part(rows / 2, rows));
  auto const half = mixed.finish(f.env);
  stage::set_stage_runtime_test_hooks(nullptr);
  check(d, "half accumulated, half partials" + tag, want, half);
  CHECK(cudaStreamSynchronize(d.raw) == cudaSuccess, "complete");
}

// The q-keyed SUM/AVG(p * p * p): sums of values past 38 digits (and
// their cancellation to zero) merged from their per-block partial rows.
void wide_differential(Device& d, bool spill) {
  stage::StageRuntimeTestHooks hooks;
  if (spill) {
    hooks.hull_partition_bits = 3;
    hooks.hull_spill_ranges = std::numeric_limits<std::uint64_t>::max();
    hooks.hull_finish_ranges = 1;
    hooks.hull_finish_batch_rows = 2;
    hooks.merge_rows = 2;
  }
  auto const tag = std::string{spill ? " (spilled)" : ""};
  auto const rows = kRows.size();
  PartialsFixture f{d, build_wide};
  PartialsFixture cubes{d, build_cubes};
  stage::AggregateState generic{f.plan, f.aggregate};
  generic.accumulate(f.env, frame_of(d, f.env, kRows));
  auto const want = generic.finish(f.env);

  if (spill) stage::set_stage_runtime_test_hooks(&hooks);
  stage::AggregateState merged{f.plan, f.aggregate};
  merge_wide_rows(d, f, cubes, merged, part(0, rows / 3));
  merge_wide_rows(d, f, cubes, merged, part(rows / 3, 2 * rows / 3));
  merge_wide_rows(d, f, cubes, merged, part(2 * rows / 3, rows));
  auto const got = merged.finish(f.env);
  stage::set_stage_runtime_test_hooks(nullptr);
  check(d, "wide: every row a partial" + tag, want, got, 12);

  if (spill) stage::set_stage_runtime_test_hooks(&hooks);
  stage::AggregateState mixed{f.plan, f.aggregate};
  mixed.accumulate(f.env, frame_of(d, f.env, part(0, rows / 2)));
  merge_wide_rows(d, f, cubes, mixed, part(rows / 2, rows));
  auto const half = mixed.finish(f.env);
  stage::set_stage_runtime_test_hooks(nullptr);
  check(d, "wide: half accumulated, half partials" + tag, want, half, 12);
  CHECK(cudaStreamSynchronize(d.raw) == cudaSuccess, "complete");
}

}

int main() {
  Device d;
  differential(d, false);
  differential(d, true);
  wide_differential(d, false);
  wide_differential(d, true);
  ++g_checks;
  CHECK(g_wide_merges >= 4, "values past 38 digits merged as partials (%d calls)",
        g_wide_merges);
  std::printf("exact NUMERIC / wide Decimal partial merges: %d checks PASS\n", g_checks);
  return 0;
}
