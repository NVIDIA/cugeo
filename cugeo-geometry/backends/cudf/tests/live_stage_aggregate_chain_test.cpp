// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// An AGGREGATE over a generic AGGREGATE (COUNT(DISTINCT) as the SQL frontend
// lowers it, and an aggregate of aggregates) on the GPU, through the public
// C ABI, against a host model of PostgreSQL's answer.
#include "live_stage_exact_support.hpp"
#include "live_stage_sections.hpp"

#include "stage_plan/stage_runtime.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace {

namespace stage = cugeo::geometry::cudf::detail::stage;

constexpr std::uint32_t kInnerA = 1560;
constexpr std::uint32_t kInnerB = 1561;
constexpr std::uint32_t kInnerRows = 1562;
constexpr std::uint32_t kInnerMaxC = 1563;
constexpr std::uint32_t kMiddleA = 1564;
constexpr std::uint32_t kMiddleGroups = 1565;
constexpr std::uint32_t kInnerSumF = 1566;
constexpr std::uint32_t kInnerAvgF = 1567;
constexpr std::uint32_t kInnerMinC = 1568;
constexpr std::size_t kRowCount = 240;
constexpr std::int32_t kNullPA = 8;

// a in [0, 9) or NULL, b in [0, 6) or NULL, c over both signs or NULL, p
// (numeric(15,5)) a multiple of 1/32 in [-6, 6], so its Float64 value and
// the sums of up to every row of them are exact; p is NULL in about one row
// in five and in every row of a = kNullPA, whose Float64 SUM/AVG are NULL.
// Every (a, b) group repeats, NULL keys group together.
Rows chain_rows() {
  Rows r;
  std::uint64_t state = 0x5eed;
  auto next = [&](std::uint64_t bound) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<std::int64_t>((state >> 33) % bound);
  };
  for (std::size_t row = 0; row < kRowCount; ++row) {
    auto const a = next(10);
    auto const b = next(7);
    auto const c = next(13);
    auto const f = next(401);
    r.a.push_back(a == 9 ? I32{} : I32{static_cast<std::int32_t>(a)});
    r.b.push_back(b == 6 ? I32{} : I32{static_cast<std::int32_t>(b)});
    r.c.push_back(c == 12 ? I64{} : I64{(c - 6) * 1'000'000'007LL});
    r.d.push_back(I64{static_cast<std::int64_t>(row)});
    r.p.push_back(f >= 320 || a == kNullPA ? I64{} : I64{(f - 200) * 3125});
    r.q.push_back(I64{0});
  }
  return r;
}

enum class Shape {
  // SELECT a, COUNT(DISTINCT b), SUM(DISTINCT b), SUM(n), MAX(m) FROM (SELECT
  // a, b, COUNT(*) n, MAX(c) m FROM xa GROUP BY a, b) GROUP BY a ORDER BY a
  // NULLS LAST.
  kByA,
  // SELECT COUNT(*), COUNT(b), SUM(n) FROM (the same inner).
  kKeyless,
  // SELECT n, COUNT(*) FROM (the same inner) GROUP BY n ORDER BY n.
  kByCount,
  // SELECT g, COUNT(*) FROM (SELECT a, COUNT(*) g FROM (the same inner) GROUP
  // BY a) GROUP BY g ORDER BY g: three AGGREGATEs in a chain.
  kThreeLevel,
  // SELECT a, SUM(s), AVG(s), MIN(v), MAX(v), MIN(lo), MIN(b) FROM (SELECT a,
  // b, SUM(p::float8) s, AVG(p::float8) v, MIN(c) lo FROM xa GROUP BY a, b)
  // GROUP BY a ORDER BY a NULLS LAST.
  kKinds,
  // SELECT COUNT(*), COUNT(m), MAX(n) FROM (SELECT COUNT(*) n, MAX(c) m FROM
  // xa): a keyless inner, one row even over no input.
  kKeylessInner,
  // SELECT a, COUNT(v), MIN(v), MAX(v) FROM (SELECT a, b, AVG(p::float8) v
  // FROM xa GROUP BY a, b), the inner AVG under the ORDERED Float8 contract,
  // GROUP BY a ORDER BY a NULLS LAST.
  kOrderedInner,
};

// The inner state is one range, so it hands the outer a single part.
bool one_range_inner(Shape shape) {
  return shape == Shape::kKeylessInner || shape == Shape::kOrderedInner;
}

// `project`: the outer's outputs pass through a PROJECT before the sort.
void build_chain(StageProgramBuilder& b, Shape shape, bool none, bool project) {
  auto rows = read(b);
  if (none) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    rows = b.filter(rows, equal(b, b.field_in(rows, kA), int_literal(b, sb::int32(false), -1)));
  }
  auto inner = std::uint64_t{};
  if (shape == Shape::kKeylessInner) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
    inner = b.aggregate(rows, {},
                        {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)},
                         {sb::AggKind::MAX, b.field_in(rows, kC), sb::int64(true)}},
                        {{kInnerRows, "n", sb::int64(false)}, {kInnerMaxC, "m", sb::int64(true)}});
  } else if (shape == Shape::kOrderedInner) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    auto const f = sb::to_float64(b, b.field_in(rows, kP));
    inner = b.aggregate(rows, {b.field_in(rows, kA), b.field_in(rows, kB)},
                        {{sb::AggKind::AVG_ORDERED, f, sb::float64(true)}},
                        {{kInnerA, "a", sb::int32(true)},
                         {kInnerB, "b", sb::int32(true)},
                         {kInnerAvgF, "v", sb::float64(true)}});
  } else if (shape == Shape::kKinds) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    auto const f = sb::to_float64(b, b.field_in(rows, kP));
    inner = b.aggregate(rows, {b.field_in(rows, kA), b.field_in(rows, kB)},
                        {{sb::AggKind::SUM, f, sb::float64(true)},
                         {sb::AggKind::AVG, f, sb::float64(true)},
                         {sb::AggKind::MIN, b.field_in(rows, kC), sb::int64(true)}},
                        {{kInnerA, "a", sb::int32(true)},
                         {kInnerB, "b", sb::int32(true)},
                         {kInnerSumF, "s", sb::float64(true)},
                         {kInnerAvgF, "v", sb::float64(true)},
                         {kInnerMinC, "lo", sb::int64(true)}});
  } else {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    inner = b.aggregate(rows, {b.field_in(rows, kA), b.field_in(rows, kB)},
                        {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)},
                         {sb::AggKind::MAX, b.field_in(rows, kC), sb::int64(true)}},
                        {{kInnerA, "a", sb::int32(true)},
                         {kInnerB, "b", sb::int32(true)},
                         {kInnerRows, "n", sb::int64(false)},
                         {kInnerMaxC, "m", sb::int64(true)}});
  }
  auto source = inner;
  if (shape == Shape::kThreeLevel) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    source = b.aggregate(inner, {b.field_in(inner, kInnerA)},
                         {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                         {{kMiddleA, "a", sb::int32(true)},
                          {kMiddleGroups, "g", sb::int64(false)}});
  }
  auto const keyless = shape == Shape::kKeyless || shape == Shape::kKeylessInner;
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE,
                keyless ? CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR : CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
  std::vector<std::uint64_t> keys;
  std::vector<sb::AggSpec> specs;
  std::vector<sb::FieldSpec> outputs;
  auto const field = [&](std::uint32_t id) { return b.field_in(source, id); };
  switch (shape) {
    case Shape::kByA:
      keys.push_back(field(kInnerA));
      specs = {{sb::AggKind::COUNT_VALID, field(kInnerB), sb::int64(false)},
               {sb::AggKind::SUM, field(kInnerB), sb::int64(true)},
               {sb::AggKind::SUM, field(kInnerRows), sb::decimal(38, 0, true)},
               {sb::AggKind::MAX, field(kInnerMaxC), sb::int64(true)}};
      outputs = {{kOutFirst, "a", sb::int32(true)},
                 {kOutFirst + 1, "distinct_b", sb::int64(false)},
                 {kOutFirst + 2, "sum_distinct_b", sb::int64(true)},
                 {kOutFirst + 3, "rows", sb::decimal(38, 0, true)},
                 {kOutFirst + 4, "max_c", sb::int64(true)}};
      break;
    case Shape::kKeyless:
      specs = {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)},
               {sb::AggKind::COUNT_VALID, field(kInnerB), sb::int64(false)},
               {sb::AggKind::SUM, field(kInnerRows), sb::decimal(38, 0, true)}};
      outputs = {{kOutFirst, "groups", sb::int64(false)},
                 {kOutFirst + 1, "distinct_b", sb::int64(false)},
                 {kOutFirst + 2, "rows", sb::decimal(38, 0, true)}};
      break;
    case Shape::kByCount:
      keys.push_back(field(kInnerRows));
      specs = {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}};
      outputs = {{kOutFirst, "n", sb::int64(false)},
                 {kOutFirst + 1, "groups", sb::int64(false)}};
      break;
    case Shape::kThreeLevel:
      keys.push_back(field(kMiddleGroups));
      specs = {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}};
      outputs = {{kOutFirst, "g", sb::int64(false)},
                 {kOutFirst + 1, "a_values", sb::int64(false)}};
      break;
    case Shape::kKinds:
      keys.push_back(field(kInnerA));
      specs = {{sb::AggKind::SUM, field(kInnerSumF), sb::float64(true)},
               {sb::AggKind::AVG, field(kInnerSumF), sb::float64(true)},
               {sb::AggKind::MIN, field(kInnerAvgF), sb::float64(true)},
               {sb::AggKind::MAX, field(kInnerAvgF), sb::float64(true)},
               {sb::AggKind::MIN, field(kInnerMinC), sb::int64(true)},
               {sb::AggKind::MIN, field(kInnerB), sb::int32(true)}};
      outputs = {{kOutFirst, "a", sb::int32(true)},
                 {kOutFirst + 1, "sum_s", sb::float64(true)},
                 {kOutFirst + 2, "avg_s", sb::float64(true)},
                 {kOutFirst + 3, "min_v", sb::float64(true)},
                 {kOutFirst + 4, "max_v", sb::float64(true)},
                 {kOutFirst + 5, "min_lo", sb::int64(true)},
                 {kOutFirst + 6, "min_b", sb::int32(true)}};
      break;
    case Shape::kOrderedInner:
      keys.push_back(field(kInnerA));
      specs = {{sb::AggKind::COUNT_VALID, field(kInnerAvgF), sb::int64(false)},
               {sb::AggKind::MIN, field(kInnerAvgF), sb::float64(true)},
               {sb::AggKind::MAX, field(kInnerAvgF), sb::float64(true)}};
      outputs = {{kOutFirst, "a", sb::int32(true)},
                 {kOutFirst + 1, "averages", sb::int64(false)},
                 {kOutFirst + 2, "min_v", sb::float64(true)},
                 {kOutFirst + 3, "max_v", sb::float64(true)}};
      break;
    case Shape::kKeylessInner:
      specs = {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)},
               {sb::AggKind::COUNT_VALID, field(kInnerMaxC), sb::int64(false)},
               {sb::AggKind::MAX, field(kInnerRows), sb::int64(true)}};
      outputs = {{kOutFirst, "groups", sb::int64(false)},
                 {kOutFirst + 1, "valid_m", sb::int64(false)},
                 {kOutFirst + 2, "max_n", sb::int64(true)}};
      break;
  }
  auto relation = b.aggregate(source, keys, specs, outputs);
  if (project) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    std::vector<std::uint64_t> items;
    for (auto const& output : outputs) items.push_back(b.field_in(relation, output.id));
    relation = b.project(relation, items, outputs);
  }
  if (!keys.empty()) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    relation = b.sort(relation, {{b.field_in(relation, kOutFirst), false, false}});
  }
  b.result(relation, outputs);
}

using Cell = std::optional<std::string>;
struct Expected final {
  std::string tags;
  std::vector<std::vector<Cell>> rows;
};

template <typename T>
Cell text(std::optional<T> value) {
  return value ? Cell{std::to_string(*value)} : Cell{};
}

Cell real(std::optional<double> value) {
  if (!value) return {};
  char out[64];
  std::snprintf(out, sizeof(out), "%.17g", *value);
  return Cell{out};
}

template <typename T>
void keep_min(std::optional<T>& slot, std::optional<T> value) {
  if (value) slot = std::min(slot.value_or(*value), *value);
}

template <typename T>
void keep_max(std::optional<T>& slot, std::optional<T> value) {
  if (value) slot = std::max(slot.value_or(*value), *value);
}

// The kKinds answer. Every Float64 value is a multiple of 1/32 under 2^3 in
// magnitude and every sum below holds at most kRowCount of them, so the
// sums are exact and each AVG is one correctly rounded division.
Expected kinds_model(Rows const& r, bool none, bool ordered = false) {
  struct Group final {
    double sum{};
    std::int64_t values{};
    I64 min_c;
  };
  std::map<std::pair<I32, I32>, Group> inner;
  for (std::size_t row = 0; row < r.size() && !none; ++row) {
    auto& group = inner[{r.a[row], r.b[row]}];
    if (r.p[row]) {
      group.sum += static_cast<double>(*r.p[row] / 3125) / 32.0;
      ++group.values;
    }
    keep_min(group.min_c, r.c[row]);
  }
  struct Outer final {
    double sum{};
    std::int64_t sums{};
    std::optional<double> min_v, max_v;
    I64 min_lo;
    I32 min_b;
  };
  std::map<std::pair<bool, I32>, Outer> groups;
  for (auto const& [key, group] : inner) {
    auto& outer = groups[{!key.first.has_value(), key.first}];
    if (group.values != 0) {
      outer.sum += group.sum;
      ++outer.sums;
      auto const average = group.sum / static_cast<double>(group.values);
      keep_min(outer.min_v, std::optional<double>{average});
      keep_max(outer.max_v, std::optional<double>{average});
    }
    keep_min(outer.min_lo, group.min_c);
    keep_min(outer.min_b, key.second);
  }
  Expected out;
  if (ordered) {
    // Each inner AVG is the exact sum over the count, one rounding, as
    // PostgreSQL's float8_accum over exact sums gives it.
    std::map<std::pair<bool, I32>, std::int64_t> averages;
    for (auto const& [key, group] : inner) {
      averages[{!key.first.has_value(), key.first}] += group.values != 0 ? 1 : 0;
    }
    out.tags = "iiff";
    for (auto const& [key, outer] : groups) {
      out.rows.push_back({text(key.second), std::to_string(averages[key]), real(outer.min_v),
                          real(outer.max_v)});
    }
    return out;
  }
  out.tags = "iffffii";
  for (auto const& [key, outer] : groups) {
    auto const sum = outer.sums != 0 ? std::optional<double>{outer.sum} : std::nullopt;
    auto const average = outer.sums != 0
                             ? std::optional<double>{outer.sum / static_cast<double>(outer.sums)}
                             : std::nullopt;
    out.rows.push_back({text(key.second), real(sum), real(average), real(outer.min_v),
                        real(outer.max_v), text(outer.min_lo), text(outer.min_b)});
  }
  return out;
}

// PostgreSQL's answer from the rows: the inner groups, then the outer.
Expected model(Rows const& r, Shape shape, bool none) {
  if (shape == Shape::kKinds) return kinds_model(r, none);
  if (shape == Shape::kOrderedInner) return kinds_model(r, none, true);
  if (shape == Shape::kKeylessInner) {
    I64 max_c;
    for (std::size_t row = 0; row < r.size() && !none; ++row) keep_max(max_c, r.c[row]);
    auto const rows = none ? std::int64_t{0} : static_cast<std::int64_t>(r.size());
    return {"iii", {{"1", max_c ? "1" : "0", std::to_string(rows)}}};
  }
  struct Group final {
    std::int64_t rows{};
    I64 max_c;
  };
  std::map<std::pair<I32, I32>, Group> inner;
  for (std::size_t row = 0; row < r.size() && !none; ++row) {
    auto& group = inner[{r.a[row], r.b[row]}];
    ++group.rows;
    if (r.c[row]) group.max_c = std::max(group.max_c.value_or(*r.c[row]), *r.c[row]);
  }
  Expected out;
  switch (shape) {
    case Shape::kByA: {
      out.tags = "iiini";
      struct Outer final {
        std::int64_t distinct{};
        I64 sum;
        std::int64_t rows{};
        I64 max_c;
      };
      // NULLS LAST: std::optional orders NULL first, so key it after.
      std::map<std::pair<bool, I32>, Outer> groups;
      for (auto const& [key, group] : inner) {
        auto& outer = groups[{!key.first.has_value(), key.first}];
        if (key.second) {
          ++outer.distinct;
          outer.sum = outer.sum.value_or(0) + *key.second;
        }
        outer.rows += group.rows;
        if (group.max_c) outer.max_c = std::max(outer.max_c.value_or(*group.max_c), *group.max_c);
      }
      for (auto const& [key, outer] : groups) {
        out.rows.push_back({text(key.second), std::to_string(outer.distinct), text(outer.sum),
                            std::to_string(outer.rows), text(outer.max_c)});
      }
      break;
    }
    case Shape::kKeyless: {
      out.tags = "iin";
      std::int64_t distinct = 0;
      I64 rows;
      for (auto const& [key, group] : inner) {
        if (key.second) ++distinct;
        rows = rows.value_or(0) + group.rows;
      }
      out.rows.push_back({std::to_string(inner.size()), std::to_string(distinct), text(rows)});
      break;
    }
    case Shape::kByCount: {
      out.tags = "ii";
      std::map<std::int64_t, std::int64_t> groups;
      for (auto const& [key, group] : inner) ++groups[group.rows];
      for (auto const& [rows, count] : groups) {
        out.rows.push_back({std::to_string(rows), std::to_string(count)});
      }
      break;
    }
    case Shape::kKinds:
    case Shape::kKeylessInner:
    case Shape::kOrderedInner:
      break;
    case Shape::kThreeLevel: {
      out.tags = "ii";
      std::map<I32, std::int64_t> per_a;
      for (auto const& [key, group] : inner) ++per_a[key.first];
      std::map<std::int64_t, std::int64_t> groups;
      for (auto const& [a, count] : per_a) ++groups[count];
      for (auto const& [count, values] : groups) {
        out.rows.push_back({std::to_string(count), std::to_string(values)});
      }
      break;
    }
  }
  return out;
}

void expect(std::string const& check, Run const& run, Expected const& want) {
  ++g_checks;
  CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] status %d (%s)", check.c_str(), run.status,
        run.message.c_str());
  auto const& result = *run.result;
  CHECK(result.rows == want.rows.size() && result.columns.size() == want.tags.size(),
        "[%s] shape %llu x %zu, want %zu x %zu", check.c_str(),
        static_cast<unsigned long long>(result.rows), result.columns.size(), want.rows.size(),
        want.tags.size());
  for (std::size_t row = 0; row < want.rows.size(); ++row) {
    for (std::size_t c = 0; c < want.tags.size(); ++c) {
      auto const& cell = want.rows[row][c];
      auto const expected = oracle_cell(cell ? cell->c_str() : nullptr, want.tags[c]);
      auto const got = native_cell(result.columns[c], row, want.tags[c]);
      CHECK(got == expected, "[%s] row %zu column %zu: %s, want %s", check.c_str(), row, c,
            got.c_str(), expected.c_str());
    }
  }
}

// Both aggregate states partitioned into 8 ranges, finished one range of 2
// rows at a time, merged every 2 rows.
// With `spill`, every range spilled to the host after every frame; without,
// the ranges stay on the device, so a finish step that runs out of memory
// has later ranges to spill before it runs again.
void partition_everything(stage::StageRuntimeTestHooks& h, bool spill) {
  h.hull_partition_bits = 3;
  h.hull_spill_ranges = spill ? ~std::uint64_t{0} : 0;
  h.hull_finish_ranges = 1;
  h.hull_finish_batch_rows = 2;
  h.merge_rows = 2;
}

// A run's layout (partition_everything when `partition`, spilled when
// `spill`) and injected failures: the fold's own state steps
// (CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED with `limit`), and the fold of a part before it
// reaches that state.
struct Mode final {
  char const* suffix;
  bool chunked;
  bool partition;
  bool spill;
  std::uint64_t step_failures{};
  bool limit{};
  std::uint64_t fold_failures{};
};

struct ChainSuite final {
  Executor& executor;

  Run run(Table& t, Shape shape, bool none, bool project, Chunks* chunks, Mode const& mode,
          stage::StageRuntimeTestHooks& hooks) {
    StageProgramBuilder b;
    build_chain(b, shape, none, project);
    if (mode.partition) partition_everything(hooks, mode.spill);
    hooks.fold_step_failures = mode.step_failures;
    hooks.aggregate_fail_limit = mode.limit;
    hooks.fold_failures = mode.fold_failures;
    stage::set_stage_runtime_test_hooks(&hooks);
    auto result = executor.run(b, {{kInput, t.whole}}, chunks);
    stage::set_stage_runtime_test_hooks(nullptr);
    if (chunks != nullptr) chunks->next = 1;
    return result;
  }

  // Every mode: the model's rows; the outer folded the inner's parts (more
  // than one when partitioned, but for an input with no row or an inner of
  // one range); every injected failure was raised. A fold that fails is
  // retried after a spill: of the outer state when the failure is in its
  // state step, which a keyless outer cannot spill; of the inner otherwise,
  // which an inner of one range cannot. Over no row neither can. Then the
  // query reports the exhaustion (CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, or
  // CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED as injected); otherwise the rows are the model's.
  // Runs the modes `i` with i % parts == part.
  void chain(std::string const& name, Table& t, Rows const& rows, Shape shape, bool none,
             bool project = false, std::size_t part = 0, std::size_t parts = 1) {
    auto const want = model(rows, shape, none);
    std::size_t index = 0;
    for (auto const& mode :
         {Mode{"", false, false, false}, Mode{"_streamed", true, false, false},
          Mode{"_chunk1", true, false, false}, Mode{"_resident_spilled", false, true, true},
          Mode{"_spilled", true, true, true}, Mode{"_partitioned", true, true, false},
          Mode{"_fold_step_fails", true, true, false, 1},
          Mode{"_fold_step_limit", false, true, false, 1, true},
          Mode{"_fold_fails", true, true, false, 0, false, 1},
          Mode{"_resident_fold_fails", false, true, false, 0, false, 1}}) {
      if (index++ % parts != part) continue;
      auto const check = name + mode.suffix;
      auto* chunks = !mode.chunked ? nullptr
                     : std::string_view{mode.suffix} == "_streamed" ? &t.chunks
                                                                    : &t.single;
      stage::StageRuntimeTestHooks hooks;
      auto const result = run(t, shape, none, project, chunks, mode, hooks);
      auto const exhausted =
          (mode.step_failures != 0 && (none || shape == Shape::kKeylessInner)) ||
          (mode.fold_failures != 0 && (none || one_range_inner(shape)));
      if (exhausted) {
        expect_status(mode.limit ? CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED : CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, result, check);
      } else {
        expect(check, result, want);
      }
      auto const folded = hooks.hull.folded_parts;
      std::printf("[%s] %zu rows, %llu parts folded\n", check.c_str(), want.rows.size(),
                  static_cast<unsigned long long>(folded));
      auto const many = mode.partition && !none && !one_range_inner(shape);
      auto const least = result.status != CUGEO_GEOMETRY_CUDF_SUCCESS ? 0U
                         : (shape == Shape::kThreeLevel ? 2U : 1U) * (many ? 2U : 1U);
      ++g_checks;
      CHECK(folded >= least, "[%s] %llu parts folded", check.c_str(),
            static_cast<unsigned long long>(folded));
      ++g_checks;
      CHECK(hooks.fold_step_failures == 0 && hooks.aggregate_fail_steps == 0 &&
                hooks.fold_failures == 0,
            "[%s] injected failures left: %llu fold steps, %llu steps, %llu folds",
            check.c_str(), static_cast<unsigned long long>(hooks.fold_step_failures),
            static_cast<unsigned long long>(hooks.aggregate_fail_steps),
            static_cast<unsigned long long>(hooks.fold_failures));
    }
  }

  // The stage contracts' AGGREGATE finish: a finish whose parts its reader
  // folds holds none of them. The keyless outer's own finish is one part,
  // so with the inner partitioned into 4 and then 16 ranges, finished one
  // range at a time, the most parts held at once stays the outer's one
  // while the parts folded grow fourfold. The rows are the model's.
  void retained(Table& t, Rows const& rows) {
    auto const want = model(rows, Shape::kKeyless, false);
    std::uint64_t folded[2]{};
    for (std::size_t run = 0; run < 2; ++run) {
      auto const check = std::string{"retained_bits"} + (run == 0 ? "2" : "4");
      stage::StageRuntimeTestHooks hooks;
      hooks.hull_partition_bits = run == 0 ? 2 : 4;
      hooks.hull_finish_ranges = 1;
      stage::set_stage_runtime_test_hooks(&hooks);
      StageProgramBuilder b;
      build_chain(b, Shape::kKeyless, false, false);
      auto const result = executor.run(b, {{kInput, t.whole}}, nullptr);
      stage::set_stage_runtime_test_hooks(nullptr);
      expect(check, result, want);
      folded[run] = hooks.hull.folded_parts;
      std::printf("[%s] %llu parts folded, at most %llu held\n", check.c_str(),
                  static_cast<unsigned long long>(folded[run]),
                  static_cast<unsigned long long>(hooks.hull.held_parts));
      ++g_checks;
      CHECK(hooks.hull.held_parts == 1, "[%s] %llu parts held at once", check.c_str(),
            static_cast<unsigned long long>(hooks.hull.held_parts));
    }
    ++g_checks;
    CHECK(folded[0] >= 2 && folded[1] >= 4 * folded[0], "parts folded: %llu, then %llu",
          static_cast<unsigned long long>(folded[0]),
          static_cast<unsigned long long>(folded[1]));
  }
};

}

int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  {
    Executor executor{context};
    ChainSuite suite{executor};
    auto const rows = chain_rows();
    // The Float64 chains must see an outer group whose arguments are all
    // NULL and inner groups that mix NULL and non-NULL arguments.
    std::map<std::pair<I32, I32>, std::pair<int, int>> nulls;
    for (std::size_t row = 0; row < rows.size(); ++row) {
      auto& [null, valid] = nulls[{rows.a[row], rows.b[row]}];
      ++(rows.p[row] ? valid : null);
    }
    auto const mixed = std::count_if(nulls.begin(), nulls.end(), [](auto const& group) {
      return group.second.first != 0 && group.second.second != 0;
    });
    auto const kinds = model(rows, Shape::kKinds, false);
    auto const all_null = std::count_if(kinds.rows.begin(), kinds.rows.end(),
                                        [](auto const& row) { return !row[1] && !row[2]; });
    ++g_checks;
    CHECK(mixed != 0 && all_null == 1 && kinds.rows.size() > 2,
          "Float64 NULL coverage: %zd mixed inner groups, %zd all-NULL outer groups",
          static_cast<std::ptrdiff_t>(mixed), static_cast<std::ptrdiff_t>(all_null));
    std::printf("Float64 arguments: %zd inner groups mix NULL, %zd outer group all NULL\n",
                static_cast<std::ptrdiff_t>(mixed), static_cast<std::ptrdiff_t>(all_null));
    Table t(context, rows);
    sections("by_a", [&] { suite.chain("by_a", t, rows, Shape::kByA, false); });
    sections("keyless", [&] { suite.chain("keyless", t, rows, Shape::kKeyless, false); });
    sections("by_count", [&] { suite.chain("by_count", t, rows, Shape::kByCount, false); });
    sections("by_a_projected",
             [&] { suite.chain("by_a_projected", t, rows, Shape::kByA, false, true); });
    sections("keyless_projected",
             [&] { suite.chain("keyless_projected", t, rows, Shape::kKeyless, false, true); });
    sections("three_level",
             [&] { suite.chain("three_level", t, rows, Shape::kThreeLevel, false); });
    sections("three_level_projected",
             [&] {
               suite.chain("three_level_projected", t, rows, Shape::kThreeLevel, false, true);
             });
    // The costliest shapes in shares of their modes, one section each.
    auto const shares = [&](char const* name, std::size_t parts, Shape shape, bool project) {
      for (std::size_t part = 0; part < parts; ++part) {
        auto const section = std::string{name} + "_" + std::to_string(part);
        sections(section.c_str(), [&] {
          suite.chain(name, t, rows, shape, false, project, part, parts);
        });
      }
    };
    shares("kinds", 2, Shape::kKinds, false);
    shares("kinds_projected", 3, Shape::kKinds, true);
    sections("keyless_inner",
             [&] { suite.chain("keyless_inner", t, rows, Shape::kKeylessInner, false); });
    sections("by_a_none", [&] { suite.chain("by_a_none", t, rows, Shape::kByA, true); });
    sections("keyless_none", [&] { suite.chain("keyless_none", t, rows, Shape::kKeyless, true); });
    sections("kinds_none", [&] { suite.chain("kinds_none", t, rows, Shape::kKinds, true); });
    sections("keyless_inner_none",
             [&] { suite.chain("keyless_inner_none", t, rows, Shape::kKeylessInner, true); });
    shares("ordered_inner", 2, Shape::kOrderedInner, false);
    sections("ordered_inner_none",
             [&] { suite.chain("ordered_inner_none", t, rows, Shape::kOrderedInner, true); });
    sections("retained", [&] { suite.retained(t, rows); });
  }
  sections.finish();
  std::printf("aggregate over aggregate stage programs (host model): %d checks PASS\n",
              g_checks);
  return 0;
}
