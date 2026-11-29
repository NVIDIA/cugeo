// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Public stage execution against input-derived join bags. API observations
// guard indexed clean domains and the batched-readback rule, beside full
// values, NULLs and demanded errors. Tier: every merge.
// Contracts: geometry GPU engineering, "Batched readback" / "Control on the
// device"; root AGENTS.md, "Keep every accelerator".
#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "stage_plan/stage_runtime.hpp"
#include "cugeo_geometry_cuda_test_support/copy_recorder.hpp"

#include <algorithm>
#include <iterator>
#include <optional>
#include <tuple>
#include <vector>

namespace {
namespace stage = cugeo::geometry::cudf::detail::stage;
namespace copies = cugeo::geometry::cuda::test_support;
constexpr std::uint32_t kLeftId = 7300, kLeftKey = 7301, kLeftGeometry = 7302;
constexpr std::uint32_t kPayload = 7303, kRightId = 7310, kRightKey = 7311;
constexpr std::uint32_t kRightGeometry = 7312, kQuotient = 7320;
constexpr std::int64_t kPreserved = 7;
constexpr std::int64_t kRightIds[]{0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 3};
constexpr char const* kPoint = "010100000000000000000000000000000000000000";
constexpr char const* kEmpty = "0101000000000000000000f87f000000000000f87f";
constexpr char const* kBox =
    "01030000000100000005000000000000000000f0bf000000000000f0bf"
    "000000000000f03f000000000000f0bf000000000000f03f000000000000f03f"
    "000000000000f0bf000000000000f03f000000000000f0bf000000000000f0bf";
using Row = std::tuple<std::int64_t, std::optional<std::int64_t>,
                       std::optional<std::int64_t>>;

std::uint64_t f64(StageProgramBuilder& b, double value) {
  return b.literal(sb::float64(false), true, sb::float_bits(value));
}
std::uint64_t integer(StageProgramBuilder& b, std::int64_t value) {
  return b.literal(sb::int64(false), true, sb::signed_bits(value));
}
std::uint64_t equal(StageProgramBuilder& b, std::uint64_t a, std::uint64_t c) {
  return sb::compare(b, "core:equal", "int64", {a, c});
}
std::uint64_t less(StageProgramBuilder& b, std::uint64_t a, std::uint64_t c) {
  return sb::compare(b, "core:less_than", "int64", {a, c});
}

cugeo_geometry_cudf_table* left_table(Context const& context, bool rejected,
                        std::size_t first = 0, std::size_t last = kPreserved) {
  std::vector<std::optional<std::int64_t>> ids, keys, payload;
  std::vector<char const*> points;
  for (auto row = first; row < last; ++row) {
    auto const id = static_cast<std::int64_t>(row);
    ids.emplace_back(id);
    keys.emplace_back(rejected ? id : 0);
    payload.push_back(id % 3 == 0 ? std::nullopt : std::optional{-id});
    points.push_back(rejected && id == 2 ? "0101000000"
                     : rejected && id == 5 ? nullptr
                     : rejected && id == 6 ? kEmpty : kPoint);
  }
  TableImport table(context, ids.size());
  table.fixed(kLeftId, "left_id", sb::int64(false), ids);
  table.fixed(kLeftKey, "left_key", sb::int64(false), keys);
  table.fixed(kPayload, "payload", sb::int64(true), payload);
  auto rejections = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_decode_rejections);
  table.geometry(kLeftGeometry, "point", true,
                 decode_wkb(context, points, CUGEO_GEOMETRY_CUDA_POINT, 0, nullptr,
                            CUGEO_GEOMETRY_CUDA_FAMILY_POINT, rejected ? &rejections : nullptr),
                 0, std::nullopt, std::nullopt, rejected ? &rejections : nullptr);
  auto* result = table.import("demand_left", "demand_left_rows");
  if (rejections.rejected_owner != nullptr)
    cugeo_geometry_cudf_external_owner_release(rejections.rejected_owner);
  return result;
}

cugeo_geometry_cudf_table* right_table(Context const& context, std::size_t first,
                         std::size_t last, bool metadata) {
  std::vector<std::optional<std::int64_t>> ids, keys;
  std::vector<char const*> boxes;
  for (auto row = first; row < last; ++row) {
    ids.emplace_back(metadata ? static_cast<std::int64_t>(row) : kRightIds[row]);
    keys.emplace_back(metadata ? static_cast<std::int64_t>(row) : 0);
    boxes.push_back(metadata && row == 2 ? nullptr : kBox);
  }
  TableImport table(context, ids.size());
  table.fixed(kRightId, "right_id", sb::int64(false), ids);
  table.fixed(kRightKey, "right_key", sb::int64(false), keys);
  table.geometry(kRightGeometry, "box", true,
                 decode_wkb(context, boxes, CUGEO_GEOMETRY_CUDA_REGION, 0, nullptr,
                            CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON));
  return table.import("demand_right", "demand_right_rows");
}

std::uint64_t read_left(StageProgramBuilder& b) {
  return b.read("demand_left", "demand_left_rows",
                {{kLeftId, "left_id", sb::int64(false)},
                 {kLeftKey, "left_key", sb::int64(false)},
                 {kPayload, "payload", sb::int64(true)},
                 {kLeftGeometry, "point", sb::binary(true)}});
}
std::uint64_t read_right(StageProgramBuilder& b) {
  return b.read("demand_right", "demand_right_rows",
                {{kRightId, "right_id", sb::int64(false)},
                 {kRightKey, "right_key", sb::int64(false)},
                 {kRightGeometry, "box", sb::binary(true)}});
}

void program(StageProgramBuilder& b, std::uint32_t join_kind, bool spatial,
               bool metadata, bool demand_error) {
  auto left = read_left(b);
  auto right = read_right(b);
  if (metadata && !demand_error) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const bad = equal(b, b.field_in(left, kLeftId), integer(b, 2));
    left = b.filter(left, b.call("core:not", "boolean", {bad}, sb::boolean(false)));
  }
  if (metadata && !spatial) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const denominator = sb::to_float64(b, b.field_in(right, kRightId));
    auto const division = b.call("core:divide", "float64_checked",
                                 {f64(b, 1), denominator}, sb::float64(false));
    auto const positive = sb::compare(b, "core:less_than", "float64", {f64(b, 0), division});
    right = b.filter(right, positive);
    if (!demand_error) {
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      right = b.filter(right, less(b, integer(b, 0), b.field_in(right, kRightId)));
    }
  }
  if (!metadata) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const denominator = sb::to_float64(b, b.field_in(right, kRightId));
    auto const division = b.call("core:divide", "float64_checked",
                                 {f64(b, 1), denominator}, sb::float64(false));
    right = b.project(right,
        {b.field_in(right, kRightId), b.field_in(right, kRightKey),
         b.field_in(right, kRightGeometry), division},
        {{kRightId, "right_id", sb::int64(false)}, {kRightKey, "right_key", sb::int64(false)},
         {kRightGeometry, "box", sb::binary(true)}, {kQuotient, "quotient", sb::float64(false)}});
  }
  b.begin_stage(spatial ? CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN : CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN,
                CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  auto condition = spatial
      ? b.call("spatial:intersects", "geometry_geometry",
               {sb::geom_from_wkb(b, b.field_in(left, kLeftGeometry), sb::kPointFamily),
                sb::geom_from_wkb(b, b.field_in(right, kRightGeometry), sb::kRegionFamilies)},
               sb::boolean(true))
      : equal(b, b.field_in(left, kLeftKey), b.field_in(right, kRightKey));
  if (!metadata) {
    auto const l = b.field_in(left, kLeftId), r = b.field_in(right, kRightId);
    auto const positive = sb::compare(b, "core:less_than", "float64",
                                       {f64(b, 0), b.field_in(right, kQuotient)});
    auto const residual = b.call("core:case_when", "searched_value",
        {equal(b, r, integer(b, 0)), positive, equal(b, l, r)}, sb::boolean(false));
    condition = sb::and_(b, condition,
                          sb::and_(b, less(b, l, integer(b, 5)), residual));
  }
  auto joined = b.join(left, right, condition, join_kind);
  if (!metadata) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const key = b.field_in(joined,
        join_kind == CUGEO_GEOMETRY_CUDF_JOIN_LEFT && !demand_error ? kRightId : kLeftId);
    joined = b.filter(joined, demand_error ? equal(b, key, integer(b, 0))
                                          : less(b, integer(b, 0), key));
  }
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  std::vector<std::uint64_t> items{b.field_in(joined, kLeftId)};
  std::vector<sb::FieldSpec> fields{{7400, "left_id", sb::int64(false)}};
  if (join_kind == CUGEO_GEOMETRY_CUDF_JOIN_INNER || join_kind == CUGEO_GEOMETRY_CUDF_JOIN_LEFT) {
    auto const value = b.field_in(joined, kRightId);
    items.push_back(value);
    fields.push_back({7401, "right_id", b.occurrence_type(value)});
  }
  items.push_back(b.field_in(joined, kPayload));
  fields.push_back({7402, "payload", sb::int64(true)});
  b.result(b.project(joined, items, fields));
}

std::vector<Row> expected(std::uint32_t kind, bool metadata, bool spatial) {
  std::vector<Row> result;
  for (std::int64_t left = 0; left < kPreserved; ++left) {
    if ((metadata && left == 2) || (!metadata && left == 0)) continue;
    auto const payload = left % 3 == 0 ? std::nullopt : std::optional{-left};
    std::vector<std::int64_t> matches;
    auto const right_rows = metadata ? (spatial ? std::size_t{3} : std::size_t{6}) : std::size(kRightIds);
    for (std::size_t row = 0; row < right_rows; ++row) {
      auto const right = metadata ? static_cast<std::int64_t>(row) : kRightIds[row];
      if (metadata ? (spatial ? left < 5 && row != 2 : right != 0 && left == right)
                   : left < 5 && right == left)
        matches.push_back(right);
    }
    if (kind == CUGEO_GEOMETRY_CUDF_JOIN_INNER || kind == CUGEO_GEOMETRY_CUDF_JOIN_LEFT) {
      for (auto const right : matches) result.emplace_back(left, right, payload);
      if (metadata && kind == CUGEO_GEOMETRY_CUDF_JOIN_LEFT && matches.empty())
        result.emplace_back(left, std::nullopt, payload);
    } else if ((kind == CUGEO_GEOMETRY_CUDF_JOIN_SEMI) == !matches.empty()) {
      result.emplace_back(left, std::nullopt, payload);
    }
  }
  std::sort(result.begin(), result.end());
  return result;
}

void compare(Run const& run, std::uint32_t kind, std::vector<Row> const& want) {
  CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && run.result.has_value(), "join status %d %s",
        run.status, run.message.c_str());
  auto const& output = *run.result;
  auto const pairs = kind == CUGEO_GEOMETRY_CUDF_JOIN_INNER || kind == CUGEO_GEOMETRY_CUDF_JOIN_LEFT;
  CHECK(output.columns.size() == (pairs ? 3U : 2U), "complete result columns");
  for (auto const& column : output.columns)
    CHECK(column.logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64, "result types");
  std::vector<Row> rows;
  for (std::size_t i = 0; i < output.rows; ++i) {
    CHECK(output.columns[0].valid(i), "left identity is present");
    auto const value = [&](std::size_t at) -> std::optional<std::int64_t> {
      return output.columns[at].valid(i) ? std::optional{output.columns[at].integer(i)}
                                         : std::nullopt;
    };
    rows.emplace_back(output.columns[0].integer(i), pairs ? value(1) : std::nullopt,
                      value(pairs ? 2 : 1));
  }
  std::sort(rows.begin(), rows.end());
  CHECK(rows == want, "full independent join bag");
  ++g_checks;
}

// With `only_streamed`, only the runs of that streaming mode.
void joins(Context const& context, bool metadata, bool spatial,
           std::optional<bool> only_streamed = std::nullopt) {
  Executor executor(context);
  auto* left = left_table(context, metadata);
  auto const count = metadata ? (spatial ? std::size_t{3} : std::size_t{6}) : std::size(kRightIds);
  auto* whole = right_table(context, 0, count, metadata);
  Chunks chunks;
  auto const stream_left = metadata && spatial;
  chunks.input_id = stream_left ? "demand_left" : "demand_right";
  chunks.total_rows = stream_left ? kPreserved : count;
  std::vector<std::size_t> bounds;
  for (std::size_t row = 0; row < chunks.total_rows; row += 3)
    bounds.push_back(row);
  bounds.push_back(chunks.total_rows);
  append_chunks(chunks, bounds, [&](auto first, auto last) {
    return stream_left ? left_table(context, true, first, last)
                        : right_table(context, first, last, metadata);
  });
  for (auto const kind : {CUGEO_GEOMETRY_CUDF_JOIN_INNER, CUGEO_GEOMETRY_CUDF_JOIN_LEFT, CUGEO_GEOMETRY_CUDF_JOIN_SEMI, CUGEO_GEOMETRY_CUDF_JOIN_ANTI}) {
    if (!metadata && kind == CUGEO_GEOMETRY_CUDF_JOIN_INNER) continue;
    for (auto const streamed : {false, true}) for (auto const page : {1, 3}) {
      if (only_streamed && *only_streamed != streamed) continue;
      stage::StageRuntimeTestHooks hooks;
      hooks.spatial_join_page_capacity = page;
      stage::set_stage_runtime_test_hooks(&hooks);
      copies::observe_device_downloads(kPreserved * sizeof(std::int64_t));
      std::uint64_t downloads{};
      executor.after_execute = [&] { downloads = copies::observed_device_downloads().copies; };
      StageProgramBuilder builder;
      program(builder, kind, spatial, metadata, false);
      auto const run = executor.run(builder, {{"demand_left", left}, {"demand_right", whole}},
                                      streamed ? &chunks : nullptr);
      executor.after_execute = {};
      stage::set_stage_runtime_test_hooks(nullptr);
      copies::observe_device_downloads(0);
      compare(run, kind, expected(kind, metadata, spatial));
      if (metadata && spatial)
        CHECK(hooks.spatial_join_index_pairs != 0, "clean selected rows retain the index");
      if (metadata && !spatial) {
        CHECK(hooks.equi_join_pairs != 0, "clean keyed membership was exercised");
        CHECK(hooks.equi_join_pairs <= kPreserved + count,
              "clean key-only membership must avoid the input product: %llu pairs",
              static_cast<unsigned long long>(hooks.equi_join_pairs));
      }
      if (metadata) {
        StageProgramBuilder demanded;
        program(demanded, kind, spatial, true, true);
        auto const failed = executor.run(demanded,
            {{"demand_left", left}, {"demand_right", whole}}, streamed ? &chunks : nullptr);
        CHECK(failed.status == (spatial ? CUGEO_GEOMETRY_CUDF_INVALID_WKB : CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO) &&
                  !failed.result.has_value(),
              "required malformed record status %d %s", failed.status, failed.message.c_str());
        ++g_checks;
      }
      if (!metadata) {
        // At most one list entry plus one witness row per failing pair.
        // The batched-readback rule excludes a preserved-name read per page.
        auto const bad_pairs = static_cast<std::uint64_t>(std::min<std::int64_t>(5, kPreserved)) *
            static_cast<std::uint64_t>(std::count(std::begin(kRightIds), std::end(kRightIds), 0));
        auto const appended = 2 * bad_pairs;
        CHECK(downloads != 0, "canonical witness compaction was exercised");
        CHECK(downloads <= 2 + (2 * kPreserved + appended) / kPreserved,
              "preserved-name downloads %llu", static_cast<unsigned long long>(downloads));
        StageProgramBuilder demanded;
        program(demanded, kind, spatial, false, true);
        auto const failed = executor.run(demanded,
            {{"demand_left", left}, {"demand_right", whole}}, streamed ? &chunks : nullptr);
        CHECK(failed.status == CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO && !failed.result.has_value(),
              "required fault status %d %s", failed.status, failed.message.c_str());
        ++g_checks;
      }
    }
  }
  for (auto* table : chunks.tables) cugeo_geometry_cudf_table_release(table);
  cugeo_geometry_cudf_table_release(whole);
  cugeo_geometry_cudf_table_release(left);
}

void membership_joins(Context const& context, bool spatial, std::size_t rejected) {
  std::vector<std::int64_t> ids(rejected, -1);
  for (std::int64_t id = 0; id < kPreserved; ++id) ids.push_back(id);
  ids.push_back(3);
  auto table = [&](std::size_t first, std::size_t last) {
    TableImport input(context, last - first);
    std::vector<std::optional<std::int64_t>> values, keys(last - first, 0);
    std::vector<char const*> boxes(last - first, kBox);
    for (auto row = first; row < last; ++row) values.emplace_back(ids[row]);
    input.fixed(kRightId, "right_id", sb::int64(false), values);
    input.fixed(kRightKey, "right_key", sb::int64(false), keys);
    input.geometry(kRightGeometry, "box", true,
        decode_wkb(context, boxes, CUGEO_GEOMETRY_CUDA_REGION, 0, nullptr, CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON));
    return input.import("demand_right", "demand_right_rows");
  };
  auto* left = left_table(context, false);
  auto* right = table(0, ids.size());
  Chunks chunks;
  chunks.input_id = "demand_right";
  chunks.total_rows = ids.size();
  append_chunks(chunks, std::vector<std::size_t>{0, rejected, ids.size()}, table);
  Executor executor(context);
  auto observed_compaction = false;
  for (auto const kind : {CUGEO_GEOMETRY_CUDF_JOIN_LEFT, CUGEO_GEOMETRY_CUDF_JOIN_SEMI, CUGEO_GEOMETRY_CUDF_JOIN_ANTI}) {
    for (auto const streamed : {false, true}) for (auto const capacity : {1, 3}) {
      auto build = [&](StageProgramBuilder& b, bool demanded) {
        auto l = read_left(b), r = read_right(b);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const denominator = b.call("core:add", "float64",
            {sb::to_float64(b, b.field_in(r, kRightId)), f64(b, 1)}, sb::float64(false));
        auto const quotient = b.call("core:divide", "float64_checked",
            {f64(b, 1), denominator}, sb::float64(false));
        r = b.filter(r, sb::compare(b, "core:less_than", "float64", {f64(b, 0), quotient}));
        if (demanded) {
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          r = b.filter(r, less(b, b.field_in(r, kRightId), integer(b, 0)));
        }
        b.begin_stage(spatial ? CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN : CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN,
                      CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
        auto const predicate = spatial
            ? b.call("spatial:intersects", "geometry_geometry",
                {sb::geom_from_wkb(b, b.field_in(l, kLeftGeometry), sb::kPointFamily),
                 sb::geom_from_wkb(b, b.field_in(r, kRightGeometry), sb::kRegionFamilies)},
                sb::boolean(true))
            : equal(b, b.field_in(l, kLeftKey), b.field_in(r, kRightKey));
        auto joined = b.join(l, r, predicate, kind);
        if (kind == CUGEO_GEOMETRY_CUDF_JOIN_LEFT && !demanded) {
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          joined = b.filter(joined, less(b, integer(b, -1), b.field_in(joined, kRightId)));
        }
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        std::vector<std::uint64_t> items{b.field_in(joined, kLeftId)};
        std::vector<sb::FieldSpec> fields{{7400, "left_id", sb::int64(false)}};
        if (kind == CUGEO_GEOMETRY_CUDF_JOIN_LEFT) {
          auto const value = b.field_in(joined, kRightId);
          items.push_back(value);
          fields.push_back({7401, "right_id", b.occurrence_type(value)});
        }
        items.push_back(b.field_in(joined, kPayload));
        fields.push_back({7402, "payload", sb::int64(true)});
        b.result(b.project(joined, items, fields));
      };
      std::vector<Row> want;
      for (std::int64_t id = 0; id < kPreserved; ++id) {
        auto const payload = id % 3 == 0 ? std::nullopt : std::optional{-id};
        if (kind == CUGEO_GEOMETRY_CUDF_JOIN_LEFT) {
          for (auto const value : ids) if (value >= 0) want.emplace_back(id, value, payload);
        } else if (kind == CUGEO_GEOMETRY_CUDF_JOIN_SEMI) {
          want.emplace_back(id, std::nullopt, payload);
        }
      }
      std::sort(want.begin(), want.end());
      stage::StageRuntimeTestHooks hooks;
      hooks.spatial_join_page_capacity = capacity;
      stage::set_stage_runtime_test_hooks(&hooks);
      copies::observe_device_downloads(kPreserved * sizeof(std::int64_t));
      std::uint64_t downloads{};
      executor.after_execute = [&] { downloads = copies::observed_device_downloads().copies; };
      StageProgramBuilder b;
      build(b, false);
      auto const result = executor.run(b, {{"demand_left", left}, {"demand_right", right}},
                                      streamed ? &chunks : nullptr);
      executor.after_execute = {};
      copies::observe_device_downloads(0);
      stage::set_stage_runtime_test_hooks(nullptr);
      compare(result, kind, want);
      CHECK((spatial ? hooks.spatial_join_pairs : hooks.equi_join_pairs) != 0,
            "membership join pairs exercised");
      // Batched readback amortizes preserved-name copies over page-local work,
      // even when the same input witness is larger than the preserved domain.
      auto const pairs = static_cast<std::uint64_t>(kPreserved) * rejected;
      observed_compaction = observed_compaction || downloads != 0;
      CHECK(downloads <= 2 + (2 * kPreserved + 2 * pairs + rejected) / kPreserved,
            "right membership preserved-name downloads %llu", static_cast<unsigned long long>(downloads));
      std::printf("membership spatial %d kind %u streamed %d capacity %d rejected %zu downloads %llu\n",
          spatial, kind, streamed, capacity, rejected, static_cast<unsigned long long>(downloads));
      std::fflush(stdout);
      StageProgramBuilder required;
      build(required, true);
      auto const failed = executor.run(required,
          {{"demand_left", left}, {"demand_right", right}}, streamed ? &chunks : nullptr);
      CHECK(failed.status == CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO && !failed.result.has_value(),
            "required right membership status %d %s", failed.status, failed.message.c_str());
      ++g_checks;
    }
  }
  CHECK(observed_compaction, "canonical membership compaction exercised");
  for (auto* item : chunks.tables) cugeo_geometry_cudf_table_release(item);
  cugeo_geometry_cudf_table_release(right);
  cugeo_geometry_cudf_table_release(left);
}

void subset_payload(Context const& parent) {
  constexpr std::size_t rows = 257, width = 4, chars = 4096;
  constexpr std::uint32_t id_field = 7500, denominator_field = 7501;
  constexpr std::uint32_t first_field = 7502, expected_field = 7503, payload_field = 7510;
  constexpr char const* names[]{"description", "category", "comment", "source"};
  CurrentContext current(parent.cuda());
  CUmemoryPool pool{};
  cuda_check(cuDeviceGetDefaultMemPool(&pool, parent.info.device_ordinal));
  for (auto const proper : {false, true}) for (int shape = 0; shape < 3; ++shape) {
    std::uint64_t bytes[2]{};
    for (int guarded = 0; guarded < 2; ++guarded) {
      ApplicationAllocator allocator(pool);
      auto callbacks = allocator.callbacks();
      ContextResources resources;
      resources.device_allocator = &callbacks;
      {
        Context context(resources);
        TableImport input(context, rows);
        std::vector<std::optional<std::int64_t>> ids;
        std::vector<std::optional<double>> denominator, first, want;
        std::vector<sb::FieldSpec> fields{
            {id_field, "id", sb::int64(false)},
            {denominator_field, "denominator", sb::float64(false)},
            {first_field, "first_value", sb::float64(true)},
            {expected_field, "expected", sb::float64(false)}};
        for (std::size_t row = 0; row < rows; ++row) {
          auto const selected = !proper || row < rows / 2;
          ids.emplace_back(row);
          denominator.emplace_back(selected ? 1 : 0);
          first.push_back(selected ? std::nullopt : std::optional{42.0});
          want.emplace_back(shape == 0 || selected ? 1.0 : shape == 1 ? -1.0 : 42.0);
        }
        input.fixed(id_field, "id", sb::int64(false), ids);
        input.fixed(denominator_field, "denominator", sb::float64(false), denominator);
        input.fixed(first_field, "first_value", sb::float64(true), first);
        input.fixed(expected_field, "expected", sb::float64(false), want);
        std::vector<std::vector<std::string>> text(width);
        for (std::size_t field = 0; field < width; ++field) {
          std::vector<char const*> values;
          text[field].reserve(rows);
          for (std::size_t row = 0; row < rows; ++row) {
            text[field].push_back(std::to_string(row) + ':' +
                                   std::string(chars, static_cast<char>('a' + field)));
            values.push_back(row % 11 == 0 ? nullptr : text[field].back().c_str());
          }
          input.text(payload_field + field, names[field], sb::text(true), values);
          fields.push_back({payload_field + static_cast<std::uint32_t>(field), names[field],
                             sb::text(true)});
        }
        auto* table = input.import("wide_rows", "wide_row_domain");
        StageProgramBuilder b;
        auto relation = b.read("wide_rows", "wide_row_domain", fields);
        auto const taken = [&] {
          auto const id = b.field_in(relation, id_field);
          return proper ? less(b, id, integer(b, rows / 2))
                        : sb::not_(b, less(b, id, integer(b, 0)));
        };
        auto const divided = [&] {
          return b.call("core:divide", "float64_checked",
              {f64(b, 1), b.field_in(relation, denominator_field)}, sb::float64(false));
        };
        if (shape == 0) {
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          auto const selected = taken();
          auto const condition = guarded ? sb::and_(b, selected,
              sb::compare(b, "core:less_than", "float64", {f64(b, 0), divided()})) : selected;
          relation = b.filter(relation, condition);
        }
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const value = [&] {
          if (!guarded || shape == 0) return b.field_in(relation, expected_field);
          if (shape == 1)
            return b.call("core:case_when", "searched_float64",
                            {taken(), divided(), f64(b, -1)}, sb::float64(false));
          return b.call("core:coalesce", "coalesce_float64",
                          {b.field_in(relation, first_field), divided()}, sb::float64(false));
        }();
        std::vector<std::uint64_t> items{b.field_in(relation, id_field), value};
        std::vector<sb::FieldSpec> outputs{{7600, "id", sb::int64(false)},
                                           {7601, "value", sb::float64(false)}};
        for (std::size_t field = 0; field < width; ++field) {
          items.push_back(b.field_in(relation, payload_field + field));
          outputs.push_back({7610 + static_cast<std::uint32_t>(field), names[field], sb::text(true)});
        }
        b.result(b.project(relation, items, outputs));
        Executor executor(context);
        auto const before = allocator.allocated_bytes.load();
        executor.after_execute = [&] { bytes[guarded] = allocator.allocated_bytes.load() - before; };
        auto const result = executor.run(b, {{"wide_rows", table}});
        CHECK(result.status == CUGEO_GEOMETRY_CUDF_SUCCESS && result.result.has_value(),
              "wide shape %d proper %d guarded %d status %d %s", shape, proper, guarded,
              result.status, result.message.c_str());
        auto const& output = *result.result;
        auto const kept = shape == 0 && proper ? rows / 2 : rows;
        CHECK(output.rows == kept && output.columns.size() == 2 + width, "complete wide rows");
        CHECK(output.columns[0].logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 &&
                  output.columns[1].logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, "wide scalar types");
        for (std::size_t row = 0; row < kept; ++row) {
          CHECK(output.columns[0].integer(row) == static_cast<std::int64_t>(row) &&
                    output.columns[1].valid(row) &&
                    output.columns[1].fixed<double>(row) == *want[row], "wide scalar values");
          for (std::size_t field = 0; field < width; ++field) {
            auto const& column = output.columns[2 + field];
            CHECK(column.logical == CUGEO_GEOMETRY_CUDF_TYPE_TEXT && column.valid(row) == (row % 11 != 0),
                  "wide payload type and NULL");
            if (column.valid(row)) CHECK(column.text(row) == text[field][row], "whole payload");
          }
        }
        ++g_checks;
        cugeo_geometry_cudf_table_release(table);
      }
      CHECK(allocator.live == 0 && allocator.releases == 1, "application allocator released");
    }
    // Only the scalar operand's fields may be copied for a guard. The same
    // output's direct spelling supplies its unavoidable allocation baseline;
    // a quarter of the input payload leaves room for scalar masks and maps.
    CHECK(bytes[1] <= bytes[0] + width * rows * chars / 4,
          "unread payload copied: shape %d proper %d direct %llu guarded %llu", shape, proper,
          static_cast<unsigned long long>(bytes[0]), static_cast<unsigned long long>(bytes[1]));
    std::printf("wide shape %d proper %d allocations direct %llu guarded %llu\n", shape, proper,
                static_cast<unsigned long long>(bytes[0]), static_cast<unsigned long long>(bytes[1]));
  }
}

void metric_subset_fields(Context const& context) {
  constexpr std::uint32_t id_field = 7700, a_field = 7701, b_field = 7702;
  auto const table = [&](std::size_t first, std::size_t last) {
    TableImport input(context, last - first);
    std::vector<std::optional<std::int64_t>> ids;
    std::vector<char const*> a, c;
    for (auto row = first; row < last; ++row) {
      ids.emplace_back(row);
      a.push_back(row == 4 ? nullptr : row == 5 ? kEmpty : kPoint);
      c.push_back(row == 3 ? nullptr : row == 4 ? kEmpty : kPoint);
    }
    input.fixed(id_field, "id", sb::int64(false), ids);
    input.geometry(a_field, "a", true,
                    decode_wkb(context, a, CUGEO_GEOMETRY_CUDA_POINT, 0, nullptr, CUGEO_GEOMETRY_CUDA_FAMILY_POINT));
    input.geometry(b_field, "b", true,
                    decode_wkb(context, c, CUGEO_GEOMETRY_CUDA_POINT, 0, nullptr, CUGEO_GEOMETRY_CUDA_FAMILY_POINT));
    return input.import("metric_rows", "metric_row_domain");
  };
  auto* whole = table(0, 7);
  Executor executor(context);
  for (auto const chunk : {0, 1, 7}) {
    Chunks chunks;
    chunks.input_id = "metric_rows";
    chunks.total_rows = 7;
    if (chunk != 0) {
      std::vector<std::size_t> bounds;
      for (std::size_t row = 0; row < 7; row += chunk) bounds.push_back(row);
      bounds.push_back(7);
      append_chunks(chunks, bounds, table);
    }
    for (auto const required : {false, true}) {
      StageProgramBuilder b;
      auto relation = b.read("metric_rows", "metric_row_domain",
          {{id_field, "id", sb::int64(false)}, {a_field, "a", sb::binary(true)},
           {b_field, "b", sb::binary(true)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const id = b.field_in(relation, id_field);
      auto const first = sb::geom_from_wkb(b, b.field_in(relation, a_field), sb::kPointFamily);
      auto const other = sb::geom_from_wkb(b, b.field_in(relation, b_field), sb::kPointFamily);
      auto const denominator = sb::to_float64(b, id);
      auto const divided = b.call("core:divide", "float64_checked",
                                  {f64(b, 1), denominator}, sb::float64(false));
      auto const distance = sb::distance(b, first, first);
      auto const value = b.call("core:add", "float64",
          {divided, distance}, sb::float64(true));
      auto const positive = sb::and_(b,
          sb::compare(b, "core:less_than", "float64", {f64(b, 0), divided}),
          sb::compare(b, "core:less_than", "float64", {f64(b, -1), distance}));
      auto const guarded = b.call("core:case_when", "searched_float64",
          {positive, value, f64(b, 0)}, sb::float64(true));
      auto const selected = b.call("core:case_when", "searched_float64",
          {less(b, id, integer(b, 3)), guarded, f64(b, -1)}, sb::float64(true));
      relation = b.project(relation, {id, selected, sb::distance(b, other, other)},
          {{7800, "id", sb::int64(false)}, {7801, "value", sb::float64(true)},
           {7802, "other_metric", sb::float64(true)}});
      if (!required) {
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        relation = b.filter(relation, less(b, integer(b, 0), b.field_in(relation, 7800)));
      }
      b.result(relation);
      auto const result = executor.run(b, {{"metric_rows", whole}}, chunk != 0 ? &chunks : nullptr);
      if (required) {
        CHECK(result.status == CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO && !result.result.has_value(),
              "required metric subset fault: %d %s", result.status, result.message.c_str());
      } else {
        CHECK(result.status == CUGEO_GEOMETRY_CUDF_SUCCESS && result.result.has_value(),
              "metric subset status %d %s", result.status, result.message.c_str());
        auto const& output = *result.result;
        CHECK(output.rows == 6 && output.columns.size() == 3 &&
                  output.columns[0].logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 &&
                  output.columns[1].logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 &&
                  output.columns[2].logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, "full metric subset types");
        for (std::size_t row = 0; row < output.rows; ++row) {
          auto const id = static_cast<std::int64_t>(row + 1);
          CHECK(output.columns[0].valid(row) && output.columns[0].integer(row) == id &&
                    output.columns[1].valid(row) &&
                    output.columns[1].fixed<double>(row) == (id < 3 ? 1.0 / id : -1),
                "input-derived metric subset values");
          CHECK(output.columns[2].valid(row) == (id != 3 && id != 4), "metric NULL and EMPTY");
          if (output.columns[2].valid(row))
            CHECK(output.columns[2].fixed<double>(row) == 0, "self distance");
        }
      }
      ++g_checks;
    }
    for (auto* item : chunks.tables) cugeo_geometry_cudf_table_release(item);
  }
  cugeo_geometry_cudf_table_release(whole);
}
void column_error_topk(Context const& context) {
  constexpr std::uint32_t id_field = 7900, first_field = 7901, second_field = 7902;
  constexpr std::uint32_t payload_field = 7903, a_field = 7910, b_field = 7911, alias_field = 7912;
  std::vector<std::int64_t> const ids{9, 8, 3, 0, 2, 1, 0};
  auto const table = [&](std::size_t first, std::size_t last) {
    TableImport input(context, last - first);
    std::vector<std::optional<std::int64_t>> keys, payload;
    std::vector<std::optional<double>> a, c;
    for (auto at = first; at < last; ++at) {
      auto const id = ids[at];
      keys.emplace_back(id);
      payload.push_back(id % 2 ? std::nullopt : std::optional{id + 10});
      a.emplace_back(id == 8 ? 0 : 2);
      c.push_back(id == 1 ? std::nullopt : std::optional{id == 9 ? 0.0 : 4.0});
    }
    input.fixed(id_field, "id", sb::int64(false), keys);
    input.fixed(first_field, "first_denominator", sb::float64(false), a);
    input.fixed(second_field, "second_denominator", sb::float64(true), c);
    input.fixed(payload_field, "payload", sb::int64(true), payload);
    return input.import("error_columns", "error_column_rows");
  };
  auto* whole = table(0, ids.size());
  for (auto const chunk : {0, 1, 3}) {
    Chunks chunks;
    chunks.input_id = "error_columns";
    chunks.total_rows = ids.size();
    if (chunk != 0) {
      std::vector<std::size_t> bounds;
      for (std::size_t row = 0; row < ids.size(); row += chunk) bounds.push_back(row);
      bounds.push_back(ids.size());
      append_chunks(chunks, bounds, table);
    }
    for (int mode = 0; mode < 5; ++mode) {
      StageProgramBuilder b;
      auto rows = b.read("error_columns", "error_column_rows",
          {{id_field, "id", sb::int64(false)},
           {first_field, "first_denominator", sb::float64(false)},
           {second_field, "second_denominator", sb::float64(true)},
           {payload_field, "payload", sb::int64(true)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const a = b.call("core:divide", "float64_checked",
          {f64(b, 8), b.field_in(rows, first_field)}, sb::float64(false));
      auto const c = b.call("core:divide", "float64_checked",
          {f64(b, 20), b.field_in(rows, second_field)}, sb::float64(true));
      rows = b.project(rows, {b.field_in(rows, id_field), a, c, a,
                               b.field_in(rows, payload_field)},
          {{id_field, "id", sb::int64(false)}, {a_field, "a", sb::float64(false)},
           {b_field, "b", sb::float64(true)}, {alias_field, "alias", sb::float64(false)},
           {payload_field, "payload", sb::int64(true)}});
      auto const target = mode == 1 || mode == 3 ? 8 : 9;
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
      auto const id = b.field_in(rows, id_field);
      std::vector<sb::KeySpec> keys{{id, false, false}};
      if (mode != 0) {
        auto const priority = b.call("core:case_when", "searched_value",
            {equal(b, id, integer(b, target)), integer(b, 0), integer(b, 1)}, sb::int64(false));
        keys.insert(keys.begin(), {priority, false, false});
      }
      rows = b.top_k(rows, keys, mode == 0 ? 3 : 1);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const guarded = [&](std::uint32_t field, int bad_id, double fallback, bool shield,
                                 bool nullable) {
        auto value = b.field_in(rows, field);
        if (shield) value = b.call("core:case_when", "searched_float64",
            {equal(b, b.field_in(rows, id_field), integer(b, bad_id)), f64(b, fallback), value},
            sb::float64(nullable));
        return value;
      };
      b.result(b.project(rows, {b.field_in(rows, id_field),
          guarded(a_field, 8, 42, mode != 1, false),
          guarded(b_field, 9, 43, mode != 2, true),
          guarded(alias_field, 8, 42, mode != 1, false), b.field_in(rows, payload_field)},
          {{id_field, "id", sb::int64(false)}, {a_field, "a", sb::float64(false)},
           {b_field, "b", sb::float64(true)}, {alias_field, "alias", sb::float64(false)},
           {payload_field, "payload", sb::int64(true)}}));
      Executor executor(context);
      auto const result = executor.run(b, {{"error_columns", whole}}, chunk ? &chunks : nullptr);
      if (mode == 1 || mode == 2) {
        CHECK(result.status == CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO && !result.result.has_value(),
              "independent demanded column %d status %d %s", mode, result.status, result.message.c_str());
      } else {
        CHECK(result.status == CUGEO_GEOMETRY_CUDF_SUCCESS && result.result.has_value(),
              "excluded column errors mode %d chunk %d: %d %s", mode, chunk, result.status,
              result.message.c_str());
        auto const& output = *result.result;
        auto expected = mode == 0 ? std::vector<std::int64_t>{0, 0, 1}
                                  : std::vector<std::int64_t>{target};
        CHECK(output.rows == expected.size() && output.columns.size() == 5, "complete TopK rows");
        for (std::size_t row = 0; row < expected.size(); ++row) {
          auto const key = expected[row];
          for (auto const column : {0, 4})
            CHECK(output.columns[column].logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64, "TopK integer types");
          CHECK(output.columns[0].valid(row) && output.columns[0].integer(row) == key,
                "TopK source identity and multiplicity");
          for (auto const column : {1, 2, 3}) {
            auto const valid = column != 2 || key != 1;
            auto const value = column == 2 ? (key == 9 ? 43.0 : 5.0) : (key == 8 ? 42.0 : 4.0);
            CHECK(output.columns[column].logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 &&
                      output.columns[column].valid(row) == valid, "TopK value types and NULL");
            if (valid) CHECK(output.columns[column].fixed<double>(row) == value,
                             "independent arithmetic and guarded alias values");
          }
          CHECK(output.columns[4].valid(row) == (key % 2 == 0), "nullable payload");
          if (key % 2 == 0) CHECK(output.columns[4].integer(row) == key + 10, "complete payload");
        }
      }
      ++g_checks;
    }
    for (auto* item : chunks.tables) cugeo_geometry_cudf_table_release(item);
  }
  cugeo_geometry_cudf_table_release(whole);
}
}

int main(int argc, char** argv) {
  Sections sections(argc, argv);
  Context context;
  copies::sdk_image_anchor.store(reinterpret_cast<void const*>(&cugeo_geometry_cudf_execute));
  sections("metadata_clean", [&] { joins(context, true, true); });
  sections("metadata_equi", [&] { joins(context, true, false); });
  for (auto const streamed : {false, true}) {
    auto const mode = std::string(streamed ? "_streamed" : "_resident");
    sections(("spatial_preserving" + mode).c_str(), [&] { joins(context, false, true, streamed); });
    sections(("equi_preserving" + mode).c_str(), [&] { joins(context, false, false, streamed); });
  }
  sections("spatial_membership_0", [&] { membership_joins(context, true, std::size_t{kPreserved + 2}); });
  sections("spatial_membership_1", [&] { membership_joins(context, true, std::size_t{32}); });
  sections("equi_membership", [&] {
    for (auto const rejected : {std::size_t{kPreserved + 2}, std::size_t{32}})
      membership_joins(context, false, rejected);
  });
  sections("subset_payload", [&] { subset_payload(context); });
  sections("metric_subset_fields", [&] { metric_subset_fields(context); });
  sections("column_error_topk", [&] { column_error_topk(context); });
  sections.finish();
  std::printf("demand resources: %d checks\n", g_checks);
}
