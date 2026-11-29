// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A searched CASE over geometry arms (core:case_when, detail
// searched_geometry) on the GPU through the public C ABI, over the stage
// oracle's `zone_m` table (a Point, a Polygon, a NULL, an EMPTY Point, a
// MultiPolygon, a Point and a Polygon with a hole, decoded as any family).
#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "live_stage_join_support.hpp"
#include "stage_plan/stage_runtime.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr char const* kMixed = "zone_m";
constexpr char const* kMixedRows = "zone_m_rows";
constexpr std::uint32_t kMixedId = 71;
constexpr std::uint32_t kMixedWkb = 72;
constexpr std::uint32_t kOutId = 81;
constexpr std::uint32_t kOutCondition = 82;
constexpr std::uint32_t kOutThen = 83;
constexpr std::uint32_t kOutElse = 84;
constexpr std::uint32_t kOutCase = 85;
constexpr char const* kPoint = "POINT (1 2)";
constexpr char const* kPolygon = "POLYGON ((0 0, 3 0, 3 3, 0 3, 0 0))";

// The root type word of a WKB or EWKB record and its byte order.
std::uint32_t record_word(std::vector<std::uint8_t> const& record) {
  std::uint32_t word{};
  for (std::size_t byte = 0; byte < 4; ++byte) {
    auto const at = record[0] == 1 ? 4 - byte : 1 + byte;
    word = (word << 8) | record[at];
  }
  return word;
}

// The root SRID of hex WKB or EWKB `text`, 0 without the EWKB SRID flag.
std::int32_t record_srid(char const* text) {
  auto const record = *unhex(text);
  if ((record_word(record) & 0x20000000u) == 0) return 0;
  std::uint32_t srid{};
  for (std::size_t byte = 0; byte < 4; ++byte) {
    auto const at = record[0] == 1 ? 8 - byte : 5 + byte;
    srid = (srid << 8) | record[at];
  }
  return static_cast<std::int32_t>(srid);
}

// `record` as ISO WKB writes it: the root's EWKB SRID flag and SRID removed.
std::vector<std::uint8_t> iso_record(std::vector<std::uint8_t> record) {
  if ((record_word(record) & 0x20000000u) == 0) return record;
  auto const flag = record[0] == 1 ? std::size_t{4} : std::size_t{1};
  record[flag] &= static_cast<std::uint8_t>(~0x20u);
  record.erase(record.begin() + 5, record.begin() + 9);
  return record;
}

cugeo_geometry_cudf_table* import_mixed_rows(Context const& context, std::size_t begin, std::size_t end) {
  TableImport table(context, end - begin);
  std::vector<std::optional<std::int64_t>> ids;
  for (std::size_t z = begin; z < end; ++z) ids.emplace_back(oracle::kZoneMixedId[z]);
  table.fixed<std::int64_t>(kMixedId, "zone_id", sb::int64(false), ids);
  table.geometry(kMixedWkb, "boundary_wkb", true,
                 decode_wkb(context, slice(oracle::kZoneMixedBoundaryWkb, begin, end), CUGEO_GEOMETRY_CUDA_ANY));
  return table.import(kMixed, kMixedRows);
}

enum class Arm : std::uint8_t { kBoundary, kPoint, kPolygon, kNull };
enum class Condition : std::uint8_t { kIdAbove3, kIsEmpty };

struct Shape final {
  char const* name;
  Condition condition;
  Arm then_arm;
  Arm else_arm;
  bool zero_rows;
};

constexpr Shape kShapes[] = {
    {"boundary or Point constant", Condition::kIdAbove3, Arm::kBoundary, Arm::kPoint, false},
    {"Point constant or boundary", Condition::kIdAbove3, Arm::kPoint, Arm::kBoundary, false},
    {"Polygon constant or boundary, NULL condition", Condition::kIsEmpty, Arm::kPolygon,
     Arm::kBoundary, false},
    {"NULL arm or boundary", Condition::kIdAbove3, Arm::kNull, Arm::kBoundary, false},
    {"boundary or NULL arm, NULL condition", Condition::kIsEmpty, Arm::kBoundary, Arm::kNull,
     false},
    {"zero rows", Condition::kIdAbove3, Arm::kBoundary, Arm::kPoint, true},
};

void build(StageProgramBuilder& b, Shape const& shape) {
  auto relation = b.read(kMixed, kMixedRows,
                         {{kMixedId, "zone_id", sb::int64(false)},
                          {kMixedWkb, "boundary_wkb", sb::binary(true)}});
  if (shape.zero_rows) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    relation = b.filter(relation, sb::compare(b, "core:less_than", "int64",
                                              {b.field_in(relation, kMixedId),
                                               b.literal(sb::int64(false), true, 0)}));
  }
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const boundary = [&] {
    return sb::geom_from_wkb(b, b.field_in(relation, kMixedWkb),
                             sb::kPointFamily | sb::kRegionFamilies);
  };
  auto const arm = [&](Arm which) {
    switch (which) {
      case Arm::kBoundary: return boundary();
      case Arm::kPoint: return b.literal_geometry(kPoint);
      case Arm::kPolygon: return b.literal_geometry(kPolygon);
      case Arm::kNull: break;
    }
    return b.literal(sb::geometry(sb::kPointFamily, true), false, 0);
  };
  auto const condition = [&] {
    if (shape.condition == Condition::kIsEmpty) return sb::is_empty(b, boundary());
    return sb::compare(b, "core:less_than", "int64",
                       {b.literal(sb::int64(false), true, 3), b.field_in(relation, kMixedId)});
  };
  auto const then_value = arm(shape.then_arm);
  auto const else_value = arm(shape.else_arm);
  auto const nullable = b.occurrence_type(then_value).nullable ||
                        b.occurrence_type(else_value).nullable;
  auto const selected =
      b.call("core:case_when", "searched_geometry", {condition(), arm(shape.then_arm),
                                                     arm(shape.else_arm)},
             sb::geometry(sb::kPointFamily | sb::kRegionFamilies, nullable));
  auto const shown_condition = condition();
  auto const project = b.project(
      relation, {b.field_in(relation, kMixedId), shown_condition, then_value, else_value, selected},
      {{kOutId, "zone_id", sb::int64(false)},
       {kOutCondition, "condition", b.occurrence_type(shown_condition)},
       {kOutThen, "then", b.occurrence_type(then_value)},
       {kOutElse, "else", b.occurrence_type(else_value)},
       {kOutCase, "selected", b.occurrence_type(selected)}});
  auto const wkb = [&](std::uint32_t field, char const* name) {
    return sb::FieldSpec{field, name, b.field_type(project, field), 0, CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB};
  };
  b.result(project, std::vector<sb::FieldSpec>{
                        {kOutId, "zone_id", sb::int64(false)},
                        {kOutCondition, "condition", b.field_type(project, kOutCondition)},
                        wkb(kOutThen, "then"), wkb(kOutElse, "else"),
                        wkb(kOutCase, "selected")});
}

// The WKB bytes of a valid geometry cell; nullopt for a NULL one.
std::optional<std::string> cell(HostColumn const& column, std::size_t row) {
  CHECK(column.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB, "geometry layout %u", column.layout);
  if (!column.valid(row)) return std::nullopt;
  auto const first = static_cast<std::size_t>(column.offsets.at(row));
  auto const last = static_cast<std::size_t>(column.offsets.at(row + 1));
  return std::string(reinterpret_cast<char const*>(column.chars.data()) + first, last - first);
}

// Every CASE cell is its row's THEN cell where the condition is TRUE and
// its ELSE cell otherwise (FALSE or NULL).
void expect_selected(std::string const& label, Run const& run, std::size_t rows) {
  ++g_checks;
  CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] status %d %s", label.c_str(), run.status,
        run.message.c_str());
  auto const& result = *run.result;
  CHECK(result.rows == rows && result.columns.size() == 5, "[%s] %llu rows, %zu columns",
        label.c_str(), static_cast<unsigned long long>(result.rows), result.columns.size());
  auto const& condition = result.columns[1];
  for (std::size_t r = 0; r < result.rows; ++r) {
    auto const taken = condition.valid(r) && condition.fixed<std::uint8_t>(r) != 0;
    auto const want = cell(result.columns[taken ? 2 : 3], r);
    auto const got = cell(result.columns[4], r);
    CHECK(got == want, "[%s] zone %lld (%s arm): %s, want %s", label.c_str(),
          static_cast<long long>(result.columns[0].integer(r)), taken ? "THEN" : "ELSE",
          got.has_value() ? "a geometry" : "NULL", want.has_value() ? "a geometry" : "NULL");
    if (got.has_value() && want.has_value()) {
      CHECK(*got == *want, "[%s] zone %lld: WKB differs from the selected arm", label.c_str(),
            static_cast<long long>(result.columns[0].integer(r)));
    }
  }
}

struct Inputs final {
  cugeo_geometry_cudf_table* whole{};
  Chunks contiguous;
  Chunks single;
};

Chunks chunking(Context const& context, std::vector<std::size_t> const& bounds) {
  Chunks chunks;
  chunks.input_id = kMixed;
  chunks.total_rows = oracle::kZoneMixedRows;
  append_chunks(chunks, bounds, [&](std::size_t first, std::size_t last) {
    return import_mixed_rows(context, first, last);
  });
  return chunks;
}

Observed run_shape(Executor& ex, Inputs& in, Shape const& shape, Chunks* chunks,
                   std::uint64_t fail_call = 0) {
  stage::StageRuntimeTestHooks hooks;
  hooks.faults.fail_spatial_call = fail_call;
  stage::set_stage_runtime_test_hooks(&hooks);
  StageProgramBuilder b;
  build(b, shape);
  auto run = ex.run(b, {{kMixed, in.whole}}, chunks);
  stage::set_stage_runtime_test_hooks(nullptr);
  return {std::move(run), hooks};
}

void arms(Executor& ex, Inputs& in) {
  for (auto const& shape : kShapes) {
    auto const rows = shape.zero_rows ? std::size_t{0} : oracle::kZoneMixedRows;
    auto const resident = run_shape(ex, in, shape, nullptr);
    expect_selected(std::string{shape.name} + " resident", resident.run, rows);
    CHECK(shape.zero_rows || resident.hooks.guarded_evaluations > 0,
          "[%s] no guarded arm evaluation", shape.name);
    for (auto* chunks : {&in.contiguous, &in.single}) {
      auto const label = std::string{shape.name} +
                         (chunks == &in.single ? " one row per chunk" : " streamed");
      auto const streamed = run_shape(ex, in, shape, chunks);
      expect_selected(label, streamed.run, rows);
      same_result(label + " equals resident", streamed.run, resident.run);
    }
  }
}

void labelled_arms(Executor& ex, Context const& context) {
  constexpr char const* input = "labelled_case";
  constexpr char const* domain = "labelled_rows";
  constexpr std::uint32_t left_id = 91, right_id = 92, condition_id = 93;
  auto const* point = oracle::kZoneMixedBoundaryWkb[0];
  auto const* other_point = oracle::kZoneMixedBoundaryWkb[5];
  auto const* empty = oracle::kZoneMixedBoundaryWkb[3];
  std::vector<char const*> const left{point, other_point, nullptr, empty,
                                      point, other_point, point};
  struct Labelled final {
    char const* name;
    std::vector<char const*> right;
    cugeo_geometry_cuda_srid_mode mode;
    std::int32_t srid;
    std::uint32_t families;
    bool null_left{};
    bool all_true{};
  };
  std::vector<char const*> const varying{
      oracle::kPpTripSridDropoffWkb[1], oracle::kPpTripSridDropoffWkb[0], nullptr,
      oracle::kPpTripSridEmptyPickupWkb[1], point,
      oracle::kPpTripSridDropoffWkb[2], oracle::kPpTripSridDropoffWkb[3]};
  std::vector<Labelled> const shapes{
      {"uniform0/per-value0", {other_point, point, point, nullptr, empty, point, other_point},
       CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE, 0, sb::kPointFamily},
      {"uniform0/per-value labels", varying, CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE, 0, sb::kPointFamily},
      {"different uniform labels",
       {varying[0], varying[5], nullptr, varying[3], varying[6], varying[0], varying[3]},
       CUGEO_GEOMETRY_CUDA_SRID_UNIFORM, 4326, sb::kPointFamily},
      {"Point/region labels",
       {oracle::kPpBldgSridGeomWkb[0], oracle::kPpBldgSridGeomWkb[1], nullptr,
        oracle::kPpBldgSridEmptyGeomWkb[1], oracle::kPpBldgSridGeomWkb[2],
        oracle::kPpBldgSridGeomWkb[0], oracle::kPpBldgSridGeomWkb[1]},
       CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE, 0, CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON},
      {"NULL/per-value labels", varying, CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE, 0, sb::kPointFamily, true},
      {"one selected arm", varying, CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE, 0, sb::kPointFamily, false, true},
  };
  auto const type = [](std::uint32_t families, bool unknown = true, std::int32_t srid = 0) {
    auto value = sb::geometry(families, true);
    value.unknown_crs = unknown;
    value.srid = srid;
    return value;
  };
  for (auto const& shape : shapes) {
    for (bool unconstrained : {true, false}) {
      if (!unconstrained && shape.mode != CUGEO_GEOMETRY_CUDA_SRID_UNIFORM) continue;
      auto const left_type = type(sb::kPointFamily, unconstrained);
      auto const right_type = type(shape.families, unconstrained, unconstrained ? 0 : shape.srid);
      std::vector<std::optional<std::uint8_t>> condition{1, 0, std::nullopt, 1,
                                                        0, std::nullopt, 1};
      if (shape.all_true) condition.assign(left.size(), std::uint8_t{1});
      auto const import = [&](std::size_t first, std::size_t last) {
        TableImport table(context, last - first);
        std::vector<std::optional<std::int64_t>> ids;
        for (auto row = first; row < last; ++row) ids.emplace_back(row);
        table.fixed<std::int64_t>(kMixedId, "id", sb::int64(false), ids);
        table.fixed<std::uint8_t>(condition_id, "condition", sb::boolean(true),
                                 {condition.begin() + first, condition.begin() + last});
        table.geometry(left_id, "left", true,
                       decode_wkb(context, {left.begin() + first, left.begin() + last},
                                  CUGEO_GEOMETRY_CUDA_POINT, 0, nullptr, CUGEO_GEOMETRY_CUDA_FAMILY_POINT),
                       0, std::nullopt, std::nullopt, nullptr, unconstrained);
        table.geometry(right_id, "right", true,
                       decode_wkb(context, {shape.right.begin() + first, shape.right.begin() + last},
                                  CUGEO_GEOMETRY_CUDA_ANY, shape.srid, nullptr, shape.families, nullptr, shape.mode),
                       shape.srid, std::nullopt, unconstrained ? 0 : shape.srid, nullptr, unconstrained);
        return table.import(input, domain);
      };
      auto* whole = import(0, left.size());
      Chunks contiguous, single;
      for (auto* chunks : {&contiguous, &single}) {
        chunks->input_id = input;
        chunks->total_rows = left.size();
      }
      append_chunks(contiguous, std::vector<std::size_t>{0, 1, 3, 4, left.size()}, import);
      std::vector<std::size_t> bounds;
      for (std::size_t row = 0; row <= left.size(); ++row) bounds.push_back(row);
      append_chunks(single, bounds, import);
      for (auto reverse : {false, true}) {
        for (auto layout : {CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR, CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB,
                             CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW}) {
          StageProgramBuilder b;
          auto const read = b.read(input, domain,
                                  {{kMixedId, "id", sb::int64(false)},
                                   {condition_id, "condition", sb::boolean(true)},
                                   {left_id, "left", left_type},
                                   {right_id, "right", right_type}});
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          auto const l = shape.null_left ? b.literal(left_type, false, 0)
                                         : b.field_in(read, left_id);
          auto const rr = b.field_in(read, right_id);
          auto const selected = b.call(
              "core:case_when", "searched_geometry",
              {b.field_in(read, condition_id), reverse ? rr : l, reverse ? l : rr},
              type(sb::kPointFamily | shape.families));
          auto const projected = b.project(
              read, {b.field_in(read, kMixedId), selected},
              {{kOutId, "id", sb::int64(false)}, {kOutCase, "selected", b.occurrence_type(selected)}});
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          auto const sorted = b.sort(projected, {{b.field_in(projected, kOutId), false, false}});
          b.result(sorted, std::vector<sb::FieldSpec>{
                               {kOutId, "id", sb::int64(false)},
                               {kOutCase, "selected", b.field_type(sorted, kOutCase), 0,
                                static_cast<std::uint32_t>(layout), 0, 0,
                                static_cast<cugeo_geometry_cudf_srid_source>(layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR
                                                                 ? CUGEO_GEOMETRY_CUDF_SRID_DECLARED
                                                                 : CUGEO_GEOMETRY_CUDF_SRID_FROM_ROWS)}});
          for (auto* chunks : {static_cast<Chunks*>(nullptr), &contiguous, &single}) {
            auto const label = std::string{shape.name} + (unconstrained ? " unconstrained" : " declared") +
                               " layout " + std::to_string(layout) + (reverse ? " reversed" : " forward") +
                               (chunks == nullptr ? " resident" :
                                chunks == &single ? " single rows" : " streamed");
            auto const run = ex.run(b, {{input, whole}}, chunks);
            ++g_checks;
            // ISO WKB and GeoArrow publish the one SRID the published non-NULL
            // rows carry and refuse several (geometry-results.md); `left` is
            // decoded at uniform SRID 0, `right` at the shape's uniform SRID or
            // each record's own.
            std::set<std::int32_t> labels;
            for (std::size_t row = 0; row < left.size(); ++row) {
              auto const take_left = (condition[row].value_or(0) != 0) != reverse;
              auto const* value = take_left ? (shape.null_left ? nullptr : left[row])
                                            : shape.right[row];
              if (value == nullptr) continue;
              labels.insert(!take_left && shape.mode == CUGEO_GEOMETRY_CUDA_SRID_UNIFORM ? shape.srid
                                                                           : record_srid(value));
            }
            if (!unconstrained || (layout != CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR && labels.size() > 1)) {
              CHECK(run.status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE && !run.result.has_value(),
                    "[%s] uniform-label capability refusal: %d %s", label.c_str(), run.status,
                    run.message.c_str());
              continue;
            }
            CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] status %d %s", label.c_str(), run.status,
                  run.message.c_str());
            auto const& result = *run.result;
            CHECK(result.rows == left.size() && result.columns.size() == 2,
                  "[%s] CASE result shape", label.c_str());
            CHECK(result.columns[1].layout == layout, "[%s] result layout", label.c_str());
            for (std::size_t row = 0; row < left.size(); ++row) {
              CHECK(result.columns[0].integer(row) == static_cast<std::int64_t>(row),
                    "[%s] CASE row order", label.c_str());
              auto const take_left = (condition[row].value_or(0) != 0) != reverse;
              auto expected = unhex(take_left ? (shape.null_left ? nullptr : left[row])
                                              : shape.right[row]);
              if (expected.has_value() && layout != CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR)
                expected = iso_record(std::move(*expected));
              auto const& got = result.columns[1];
              CHECK(got.valid(row) == expected.has_value(), "[%s] row %zu validity", label.c_str(), row);
              if (!expected.has_value()) continue;
              auto const bytes = std::string(reinterpret_cast<char const*>(expected->data()),
                                              expected->size());
              if (layout != CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW) {
                CHECK(got.text(row) == bytes, "[%s] row %zu selected values/SRID", label.c_str(), row);
                continue;
              }
              // A little-endian XY Point record: X and Y after its 5-byte header.
              for (std::size_t axis = 0; axis < 2; ++axis) {
                double want{};
                std::memcpy(&want, expected->data() + 5 + axis * sizeof(double), sizeof(double));
                auto const have = got.fixed<double>(axis * left.size() + row);
                CHECK(have == want || (std::isnan(have) && std::isnan(want)),
                      "[%s] row %zu GeoArrow ordinate %zu", label.c_str(), row, axis);
              }
            }
          }
        }
      }
      cugeo_geometry_cudf_table_release(whole);
      for (auto* chunks : {&contiguous, &single}) {
        for (auto* table : chunks->tables) cugeo_geometry_cudf_table_release(table);
      }
    }
  }
}

void faults(Executor& ex, Inputs& in, Context const& context) {
  auto const& shape = kShapes[0];
  auto const reference = run_shape(ex, in, shape, nullptr);
  expect_selected("fault reference", reference.run, oracle::kZoneMixedRows);
  auto const baseline = context.spatial_owned_bytes();
  inject_every_spatial_call(
      "faults geometry CASE streamed", 2,
      [&](std::uint64_t n) {
        auto observed = run_shape(ex, in, shape, &in.contiguous, n);
        return FaultRun{std::move(observed.run), observed.hooks.faults.spatial_calls};
      },
      [&](std::string const& check, Run const& run) {
        expect_selected(check, run, oracle::kZoneMixedRows);
        same_result(check + " equals resident", run, reference.run);
      },
      [&] { return static_cast<std::int64_t>(context.spatial_owned_bytes() - baseline); });
}

}

int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  Inputs inputs;
  inputs.whole = import_mixed_rows(context, 0, oracle::kZoneMixedRows);
  inputs.contiguous = chunking(context, {0, 1, 3, 4, oracle::kZoneMixedRows});
  std::vector<std::size_t> single;
  for (std::size_t row = 0; row <= oracle::kZoneMixedRows; ++row) single.push_back(row);
  inputs.single = chunking(context, single);
  {
    Executor executor{context};
    sections("arms", [&] {
      arms(executor, inputs);
      labelled_arms(executor, context);
    });
    sections("faults", [&] { faults(executor, inputs, context); });
  }
  sections.finish();
  cugeo_geometry_cudf_table_release(inputs.whole);
  for (auto* chunks : {&inputs.contiguous, &inputs.single}) {
    for (auto* table : chunks->tables) cugeo_geometry_cudf_table_release(table);
  }
  std::printf("live geometry CASE (arms published directly): %d checks PASS\n", g_checks);
  return 0;
}
