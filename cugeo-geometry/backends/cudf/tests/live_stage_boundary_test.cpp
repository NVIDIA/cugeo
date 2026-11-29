// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "live_stage_support.hpp"
#include "../../cuda/tests/sdk/boundary-records.hpp"

#include <cstdint>
#include <cstdio>
#include <optional>
#include <vector>

namespace {
constexpr auto kInputs = CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON;
constexpr auto kOutputs = CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING |
                          CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING | CUGEO_GEOMETRY_CUDF_FAMILY_GEOMETRYCOLLECTION;

cugeo_geometry_cudf_table* input(Context const& context, std::size_t first, std::size_t last) {
  std::vector<char const*> rows;
  std::vector<std::optional<std::int64_t>> ids;
  for (auto i = first; i < last; ++i) {
    rows.push_back(boundary_fixture::records[i].input);
    ids.push_back(static_cast<std::int64_t>(i));
  }
  TableImport table{context, rows.size()};
  table.fixed(1, "id", sb::int64(false), ids);
  table.geometry(2, "g", true, decode_wkb(context, rows, CUGEO_GEOMETRY_CUDA_ANY, 3857), 3857);
  return table.import("v", "rows");
}

void check_rows(Executor& executor, cugeo_geometry_cudf_table* table, Chunks* chunks) {
  sb::StageProgramBuilder b;
  auto const read = b.read("v", "rows", {{1, "id", sb::int64(false)},
                                        {2, "g", sb::geometry(kInputs, true, true, 3857)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const boundary = b.call("spatial:boundary", "planar_geometry", {b.field_in(read, 2)},
                               sb::geometry(kOutputs, true, true, 3857));
  auto const ewkb = b.call("spatial:as_ewkb", "geometry", {boundary}, sb::binary(true));
  b.result(b.project(read, {b.field_in(read, 1), ewkb},
                     {{3, "id", sb::int64(false)}, {4, "boundary", sb::binary(true)}}));
  auto const run = executor.run(b, {{"v", table}}, chunks);
  CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "Boundary status %d %s", run.status, run.message.c_str());
  auto const& result = *run.result;
  CHECK(result.rows == boundary_fixture::records.size() && result.columns.size() == 2,
        "Boundary result shape");
  for (std::size_t i = 0; i < result.rows; ++i) {
    auto const expected = unhex(boundary_fixture::records[i].output);
    CHECK(result.columns[0].integer(i) == static_cast<std::int64_t>(i), "Boundary occurrence");
    CHECK(result.columns[1].valid(i) == expected.has_value(), "Boundary NULL row %zu", i);
    if (expected) {
      auto const actual = result.columns[1].text(i);
      CHECK(actual == std::string(expected->begin(), expected->end()), "Boundary exact EWKB row %zu", i);
    }
  }
  ++g_checks;
}
}

int main() {
  cuda_check(cuInit(0));
  Context context;
  auto* whole = input(context, 0, boundary_fixture::records.size());
  Chunks chunks;
  chunks.input_id = "v";
  chunks.total_rows = boundary_fixture::records.size();
  for (std::size_t i = 0; i < boundary_fixture::records.size(); ++i) {
    chunks.tables.push_back(input(context, i, i + 1));
    chunks.firsts.push_back(i);
  }
  {
    Executor executor{context};
    check_rows(executor, whole, nullptr);
    check_rows(executor, whole, &chunks);
  }
  cugeo_geometry_cudf_table_release(whole);
  for (auto* table : chunks.tables) cugeo_geometry_cudf_table_release(table);
  std::printf("Boundary stored EWKB: %d checks PASS\n", g_checks);
}
