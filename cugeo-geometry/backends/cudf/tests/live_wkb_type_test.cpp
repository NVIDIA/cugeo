// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "live_stage_support.hpp"
#include "../../cuda/tests/sdk/wkb_result_fixture.hpp"
#include "../../cuda/tests/sdk/geometry_spans.hpp"

namespace {
namespace wire = wkb_result_fixture;
struct Capture {
  const char *wkb;
  bool empty;
  std::int32_t srid;
};
#include "wkb_type_records.hpp"

void transported_types(Context const &context, std::int32_t srid, bool &null, bool &empty_collection,
                       bool &nonempty_collection) {
  std::vector<std::uint8_t> payload, states, dimensions, families;
  std::vector<std::int64_t> offsets{0};
  std::vector<std::optional<std::int64_t>> ids;
  auto shape = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_desc>();
  shape.kind = CUGEO_GEOMETRY_CUDA_WKB;
  auto const version = next_identity();
  shape.identity.hi = version.hi;
  shape.identity.lo = version.lo;
  shape.identity.srid = srid;
  std::uint32_t family_mask = 0;
  for (auto const &captured : captures) {
    if (captured.srid != srid)
      continue;
    auto tree = wire::decode(captured.wkb);
    bool usable = !tree || tree->axes == CUGEO_GEOMETRY_CUDA_XY;
    if (tree)
      wire::visit(*tree, [&](auto const &, wire::Tree const &t) {
        for (auto const &line : t.rings)
          for (auto const &point : line)
            for (auto word : point) {
              double value;
              std::memcpy(&value, &word, sizeof(value));
              usable = usable && std::isfinite(value);
            }
      });
    if (!usable)
      continue;
    auto const bytes = unhex(captured.wkb);
    if (bytes)
      payload.insert(payload.end(), bytes->begin(), bytes->end());
    offsets.push_back(payload.size());
    states.push_back(!tree ? CUGEO_GEOMETRY_CUDA_NULL : captured.empty ? CUGEO_GEOMETRY_CUDA_EMPTY : CUGEO_GEOMETRY_CUDA_NONEMPTY);
    dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
    families.push_back(tree ? tree->family : 0);
    ids.emplace_back(ids.size());
    if (!tree)
      continue;
    family_mask |= 1u << (tree->family - 1);
    wire::visit(*tree, [&](auto const &, wire::Tree const &t) {
      if (t.family > 3)
        return;
      ++shape.parts;
      if (t.family == 3)
        shape.rings += t.rings.size();
      for (auto const &line : t.rings)
        shape.vertices += line.size();
    });
  }
  CHECK((family_mask & CUGEO_GEOMETRY_CUDA_FAMILY_GEOMETRYCOLLECTION) && !ids.empty(), "captured collections reached");
  for (size_t i = 0; i < states.size(); ++i) {
    null = null || states[i] == CUGEO_GEOMETRY_CUDA_NULL;
    empty_collection = empty_collection || (families[i] == 7 && states[i] == CUGEO_GEOMETRY_CUDA_EMPTY);
    nonempty_collection = nonempty_collection || (families[i] == 7 && states[i] == CUGEO_GEOMETRY_CUDA_NONEMPTY);
  }
  shape.rows = states.size();
  shape.states = states.data();
  shape.states_bytes = states.size();
  shape.dimensions = dimensions.data();
  shape.dimensions_bytes = dimensions.size();
  shape.families = families.data();
  shape.families_bytes = families.size();
  shape.wkb_offsets = offsets.data();
  shape.wkb_offsets_bytes = offsets.size() * 8;
  shape.wkb_payload = payload.data();
  shape.wkb_payload_bytes = payload.size();
  CurrentContext current(context.cuda());
  CUstream producer{};
  cuda_check(cuStreamCreate(&producer, CU_STREAM_NON_BLOCKING));
  std::unique_ptr<std::remove_pointer_t<CUstream>, decltype(&cuStreamDestroy)> stream(producer,
                                                                                      cuStreamDestroy);
  auto fill = cugeo::geometry::cuda::sdk_test::fill_shape(shape, {family_mask, CUGEO_GEOMETRY_CUDA_AXES_MASK_XY}, context.cuda(),
                                                producer, context.info.device_ordinal);
  Decoded decoded;
  decoded.version = version;
  auto diag = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  CHECK(cugeo_geometry_cuda_geometry_fill_device(context.spatial, &fill, cugeo::geometry::cuda::sdk_test::fill_from_spans, &shape,
                                   &decoded.geometry, nullptr, &diag) == CUGEO_GEOMETRY_CUDA_SUCCESS,
        "fill captured WKB: %s", diag.message);
  auto const info_status = cugeo_geometry_cuda_geometry_get_info(context.spatial, decoded.geometry, &decoded.info, &diag);
  CHECK(info_status == CUGEO_GEOMETRY_CUDA_SUCCESS,
        "captured WKB info: status=%u diagnostic_status=%u diagnostic=%.*s srid=%d", unsigned(info_status),
        unsigned(diag.status), int(sizeof(diag.message)), diag.message, srid);
  TableImport table(context, states.size());
  table.fixed<std::int64_t>(1, "id", sb::int64(false), ids);
  table.geometry(2, "g", true, decoded, srid);
  auto *input = table.import("carrier", "carrier-rows");
  std::unique_ptr<cugeo_geometry_cudf_table, decltype(&cugeo_geometry_cudf_table_release)> owned(input, cugeo_geometry_cudf_table_release);
  StageProgramBuilder b;
  auto read = b.read("carrier", "carrier-rows",
                     {{1, "id", sb::int64(false)}, {2, "g", sb::geometry(family_mask, true, true, srid)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto g = b.field_in(read, 2);
  b.result(
      b.project(read,
                {b.field_in(read, 1), b.call("spatial:geometry_type", "geometry", {g}, sb::text(true)),
                 b.call("spatial:st_geometry_type", "geometry", {g}, sb::text(true))},
                {{3, "id", sb::int64(false)}, {4, "type", sb::text(true)}, {5, "st_type", sb::text(true)}}));
  Executor executor(context);
  auto output = executor.run(b, {{"carrier", input}});
  CHECK(output.status == CUGEO_GEOMETRY_CUDF_SUCCESS && output.result && output.result->rows == states.size(),
        "transported TYPE rows/status: %d %s", output.status, output.message.c_str());
  static const char *upper[] = {"",           "POINT",           "LINESTRING",   "POLYGON",
                                "MULTIPOINT", "MULTILINESTRING", "MULTIPOLYGON", "GEOMETRYCOLLECTION"};
  static const char *camel[] = {"",
                                "ST_Point",
                                "ST_LineString",
                                "ST_Polygon",
                                "ST_MultiPoint",
                                "ST_MultiLineString",
                                "ST_MultiPolygon",
                                "ST_GeometryCollection"};
  for (std::size_t row = 0; row < states.size(); ++row) {
    auto const &columns = output.result->columns;
    CHECK(columns[0].integer(row) == std::int64_t(row), "TYPE original row order");
    CHECK(columns[1].valid(row) == bool(states[row]) && columns[2].valid(row) == bool(states[row]),
          "TYPE NULL validity");
    if (!states[row])
      continue;
    CHECK(columns[1].text(row) == upper[families[row]] && columns[2].text(row) == camel[families[row]],
          "captured root family names at row %zu", row);
  }
  auto point = states.size();
  for (std::size_t row = 0; row < states.size(); ++row) {
    if (families[row] == 1 && states[row] != CUGEO_GEOMETRY_CUDA_NULL) {
      point = row;
      break;
    }
  }
  CHECK(point != states.size(), "captured non-NULL Point reached");
  auto const point_id = static_cast<std::int64_t>(point);
  for (bool selected : {true, false}) {
    StageProgramBuilder measure;
    auto rows = measure.read("carrier", "carrier-rows",
                             {{1, "id", sb::int64(false)},
                              {2, "g", sb::geometry(family_mask, true, true, srid)}});
    if (selected) {
      measure.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const chosen = measure.literal(sb::int64(false), true, sb::signed_bits(point_id));
      rows = measure.filter(rows, sb::compare(measure, "core:equal", "int64",
                                             {measure.field_in(rows, 1), chosen}));
    }
    measure.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const perimeter = measure.call("spatial:perimeter", "geometry",
                                        {measure.field_in(rows, 2)}, sb::float64(true));
    measure.result(measure.project(rows, {measure.field_in(rows, 1), perimeter},
                                    {{3, "id", sb::int64(false)}, {4, "perimeter", sb::float64(true)}}));
    auto measured = executor.run(measure, {{"carrier", input}});
    if (!selected) {
      CHECK(measured.status == CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH && !measured.result,
            "demanded collection perimeter refuses: %d %s", measured.status, measured.message.c_str());
      continue;
    }
    CHECK(measured.status == CUGEO_GEOMETRY_CUDF_SUCCESS && measured.result && measured.result->rows == 1,
          "selected Point perimeter: %d %s", measured.status, measured.message.c_str());
    auto const& columns = measured.result->columns;
    CHECK(columns[0].integer(0) == point_id && columns[1].valid(0) && columns[1].fixed<double>(0) == 0.,
          "selected Point perimeter and occurrence");
  }
}
}

int main() {
  cuda_check(cuInit(0));
  Context context;
  bool null = false, empty_collection = false, nonempty_collection = false;
  transported_types(context, 4326, null, empty_collection, nonempty_collection);
  transported_types(context, 0, null, empty_collection, nonempty_collection);
  CHECK(null && empty_collection && nonempty_collection, "NULL and both collection states reached");
  std::puts("transported WKB native TYPE PASS");
}
