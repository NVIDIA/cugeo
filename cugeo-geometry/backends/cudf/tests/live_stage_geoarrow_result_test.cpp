// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "live_stage_executor_support.hpp"

#include "cugeo/geometry/cudf/api.h"
#include "cugeo/geometry/cudf/arrow_c_abi.h"

#include <cuda.h>

#include <cstdint>
#include <cstring>
#include <utility>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr std::uint32_t kPointType = 1;
constexpr std::uint32_t kPolygonType = 3;
constexpr std::uint32_t kMultiPolygonType = 6;

constexpr std::uint32_t kIdField = 301;
constexpr std::uint32_t kGeometryField = 302;
constexpr std::uint32_t kConstantField = 303;

using Row = std::function<std::uint64_t(StageProgramBuilder&)>;

void publish(StageProgramBuilder& b, std::uint64_t relation, std::uint32_t geometry_type,
             std::uint32_t layout = CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW, std::int32_t srid = 0) {
  b.result(relation,
           std::vector<sb::FieldSpec>{
               {kIdField, "id", sb::int64(false)},
               {kGeometryField, "g", b.field_type(relation, kGeometryField), 0, layout,
                geometry_type, srid}});
}

// READ trip -> CONSTANT_JOIN `row` -> PROJECT [id, g] -> RESULT: the one
// geometry of `row` on every trip row.
void build_constant(StageProgramBuilder& b, Row const& row, std::uint32_t geometry_type,
                    std::uint32_t layout = CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW, std::int32_t srid = 0) {
  auto const constant = row(b);
  auto const read = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const join = b.constant_join(read, constant);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const project =
      b.project(join, {b.field_in(join, trip::kId), b.field_in(join, kConstantField)},
                {{kIdField, "id", sb::int64(false)},
                 {kGeometryField, "g", b.field_type(join, kConstantField)}});
  publish(b, project, geometry_type, layout, srid);
}

// The one geometry of trip `id`'s pickup.
Row pickup_of(std::int64_t id) {
  return [id](StageProgramBuilder& b) { return trip_point_row(b, id, kConstantField); };
}

// The one boundary of the zone `name`.
Row boundary_of(std::string name) {
  return [name](StageProgramBuilder& b) { return zone_row(b, name, kConstantField); };
}

// READ trip -> FILTER id < 0 -> PROJECT [id, pickup] -> RESULT: no rows.
void build_zero_rows(StageProgramBuilder& b, std::uint32_t geometry_type) {
  auto const read = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kPickupWkb}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const filter = b.filter(
      read, sb::compare(b, "core:less_than", "int64",
                        {b.field_in(read, trip::kId), b.literal(sb::int64(false), true, 0)}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const point = sb::geom_from_wkb(b, b.field_in(filter, trip::kPickupWkb), sb::kPointFamily);
  auto const project = b.project(
      filter, {b.field_in(filter, trip::kId), point},
      {{kIdField, "id", sb::int64(false)}, {kGeometryField, "g", b.occurrence_type(point)}});
  publish(b, project, geometry_type);
}


void put_u32(std::string& out, std::uint32_t value) {
  for (int shift = 0; shift < 32; shift += 8) out += static_cast<char>((value >> shift) & 0xff);
}

// The rows of a host GeoArrow column of Point, Polygon or MultiPolygon, XY,
// as ISO WKB.
class GeoArrowRows final {
 public:
  GeoArrowRows(HostColumn const& column, std::uint64_t rows) : column_(column) {
    CHECK(column.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW, "GeoArrow layout %u", column.layout);
    auto const type = column.geometry_type;
    CHECK(type == kPointType || type == kPolygonType || type == kMultiPolygonType,
          "GeoArrow type %u", type);
    auto const levels = type == kPointType ? 0 : type == kPolygonType ? 2 : 3;
    std::size_t at = 0;
    std::size_t entries = rows + 1;
    for (int level = 0; level < levels; ++level) {
      level_at_[level] = at;
      at += entries;
      entries = static_cast<std::size_t>(column.offsets.at(at - 1)) + 1;
    }
    CHECK(at == column.offsets.size(), "GeoArrow offsets %zu, want %zu", column.offsets.size(), at);
    coordinates_ = levels == 0 ? rows : entries - 1;
    CHECK(column.values.size() == coordinates_ * 2 * sizeof(double), "GeoArrow ordinates");
  }

  // The ISO WKB of row `row`, in hex.
  std::string hex(std::size_t row) const {
    std::string wkb;
    switch (column_.geometry_type) {
      case kPointType:
        header(wkb, kPointType);
        coordinate(wkb, row);
        break;
      case kPolygonType: polygon(wkb, 0, row); break;
      default:
        header(wkb, kMultiPolygonType);
        put_u32(wkb, static_cast<std::uint32_t>(offset(0, row + 1) - offset(0, row)));
        for (auto at = offset(0, row); at < offset(0, row + 1); ++at) polygon(wkb, 1, at);
        break;
    }
    static char const digits[] = "0123456789abcdef";
    std::string out;
    for (unsigned char const byte : wkb) {
      out += digits[byte >> 4];
      out += digits[byte & 15];
    }
    return out;
  }

 private:
  std::size_t offset(int level, std::size_t index) const {
    return static_cast<std::size_t>(column_.offsets.at(level_at_[level] + index));
  }
  static void header(std::string& out, std::uint32_t type) {
    out += '\x01';
    put_u32(out, type);
  }
  static void put_double(std::string& out, double value) {
    std::uint64_t bits{};
    std::memcpy(&bits, &value, sizeof(bits));
    for (int shift = 0; shift < 64; shift += 8) out += static_cast<char>((bits >> shift) & 0xff);
  }
  void coordinate(std::string& out, std::size_t at) const {
    for (std::size_t axis = 0; axis < 2; ++axis) {
      double value{};
      std::memcpy(&value, column_.values.data() + (axis * coordinates_ + at) * sizeof(double),
                  sizeof(double));
      put_double(out, value);
    }
  }
  // The Polygon whose rings are entry `index` of the level `rings_level`.
  void polygon(std::string& out, int rings_level, std::size_t index) const {
    header(out, kPolygonType);
    put_u32(out, static_cast<std::uint32_t>(offset(rings_level, index + 1) -
                                            offset(rings_level, index)));
    for (auto ring = offset(rings_level, index); ring < offset(rings_level, index + 1); ++ring) {
      put_u32(out, static_cast<std::uint32_t>(offset(rings_level + 1, ring + 1) -
                                              offset(rings_level + 1, ring)));
      for (auto at = offset(rings_level + 1, ring); at < offset(rings_level + 1, ring + 1); ++at) {
        coordinate(out, at);
      }
    }
  }

  HostColumn const& column_;
  std::size_t level_at_[3]{};
  std::size_t coordinates_{};
};

// `run` with its geometry column (the second) as Text, the hex of each valid
// row's WKB, after checking the column is native GeoArrow of `geometry_type`.
Run as_wkb(Run run, std::uint32_t geometry_type) {
  if (run.status != CUGEO_GEOMETRY_CUDF_SUCCESS) return run;
  auto& host = *run.result;
  CHECK(host.columns.size() == 2, "%zu columns", host.columns.size());
  auto const& geometry = host.columns[1];
  CHECK(geometry.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW && geometry.geometry_type == geometry_type,
        "geometry column layout %u type %u, want GeoArrow %u", geometry.layout,
        geometry.geometry_type, geometry_type);
  GeoArrowRows const rows{geometry, host.rows};
  HostColumn text;
  text.logical = CUGEO_GEOMETRY_CUDF_TYPE_TEXT;
  text.nullable = true;
  text.offsets.push_back(0);
  for (std::size_t row = 0; row < host.rows; ++row) {
    auto const valid = geometry.valid(row);
    text.validity.push_back(valid ? 1 : 0);
    if (valid) {
      auto const hex = rows.hex(row);
      text.chars.insert(text.chars.end(), hex.begin(), hex.end());
    }
    text.offsets.push_back(static_cast<std::int64_t>(text.chars.size()));
  }
  host.columns[1] = std::move(text);
  return run;
}

// The metadata entries of an Arrow schema node, in order.
std::vector<std::pair<std::string, std::string>> metadata_entries(ArrowSchema const& node) {
  std::vector<std::pair<std::string, std::string>> entries;
  if (node.metadata == nullptr) return entries;
  auto const* at = node.metadata;
  auto const next_i32 = [&] {
    std::int32_t value{};
    std::memcpy(&value, at, sizeof(value));
    at += sizeof(value);
    return value;
  };
  auto const next_text = [&] {
    auto const size = static_cast<std::size_t>(next_i32());
    std::string text{at, size};
    at += size;
    return text;
  };
  for (auto count = next_i32(); count > 0; --count) {
    auto key = next_text();
    entries.emplace_back(std::move(key), next_text());
  }
  return entries;
}

// The geometry field of the result `build` makes over `inputs`: the
// ARROW:extension:name and ARROW:extension:metadata that
// cugeo_geometry_cudf_result_export_arrow_schema publishes for it, and its CRS facts once
// the result registers as a source table (cugeo_geometry_cudf_table_import_arrow).
struct GeometryField final {
  std::string name, metadata;
  cugeo_geometry_cudf_geometry_crs_state crs_state{};
  std::string crs;
  std::int32_t srid{};
  bool kept{};
  std::int32_t kept_srid{-1};
};

GeometryField geometry_extension(Context const& context, Executor& ex, Build const& build,
                                 std::vector<Input> const& inputs) {
  StageProgramBuilder b;
  build(b);
  auto const prepared = ex.prepare(b, inputs);
  CHECK(prepared->status == CUGEO_GEOMETRY_CUDF_SUCCESS, "compile: %s", prepared->message.c_str());
  cugeo_geometry_cudf_result* result{};
  auto diag = diagnostic();
  CHECK(cugeo_geometry_cudf_execute(context.value, prepared->program, &prepared->desc, &result, &diag) ==
            CUGEO_GEOMETRY_CUDF_SUCCESS,
        "execute: %s", diag.message);
  ArrowSchema schema{};
  diag = diagnostic();
  CHECK(cugeo_geometry_cudf_result_export_arrow_schema(result, nullptr, &schema, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "schema export: %s", diag.message);
  CHECK(schema.n_children == 2, "%lld schema children", static_cast<long long>(schema.n_children));
  GeometryField out;
  for (auto const& [key, value] : metadata_entries(*schema.children[1])) {
    if (key == "ARROW:extension:name") out.name = value;
    if (key == "ARROW:extension:metadata") out.metadata = value;
  }
  schema.release(&schema);

  auto import = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_arrow_table_import_desc);
  import.result = result;
  import.input_id = cugeo_geometry_cudf_bytes{reinterpret_cast<std::uint8_t const*>("result"), 6};
  import.row_domain_name = cugeo_geometry_cudf_bytes{reinterpret_cast<std::uint8_t const*>("result-rows"), 11};
  cugeo_geometry_cudf_table* table{};
  diag = diagnostic();
  CHECK(cugeo_geometry_cudf_table_import_arrow(context.value, &import, &table, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "register the result: %s", diag.message);
  auto column = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_column_info);
  diag = diagnostic();
  CHECK(cugeo_geometry_cudf_table_get_source_column_info(table, 1, &column, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "registered column info: %s", diag.message);
  CHECK(column.is_geometry == 1, "the registered column is geometry");
  out.crs_state = column.geometry_crs_state;
  out.crs.assign(reinterpret_cast<char const*>(column.geometry_crs.data),
                 column.geometry_crs.size);
  out.srid = column.geometry_srid;
  auto source = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_source_geometry_info);
  cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
  cugeo_geometry_cuda_cuda_wkb_decode_report report = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_decode_report);
  void* geometry{};
  diag = diagnostic();
  CHECK(cugeo_geometry_cudf_table_get_source_geometry(table, 1, &source, &geometry, &info, &report, &diag) ==
            CUGEO_GEOMETRY_CUDF_SUCCESS,
        "registered source geometry: %s", diag.message);
  if (geometry != nullptr) {
    out.kept = true;
    out.kept_srid = source.srid;
    CHECK(info.identity.srid == source.srid, "kept identity SRID %d", info.identity.srid);
    cugeo_geometry_cudf_spatial_geometry_release(geometry);
  }
  cugeo_geometry_cudf_table_release(table);
  cugeo_geometry_cudf_result_release(result);
  return out;
}

void crs_cases(Sections& sections, Context const& context, Executor& ex, Tables& t) {
  sections("geoarrow_crs_metadata", [&] {
    struct Case final {
      std::uint32_t layout;
      std::uint32_t geometry_type;
      std::int32_t srid;
      std::string name;
      std::string metadata;
    };
    std::vector<Case> const cases{
        {CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW, kPointType, 4326, "geoarrow.point",
         R"({"crs":"4326","crs_type":"srid"})"},
        {CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW, kPointType, 0, "geoarrow.point", "{}"},
        {CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB, 0, 3857, "geoarrow.wkb", R"({"crs":"3857","crs_type":"srid"})"},
        {CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB, 0, 0, "geoarrow.wkb", "{}"},
    };
    for (auto const& item : cases) {
      auto const field = geometry_extension(
          context, ex,
          [&](auto& b) {
            build_constant(b, pickup_of(1001), item.geometry_type, item.layout, item.srid);
          },
          trip_only(t));
      CHECK(field.name == item.name && field.metadata == item.metadata,
            "layout %u SRID %d: extension %s metadata %s", item.layout, item.srid,
            field.name.c_str(), field.metadata.c_str());
      ++g_checks;
      auto const crs = item.srid == 0 ? std::string{} : "\"EPSG:" + std::to_string(item.srid) + '"';
      CHECK(field.srid == item.srid &&
                field.crs_state ==
                    (item.srid == 0 ? CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NONE : CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OTHER) &&
                field.crs == crs,
            "layout %u SRID %d registers SRID %d, CRS state %u %s", item.layout, item.srid,
            field.srid, field.crs_state, field.crs.c_str());
      ++g_checks;
      CHECK(field.kept == (item.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW) &&
                (!field.kept || field.kept_srid == item.srid),
            "layout %u SRID %d: kept %d with SRID %d", item.layout, item.srid, field.kept,
            field.kept_srid);
      ++g_checks;
    }
    // The SRID leaves the values alone.
    compare_case("ga_constant_point with an SRID",
                 as_wkb(execute(ex,
                                [](auto& b) {
                                  build_constant(b, pickup_of(1001), kPointType,
                                                 CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW, 4326);
                                },
                                trip_only(t)),
                        kPointType),
                 find_case("ga_constant_point"));
  });
}

void geoarrow_cases(Sections& sections, Executor& ex, Tables& t) {
  // 1003's pickup is NULL; 1001's is the Point (3.5 2.5).
  sections("geoarrow_null_constant", [&] {
    compare_case("ga_null_constant",
                 as_wkb(execute(ex, [](auto& b) { build_constant(b, pickup_of(1003), kPointType); },
                                trip_only(t)),
                        kPointType),
                 find_case("ga_null_constant"));
  });
  sections("geoarrow_constant_point", [&] {
    compare_case("ga_constant_point",
                 as_wkb(execute(ex, [](auto& b) { build_constant(b, pickup_of(1001), kPointType); },
                                trip_only(t)),
                        kPointType),
                 find_case("ga_constant_point"));
  });
  sections("geoarrow_constant_polygon", [&] {
    compare_case(
        "ga_constant_polygon",
        as_wkb(execute(ex, [](auto& b) { build_constant(b, boundary_of("hole"), kPolygonType); },
                       both(t)),
               kPolygonType),
        find_case("ga_constant_polygon"));
  });
  sections("geoarrow_constant_multipolygon", [&] {
    compare_case(
        "ga_constant_multipolygon",
        as_wkb(execute(ex,
                       [](auto& b) { build_constant(b, boundary_of("Z2"), kMultiPolygonType); },
                       both(t)),
               kMultiPolygonType),
        find_case("ga_constant_multipolygon"));
  });
  sections("geoarrow_zero_rows", [&] {
    compare_case("ga_zero_rows type given",
                 as_wkb(execute(ex, [](auto& b) { build_zero_rows(b, kPointType); }, trip_only(t)),
                        kPointType),
                 find_case("ga_zero_rows"));
    compare_case("ga_zero_rows type from the masks",
                 as_wkb(execute(ex, [](auto& b) { build_zero_rows(b, 0); }, trip_only(t)),
                        kPointType),
                 find_case("ga_zero_rows"));
  });
}

}

int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  Tables tables = import_tables(context);
  {
    Executor executor{context};
    geoarrow_cases(sections, executor, tables);
    crs_cases(sections, context, executor, tables);
  }
  sections.finish();
  release_tables(tables);
  std::cout << "GeoArrow results: " << g_checks << " checks: PASS\n";
  return 0;
}
