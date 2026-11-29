// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// File source calls whose context pop fails after they built their outputs:
// each Parquet, CSV, Shapefile, GeoJSON, FlatGeobuf, FileGDB and KML entry point that
// publishes a table, a source or a geometry, run with each pop of the
// primary context failing in turn, returns a status other than success,
// leaves its outputs NULL and holds no input envelope storage (publication_failures,
// support/failing_pop_context.hpp). The oracle is the header's rule that a
// failed call publishes nothing; memcheck's leak report checks the device
// memory of what a failed call built.
//
// Usage: live_source_publication_test CASE FIXTURES, where FIXTURES is
// crates/execution/tests/fixtures (points.shp, points.fgb, u.parquet
// and trip-covered-uncompressed.parquet are read from it) and CASE one of the
// names in kCases. FileGDB cases take tests/fixtures/filegdb instead.
#include "support/failing_pop_context.hpp"

#include <cugeo/geometry/cuda/api.h>

#include <cuda_runtime_api.h>
#include <kvikio/bounce_buffer.hpp>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace {

int g_checks = 0;

void expect(bool condition, std::string const& message) {
  ++g_checks;
  if (!condition) {
    std::cerr << "check failed: " << message << '\n';
    std::exit(1);
  }
}

cugeo_geometry_cudf_bytes bytes(std::string_view value) {
  return {reinterpret_cast<std::uint8_t const*>(value.data()), value.size()};
}

cugeo_geometry_cudf_diagnostic diagnostic() { return CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic); }

void require(cugeo_geometry_cudf_status status, cugeo_geometry_cudf_diagnostic const& diag, std::string const& what) {
  expect(status == CUGEO_GEOMETRY_CUDF_SUCCESS,
         what + ": status " + std::to_string(status) + ": " + diag.message);
}

// A projection of `names`, which stay live while it is used.
struct Projection final {
  explicit Projection(std::vector<std::string> names) : names_{std::move(names)} {
    for (auto const& name : names_) columns_.push_back(bytes(name));
    value.column_count = columns_.size();
    value.columns = columns_.data();
    value.input_id = bytes("source");
  }
  cugeo_geometry_cudf_parquet_projection value = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);

 private:
  std::vector<std::string> names_;
  std::vector<cugeo_geometry_cudf_bytes> columns_;
};

cugeo_geometry_cuda_geometry_identity identity(std::int32_t srid) {
  static std::uint64_t next = 1;
  cugeo_geometry_cuda_geometry_identity result{};
  result.hi = result.assurance_hi = 0x5055;
  result.lo = result.assurance_lo = next++;
  result.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
  result.srid = srid;
  return result;
}

cugeo_geometry_cuda_geometry_info geometry_info() {
  cugeo_geometry_cuda_geometry_info info{};
  info.struct_size = sizeof(info);
  return info;
}

// Writes `text` to a file of this process's own under the temporary
// directory, removed with this object.
struct TextFile final {
  TextFile(std::string const& name, std::string_view text)
      : path{std::filesystem::temp_directory_path() /
             ("cugeo_geometry_cudf-publication-" + std::to_string(::getpid()) + "-" + name)} {
    std::ofstream{path, std::ios::binary} << text;
  }
  TextFile(TextFile const&) = delete;
  TextFile& operator=(TextFile const&) = delete;
  ~TextFile() { std::filesystem::remove(path); }
  std::filesystem::path path;
};

// Checks the table call `read(&table, &diag)` under publication_failures.
template <class Read>
void table_failures(FailingPopContext const& context, std::string const& label, Read&& read) {
  cugeo_geometry_cudf_table* table = nullptr;
  publication_failures(
      context, label, expect,
      [&] {
        auto diag = diagnostic();
        auto const status = read(&table, &diag);
        return Publication{status, table != nullptr};
      },
      [&] { cugeo_geometry_cudf_table_release(table); });
}

// Checks the geometry call `decode(&geometry, &info, &diag)` under
// publication_failures.
template <class Decode>
void geometry_failures(FailingPopContext const& context, std::string const& label,
                       Decode&& decode) {
  void* geometry = nullptr;
  publication_failures(
      context, label, expect,
      [&] {
        auto info = geometry_info();
        auto diag = diagnostic();
        auto const status = decode(&geometry, &info, &diag);
        return Publication{status, geometry != nullptr};
      },
      [&] { cugeo_geometry_cudf_spatial_geometry_release(geometry); });
}

// parquet_read_filtered_prune reads the GeoParquet trip fixture under a bbox
// prune alone whose envelope covers every row group; the other cases read
// u.parquet.
void parquet(FailingPopContext const& context, std::filesystem::path const& fixtures,
             std::string_view entry) {
  auto const prune = entry == "parquet_read_filtered_prune";
  auto const path =
      (prune ? fixtures / "geoparquet-bbox-prune" / "trip-covered-uncompressed.parquet"
             : fixtures / "query-output-text" / "u.parquet")
          .string();
  auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_desc);
  descriptor.path = bytes(path);
  cugeo_geometry_cudf_parquet_source* source = nullptr;
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_parquet_source_open(context.value, &descriptor, &source, &diag), diag,
          "Parquet source open");
  Projection const projection{prune ? std::vector<std::string>{"t_tripkey"}
                                    : std::vector<std::string>{"a", "c"}};
  if (entry == "parquet_read") {
    table_failures(context, "the Parquet read", [&](cugeo_geometry_cudf_table** table, cugeo_geometry_cudf_diagnostic* d) {
      return cugeo_geometry_cudf_parquet_source_read(source, &projection.value, table, d);
    });
  } else if (entry == "parquet_read_rows") {
    auto range = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_range);
    range.first_row = 1;
    range.row_count = 2;
    table_failures(context, "the Parquet range read",
                   [&](cugeo_geometry_cudf_table** table, cugeo_geometry_cudf_diagnostic* d) {
                     auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_range_read_info);
                     return cugeo_geometry_cudf_parquet_source_read_rows(source, &projection.value, &range,
                                                           table, &info, d);
                   });
  } else if (entry == "parquet_read_filtered") {
    auto filter = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_filter);
    filter.kind = CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_TEXT_EQUAL;
    filter.column = bytes("c");
    filter.literal = bytes("q");
    table_failures(context, "the filtered Parquet read",
                   [&](cugeo_geometry_cudf_table** table, cugeo_geometry_cudf_diagnostic* d) {
                     auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_filtered_read_info);
                     return cugeo_geometry_cudf_parquet_source_read_filtered(source, &projection.value,
                                                               &filter, table, &info, d);
                   });
  } else {
    auto filter = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_filter);
    filter.kind = CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_NONE;
    filter.prune = CUGEO_GEOMETRY_CUDF_PARQUET_ROW_PRUNE_BBOX;
    filter.prune_column = bytes("t_pickuploc");
    filter.prune_xmin = -180.0;
    filter.prune_ymin = -90.0;
    filter.prune_xmax = 180.0;
    filter.prune_ymax = 90.0;
    auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_filtered_read_info);
    table_failures(context, "the pruned Parquet read",
                   [&](cugeo_geometry_cudf_table** table, cugeo_geometry_cudf_diagnostic* d) {
                     info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_filtered_read_info);
                     return cugeo_geometry_cudf_parquet_source_read_filtered(source, &projection.value,
                                                               &filter, table, &info, d);
                   });
    // With no text filter, a prune that excludes no row group is the
    // complete-read path.
    expect(info.row_groups_total > 1 && info.row_groups_pruned == 0 &&
               info.row_groups_read == info.row_groups_total &&
               info.selected_rows == info.source_row_count,
           "the pruned Parquet read keeps every row group");
  }
  cugeo_geometry_cudf_parquet_source_release(source);
}

void csv(FailingPopContext const& context, std::string_view entry) {
  TextFile const file{"points.csv", "id,name,x,y\n1,a,1.5,2.5\n2,b,3,4\n3,,-1,0.25\n"};
  auto const path = file.path.string();
  auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_csv_source_desc);
  descriptor.path = bytes(path);
  descriptor.geometry_mode = CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_POINT_XY;
  descriptor.x_column = bytes("x");
  descriptor.y_column = bytes("y");
  if (entry == "csv_open") {
    cugeo_geometry_cudf_csv_source* opened = nullptr;
    publication_failures(
        context, "the CSV open", expect,
        [&] {
          auto diag = diagnostic();
          auto const status = cugeo_geometry_cudf_csv_source_open(context.value, &descriptor, &opened, &diag);
          return Publication{status, opened != nullptr};
        },
        [&] { cugeo_geometry_cudf_csv_source_release(opened); });
    return;
  }
  cugeo_geometry_cudf_csv_source* source = nullptr;
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_csv_source_open(context.value, &descriptor, &source, &diag), diag,
          "CSV source open");
  if (entry == "csv_read") {
    Projection const projection{{"id", "name"}};
    table_failures(context, "the CSV read", [&](cugeo_geometry_cudf_table** table, cugeo_geometry_cudf_diagnostic* d) {
      return cugeo_geometry_cudf_csv_source_read(source, &projection.value, table, d);
    });
  } else {
    auto const id = identity(0);
    geometry_failures(context, "the CSV geometry decode",
                      [&](void** geometry, cugeo_geometry_cuda_geometry_info* info, cugeo_geometry_cudf_diagnostic* d) {
                        return cugeo_geometry_cudf_csv_source_decode_geometry(source, CUGEO_GEOMETRY_CUDA_POINT, 0, &id, 0,
                                                                nullptr, geometry, info, nullptr,
                                                                d);
                      });
  }
  cugeo_geometry_cudf_csv_source_release(source);
}

void shapefile(FailingPopContext const& context, std::filesystem::path const& fixtures,
               std::string_view entry) {
  auto const path = (fixtures / "shapefile" / "points.shp").string();
  auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_shapefile_source_desc);
  descriptor.path = bytes(path);
  cugeo_geometry_cudf_shapefile_source* source = nullptr;
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_shapefile_source_open(context.value, &descriptor, &source, &diag), diag,
          "Shapefile source open");
  if (entry == "shapefile_read") {
    Projection const projection{{"ID", "NAME"}};
    table_failures(context, "the Shapefile read", [&](cugeo_geometry_cudf_table** table, cugeo_geometry_cudf_diagnostic* d) {
      return cugeo_geometry_cudf_shapefile_source_read(source, &projection.value, table, d);
    });
  } else {
    auto const id = identity(0);
    geometry_failures(context, "the Shapefile geometry decode",
                      [&](void** geometry, cugeo_geometry_cuda_geometry_info* info, cugeo_geometry_cudf_diagnostic* d) {
                        return cugeo_geometry_cudf_shapefile_source_decode_geometry(
                            source, CUGEO_GEOMETRY_CUDA_POINT, &id, 0, nullptr, geometry, info, d);
                      });
  }
  cugeo_geometry_cudf_shapefile_source_release(source);
}

void geojson(FailingPopContext const& context, std::string_view entry) {
  TextFile const file{
      "points.geojson",
      R"({"type":"FeatureCollection","features":[)"
      R"({"type":"Feature","properties":{"name":"a","n":1},)"
      R"("geometry":{"type":"Point","coordinates":[1.5,2.5]}},)"
      R"({"type":"Feature","properties":{"name":"b","n":2},)"
      R"("geometry":{"type":"Point","coordinates":[3,4]}}]})"};
  auto const path = file.path.string();
  auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_geojson_source_desc);
  descriptor.path = bytes(path);
  descriptor.format = CUGEO_GEOMETRY_CUDF_GEOJSON_FEATURE_COLLECTION;
  descriptor.staging = CUGEO_GEOMETRY_CUDF_GEOJSON_STAGING_HOST;
  cugeo_geometry_cudf_geojson_source* source = nullptr;
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_geojson_source_open(context.value, &descriptor, &source, &diag), diag,
          "GeoJSON source open");
  if (entry == "geojson_read") {
    Projection const projection{{"name", "n"}};
    table_failures(context, "the GeoJSON read", [&](cugeo_geometry_cudf_table** table, cugeo_geometry_cudf_diagnostic* d) {
      return cugeo_geometry_cudf_geojson_source_read(source, &projection.value, table, d);
    });
  } else {
    auto const id = identity(4326);
    geometry_failures(context, "the GeoJSON geometry decode",
                      [&](void** geometry, cugeo_geometry_cuda_geometry_info* info, cugeo_geometry_cudf_diagnostic* d) {
                        return cugeo_geometry_cudf_geojson_source_decode_geometry(source, CUGEO_GEOMETRY_CUDA_POINT, &id, 0, nullptr,
                                                                    geometry, info, d);
                      });
  }
  cugeo_geometry_cudf_geojson_source_release(source);
}

// The read with its geometry: a failed call publishes neither the table nor
// the geometry.
void flatgeobuf(FailingPopContext const& context, std::filesystem::path const& fixtures) {
  auto const path = (fixtures / "flatgeobuf" / "points.fgb").string();
  auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_flatgeobuf_source_desc);
  descriptor.path = bytes(path);
  cugeo_geometry_cudf_flatgeobuf_source* source = nullptr;
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_flatgeobuf_source_open(context.value, &descriptor, &source, &diag), diag,
          "FlatGeobuf source open");
  Projection const projection{{"id", "name"}};
  auto const id = identity(0);
  cugeo_geometry_cudf_table* table = nullptr;
  void* geometry = nullptr;
  publication_failures(
      context, "the FlatGeobuf read", expect,
      [&] {
        auto info = geometry_info();
        diag = diagnostic();
        auto const status = cugeo_geometry_cudf_flatgeobuf_source_read(source, &projection.value, nullptr,
                                                         CUGEO_GEOMETRY_CUDA_POINT, 0, &id, 0, nullptr, &table,
                                                         &geometry, &info, &diag);
        auto const published = table != nullptr || geometry != nullptr;
        expect(status != CUGEO_GEOMETRY_CUDF_SUCCESS || (table != nullptr && geometry != nullptr),
               "the FlatGeobuf read publishes its table and geometry together");
        return Publication{status, published};
      },
      [&] {
        cugeo_geometry_cudf_table_release(table);
        cugeo_geometry_cudf_spatial_geometry_release(geometry);
      });
  cugeo_geometry_cudf_flatgeobuf_source_release(source);
}

void filegdb(FailingPopContext const& context, std::filesystem::path const& fixtures,
             std::string_view entry) {
  auto const path = (fixtures / "ordinary" / "ordinary.gdb").string();
  auto desc = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_filegdb_source_desc);
  desc.path = bytes(path);
  desc.layer = bytes("Points");
  cugeo_geometry_cudf_filegdb_source* source{};
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_filegdb_source_open(context.value, &desc, &source, &diag), diag, "FileGDB open");
  Projection projection{{"OBJECTID", "label", "value"}};
  bool const geometry_requested = entry != "filegdb_read";
  bool const admit = entry == "filegdb_read_geometry_admitted";
  cugeo_geometry_cudf_table* table{};
  void* geometry{};
  auto rejections = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_decode_rejections);
  auto const source_identity = identity(4326);
  publication_failures(
      context, "FileGDB selected read", expect,
      [&] {
        auto info = geometry_info();
        info.rows = 91;
        auto diagnostic = ::diagnostic();
        auto status = cugeo_geometry_cudf_filegdb_source_read(source, &projection.value, nullptr,
            geometry_requested ? CUGEO_GEOMETRY_CUDA_POINT : 0,
            geometry_requested ? &source_identity : nullptr,
            admit ? CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED : 0, admit ? &rejections : nullptr, &table,
            geometry_requested ? &geometry : nullptr, geometry_requested ? &info : nullptr,
            &diagnostic);
        if (status == CUGEO_GEOMETRY_CUDF_SUCCESS)
          expect(table && (!geometry_requested || geometry), "FileGDB publishes every demanded output");
        else if (geometry_requested) {
          expect(info.rows == 91, "FileGDB failed read preserves caller geometry info");
          expect(rejections.rejected == nullptr && rejections.rejected_owner == nullptr &&
                 rejections.rejected_rows == 0, "FileGDB failed read publishes no rejections");
        }
        return Publication{status, table != nullptr || geometry != nullptr || rejections.rejected_owner != nullptr};
      },
      [&] {
        cugeo_geometry_cudf_table_release(table);
        cugeo_geometry_cudf_spatial_geometry_release(geometry);
        cugeo_geometry_cudf_external_owner_release(rejections.rejected_owner);
      });
  cugeo_geometry_cudf_filegdb_source_release(source);
}

void kml(FailingPopContext const& context) {
  TextFile file{"rejections.kml",
      "<kml xmlns=\"http://www.opengis.net/kml/2.2\"><Document><name>Demand</name>"
      "<Placemark><name>valid</name><LineString><coordinates>0,0 3,4</coordinates></LineString></Placemark>"
      "<Placemark><name>conversion</name><LineString><coordinates>bad,2</coordinates></LineString></Placemark>"
      "<Placemark><name>decode</name><LineString><coordinates>1,2</coordinates></LineString></Placemark>"
      "</Document></kml>"};
  auto const path = file.path.string();
  auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_kml_source_desc);
  descriptor.path = bytes(path); descriptor.layer = bytes("Demand");
  cugeo_geometry_cudf_kml_source* source{};
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_kml_source_open(context.value, &descriptor, &source, &diag), diag, "KML open");
  Projection projection{{"Name"}};
  auto const id = identity(4326);
  cugeo_geometry_cudf_table* table{};
  void* geometry{};
  auto rejections = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_decode_rejections);
  publication_failures(context, "KML admitted read", expect,
      [&] {
        auto info = geometry_info(); info.rows = 91;
        auto d = diagnostic();
        auto status = cugeo_geometry_cudf_kml_source_read(source, &projection.value, nullptr, CUGEO_GEOMETRY_CUDA_REGION, &id,
            CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED, &rejections, &table, &geometry, &info, &d);
        if (status == CUGEO_GEOMETRY_CUDF_SUCCESS)
          expect(table && geometry && rejections.rejected_rows == 2 && rejections.rejected_owner,
                 "KML read publishes both rejection phases with table and geometry");
        else {
          expect(info.rows == 91 && rejections.rejected_rows == 0 && rejections.rejected == nullptr,
                 "KML failed completion preserves outputs");
        }
        return Publication{status, table != nullptr || geometry != nullptr || rejections.rejected_owner != nullptr};
      },
      [&] {
        cugeo_geometry_cudf_table_release(table); cugeo_geometry_cudf_spatial_geometry_release(geometry);
        cugeo_geometry_cudf_external_owner_release(rejections.rejected_owner);
      });
  cugeo_geometry_cudf_kml_source_release(source);
}

constexpr std::string_view kCases[] = {
    "parquet_read",        "parquet_read_rows",       "parquet_read_filtered",
    "parquet_read_filtered_prune",
    "csv_open",            "csv_read",                "csv_decode_geometry",
    "shapefile_read",      "shapefile_decode_geometry",
    "geojson_read",        "geojson_decode_geometry",
    "flatgeobuf_read", "filegdb_read", "filegdb_read_geometry", "filegdb_read_geometry_admitted",
    "kml_read_geometry"};

}

int main(int argc, char** argv) {
  auto known = false;
  if (argc == 3)
    for (auto const name : kCases) known = known || name == argv[1];
  if (!known) {
    std::cerr << "usage: live_source_publication_test CASE FIXTURES\n";
    return 2;
  }
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::cerr << "live_source_publication_test: no CUDA device\n";
    return 1;
  }
  expect(cudaSetDevice(0) == cudaSuccess && cudaFree(nullptr) == cudaSuccess, "CUDA runtime");
  std::string_view const entry{argv[1]};
  std::filesystem::path const fixtures{argv[2]};
  auto run = [&](FailingPopContext const& context) {
    if (entry.starts_with("parquet_")) parquet(context, fixtures, entry);
    else if (entry.starts_with("csv_")) csv(context, entry);
    else if (entry.starts_with("shapefile_")) shapefile(context, fixtures, entry);
    else if (entry.starts_with("geojson_")) geojson(context, entry);
    else if (entry.starts_with("filegdb_")) filegdb(context, fixtures, entry);
    else if (entry == "kml_read_geometry") kml(context);
    else flatgeobuf(context, fixtures);
  };
  {
    FailingPopContext context;
    run(context);
  }
  if (entry.starts_with("filegdb_") || entry == "kml_read_geometry") {
    FailingPopContext context{mismatched_pop};
    run(context);
  }
  // KvikIO retains free pinned buffers at exit; release them while CUDA is live.
  expect(cudaDeviceSynchronize() == cudaSuccess, "retire I/O before pool teardown");
  kvikio::CudaPinnedBounceBufferPool::instance().clear();
  kvikio::CudaPageAlignedPinnedBounceBufferPool::instance().clear();
  std::cout << "live_source_publication_test " << entry << ": " << g_checks << " checks passed\n";
  return 0;
}
