// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cudf/api.h"
#include "support/native_test_context.hpp"

#include <sys/stat.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>

int main(int argc, char** argv) {
  if (argc != 2) return EXIT_FAILURE;
  std::string_view const reader{argv[1]};
  if (reader != "flatgeobuf" && reader != "shapefile") return EXIT_FAILURE;
  auto pattern = (std::filesystem::temp_directory_path() / "cugeo_geometry_cudf-fifo-XXXXXX").string();
  if (::mkdtemp(pattern.data()) == nullptr) return EXIT_FAILURE;
  std::filesystem::path const dir{pattern};
  auto const path = (dir / (reader == "flatgeobuf" ? "data.fgb" : "data.shp")).string();
  if (::mkfifo(path.c_str(), 0600) != 0) return EXIT_FAILURE;
  if (reader == "shapefile") {
    std::ofstream shx{dir / "data.shx"};
    std::ofstream dbf{dir / "data.dbf"};
    if (!shx || !dbf) return EXIT_FAILURE;
  }
  cugeo::geometry::cudf::test::NativeContext context;
  auto diag = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  cugeo_geometry_cudf_bytes const name{reinterpret_cast<std::uint8_t const*>(path.data()), path.size()};
  cugeo_geometry_cudf_status status;
  if (reader == "flatgeobuf") {
    auto desc = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_flatgeobuf_source_desc);
    desc.path = name;
    cugeo_geometry_cudf_flatgeobuf_source* source{};
    status = cugeo_geometry_cudf_flatgeobuf_source_open(context.value, &desc, &source, &diag);
    if (source != nullptr) cugeo_geometry_cudf_flatgeobuf_source_release(source);
  } else {
    auto desc = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_shapefile_source_desc);
    desc.path = name;
    cugeo_geometry_cudf_shapefile_source* source{};
    status = cugeo_geometry_cudf_shapefile_source_open(context.value, &desc, &source, &diag);
    if (source != nullptr) cugeo_geometry_cudf_shapefile_source_release(source);
  }
  std::filesystem::remove_all(dir);
  if (status != CUGEO_GEOMETRY_CUDF_IO_ERROR) {
    std::fprintf(stderr, "%s FIFO: status %d, expected %d\n", argv[1],
                 static_cast<int>(status), static_cast<int>(CUGEO_GEOMETRY_CUDF_IO_ERROR));
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
