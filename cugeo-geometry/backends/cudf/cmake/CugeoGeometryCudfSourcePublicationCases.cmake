# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The cases of cugeo_geometry_cudf_live_source_publication_test: one per file
# source call that publishes a table, a source or a geometry, run with each
# pop of its primary context failing in turn. The test's .native.cmake
# registers one ctest entry per case and its .sanitizer.cmake one memcheck
# entry per case.
#
# Sets CUGEO_GEOMETRY_CUDF_SOURCE_PUBLICATION_CASES, the case names, and
# CUGEO_GEOMETRY_CUDF_SOURCE_PUBLICATION_FIXTURES_<case>, its fixture directory.
include_guard(GLOBAL)

set(CUGEO_GEOMETRY_CUDF_SOURCE_PUBLICATION_CASES
  parquet_read parquet_read_rows parquet_read_filtered parquet_read_filtered_prune
  csv_open csv_read csv_decode_geometry
  shapefile_read shapefile_decode_geometry
  geojson_read geojson_decode_geometry
  flatgeobuf_read filegdb_read filegdb_read_geometry filegdb_read_geometry_admitted
  kml_read_geometry)
foreach(_case IN LISTS CUGEO_GEOMETRY_CUDF_SOURCE_PUBLICATION_CASES)
  if(_case MATCHES "^filegdb_")
    get_filename_component(CUGEO_GEOMETRY_CUDF_SOURCE_PUBLICATION_FIXTURES_${_case}
      "${CMAKE_CURRENT_LIST_DIR}/../../../tests/fixtures/filegdb" ABSOLUTE)
  else()
    get_filename_component(CUGEO_GEOMETRY_CUDF_SOURCE_PUBLICATION_FIXTURES_${_case}
      "${CMAKE_CURRENT_LIST_DIR}/../../../crates/execution/tests/fixtures" ABSOLUTE)
  endif()
endforeach()
