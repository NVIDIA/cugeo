# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_geopackage_source_test
  tests/live_geopackage_source_test.cpp RUNTIME
  INCLUDES include src GENERATED_INCLUDES include private NO_TEST)
foreach(_case mixed-512 mixed-4096 mixed-65536 polygons-512 polygons-4096 polygons-65536 crs capabilities invalid changed)
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_geopackage_${_case}_test
    COMMAND ${CUGEO_GEOMETRY_CUDF_GEOPACKAGE_PYTHON} "${CMAKE_CURRENT_SOURCE_DIR}/tests/geopackage_source_oracle.py"
      $<TARGET_FILE:cugeo_geometry_cudf_live_geopackage_source_test> "${_case}"
    LABELS gpu io TIMEOUT 60 SKIP_RETURN_CODE 77)
endforeach()
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_geopackage_large_offsets_test
  COMMAND ${CUGEO_GEOMETRY_CUDF_GEOPACKAGE_PYTHON} "${CMAKE_CURRENT_SOURCE_DIR}/tests/geopackage_source_oracle.py"
    $<TARGET_FILE:cugeo_geometry_cudf_live_geopackage_source_test> mixed-4096
  LABELS gpu io TIMEOUT 60 SKIP_RETURN_CODE 77
  ENVIRONMENT LIBCUDF_LARGE_STRINGS_THRESHOLD=1 CUGEO_GPKG_EXPECT_INT64_OFFSETS=1)
