# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_osm_pbf_source_test
  tests/live_osm_pbf_source_test.cpp RUNTIME
  INCLUDES include src GENERATED_INCLUDES include private NO_TEST)
foreach(_group core wire topology controls invalid capability grid limits)
  set(_osm_environment)
  if(_group STREQUAL "grid")
    set(_osm_environment CUGEO_GEOMETRY_CUDF_TEST_OSM_PBF_MAX_BLOCKS=1)
  endif()
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_osm_pbf_${_group}
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/osm_pbf_source_oracle.py"
      $<TARGET_FILE:cugeo_geometry_cudf_live_osm_pbf_source_test> ${_group}
    ENVIRONMENT ${_osm_environment} LABELS gpu io TIMEOUT 60)
endforeach()
