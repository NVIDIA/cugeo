# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

foreach(_tool memcheck initcheck racecheck synccheck)
  set(_osm_command ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND})
  set(_osm_skip ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
  set(_osm_tier)
  set(_osm_options)
  if(_tool STREQUAL "initcheck")
    set(_osm_command ${CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND})
    set(_osm_skip ${CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP})
  elseif(_tool STREQUAL "memcheck")
    set(_osm_options --leak-check full)
  else()
    set(_osm_tier tier:nightly)
  endif()
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_osm_pbf_source_${_tool}
    COMMAND ${_osm_command} --tool ${_tool} ${_osm_options} --error-exitcode 9
      $<TARGET_FILE:cugeo_geometry_cudf_live_osm_pbf_source_test>
      "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/fixtures/osm_pbf/dense-split.osm.pbf"
      multipolygons all
    LABELS gpu io sanitizer ${_osm_tier} TIMEOUT 60 ${_osm_skip})
endforeach()

foreach(_tool memcheck initcheck)
  if(_tool STREQUAL "initcheck")
    set(_osm_command ${CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND})
    set(_osm_skip ${CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP})
    set(_osm_options)
  else()
    set(_osm_command ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND})
    set(_osm_skip ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
    set(_osm_options --leak-check full)
  endif()
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_osm_pbf_rejections_${_tool}
    COMMAND ${_osm_command} --tool ${_tool} ${_osm_options} --error-exitcode 9
      $<TARGET_FILE:cugeo_geometry_cudf_live_osm_pbf_source_test>
      "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/fixtures/osm_pbf/short-standalone.osm.pbf"
      multipolygons admit
    LABELS gpu io sanitizer TIMEOUT 60 ${_osm_skip})
endforeach()
