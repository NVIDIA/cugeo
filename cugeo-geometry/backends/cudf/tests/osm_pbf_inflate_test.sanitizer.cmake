# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

foreach(_tool memcheck initcheck)
  set(_osm_command ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND})
  set(_osm_skip ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
  if(_tool STREQUAL "initcheck")
    set(_osm_command ${CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND})
    set(_osm_skip ${CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP})
  endif()
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_osm_pbf_inflate_${_tool}
    COMMAND ${_osm_command} --tool ${_tool} --error-exitcode 9
      $<TARGET_FILE:cugeo_geometry_cudf_osm_pbf_inflate_test>
    LABELS gpu io sanitizer TIMEOUT 60 ${_osm_skip})
endforeach()
