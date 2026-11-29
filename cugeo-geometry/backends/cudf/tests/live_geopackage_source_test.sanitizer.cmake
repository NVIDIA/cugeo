# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
foreach(_tool memcheck initcheck)
  if(_tool STREQUAL "initcheck")
    set(_gpkg_sanitizer ${CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND})
    set(_gpkg_options)
  else()
    set(_gpkg_sanitizer ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND})
    set(_gpkg_options --leak-check full)
  endif()
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_geopackage_${_tool}
    COMMAND ${CUGEO_GEOMETRY_CUDF_GEOPACKAGE_PYTHON} "${CMAKE_CURRENT_SOURCE_DIR}/tests/geopackage_source_oracle.py"
      $<TARGET_FILE:cugeo_geometry_cudf_live_geopackage_source_test> sanitize
      ${_gpkg_sanitizer} --tool ${_tool} ${_gpkg_options} --error-exitcode 9
    LABELS gpu io sanitizer TIMEOUT 60 SKIP_RETURN_CODE 77)
endforeach()
