# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

foreach(_tool memcheck initcheck)
  if(_tool STREQUAL "initcheck")
    set(_kml_sanitizer ${CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND})
    set(_kml_skip ${CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP})
    set(_kml_options)
  else()
    set(_kml_sanitizer ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND})
    set(_kml_skip ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
    set(_kml_options --leak-check full)
  endif()
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_kml_${_tool}
    COMMAND ${_kml_sanitizer} --tool ${_tool} ${_kml_options} --error-exitcode 9
      $<TARGET_FILE:cugeo_geometry_cudf_live_kml_source_test>
      "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/fixtures/kml/ordinary.kml"
      Features 0 all 1 id Name description integer unsigned fraction flag label
    LABELS gpu io sanitizer TIMEOUT 60 ${_kml_skip})
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_kml_rejections_${_tool}
    COMMAND ${_kml_sanitizer} --tool ${_tool} ${_kml_options} --error-exitcode 9
      --target-processes all "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/kml_source_oracle.py"
      $<TARGET_FILE:cugeo_geometry_cudf_live_kml_source_test>
      "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/fixtures/kml" sanitize-rejections
    LABELS gpu io sanitizer TIMEOUT 60 ${_kml_skip})
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_kml_work_${_tool}
    COMMAND ${_kml_sanitizer} --tool ${_tool} ${_kml_options} --error-exitcode 9
      --target-processes all "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/kml_source_oracle.py"
      $<TARGET_FILE:cugeo_geometry_cudf_live_kml_source_test>
      "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/fixtures/kml" sanitize-work
    LABELS gpu io sanitizer TIMEOUT 60 ${_kml_skip})
endforeach()
