# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_filegdb_text_test tests/filegdb_text_test.cpp RUNTIME
  INCLUDES include src tests GENERATED_INCLUDES include private NO_TEST)
# The text oracle in three shares of its layers and an entry of its wide
# models and GDAL captures; each read starts the driver once.
foreach(_share 0/3 1/3 2/3 captures)
  if(_share STREQUAL "captures")
    set(_option --captures)
    set(_suffix captures)
  else()
    set(_option --share=${_share})
    string(REGEX REPLACE "/.*" "" _suffix "${_share}")
  endif()
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_filegdb_text_test_${_suffix}
    COMMAND ${CUGEO_GEOMETRY_CUDF_FILEGDB_PYTHON} "${CMAKE_CURRENT_SOURCE_DIR}/tests/filegdb_text_oracle.py"
      $<TARGET_FILE:cugeo_geometry_cudf_filegdb_text_test> "${CUGEO_GEOMETRY_CUDF_FILEGDB_FIXTURE}" ${_option}
    LABELS gpu io TIMEOUT 180)
endforeach()
