# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_filegdb_source_test
  tests/live_filegdb_source_test.cpp RUNTIME
  INCLUDES include src GENERATED_INCLUDES include private NO_TEST)
# The source oracle in five shares of its batch reads and five entries of
# its captured, negative and control reads (CONTROL_PARTS in the oracle);
# each read starts the driver once.
foreach(_share 0/5 1/5 2/5 3/5 4/5 controls_captured_0 controls_captured_1 controls_source controls_rejections
               controls_rest)
  if(_share MATCHES "^controls_(.*)$")
    set(_option --controls=${CMAKE_MATCH_1})
    set(_suffix ${_share})
  else()
    set(_option --share=${_share})
    string(REGEX REPLACE "/.*" "" _suffix "${_share}")
  endif()
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_filegdb_source_test_${_suffix}
    COMMAND ${CUGEO_GEOMETRY_CUDF_FILEGDB_PYTHON} "${CMAKE_CURRENT_SOURCE_DIR}/tests/filegdb_source_oracle.py"
      $<TARGET_FILE:cugeo_geometry_cudf_live_filegdb_source_test> "${CUGEO_GEOMETRY_CUDF_FILEGDB_FIXTURE}" ${_option}
    LABELS gpu io TIMEOUT 300)
endforeach()
