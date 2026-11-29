# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_filegdb_datetime_test tests/filegdb_datetime_test.cpp RUNTIME
  INCLUDES include src tests GENERATED_INCLUDES include private NO_TEST)
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_filegdb_datetime_test
  COMMAND ${CUGEO_GEOMETRY_CUDF_FILEGDB_PYTHON} "${CMAKE_CURRENT_SOURCE_DIR}/tests/filegdb_datetime_oracle.py"
    $<TARGET_FILE:cugeo_geometry_cudf_filegdb_datetime_test> "${CUGEO_GEOMETRY_CUDF_FILEGDB_FIXTURE}"
  LABELS gpu io TIMEOUT 180)
