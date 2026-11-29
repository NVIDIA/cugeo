# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_filegdb_scalar_test tests/filegdb_scalar_test.cpp RUNTIME
  INCLUDES include src tests GENERATED_INCLUDES include private NO_TEST)
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_filegdb_scalar_test
  COMMAND ${CUGEO_GEOMETRY_CUDF_FILEGDB_PYTHON} "${CMAKE_CURRENT_SOURCE_DIR}/tests/filegdb_scalar_oracle.py"
    $<TARGET_FILE:cugeo_geometry_cudf_filegdb_scalar_test> "${CUGEO_GEOMETRY_CUDF_FILEGDB_FIXTURE}"
  LABELS gpu io TIMEOUT 180)
