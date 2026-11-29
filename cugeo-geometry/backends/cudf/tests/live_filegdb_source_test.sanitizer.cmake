# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_filegdb_source_test_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full
    --error-exitcode 9 --target-processes all ${CUGEO_GEOMETRY_CUDF_FILEGDB_PYTHON}
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/filegdb_source_oracle.py"
    $<TARGET_FILE:cugeo_geometry_cudf_live_filegdb_source_test> "${CUGEO_GEOMETRY_CUDF_FILEGDB_FIXTURE}" --small
  LABELS gpu io sanitizer TIMEOUT 600 RUN_SERIAL ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})

cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_filegdb_source_test_initcheck
  COMMAND ${CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND} --tool initcheck --error-exitcode 9
    --target-processes all ${CUGEO_GEOMETRY_CUDF_FILEGDB_PYTHON}
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/filegdb_source_oracle.py"
    $<TARGET_FILE:cugeo_geometry_cudf_live_filegdb_source_test> "${CUGEO_GEOMETRY_CUDF_FILEGDB_FIXTURE}" --rejections
  LABELS gpu io sanitizer TIMEOUT 60 RUN_SERIAL ${CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP})
