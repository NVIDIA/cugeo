# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_parquet_geoarrow_test_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full
          --error-exitcode 9 $<TARGET_FILE:cugeo_geometry_cudf_live_parquet_geoarrow_test>
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/native_geoarrow"
  LABELS gpu sanitizer tier:nightly TIMEOUT 600 ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_parquet_geoarrow_point_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full
          --error-exitcode 9 $<TARGET_FILE:cugeo_geometry_cudf_live_parquet_geoarrow_test>
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/native_geoarrow" point
  LABELS gpu sanitizer TIMEOUT 600 ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
