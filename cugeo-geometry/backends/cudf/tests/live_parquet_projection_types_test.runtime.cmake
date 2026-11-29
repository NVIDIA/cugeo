# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_parquet_projection_types_test
  tests/live_parquet_projection_types_test.cpp RUNTIME
  INCLUDES include src GENERATED_INCLUDES include private
  ARGS
    "${CMAKE_CURRENT_SOURCE_DIR}/../../crates/execution/tests/fixtures/wide-decimal/we.parquet"
  LABELS gpu io TIMEOUT 120)
target_link_libraries(cugeo_geometry_cudf_live_parquet_projection_types_test PRIVATE
  cugeo_geometry_cudf_cuda_error_producer kvikio::kvikio)
