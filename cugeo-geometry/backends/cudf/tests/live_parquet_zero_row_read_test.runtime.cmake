# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_parquet_zero_row_read_test
  tests/live_parquet_zero_row_read_test.cpp RUNTIME
  INCLUDES include src GENERATED_INCLUDES include private
  ARGS
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/parquet-zero-rows/building-sf0.1-zero-rows.parquet"
  LABELS gpu io TIMEOUT 120)
