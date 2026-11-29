# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_parquet_geoarrow_test
  tests/live_parquet_geoarrow_test.cpp RUNTIME
  INCLUDES include src GENERATED_INCLUDES include private
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/native_geoarrow"
  LABELS gpu io TIMEOUT 120)
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_parquet_geoarrow_preserve_members_test
  COMMAND cugeo_geometry_cudf_live_parquet_geoarrow_test
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/native_geoarrow" preserve_members
  LABELS gpu io TIMEOUT 120)
