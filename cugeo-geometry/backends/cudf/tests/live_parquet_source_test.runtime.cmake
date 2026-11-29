# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_parquet_source_test tests/live_parquet_source_test.cpp
  RUNTIME INCLUDES include src GENERATED_INCLUDES include private NO_TEST)
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_parquet_source_building_test
  COMMAND cugeo_geometry_cudf_live_parquet_source_test
    "${CMAKE_CURRENT_SOURCE_DIR}/../../crates/execution/tests/fixtures/spatialbench-q8-local-files/building-nonnull.parquet"
    --require-building
  LABELS gpu io TIMEOUT 120)
if(CUGEO_GEOMETRY_CUDF_LIVE_PARQUET_SOURCE)
  if(NOT EXISTS "${CUGEO_GEOMETRY_CUDF_LIVE_PARQUET_SOURCE}")
    message(FATAL_ERROR
      "CUGEO_GEOMETRY_CUDF_LIVE_PARQUET_SOURCE does not exist: ${CUGEO_GEOMETRY_CUDF_LIVE_PARQUET_SOURCE}")
  endif()
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_parquet_source_test
    COMMAND cugeo_geometry_cudf_live_parquet_source_test "${CUGEO_GEOMETRY_CUDF_LIVE_PARQUET_SOURCE}"
    LABELS gpu io TIMEOUT 120)
else()
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_parquet_source_test
    COMMAND /bin/sh -c "echo \"SKIP CUGEO_GEOMETRY_CUDF_LIVE_PARQUET_SOURCE is not set\" && exit 77"
    LABELS gpu io TIMEOUT 120 SKIP_RETURN_CODE 77)
endif()
