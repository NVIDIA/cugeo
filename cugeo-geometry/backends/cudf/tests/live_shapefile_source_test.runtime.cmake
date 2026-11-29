# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_shapefile_source_test
  tests/live_shapefile_source_test.cpp RUNTIME
  INCLUDES include src GENERATED_INCLUDES include private
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/../../crates/execution/tests/fixtures/shapefile"
  LABELS gpu io TIMEOUT 300)
# One DBF text column past 2^31 - 1 bytes: a 2.2 GB generated file in the
# build tree, removed by the fixture's cleanup however the case ends, and a
# context of 8192 MiB of input device memory.
set(_text_past_int32_dir "${CMAKE_CURRENT_BINARY_DIR}/text_past_int32")
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_shapefile_source_text_past_int32
  COMMAND cugeo_geometry_cudf_live_shapefile_source_test
          "${CMAKE_CURRENT_SOURCE_DIR}/../../crates/execution/tests/fixtures/shapefile"
          text_past_int32 "${_text_past_int32_dir}"
  LABELS gpu io tier:on-demand TIMEOUT 1200
  TEST_PROPERTIES FIXTURES_REQUIRED cugeo_geometry_cudf_text_past_int32_files)
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_shapefile_source_text_past_int32_cleanup
  COMMAND ${CMAKE_COMMAND} -E rm -rf "${_text_past_int32_dir}"
  LABELS io tier:on-demand
  TEST_PROPERTIES FIXTURES_CLEANUP cugeo_geometry_cudf_text_past_int32_files)
