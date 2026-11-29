# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_parquet_complete_read_test
  tests/live_parquet_complete_read_test.cpp RUNTIME
  INCLUDES include src GENERATED_INCLUDES include private
  LABELS gpu io TIMEOUT 120)
# A threshold between one batch's payload bytes and the dataset's: Int32
# batch offsets assemble into Int64 output offsets.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_parquet_complete_read_int64_offsets_test
  COMMAND cugeo_geometry_cudf_live_parquet_complete_read_test
  LABELS gpu io TIMEOUT 120 ENVIRONMENT LIBCUDF_LARGE_STRINGS_THRESHOLD=16777216)
