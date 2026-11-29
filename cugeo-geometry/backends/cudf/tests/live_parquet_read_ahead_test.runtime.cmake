# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Read-ahead of the next range or batch into the page cache, in a file the
# test writes in the build tree (skipped where its pages cannot be evicted).
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_parquet_read_ahead_test
  tests/live_parquet_read_ahead_test.cpp RUNTIME
  INCLUDES include src GENERATED_INCLUDES include private
  ARGS "${CMAKE_CURRENT_BINARY_DIR}"
  LABELS gpu io TIMEOUT 120 SKIP_RETURN_CODE 77)
