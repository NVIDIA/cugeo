# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_parquet_source_bbox_dataset_test
  tests/live_parquet_source_bbox_dataset_test.cpp RUNTIME
  INCLUDES include src GENERATED_INCLUDES include private
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/geoparquet_bbox_dataset" LABELS gpu io
  TIMEOUT 120)
