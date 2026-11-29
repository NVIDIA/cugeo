# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_flatgeobuf_fifo_test
  tests/reader_fifo_test.cpp RUNTIME
  INCLUDES include src GENERATED_INCLUDES include private
  ARGS flatgeobuf LABELS gpu io TIMEOUT 30)
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_shapefile_fifo_test
  COMMAND cugeo_geometry_cudf_flatgeobuf_fifo_test shapefile
  LABELS gpu io TIMEOUT 30)
