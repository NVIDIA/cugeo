# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Interposes the CUDA runtime's waits to fail on demand.
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_shapefile_staging_retirement_test
  tests/shapefile_staging_retirement_test.cpp RUNTIME
  INCLUDES include src GENERATED_INCLUDES include private
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/../../crates/execution/tests/fixtures/shapefile"
  LABELS gpu io memory TIMEOUT 120 RUN_SERIAL)
