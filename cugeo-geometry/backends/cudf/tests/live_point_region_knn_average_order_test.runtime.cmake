# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_point_region_knn_average_order_test
  tests/live_point_region_knn_average_order_test.cpp RUNTIME
  INCLUDES include src GENERATED_INCLUDES include private
  PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES CUDA_EXTENSIONS NO
  LABELS gpu q12 relational TIMEOUT 240 RUN_SERIAL)
cugeo_geometry_cudf_knn_average_sanitizer_tests(
  CUDA_VERSION "${CMAKE_CUDA_COMPILER_VERSION}"
  ARCHITECTURES ${CUGEO_GEOMETRY_CUDF_CUDA_ARCHITECTURES})
