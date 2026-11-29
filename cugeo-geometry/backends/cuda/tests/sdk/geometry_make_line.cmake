# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_geometry_make_line SOURCES tests/sdk/geometry_make_line.cpp
  LANGUAGE CXX INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}" SOURCE_DIR
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart cugeo::geometry_cuda_test_support
  LABELS gpu sdk geometry TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME sdk_geometry_make_line SANITIZERS memcheck LEAK_CHECK
  LABELS gpu sdk geometry TIMEOUT 300)
cugeo_geometry_cuda_add_test(NAME sdk_geometry_make_line SANITIZERS initcheck
  LABELS gpu sdk geometry TIMEOUT 300 ENVIRONMENT "CUGEO_GEOMETRY_CUDA_TEST_COPY_SYNCHRONIZES=1")
cugeo_geometry_cuda_add_test(NAME sdk_geometry_make_line_stride TARGET cugeo_geometry_cuda_sdk_geometry_make_line
  ARGS stride LABELS gpu sdk geometry tier:nightly TIMEOUT 120)
