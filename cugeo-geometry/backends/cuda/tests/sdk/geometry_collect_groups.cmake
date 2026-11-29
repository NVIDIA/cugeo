# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_geometry_collect_groups SOURCES tests/sdk/geometry_collect_groups.cpp
  LANGUAGE CXX INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}" SOURCE_DIR
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart cugeo::geometry_cuda_test_support
  LABELS gpu sdk geometry collect TIMEOUT 60 PROPERTIES ENABLE_EXPORTS ON)
cugeo_geometry_cuda_add_test(NAME sdk_geometry_collect_groups SANITIZERS memcheck LEAK_CHECK
  LABELS gpu sdk geometry collect TIMEOUT 300)
cugeo_geometry_cuda_add_test(NAME sdk_geometry_collect_groups SANITIZERS racecheck synccheck
  LABELS gpu sdk geometry collect TIMEOUT 300)
cugeo_geometry_cuda_add_test(NAME sdk_geometry_collect_groups SANITIZERS initcheck
  LABELS gpu sdk geometry collect TIMEOUT 300 ENVIRONMENT "CUGEO_GEOMETRY_CUDA_TEST_COPY_SYNCHRONIZES=1")
cugeo_geometry_cuda_add_test(NAME sdk_geometry_collect_groups_stride TARGET cugeo_geometry_cuda_sdk_geometry_collect_groups
  ARGS stride LABELS gpu sdk geometry collect tier:nightly TIMEOUT 120)
