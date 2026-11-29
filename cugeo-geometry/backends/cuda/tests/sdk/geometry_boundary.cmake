# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_geometry_boundary SOURCES tests/sdk/geometry_boundary.cpp LANGUAGE CXX
  INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}" SOURCE_DIR LINK cugeo::geometry_cuda cugeo::geometry_cuda_test_support
    CUDA::cuda_driver CUDA::cudart LABELS gpu sdk boundary RUN_SERIAL TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME sdk_geometry_boundary SANITIZERS memcheck LEAK_CHECK
  LABELS gpu sdk boundary TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME sdk_geometry_boundary SANITIZERS initcheck
  LABELS gpu sdk boundary TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME sdk_geometry_boundary SANITIZERS racecheck synccheck
  EXTERNAL_DEFECTS racecheck-cub-warpspeed-scan
  LABELS gpu sdk boundary tier:nightly TIMEOUT 60)
