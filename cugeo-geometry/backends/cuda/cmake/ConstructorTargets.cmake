# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(NOT BUILD_TESTING)
  return()
endif()
cugeo_geometry_cuda_add_test(NAME sdk_geometry_constructors SOURCES tests/sdk/geometry_constructors.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda CUDA::cudart CUDA::cuda_driver cugeo::geometry_cuda_test_support ${CMAKE_DL_LIBS}
  LABELS gpu sdk io RUN_SERIAL TIMEOUT 180)
cugeo_geometry_cuda_add_test(NAME sdk_geometry_constructors SANITIZERS memcheck initcheck LEAK_CHECK
  LABELS gpu sdk io TIMEOUT 600)
cugeo_geometry_cuda_add_test(NAME sdk_geometry_constructor_faults TARGET cugeo_geometry_cuda_sdk_geometry_constructors
  ARGS --faults
  LAUNCHER ${CMAKE_COMMAND} -E env "LD_PRELOAD=$<TARGET_FILE:cugeo_geometry_cuda_fence_faults>"
  LABELS gpu sdk ownership RUN_SERIAL TIMEOUT 60)
