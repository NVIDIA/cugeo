# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_geometry_gather_mixed SOURCES tests/sdk/geometry_gather_mixed.cpp
  LANGUAGE CXX INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}"
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart cugeo::geometry_cuda_test_support
  LABELS gpu sdk RUN_SERIAL TIMEOUT 120)
cugeo_geometry_cuda_add_test(NAME sdk_geometry_gather_mixed SANITIZERS memcheck initcheck LEAK_CHECK
  LABELS gpu sdk TIMEOUT 300)
cugeo_geometry_cuda_add_test(NAME sdk_geometry_gather_mixed SANITIZERS racecheck synccheck
  LABELS gpu sdk tier:nightly TIMEOUT 300)
