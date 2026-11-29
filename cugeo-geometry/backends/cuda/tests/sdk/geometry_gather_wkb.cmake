# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_geometry_gather_wkb SOURCES tests/sdk/geometry_gather_wkb.cpp
  LANGUAGE CXX INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}" SOURCE_DIR
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart cugeo::geometry_cuda_test_support
  LABELS gpu sdk RUN_SERIAL TIMEOUT 60 PROPERTIES ENABLE_EXPORTS ON)
cugeo_geometry_cuda_add_test(NAME sdk_geometry_gather_wkb SANITIZERS memcheck initcheck LEAK_CHECK
  LABELS gpu sdk TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME sdk_geometry_gather_wkb SANITIZERS racecheck synccheck
  EXTERNAL_DEFECTS racecheck-cub-warpspeed-scan
  LABELS gpu sdk TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME sdk_geometry_gather_wkb_timing TARGET cugeo_geometry_cuda_sdk_geometry_gather_wkb
  ARGS --timing LABELS gpu sdk benchmark tier:on-demand RUN_SERIAL TIMEOUT 600)
