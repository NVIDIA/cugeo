# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Tier: every merge. The private inline evaluator has no separately linked object.
set(_rows "${CMAKE_CURRENT_SOURCE_DIR}/tests/sdk/point-within/rows.tsv")
cugeo_geometry_cuda_add_test(NAME sdk_point_within SOURCES tests/sdk/point_within.cu LANGUAGE CUDA
  INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" SDK_OPTIONS LINK CUDA::cudart
  ARGS "${_rows}" LABELS gpu sdk TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME sdk_point_within TARGET cugeo_geometry_cuda_sdk_point_within
  SANITIZERS memcheck initcheck LEAK_CHECK ARGS "${_rows}" LABELS gpu sdk TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME sdk_point_within TARGET cugeo_geometry_cuda_sdk_point_within
  SANITIZERS racecheck synccheck ARGS "${_rows}" LABELS gpu sdk tier:nightly TIMEOUT 60)

set(_bounds "${CMAKE_CURRENT_SOURCE_DIR}/tests/sdk/point-within/bounds.tsv")
cugeo_geometry_cuda_add_test(NAME sdk_point_distance_bounds SOURCES tests/sdk/point_distance_bounds.cu
  LANGUAGE CUDA INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" SDK_OPTIONS LINK CUDA::cudart
  ARGS "${_bounds}" LABELS gpu sdk TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME sdk_point_distance_bounds TARGET cugeo_geometry_cuda_sdk_point_distance_bounds
  SANITIZERS memcheck initcheck LEAK_CHECK ARGS "${_bounds}" LABELS gpu sdk TIMEOUT 60)
