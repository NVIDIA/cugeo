# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(TARGET cugeo_geometry_cuda_sdk_geography_distance_pruning
  SOURCES tests/sdk/geography_distance_pruning.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart cugeo::geometry_cuda_test_support
  NO_TEST)
cugeo_geometry_cuda_add_test(NAME sdk_geography_distance_pruning CASES packed wkb
  LABELS gpu sdk geography TIMEOUT 60 RUN_SERIAL)
cugeo_geometry_cuda_add_test(NAME sdk_geography_distance_pruning SANITIZERS initcheck
  LABELS gpu sdk geography TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME sdk_geography_distance_pruning SANITIZERS memcheck LEAK_CHECK
  LABELS gpu sdk geography tier:nightly TIMEOUT 300)
cugeo_geometry_cuda_add_test(NAME sdk_geography_distance_pruning SANITIZERS racecheck synccheck
  LABELS gpu sdk geography tier:nightly TIMEOUT 300)
