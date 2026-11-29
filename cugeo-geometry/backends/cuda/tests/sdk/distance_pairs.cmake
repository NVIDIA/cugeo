# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set(_distance_fixtures
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/sdk/distance_pairs_postgis.tsv"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/sdk/distance_pairs_members.tsv"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/sdk/distance_pairs_guards.tsv")
cugeo_geometry_cuda_add_test(NAME sdk_distance_pairs SOURCES tests/sdk/distance_pairs.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart cugeo::geometry_cuda_test_support
  ARGS ${_distance_fixtures}
  LABELS gpu sdk RUN_SERIAL TIMEOUT 300)
# The pairs and guards with EMPTY members only: a ringless part read as a
# sequence reads past the offsets. Tier: every merge.
cugeo_geometry_cuda_add_test(NAME sdk_distance_pairs_empty_members TARGET cugeo_geometry_cuda_sdk_distance_pairs
  SANITIZERS memcheck ARGS ${_distance_fixtures} --empty-members LABELS gpu sdk proximity TIMEOUT 300)
