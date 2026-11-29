# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set(_nearest_fixtures
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/sdk/distance_pairs_members.tsv"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/sdk/nearest_postgis.tsv")
cugeo_geometry_cuda_add_test(NAME sdk_nearest_search SOURCES tests/sdk/nearest_search.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart cugeo::geometry_cuda_test_support
  ARGS ${_nearest_fixtures}
  LABELS gpu sdk nearest cursor RUN_SERIAL TIMEOUT 300)
# The EMPTY-member queries and targets only. Tier: every merge.
cugeo_geometry_cuda_add_test(NAME sdk_nearest_search_empty_members TARGET cugeo_geometry_cuda_sdk_nearest_search
  SANITIZERS memcheck ARGS ${_nearest_fixtures} --empty-members LABELS gpu sdk nearest TIMEOUT 300)
