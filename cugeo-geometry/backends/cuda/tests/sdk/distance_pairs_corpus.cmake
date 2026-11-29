# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_distance_pairs_corpus SOURCES tests/sdk/distance_pairs_corpus.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart cugeo::geometry_cuda_test_support
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/tests/proximity/postgis-moderate.bin"
       "${CMAKE_CURRENT_SOURCE_DIR}/tests/proximity/postgis-adversarial.bin"
       "${CMAKE_CURRENT_SOURCE_DIR}/tests/proximity/postgis-sentinel.bin"
  LABELS gpu sdk proximity RUN_SERIAL TIMEOUT 300)
target_link_libraries(cugeo_geometry_cuda_sdk_distance_pairs_corpus PRIVATE cugeo_geometry_cuda_fixture_identity)
cugeo_geometry_cuda_add_test(NAME sdk_distance_pairs_empty_corpus TARGET cugeo_geometry_cuda_sdk_distance_pairs_corpus
  LAUNCHER "${CMAKE_COMMAND}" -DEXPECT_EXIT=1 "-DEXPECT_OUTPUT=fixture declares no comparison rows"
           -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ExpectFailure.cmake" --
  ARGS "${CMAKE_CURRENT_BINARY_DIR}/fixture-identity/empty-proximity.bin"
  LABELS gpu sdk proximity RUN_SERIAL TIMEOUT 60)
set_property(TEST sdk_distance_pairs_empty_corpus PROPERTY FIXTURES_REQUIRED fixture_empty_proximity)
