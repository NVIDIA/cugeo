# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_region_pair_cursor_dwithin SOURCES tests/sdk/region_pair_cursor_dwithin.cpp
  LANGUAGE CXX LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart cugeo::geometry_cuda_test_support
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/tests/sdk/distance_pairs_postgis.tsv" "${CMAKE_CURRENT_SOURCE_DIR}/tests/validity"
  LABELS gpu sdk region-predicate cursor RUN_SERIAL TIMEOUT 300)
# The long-edge pairs only: the part boxes and the measure without the
# intersection test of disjoint-box part pairs run warp collectives on both
# the distance-pairs and the cursor refine kernels. Tier: every merge.
cugeo_geometry_cuda_add_test(NAME sdk_region_pair_cursor_dwithin_long_edges TARGET cugeo_geometry_cuda_sdk_region_pair_cursor_dwithin
  SANITIZERS memcheck racecheck synccheck
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/tests/sdk/distance_pairs_postgis.tsv" "${CMAKE_CURRENT_SOURCE_DIR}/tests/validity" --long-edges
  LABELS gpu sdk region-predicate TIMEOUT 600)
# The SQL oracle corpus's radii of every eighth pair: each cursor still joins
# the whole corpus.
cugeo_geometry_cuda_add_test(NAME sdk_region_pair_cursor_dwithin_grid_wrap
  TARGET cugeo_geometry_cuda_sdk_region_pair_cursor_dwithin
  LAUNCHER ${CMAKE_COMMAND} -E env CUGEO_GEOMETRY_CUDA_TEST_REGION_PAIR_GRID_BLOCKS=1
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/tests/sdk/distance_pairs_postgis.tsv" "${CMAKE_CURRENT_SOURCE_DIR}/tests/validity"
       --sampled
  LABELS gpu sdk region-predicate cursor RUN_SERIAL TIMEOUT 600)
