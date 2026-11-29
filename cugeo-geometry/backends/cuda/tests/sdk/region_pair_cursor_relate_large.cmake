# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_region_pair_cursor_relate_large SOURCES tests/sdk/region_pair_cursor_relate_large.cpp
  LANGUAGE CXX LINK cugeo::geometry_cuda CUDA::cuda_driver Threads::Threads
  LABELS gpu sdk region-predicate cursor RUN_SERIAL TIMEOUT 600)
# The same oracle checks with every region-pair grid-stride kernel capped
# at one block, so that each of their loops wraps and the relate items of
# large rows run several blocks.
cugeo_geometry_cuda_add_test(NAME sdk_region_pair_cursor_relate_large_grid_wrap TARGET cugeo_geometry_cuda_sdk_region_pair_cursor_relate_large
  LAUNCHER ${CMAKE_COMMAND} -E env CUGEO_GEOMETRY_CUDA_TEST_REGION_PAIR_GRID_BLOCKS=1
  LABELS gpu sdk region-predicate cursor RUN_SERIAL TIMEOUT 600)
