# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_region_pair_cursor_two_input SOURCES tests/sdk/region_pair_cursor_two_input.cpp
  LANGUAGE CXX LINK cugeo::geometry_cuda CUDA::cuda_driver Threads::Threads
  LABELS gpu sdk region-predicate cursor RUN_SERIAL TIMEOUT 180)
cugeo_geometry_cuda_add_test(NAME sdk_region_pair_cursor_two_input SANITIZERS memcheck synccheck
  LABELS gpu sdk region-predicate TIMEOUT 1200)
# Racecheck in three entries: the contracts without the random fixtures, and
# the random seeds in two parts. The contracts' mixed-SRID refusals run
# cub::DeviceFind::FindIf, whose blocks share their tile's result in shared
# memory and publish it with an atomic minimum. Tier: every merge.
foreach(_mode IN ITEMS contracts random-0 random-1)
  string(REPLACE "-" "_" _entry "${_mode}")
  cugeo_geometry_cuda_add_test(NAME sdk_region_pair_cursor_two_input_${_entry}
    TARGET cugeo_geometry_cuda_sdk_region_pair_cursor_two_input ARGS --${_mode} SANITIZERS racecheck
    LABELS gpu sdk region-predicate TIMEOUT 1200)
endforeach()
# The first-match contracts with every region-pair grid capped at one block,
# so that the first-match kernel's row loop wraps.
cugeo_geometry_cuda_add_test(NAME sdk_region_pair_cursor_two_input_first_match_grid_wrap
  TARGET cugeo_geometry_cuda_sdk_region_pair_cursor_two_input
  LAUNCHER ${CMAKE_COMMAND} -E env CUGEO_GEOMETRY_CUDA_TEST_REGION_PAIR_GRID_BLOCKS=1
  ARGS --first-match
  LABELS gpu sdk region-predicate cursor RUN_SERIAL TIMEOUT 180)
