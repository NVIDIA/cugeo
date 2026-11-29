# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_region_pair_cursor_relate SOURCES tests/sdk/region_pair_cursor_relate.cpp
  LANGUAGE CXX LINK cugeo::geometry_cuda CUDA::cuda_driver Threads::Threads
  LABELS gpu sdk region-predicate cursor RUN_SERIAL TIMEOUT 300)
cugeo_geometry_cuda_add_test(NAME sdk_region_pair_cursor_relate_flags TARGET cugeo_geometry_cuda_sdk_region_pair_cursor_relate
  ARGS --flag-counts LABELS gpu sdk region-predicate cursor RUN_SERIAL TIMEOUT 180)
foreach(_tool memcheck initcheck racecheck synccheck)
  set(_leaks)
  if(_tool STREQUAL "memcheck")
    set(_leaks --leak-check full)
  endif()
  cugeo_geometry_cuda_add_test(NAME sdk_region_pair_cursor_relate_${_tool}
    COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool ${_tool} ${_leaks} --error-exitcode 9
            $<TARGET_FILE:cugeo_geometry_cuda_sdk_region_pair_cursor_relate>
    LABELS gpu sdk region-predicate sanitizer RUN_SERIAL TIMEOUT 1800)
endforeach()
set_property(TEST sdk_region_pair_cursor_relate_racecheck
             APPEND PROPERTY LABELS tier:nightly)
cugeo_geometry_cuda_add_test(NAME sdk_region_pair_cursor_relate_flags TARGET cugeo_geometry_cuda_sdk_region_pair_cursor_relate
  SANITIZERS initcheck ARGS --flag-counts LABELS gpu sdk region-predicate TIMEOUT 300)
# The same oracle checks with every region-pair grid-stride kernel capped
# at one block, so that each of their loops wraps and the relate items of
# large rows run several blocks.
cugeo_geometry_cuda_add_test(NAME sdk_region_pair_cursor_relate_grid_wrap TARGET cugeo_geometry_cuda_sdk_region_pair_cursor_relate
  LAUNCHER ${CMAKE_COMMAND} -E env CUGEO_GEOMETRY_CUDA_TEST_REGION_PAIR_GRID_BLOCKS=1
  LABELS gpu sdk region-predicate cursor RUN_SERIAL TIMEOUT 600)
