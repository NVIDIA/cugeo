# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Every candidate strategy against a rectangle model, the SQL oracle reach edges
# and each other; the test sets CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE per cursor.
# Tier: every merge; the sanitizer runs nightly, with their --small cases,
# which leave out those over 200,000 rows and the infinite radius, every
# merge.
cugeo_geometry_cuda_add_test(NAME sdk_region_pair_cursor_strategies SOURCES tests/sdk/region_pair_cursor_strategies.cpp
  LANGUAGE CXX LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart Threads::Threads
  LABELS gpu sdk region-predicate cursor RUN_SERIAL TIMEOUT 180)
foreach(_tool memcheck initcheck)
  set(_leaks)
  if(_tool STREQUAL "memcheck")
    set(_leaks --leak-check full)
  endif()
  cugeo_geometry_cuda_add_test(NAME sdk_region_pair_cursor_strategies_${_tool}
    COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool ${_tool} ${_leaks} --error-exitcode 9
            $<TARGET_FILE:cugeo_geometry_cuda_sdk_region_pair_cursor_strategies> --sanitizer
    LABELS gpu sdk region-predicate sanitizer tier:nightly RUN_SERIAL TIMEOUT 900)
  cugeo_geometry_cuda_add_test(NAME sdk_region_pair_cursor_strategies_small_${_tool}
    COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool ${_tool} ${_leaks} --error-exitcode 9
            $<TARGET_FILE:cugeo_geometry_cuda_sdk_region_pair_cursor_strategies> --sanitizer --small
    LABELS gpu sdk region-predicate sanitizer RUN_SERIAL TIMEOUT 900)
endforeach()
