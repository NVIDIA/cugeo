# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include_guard(GLOBAL)
include(cmake/KnnAverageSanitizerTests.cmake)

# Preloaded by the Python Arrow export test of the device rule
# (tests/test_cugeo.py) to report no pageable memory access.
add_library(cugeo_geometry_cudf_pageable_access_off MODULE tests/support/pageable_access_off.c)
target_link_libraries(cugeo_geometry_cudf_pageable_access_off PRIVATE CUDA::toolkit ${CMAKE_DL_LIBS})
set_target_properties(cugeo_geometry_cudf_pageable_access_off PROPERTIES
  PREFIX "" C_STANDARD 11 C_STANDARD_REQUIRED YES)
target_compile_options(cugeo_geometry_cudf_pageable_access_off PRIVATE
  $<$<COMPILE_LANG_AND_ID:C,GNU,Clang,AppleClang>:-Wall;-Wextra;-Werror>)

# Preloaded by the Python per-query CUDA call count test (tests/test_cugeo.py)
# to count driver waits, nonzero memsets and device memory readings.
add_library(cugeo_geometry_cudf_cuda_call_counts MODULE tests/support/cuda_call_counts.cpp)
target_link_libraries(cugeo_geometry_cudf_cuda_call_counts PRIVATE CUDA::toolkit ${CMAKE_DL_LIBS})
set_target_properties(cugeo_geometry_cudf_cuda_call_counts PROPERTIES
  PREFIX "" CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES)
target_compile_options(cugeo_geometry_cudf_cuda_call_counts PRIVATE
  $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang>:-Wall;-Wextra;-Werror>)

# cugeo_geometry_cudf_add_router_coverage(<target> [MERGE_GROUPS <group>...] [PATHS <section>...])
#
# Reruns live stage binary <target> counting every allocation libcudf makes
# from RMM's current device resource (router_coverage in
# tests/live_stage_router_coverage.hpp): each execution reports what was
# routed to its context and what passed the router on threads inside and
# outside calls, and fails on an allocation that passed it inside a call.
# Fault-injection, pool-failure and sweep groups add no query path. The rerun
# is tier:nightly, except the groups MERGE_GROUPS names.
#
# PATHS is the merge tier's router coverage: the sections whose executions
# reach every query path (stage implementations and delivery mode) the rerun
# reaches, each path in one section, with each case run in one form per path
# (router_coverage::paths_only). The <target>_router_coverage_paths entry
# fails when its paths differ from tests/router_coverage_paths.tsv; regenerate
# that file with tests/router_coverage_paths.py from the entries' logs.
function(cugeo_geometry_cudf_add_router_coverage target)
  cmake_parse_arguments(PARSE_ARGV 1 arg "" "" "MERGE_GROUPS;PATHS")
  set(_skip)
  foreach(_group IN LISTS _cugeo_geometry_cudf_sections_${target})
    string(REGEX MATCH "^[a-z0-9_]+=" _name "${_group}")
    string(REPLACE "=" "" _name "${_name}")
    if(_name MATCHES "fault|pool|exhaustion|adversarial|spill|stress|pages|chunkings")
      list(APPEND _skip ${_name})
    endif()
  endforeach()
  cugeo_geometry_cudf_add_live_stage_test(${target} SUFFIX _router_coverage NIGHTLY
    ENVIRONMENT "CUGEO_GEOMETRY_CUDF_TEST_ROUTER_COVERAGE=1" SKIP_GROUPS ${_skip}
    MERGE_GROUPS ${arg_MERGE_GROUPS})
  if(arg_PATHS)
    cugeo_geometry_cudf_add_test_command(${target}_router_coverage_paths
      COMMAND ${target} ${arg_PATHS}
      LABELS gpu TIMEOUT 1800
      ENVIRONMENT CUGEO_GEOMETRY_CUDF_TEST_ROUTER_COVERAGE=1
        "CUGEO_GEOMETRY_CUDF_TEST_ROUTER_COVERAGE_PATHS=${CMAKE_CURRENT_SOURCE_DIR}/tests/router_coverage_paths.tsv")
  endif()
endfunction()

cugeo_geometry_cudf_include_registrations(runtime)
