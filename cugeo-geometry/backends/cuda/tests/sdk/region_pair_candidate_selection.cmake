# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Candidate selection by the rule table of src/index/selection.h: each
# cursor's strategy and decline, its pairs against a model of disjoint
# squares and Points, and its work against a cursor forced onto the same
# strategy, plus one read of the right index's facts when it builds packed
# STR; cold cursors run the BVH below q*alpha = n and build packed STR at
# it, later cursors reuse the overlay, and the quadtree runs only when
# forced, over Points; the EMPTY, NONFINITE and DEGENERATE_EXTENT guards;
# admission at a build's peak and, in VMM mode and under a caller
# allocator, at the forced strategy's threshold; refused builds; and a
# caller device allocator that fails a build's allocation or refuses the
# refinement batch. Through the preloaded runtime fault seam, its
# runtime_faults entry fails, by the call site the SDK marks
# (src/primitives/call_site.h), a memset, a copy and a device query of
# each build and its size query, packed STR's stream query in admission's
# size query, each device query of its batch cursor's requirement query in
# admission, the first device query of its batch cursor's start in and
# outside that start's requirement query and a span's pointer query in its
# build, and the stream query of each creation's final
# synchronize, and makes packed STR's batch cursor requirement query in
# admission and in the workspace see another device current, which fails
# creation with CUGEO_GEOMETRY_CUDA_DEVICE_ERROR; its runtime_fault_sweep entry fails
# each such call of a selecting creation, on the device as it reports
# itself and as one without cooperative launch, and finds a failed call of
# a batch cursor's requirement query and of its start, plan or pages, each
# CUGEO_GEOMETRY_CUDA_DEVICE_ERROR.
# Tier: every merge, sanitizers included, each sanitizer run in three
# entries: the rule table's cold, warm and forced cases, its guards, and the
# failure cases; the sweep nightly.
cugeo_geometry_cuda_add_test(NAME sdk_region_pair_candidate_selection
  SOURCES tests/sdk/region_pair_candidate_selection.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart ${CUGEO_GEOMETRY_CUDA_CCCL_TARGET}
       ${CMAKE_DL_LIBS} cugeo::geometry_cuda_test_support
  LABELS gpu sdk region-predicate cursor RUN_SERIAL TIMEOUT 300)
cugeo_geometry_cuda_add_test(NAME sdk_region_pair_candidate_selection_runtime_faults
  COMMAND ${CMAKE_COMMAND} -E env "LD_PRELOAD=$<TARGET_FILE:cugeo_geometry_cuda_runtime_faults>"
          $<TARGET_FILE:cugeo_geometry_cuda_sdk_region_pair_candidate_selection> --runtime-faults
  LABELS gpu sdk region-predicate cursor RUN_SERIAL TIMEOUT 600)
cugeo_geometry_cuda_add_test(NAME sdk_region_pair_candidate_selection_runtime_fault_sweep
  COMMAND ${CMAKE_COMMAND} -E env "LD_PRELOAD=$<TARGET_FILE:cugeo_geometry_cuda_runtime_faults>"
          $<TARGET_FILE:cugeo_geometry_cuda_sdk_region_pair_candidate_selection> --runtime-fault-sweep
  LABELS gpu sdk region-predicate cursor tier:nightly RUN_SERIAL TIMEOUT 1800)
foreach(_tool memcheck initcheck)
  set(_leaks)
  if(_tool STREQUAL "memcheck")
    set(_leaks --leak-check full)
  endif()
  foreach(_part rules guards failures)
    cugeo_geometry_cuda_add_test(NAME sdk_region_pair_candidate_selection_${_part}_${_tool}
      COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool ${_tool} ${_leaks} --error-exitcode 9
              $<TARGET_FILE:cugeo_geometry_cuda_sdk_region_pair_candidate_selection> --sanitizer ${_part}
      LABELS gpu sdk region-predicate sanitizer RUN_SERIAL TIMEOUT 900)
  endforeach()
endforeach()
