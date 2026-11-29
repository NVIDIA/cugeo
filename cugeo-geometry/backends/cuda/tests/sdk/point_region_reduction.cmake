# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The reduction objects supply cugeo_geometry_cuda_cpp_point_region_reduction_wave, the
# per-Point kernel's wave the declined-order case expects; the cases grade the
# shipped library, not this copy.
cugeo_geometry_cuda_add_test(NAME sdk_point_region_reduction
  SOURCES tests/sdk/point_region_reduction.cpp tests/sdk/point_region_reduction_progress.cpp
          tests/sdk/point_region_reduction_morton.cpp tests/sdk/point_region_reduction_topology.cpp
          tests/sdk/point_region_reduction_decline.cpp
          $<TARGET_OBJECTS:cugeo_geometry_cuda_point_region_reduction_objects> LANGUAGE CXX
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart Threads::Threads ${CMAKE_DL_LIBS}
       cugeo::geometry_cuda_test_support ${CUGEO_GEOMETRY_CUDA_CCCL_TARGET} LABELS gpu sdk RUN_SERIAL TIMEOUT 60)
# A case name the program does not have must fail it, not pass with nothing run.
cugeo_geometry_cuda_add_test(NAME sdk_point_region_reduction_rejects_unknown_case
  TARGET cugeo_geometry_cuda_sdk_point_region_reduction
  LAUNCHER "${CMAKE_COMMAND}" -DEXPECT_EXIT=1 "-DEXPECT_OUTPUT=unknown case no_such_case"
           -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ExpectFailure.cmake" --
  ARGS no_such_case LABELS gpu sdk TIMEOUT 60)
# DWithin's per-Point kernel over retained proximity flags, reached when the
# Point order is declined, under each sanitizer: it is the only entry that
# runs that kernel with flags. Tier: every merge.
cugeo_geometry_cuda_add_test(NAME sdk_point_region_reduction_order_decline TARGET cugeo_geometry_cuda_sdk_point_region_reduction
  SANITIZERS memcheck racecheck synccheck ARGS order_decline_dwithin_oracle LABELS gpu sdk proximity TIMEOUT 1800)
# The small cases that reach the Point-group kernels under each sanitizer:
# reduce_groups (fragments/point_region_group.cuh) and reduce_proximity_groups
# (fragments/proximity_group.cuh) both use warp collectives. Tier: every merge.
cugeo_geometry_cuda_add_test(NAME sdk_point_region_reduction_groups TARGET cugeo_geometry_cuda_sdk_point_region_reduction
  SANITIZERS memcheck racecheck synccheck ARGS differential_and_overflow group_reducer_and_pair_cursor_differential
       persistent_lanes_below_points_oracle topology_boundary_holes_multipart LABELS gpu sdk proximity TIMEOUT 1800)
# The wide persistent-lane state allocation fails with CAPACITY through the
# allocation fault tracer, or a caller's device allocator where the
# context's pages already hold it; the reducer must fall back to the
# configured tile.
cugeo_geometry_cuda_add_test(NAME sdk_point_region_reduction_lane_fallback TARGET cugeo_geometry_cuda_sdk_point_region_reduction
  LAUNCHER ${CMAKE_COMMAND} -E env "LD_PRELOAD=$<TARGET_FILE:cugeo_geometry_cuda_allocation_faults>"
  ARGS wide_lane_state_capacity_fallback LABELS gpu sdk allocation RUN_SERIAL TIMEOUT 120)
