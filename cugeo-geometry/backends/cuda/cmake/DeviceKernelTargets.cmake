# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Device-pass tests of tests/device, linked against the SDK's src/device
# objects or built from its device headers.
include(${CMAKE_CURRENT_LIST_DIR}/SphericalArcTargets.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/SpheroidArcTargets.cmake)
if(BUILD_TESTING)
  # The region-pair topology's ring sides against a sequential reference. It
  # links the region-pair device passes and the query objects that prepare its
  # columns.
  # The grid-wrap runs cap every grid-stride kernel at one block. chunk_lowest
  # reduces in shared memory and ring_sides across a warp: every sanitizer
  # each merge; each run is short.
  cugeo_geometry_cuda_add_test(NAME region_pair_ring_sides
    SOURCES tests/device/region_pair_ring_sides.cu $<TARGET_OBJECTS:cugeo_geometry_cuda_region_pair_cursor_objects>
            $<TARGET_OBJECTS:cugeo_geometry_cuda_query_objects> $<TARGET_OBJECTS:cugeo_geometry_cuda_primitives_objects>
            $<TARGET_OBJECTS:cugeo_geometry_cuda_free_memory_objects>
    LANGUAGE CXX CUDA
    INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/src"
    SDK_OPTIONS LINK CUDA::cudart CUDA::cuda_driver Threads::Threads ${CMAKE_DL_LIBS}
    LABELS gpu device region-predicate cursor RUN_SERIAL TIMEOUT 180)
  cugeo_geometry_cuda_add_test(NAME region_pair_ring_sides_grid_wrap TARGET cugeo_geometry_cuda_region_pair_ring_sides
    LAUNCHER ${CMAKE_COMMAND} -E env CUGEO_GEOMETRY_CUDA_TEST_REGION_PAIR_GRID_BLOCKS=1
    LABELS gpu device region-predicate cursor RUN_SERIAL TIMEOUT 180)
  cugeo_geometry_cuda_add_test(NAME region_pair_ring_sides SANITIZERS memcheck racecheck synccheck initcheck
    LABELS gpu device region-predicate TIMEOUT 600)
  cugeo_geometry_cuda_add_test(NAME region_pair_ring_sides_grid_wrap TARGET cugeo_geometry_cuda_region_pair_ring_sides
    SANITIZERS memcheck LABELS gpu device region-predicate TIMEOUT 600
    ENVIRONMENT "CUGEO_GEOMETRY_CUDA_TEST_REGION_PAIR_GRID_BLOCKS=1")
  # The Region pair cursor's first non-NULL rows against a sequential scan,
  # sides of no rows included. Its search is cub::DeviceFind::FindIf, whose
  # blocks share their tile's result in shared memory: every sanitizer each
  # merge; each run is short.
  cugeo_geometry_cuda_add_test(NAME region_pair_first_present
    SOURCES tests/device/region_pair_first_present.cu $<TARGET_OBJECTS:cugeo_geometry_cuda_region_pair_cursor_objects>
            $<TARGET_OBJECTS:cugeo_geometry_cuda_query_objects> $<TARGET_OBJECTS:cugeo_geometry_cuda_primitives_objects>
            $<TARGET_OBJECTS:cugeo_geometry_cuda_free_memory_objects>
    LANGUAGE CXX CUDA
    INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/src"
    SDK_OPTIONS LINK CUDA::cudart CUDA::cuda_driver Threads::Threads cugeo::geometry_cuda_test_support ${CMAKE_DL_LIBS}
    LABELS gpu device region-predicate cursor TIMEOUT 180)
  cugeo_geometry_cuda_add_test(NAME region_pair_first_present SANITIZERS memcheck racecheck synccheck initcheck
    LABELS gpu device region-predicate TIMEOUT 600)

  # Contracts for the shared warp-aggregated publication primitives
  # (src/device/warp_aggregate.cuh). Header-only, so the test compiles the
  # header directly rather than linking the SDK.
  cugeo_geometry_cuda_add_test(NAME warp_aggregate_contracts SOURCES tests/device/warp_aggregate.cu LANGUAGE CXX CUDA
    INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}" SDK_OPTIONS
    LINK CUDA::cudart LABELS gpu device warp RUN_SERIAL TIMEOUT 120)

  # The empty-part count kernel (src/device/empty_parts.cu) against a host
  # count. Tier: every merge.
  cugeo_geometry_cuda_add_test(NAME empty_parts_count
    SOURCES tests/device/empty_parts_count.cu $<TARGET_OBJECTS:cugeo_geometry_cuda_empty_parts_objects>
    LANGUAGE CXX CUDA INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}"
    LINK CUDA::cudart LABELS gpu device RUN_SERIAL TIMEOUT 120)
  cugeo_geometry_cuda_add_test(NAME empty_parts_count SANITIZERS memcheck LABELS gpu device TIMEOUT 600)

  # Exact orientation over the whole binary64 range
  # (src/geometry/unbounded_orientation.cuh); header-only.
  cugeo_geometry_cuda_add_test(NAME unbounded_orientation SOURCES tests/device/unbounded_orientation.cu LANGUAGE CXX CUDA
    INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}" SDK_OPTIONS
    LINK CUDA::cudart LABELS gpu device numeric RUN_SERIAL TIMEOUT 120)

  cugeo_geometry_cuda_add_test(NAME region_pair_area_fault_contracts
    SOURCES tests/device/region_pair_area_faults.cpp $<TARGET_OBJECTS:cugeo_geometry_cuda_region_pair_area_objects>
    LANGUAGE CXX CUDA INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}" SDK_OPTIONS
    LINK CUDA::cudart LABELS gpu sdk region-area RUN_SERIAL TIMEOUT 60)
endif()
