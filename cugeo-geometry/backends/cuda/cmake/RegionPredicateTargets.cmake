# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_objects(cugeo_geometry_cuda_region_predicate_provider_objects
  src/providers/region_intersects.cpp
  src/providers/scalar_region_point_count.cpp)
cugeo_geometry_cuda_objects(cugeo_geometry_cuda_region_intersects_objects src/device/region_intersects.cu)
cugeo_geometry_cuda_objects(cugeo_geometry_cuda_scalar_region_point_count_objects src/device/scalar_region_point_count.cu)

if(BUILD_TESTING)
  cugeo_geometry_cuda_add_test(NAME region_intersects_contracts TARGET cugeo_geometry_cuda_region_intersects
    SOURCES tests/region_predicate/intersects.cu $<TARGET_OBJECTS:cugeo_geometry_cuda_region_intersects_objects>
    LANGUAGE CXX CUDA INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}" SDK_OPTIONS
    LINK CUDA::cudart LABELS gpu region-predicate RUN_SERIAL TIMEOUT 180)
  cugeo_geometry_cuda_add_test(NAME region_intersects_contracts TARGET cugeo_geometry_cuda_region_intersects
    SANITIZERS memcheck racecheck synccheck LEAK_CHECK LABELS gpu region-predicate TIMEOUT 300)

  # Fewer lanes than Points, oracle-compared (internal launch).
  cugeo_geometry_cuda_add_test(NAME scalar_region_lanes
    SOURCES tests/region_predicate/scalar_region_lanes.cu
            $<TARGET_OBJECTS:cugeo_geometry_cuda_scalar_region_point_count_objects>
    LANGUAGE CXX CUDA INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}" SDK_OPTIONS
    LINK CUDA::cudart LABELS gpu region-predicate RUN_SERIAL TIMEOUT 300)
endif()
