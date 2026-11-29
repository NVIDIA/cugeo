# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Point-region nearest and k-nearest-bound SDK tests, and the k-nearest-bound
# numeric device test.
if(BUILD_TESTING)
  cugeo_geometry_cuda_add_test(NAME sdk_point_region_nearest
    SOURCES tests/sdk/point_region_nearest.cpp tests/sdk/point_region_nearest_search.cpp LANGUAGE CXX
    SOURCE_DIR LINK cugeo::geometry_cuda CUDA::cuda_driver PROPERTIES ENABLE_EXPORTS ON
    LABELS gpu sdk point-region nearest cursor RUN_SERIAL TIMEOUT 180)
  cugeo_geometry_cuda_add_test(NAME sdk_point_region_nearest_pages SOURCES tests/sdk/point_region_nearest_pages.cpp
    LANGUAGE CXX LINK cugeo::geometry_cuda CUDA::cuda_driver PROPERTIES ENABLE_EXPORTS ON
    LABELS gpu sdk point-region nearest cursor oracle RUN_SERIAL TIMEOUT 180)
  cugeo_geometry_cuda_add_test(NAME sdk_point_region_nearest_pages_matrix
    SOURCES tests/sdk/point_region_nearest_pages_matrix.cpp LANGUAGE CXX
    LINK cugeo::geometry_cuda CUDA::cuda_driver PROPERTIES ENABLE_EXPORTS ON
    LABELS gpu sdk point-region nearest cursor oracle RUN_SERIAL TIMEOUT 300)
  cugeo_geometry_cuda_add_test(NAME sdk_point_region_nearest_pruning SOURCES tests/sdk/point_region_nearest_pruning.cpp
    LANGUAGE CXX LINK cugeo::geometry_cuda CUDA::cuda_driver PROPERTIES ENABLE_EXPORTS ON
    LABELS gpu sdk point-region nearest oracle RUN_SERIAL TIMEOUT 300)
  cugeo_geometry_cuda_add_test(NAME sdk_point_region_knn_bound SOURCES tests/sdk/point_region_knn_bound.cpp LANGUAGE CXX
    LINK cugeo::geometry_cuda CUDA::cuda_driver
    LABELS gpu sdk point-region nearest certificate cursor RUN_SERIAL TIMEOUT 180)
  cugeo_geometry_cuda_add_test(NAME sdk_point_region_knn_bound_narrow TARGET cugeo_geometry_cuda_sdk_point_region_knn_bound
    ARGS --narrow LABELS gpu sdk point-region nearest certificate cursor RUN_SERIAL TIMEOUT 180)
  # Tier: nightly, the full oracle (every flag set: 0, TIGHT, TIGHT|VERTICES;
  # every large k) and its small form (flags 0, large k at the seeded/unseeded
  # boundary 4096 and 4097).
  cugeo_geometry_cuda_add_test(NAME sdk_point_region_knn_bound_oracle SOURCES tests/sdk/point_region_knn_bound_oracle.cpp
    LANGUAGE CXX SOURCE_DIR LINK cugeo::geometry_cuda CUDA::cuda_driver
    LABELS gpu sdk point-region nearest certificate cursor tier:nightly RUN_SERIAL TIMEOUT 600)
  cugeo_geometry_cuda_add_test(NAME sdk_point_region_knn_bound_oracle_small
    TARGET cugeo_geometry_cuda_sdk_point_region_knn_bound_oracle
    ARGS --flags 0 --large-k-boundary LABELS gpu sdk point-region nearest certificate cursor tier:nightly RUN_SERIAL
    TIMEOUT 600)
  # Tier: merge, the oracle fixtures that fail when any of the four rounding
  # guards of the bound walk (lower-bound gap, strip corner, farthest corner,
  # vertex witness) is dropped.
  cugeo_geometry_cuda_add_test(NAME sdk_point_region_knn_bound_oracle_guards
    TARGET cugeo_geometry_cuda_sdk_point_region_knn_bound_oracle
    ARGS --flags 3 --fixture extreme_coordinates --fixture sliver_vertex_witness_dominates_evaluator
         --fixture sliver_hole_vertex_witness_dominates_evaluator
    LABELS gpu sdk point-region nearest certificate cursor RUN_SERIAL TIMEOUT 180)
  cugeo_geometry_cuda_add_test(NAME point_region_knn_bound_numeric
    SOURCES tests/device/point_region_knn_bound_numeric.cu
            $<TARGET_OBJECTS:cugeo_geometry_cuda_point_region_knn_bound_objects>
    LANGUAGE CXX CUDA INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}" SDK_OPTIONS
    LINK CUDA::cudart LABELS gpu device nearest certificate numeric RUN_SERIAL TIMEOUT 180)
endif()
