# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_capability_contracts TARGET cugeo_geometry_cuda_sdk_capabilities
  SOURCES tests/sdk/capability_contracts.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda CUDA::cudart cugeo::geometry_cuda_test_support
  LABELS gpu sdk capabilities RUN_SERIAL TIMEOUT 180)
target_sources(cugeo_geometry_cuda_sdk_capabilities PRIVATE tests/sdk/selected_region_pairs.cpp tests/sdk/selected_relate.cpp)
target_include_directories(cugeo_geometry_cuda_sdk_capabilities PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_definitions(cugeo_geometry_cuda_sdk_capabilities PRIVATE CUGEO_GEOMETRY_CUDA_SELECTED_RELATE_NO_MAIN
  "CUGEO_GEOMETRY_CUDA_RELATE_FIXTURE=\"${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/fixtures/selected-relate/rows.tsv\"")
target_compile_definitions(cugeo_geometry_cuda_sdk_capabilities PRIVATE CUGEO_GEOMETRY_CUDA_SELECTED_REGION_PAIRS_NO_MAIN)
target_link_libraries(cugeo_geometry_cuda_sdk_capabilities PRIVATE CUDA::cuda_driver Threads::Threads
  ${CUGEO_GEOMETRY_CUDA_CCCL_TARGET})
