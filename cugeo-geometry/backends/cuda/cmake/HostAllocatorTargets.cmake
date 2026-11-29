# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# cugeo_geometry_cuda_context_options.device_allocator tests: the allocator contract test,
# and existing SDK tests rerun with every context they create allocating
# through a test host allocator (preloaded; see
# tests/sdk/host_allocator_preload.cpp), one of them under memcheck.
if(NOT BUILD_TESTING OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  return()
endif()
cugeo_geometry_cuda_add_test(NAME sdk_device_allocator SOURCES tests/sdk/device_allocator.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart ${CUGEO_GEOMETRY_CUDA_CCCL_TARGET}
  LABELS gpu sdk memory TIMEOUT 300)

add_library(cugeo_geometry_cuda_host_allocator_preload SHARED tests/sdk/host_allocator_preload.cpp)
cugeo_geometry_cuda_fault_injector(cugeo_geometry_cuda_host_allocator_preload)
target_compile_features(cugeo_geometry_cuda_host_allocator_preload PRIVATE cxx_std_17)
target_include_directories(cugeo_geometry_cuda_host_allocator_preload PRIVATE include)
target_link_libraries(cugeo_geometry_cuda_host_allocator_preload PRIVATE
  CUDA::cudart ${CUGEO_GEOMETRY_CUDA_CCCL_TARGET} ${CMAKE_DL_LIBS} cugeo::geometry_cuda_test_support)
# Runs the test with the preload. The entry fails when the preload file is
# missing or the loader reports it cannot preload the object; the preload's
# exit checks fail it when a process that loaded the SDK attached no context.
function(cugeo_geometry_cuda_host_allocator_preload test)
  set_tests_properties(${test} PROPERTIES
    REQUIRED_FILES "$<TARGET_FILE:cugeo_geometry_cuda_host_allocator_preload>"
    ENVIRONMENT "LD_PRELOAD=$<TARGET_FILE:cugeo_geometry_cuda_host_allocator_preload>"
    FAIL_REGULAR_EXPRESSION "cannot be preloaded")
endfunction()
set(_host_allocator_cases
  sdk_wkb_decode cugeo_geometry_cuda_wkb_decode
  sdk_point_region_classification cugeo_geometry_cuda_sdk_point_region_classification
  sdk_point_region_reduction cugeo_geometry_cuda_sdk_point_region_reduction
  sdk_point_region_knn_bound cugeo_geometry_cuda_sdk_point_region_knn_bound
  sdk_point_region_nearest cugeo_geometry_cuda_sdk_point_region_nearest
  sdk_region_pair_cursor cugeo_geometry_cuda_sdk_region_pair_cursor
  sdk_region_pair_cursor_two_input cugeo_geometry_cuda_sdk_region_pair_cursor_two_input
  sdk_region_pair_area cugeo_geometry_cuda_sdk_region_pair_area
  sdk_region_selection cugeo_geometry_cuda_sdk_region_selection
  sdk_geometry_gather cugeo_geometry_cuda_sdk_geometry_gather
  sdk_point_metric_filter cugeo_geometry_cuda_sdk_point_metric_filter
  sdk_point_pair_metric cugeo_geometry_cuda_sdk_point_pair_metric
  sdk_grouped_point_hull cugeo_geometry_cuda_sdk_grouped_point_hull
  sdk_scalar_region_point_count cugeo_geometry_cuda_sdk_scalar_region_point_count
  sdk_jobs cugeo_geometry_cuda_sdk_jobs)
while(_host_allocator_cases)
  list(POP_FRONT _host_allocator_cases _name _target)
  cugeo_geometry_cuda_add_test(NAME ${_name}_host_allocator TARGET ${_target}
    LABELS gpu sdk memory host-allocator RUN_SERIAL TIMEOUT 600)
  cugeo_geometry_cuda_host_allocator_preload(${_name}_host_allocator)
endwhile()
# Each device buffer is its own pool allocation here, so memcheck reports a
# read past a buffer's end (rounded up to 256 bytes) that the provider's VMM
# pages would hide, such as the buffer ring chooser's on a column's last
# ringless part. Tier: every merge.
cugeo_geometry_cuda_add_test(NAME sdk_geometry_functions_host_allocator TARGET cugeo_geometry_cuda_sdk_geometry_functions
  SANITIZERS memcheck ARGS --centroid-oracle named LABELS gpu sdk memory host-allocator TIMEOUT 600)
cugeo_geometry_cuda_host_allocator_preload(sdk_geometry_functions_host_allocator_memcheck)
