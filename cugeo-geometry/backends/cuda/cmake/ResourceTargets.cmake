# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(BUILD_TESTING)
  add_library(cugeo_geometry_cuda_fence_faults SHARED tests/sdk/fence_faults.cpp)
  cugeo_geometry_cuda_fault_injector(cugeo_geometry_cuda_fence_faults)
  target_compile_features(cugeo_geometry_cuda_fence_faults PRIVATE cxx_std_17)
  target_include_directories(cugeo_geometry_cuda_fence_faults PRIVATE include ${CUDAToolkit_INCLUDE_DIRS})
  target_link_libraries(cugeo_geometry_cuda_fence_faults PRIVATE CUDA::cuda_driver CUDA::cudart Threads::Threads ${CMAKE_DL_LIBS} cugeo::geometry_cuda_test_support)
  set(_fault_link cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart Threads::Threads ${CMAKE_DL_LIBS}
    cugeo::geometry_cuda_test_support)
  cugeo_geometry_cuda_add_test(NAME sdk_failure_retirement TARGET cugeo_geometry_cuda_sdk_retirement
    SOURCES tests/sdk/retirement.cpp LANGUAGE CXX LINK ${_fault_link}
    LAUNCHER ${CMAKE_COMMAND} -E env "LD_PRELOAD=$<TARGET_FILE:cugeo_geometry_cuda_fence_faults>"
    LABELS gpu sdk ownership RUN_SERIAL TIMEOUT 60)
  cugeo_geometry_cuda_add_test(NAME sdk_simultaneous_resource_limits TARGET cugeo_geometry_cuda_sdk_resource_limits
    SOURCES tests/sdk/resource_limits.cpp LANGUAGE CXX LINK ${_fault_link}
    LAUNCHER ${CMAKE_COMMAND} -E env "LD_PRELOAD=$<TARGET_FILE:cugeo_geometry_cuda_fence_faults>"
    LABELS gpu sdk ownership RUN_SERIAL TIMEOUT 60)
  add_library(cugeo_geometry_cuda_runtime_faults SHARED tests/sdk/runtime_faults.cpp)
  cugeo_geometry_cuda_fault_injector(cugeo_geometry_cuda_runtime_faults)
  target_compile_features(cugeo_geometry_cuda_runtime_faults PRIVATE cxx_std_17)
  target_include_directories(cugeo_geometry_cuda_runtime_faults PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
  target_link_libraries(cugeo_geometry_cuda_runtime_faults PRIVATE ${CMAKE_DL_LIBS} cugeo::geometry_cuda_test_support)
  # A component built against the installed SDK builds the seam in its own
  # tree from these files (cmake/RuntimeFaults.cmake).
  install(FILES tests/sdk/runtime_faults.cpp tests/sdk/runtime_faults.hpp src/primitives/call_site.h
    DESTINATION "${CUGEO_GEOMETRY_CUDA_TEST_SUPPORT_DIR}/src")
  install(FILES cmake/RuntimeFaults.cmake DESTINATION "${CUGEO_GEOMETRY_CUDA_TEST_SUPPORT_DIR}/cmake")
  cugeo_geometry_cuda_add_test(NAME sdk_cuda_status_faults SOURCES tests/sdk/cuda_status_faults.cpp LANGUAGE CXX
    INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/include"
    LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart ${CMAKE_DL_LIBS} cugeo::geometry_cuda_test_support
    LAUNCHER ${CMAKE_COMMAND} -E env "LD_PRELOAD=$<TARGET_FILE:cugeo_geometry_cuda_runtime_faults>"
    LABELS gpu sdk ownership RUN_SERIAL TIMEOUT 600)
endif()
