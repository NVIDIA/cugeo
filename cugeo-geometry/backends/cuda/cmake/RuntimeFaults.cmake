# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# cugeo_geometry_cuda_runtime_faults_test(<target>) makes <target> a test of a
# component built against an installed SDK that arms the CUDA runtime fault
# seam (tests/sdk/runtime_faults.cpp in the SDK source): <target> includes
# the seam's controls (runtime_faults.hpp) and the call sites the seam fails
# a call by (call_site.h), and depends on the cugeo_geometry_cuda_runtime_faults
# library its ctest entries preload. The first call defines that library from
# the source, headers and export map test_support installs in ../src beside
# this file, so the preload is a build output of the tree that runs it.
function(cugeo_geometry_cuda_runtime_faults_test target)
  set(installed "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src")
  if(NOT TARGET cugeo_geometry_cuda_runtime_faults)
    add_library(cugeo_geometry_cuda_runtime_faults SHARED "${installed}/runtime_faults.cpp")
    target_compile_features(cugeo_geometry_cuda_runtime_faults PRIVATE cxx_std_17)
    target_include_directories(cugeo_geometry_cuda_runtime_faults PRIVATE
      $<TARGET_PROPERTY:CUDA::cudart,INTERFACE_INCLUDE_DIRECTORIES>)
    target_link_libraries(cugeo_geometry_cuda_runtime_faults PRIVATE ${CMAKE_DL_LIBS}
      cugeo::geometry_cuda_test_support)
    target_link_options(cugeo_geometry_cuda_runtime_faults PRIVATE
      "LINKER:--version-script=${installed}/injector-exports.map")
    set_property(TARGET cugeo_geometry_cuda_runtime_faults APPEND PROPERTY LINK_DEPENDS
      "${installed}/injector-exports.map")
  endif()
  add_dependencies(${target} cugeo_geometry_cuda_runtime_faults)
  target_include_directories(${target} PRIVATE "${installed}")
endfunction()
