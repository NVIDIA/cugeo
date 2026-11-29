# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.28)
project(installed_ewkb LANGUAGES C CXX CUDA)
find_package(cugeo_geometry_cuda CONFIG REQUIRED COMPONENTS ewkb_effective_srids test_support)
find_package(CUDAToolkit 13 REQUIRED)
include(CTest)
foreach(language c cpp)
  add_executable(installed_ewkb_${language} effective_srids.${language})
  target_compile_features(installed_ewkb_${language} PRIVATE c_std_11 cxx_std_17)
  target_link_libraries(installed_ewkb_${language} PRIVATE cugeo::geometry_cuda CUDA::cuda_driver)
  add_test(NAME installed_ewkb_${language} COMMAND installed_ewkb_${language})
  set_tests_properties(installed_ewkb_${language} PROPERTIES TIMEOUT 60 RUN_SERIAL TRUE)
endforeach()

find_package(Threads REQUIRED)
add_executable(installed_ewkb_families ../../io/geometry_export.cu)
target_compile_features(installed_ewkb_families PRIVATE cuda_std_17)
set_target_properties(installed_ewkb_families PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
get_filename_component(_sdk_source "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
target_compile_definitions(installed_ewkb_families PRIVATE CUGEO_GEOMETRY_CUDA_SOURCE_DIR="${_sdk_source}")
target_link_libraries(installed_ewkb_families PRIVATE cugeo::geometry_cuda
  cugeo::geometry_cuda_test_support CUDA::cuda_driver CUDA::cudart Threads::Threads ${CMAKE_DL_LIBS})
add_test(NAME installed_ewkb_families COMMAND installed_ewkb_families --effective-srids)
set_tests_properties(installed_ewkb_families PROPERTIES TIMEOUT 300 RUN_SERIAL TRUE)
