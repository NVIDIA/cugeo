# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.28)
project(installed_line_geography LANGUAGES CXX)
find_package(cugeo_geometry_cuda CONFIG REQUIRED COMPONENTS contract_digest line_geography_distance test_support)
find_package(CUDAToolkit 13.0 REQUIRED)
include(CTest)
add_executable(installed_line_geography ../../sdk/line_geography.cpp)
target_compile_features(installed_line_geography PRIVATE cxx_std_17)
target_link_libraries(installed_line_geography PRIVATE cugeo::geometry_cuda
  cugeo::geometry_cuda_test_support CUDA::cuda_driver CUDA::cudart)
add_test(NAME installed_line_geography COMMAND installed_line_geography
  "${CMAKE_CURRENT_SOURCE_DIR}/../../geometry/fixtures/geography-lines/sdk.tsv")
set_tests_properties(installed_line_geography PROPERTIES TIMEOUT 60)
