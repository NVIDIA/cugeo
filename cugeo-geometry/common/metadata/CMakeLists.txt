# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.28)
project(cugeo_geometry_metadata LANGUAGES CXX)
add_library(cugeo_geometry_metadata STATIC src/geoparquet.cpp)
add_library(cugeo::geometry_metadata ALIAS cugeo_geometry_metadata)
target_include_directories(cugeo_geometry_metadata PUBLIC include)
target_compile_features(cugeo_geometry_metadata PUBLIC cxx_std_20)
target_compile_options(cugeo_geometry_metadata PRIVATE
  $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang>:-Wall;-Wextra;-Werror;-pedantic-errors>)
set_target_properties(cugeo_geometry_metadata PROPERTIES POSITION_INDEPENDENT_CODE YES
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
option(CUGEO_GEOMETRY_METADATA_BUILD_TESTS "Build dependency-free metadata tests" OFF)
if(CUGEO_GEOMETRY_METADATA_BUILD_TESTS)
  enable_testing()
  add_executable(cugeo_geometry_metadata_test tests/geoparquet.cpp)
  target_link_libraries(cugeo_geometry_metadata_test PRIVATE cugeo_geometry_metadata)
  add_test(NAME cugeo_geometry_geoparquet_metadata COMMAND cugeo_geometry_metadata_test)
  add_executable(cugeo_geometry_geoarrow_metadata_test tests/geoarrow.cpp)
  target_link_libraries(cugeo_geometry_geoarrow_metadata_test PRIVATE cugeo_geometry_metadata)
  add_test(NAME cugeo_geometry_geoarrow_metadata COMMAND cugeo_geometry_geoarrow_metadata_test)
endif()
