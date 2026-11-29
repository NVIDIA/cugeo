# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# A C-only engine stand-in. By default it links only
# cugeo::geometry_execution_c_headers and needs no cargo; with
# -DCONSUMER_LINK_LIBRARY=ON it adds the crate and calls the library.
cmake_minimum_required(VERSION 3.28)
project(cugeo_geometry_execution_c_consumer LANGUAGES C)
option(CONSUMER_LINK_LIBRARY "Link cugeo::geometry_execution_c and compile a fragment" OFF)
get_filename_component(crate "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
add_executable(consumer consumer.c)
set_target_properties(consumer PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
target_compile_options(consumer PRIVATE -Wall -Wextra -Werror)
if(CONSUMER_LINK_LIBRARY)
  add_subdirectory("${crate}" cugeo-geometry-execution-c)
  target_compile_definitions(consumer PRIVATE CONSUMER_CALLS_LIBRARY)
  target_link_libraries(consumer PRIVATE cugeo::geometry_execution_c)
else()
  include("${crate}/cmake/headers.cmake")
  target_link_libraries(consumer PRIVATE cugeo::geometry_execution_c_headers)
endif()
enable_testing()
add_test(NAME consumer COMMAND consumer)
