# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.24)
project(cugeo-raster-cpp-install-consumer LANGUAGES CXX)

find_package(cugeo_raster CONFIG REQUIRED)

add_executable(cugeo-raster-cpp-install-consumer main.cpp)
target_link_libraries(cugeo-raster-cpp-install-consumer PRIVATE cugeo::raster_cpp)
target_compile_options(cugeo-raster-cpp-install-consumer PRIVATE
  -Wall -Wextra -Werror -pedantic)

add_executable(cugeo-raster-cpp-rpc-consumer ../rpc.cpp)
target_link_libraries(cugeo-raster-cpp-rpc-consumer PRIVATE cugeo::raster_cpp)
target_compile_options(cugeo-raster-cpp-rpc-consumer PRIVATE
  -Wall -Wextra -Werror -pedantic)

add_executable(cugeo-raster-cpp-rpc-uncertainty-consumer ../rpc_uncertainty.cpp)
target_link_libraries(cugeo-raster-cpp-rpc-uncertainty-consumer PRIVATE cugeo::raster_cpp)
target_compile_options(cugeo-raster-cpp-rpc-uncertainty-consumer PRIVATE
  -Wall -Wextra -Werror -pedantic)
