# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.24)
project(cugeo-proj-cpp-install-consumer LANGUAGES CXX)

find_package(cugeo_proj CONFIG REQUIRED)

add_executable(cugeo-proj-cpp-install-consumer main.cpp)
target_link_libraries(cugeo-proj-cpp-install-consumer PRIVATE cugeo::proj_cpp)
target_compile_options(cugeo-proj-cpp-install-consumer PRIVATE
  -Wall -Wextra -Werror -pedantic)
