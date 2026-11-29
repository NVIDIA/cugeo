# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.24)
project(cugeo_proj_usd_install_consumer LANGUAGES CXX)

find_package(cugeo-proj-usd 0.1 CONFIG REQUIRED)

add_executable(cugeo_proj_usd_install_consumer main.cpp)
target_compile_features(cugeo_proj_usd_install_consumer PRIVATE cxx_std_17)
target_link_libraries(cugeo_proj_usd_install_consumer PRIVATE cugeo::proj_usd)
