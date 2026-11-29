# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# A consumer of the installed package: find_package(cugeo_geometry_cudf_interop) and
# cugeo::geometry_cudf_interop are all it needs.
cmake_minimum_required(VERSION 4.0)
project(cugeo_geometry_cudf_interop_package_consumer LANGUAGES CXX)
find_package(cugeo_geometry_cudf_interop 0.1 CONFIG REQUIRED)
add_executable(cugeo_geometry_cudf_interop_package_consumer main.cpp)
target_link_libraries(cugeo_geometry_cudf_interop_package_consumer PRIVATE cugeo::geometry_cudf_interop)
