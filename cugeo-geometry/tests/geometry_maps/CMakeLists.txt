# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.28)
project(cugeo_geometry_maps LANGUAGES CXX)
find_package(Python3 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(CUDAToolkit 13 REQUIRED)
find_package(cugeo_geometry_cuda CONFIG REQUIRED COMPONENTS test_support)
Python3_add_library(_geometry_maps MODULE consumer.cpp WITH_SOABI)
target_compile_features(_geometry_maps PRIVATE cxx_std_17)
target_link_libraries(_geometry_maps PRIVATE cugeo::geometry_cuda cugeo::geometry_cuda_test_support CUDA::cuda_driver CUDA::cudart)
set_target_properties(_geometry_maps PROPERTIES BUILD_RPATH_USE_ORIGIN ON)
target_link_options(_geometry_maps PRIVATE "LINKER:--wrap=cuStreamDestroy_v2")
