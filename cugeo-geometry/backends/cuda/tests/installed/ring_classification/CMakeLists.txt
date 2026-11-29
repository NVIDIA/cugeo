# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.28)
project(cugeo_geometry_cuda_ring_client LANGUAGES CXX CUDA)
find_package(cugeo_geometry_cuda CONFIG REQUIRED COMPONENTS ring_classification)
find_package(CUDAToolkit 13.0 REQUIRED)
include(CTest)
add_executable(installed_ring_classification client.cu)
target_compile_features(installed_ring_classification PRIVATE cuda_std_17)
set_target_properties(installed_ring_classification PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
target_link_libraries(installed_ring_classification PRIVATE cugeo::geometry_cuda CUDA::cudart)
add_test(NAME installed_ring_classification COMMAND installed_ring_classification)
set_tests_properties(installed_ring_classification PROPERTIES LABELS "gpu;sdk" TIMEOUT 60 RUN_SERIAL TRUE)
