# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.24)
project(cugeo-proj-device-install-consumer LANGUAGES CXX CUDA)

find_package(cugeo_proj CONFIG REQUIRED)
find_package(CUDAToolkit REQUIRED)

add_executable(cugeo-proj-device-install-consumer ../device_utm_runtime.cu)
target_link_libraries(cugeo-proj-device-install-consumer PRIVATE
  cugeo::proj_device_utm_experimental)
set_target_properties(cugeo-proj-device-install-consumer PROPERTIES
  CUDA_ARCHITECTURES 89
  CUDA_SEPARABLE_COMPILATION OFF)

add_executable(cugeo-proj-cpp-cuda-example ../../../examples/cpp_cuda.cu)
target_link_libraries(cugeo-proj-cpp-cuda-example PRIVATE
  cugeo::proj_cpp CUDA::cudart CUDA::cuda_driver)
set_target_properties(cugeo-proj-cpp-cuda-example PROPERTIES
  CUDA_ARCHITECTURES 89
  CUDA_SEPARABLE_COMPILATION OFF)
