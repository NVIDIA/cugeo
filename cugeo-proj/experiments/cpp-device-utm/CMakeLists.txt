# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.24)
project(cugeo-proj-device-utm-experiment LANGUAGES CXX CUDA)

find_package(cugeo_proj CONFIG REQUIRED)
find_package(CUDAToolkit REQUIRED)

set(CUGEO_PROJ_DEVICE_EXPERIMENT_CUDA_ARCHITECTURE "89" CACHE STRING
  "CUDA architecture used to compile the experimental fused caller")

add_executable(cugeo-proj-device-utm-fused-runner fused_runner.cu)
target_link_libraries(cugeo-proj-device-utm-fused-runner PRIVATE
  cugeo::proj_device_utm_experimental
  CUDA::cudart
  CUDA::cuda_driver)
set_target_properties(cugeo-proj-device-utm-fused-runner PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED YES
  CUDA_STANDARD 20
  CUDA_STANDARD_REQUIRED YES
  CUDA_ARCHITECTURES "${CUGEO_PROJ_DEVICE_EXPERIMENT_CUDA_ARCHITECTURE}"
  CUDA_SEPARABLE_COMPILATION OFF)
target_compile_options(cugeo-proj-device-utm-fused-runner PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Werror>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>)
target_compile_definitions(cugeo-proj-device-utm-fused-runner PRIVATE
  CUGEO_PROJ_EXPERIMENT_CUDA_COMPILER="${CMAKE_CUDA_COMPILER_ID}-${CMAKE_CUDA_COMPILER_VERSION}"
  CUGEO_PROJ_EXPERIMENT_CUDA_TOOLKIT="${CUDAToolkit_VERSION}"
  CUGEO_PROJ_EXPERIMENT_CUDA_ARCH="sm_${CUGEO_PROJ_DEVICE_EXPERIMENT_CUDA_ARCHITECTURE}"
  CUGEO_PROJ_EXPERIMENT_CUDA_FLAGS="C++20,precise-defaults")
