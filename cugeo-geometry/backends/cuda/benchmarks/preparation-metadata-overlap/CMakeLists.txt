# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.28)
project(metadata_overlap_probe LANGUAGES CXX CUDA)
find_package(CUDAToolkit 13.0 REQUIRED)
if(NOT CUGEO_GEOMETRY_CUDA_FROZEN_SOURCE OR NOT CUGEO_GEOMETRY_CUDA_METADATA_REFERENCE)
  message(FATAL_ERROR "Explicit frozen allocator/API and metadata source roots required")
endif()
foreach(name contracts benchmark)
  add_executable(overlap_${name} ${name}.cu)
  target_include_directories(overlap_${name} PRIVATE "${CUGEO_GEOMETRY_CUDA_FROZEN_SOURCE}/include" "${CUGEO_GEOMETRY_CUDA_METADATA_REFERENCE}")
  target_link_libraries(overlap_${name} PRIVATE CUDA::cudart CUDA::cuda_driver ${CMAKE_DL_LIBS})
  set_target_properties(overlap_${name} PROPERTIES CUDA_ARCHITECTURES 89 CUDA_STANDARD 17 CUDA_RUNTIME_LIBRARY Shared)
  target_compile_options(overlap_${name} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3;--fmad=false;--ftz=false;--prec-div=true;--prec-sqrt=true;-lineinfo;-Xcompiler=-Wall,-Wextra,-Werror>)
endforeach()
