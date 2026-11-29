# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Internal Dependencies ownership for cugeo-proj-usd.

set(_usdex_root "${CUGEO_PROJ_USDEX_DEPS_ROOT}/usd-exchange/release")
set(USDEX_USD_ROOT "${CUGEO_PROJ_USDEX_DEPS_ROOT}/usd/release")
set(USDEX_TBB_ROOT "${CUGEO_PROJ_USDEX_DEPS_ROOT}/tbb/release")
set(USDEX_MATERIALX_ROOT "${CUGEO_PROJ_USDEX_DEPS_ROOT}/materialx/release")

find_package(cugeo_proj CONFIG REQUIRED)
get_target_property(_cugeo_proj_core_library cugeo::proj IMPORTED_LOCATION)
get_filename_component(CUGEO_PROJ_CORE_RUNTIME_DIR
  "${_cugeo_proj_core_library}" DIRECTORY)
get_filename_component(CUGEO_PROJ_CORE_INSTALL_PREFIX
  "${CUGEO_PROJ_CORE_RUNTIME_DIR}" DIRECTORY)

foreach(_required_path IN ITEMS
    "${_usdex_root}/lib/cmake/usd-exchange/usd-exchange-config.cmake"
    "${USDEX_USD_ROOT}/include/pxr/pxr.h"
    "${USDEX_TBB_ROOT}/include"
    "${USDEX_MATERIALX_ROOT}/include")
  if(NOT EXISTS "${_required_path}")
    message(FATAL_ERROR
      "Required cugeo-proj-usd dependency is missing: ${_required_path}\n"
      "See docs/usd-adapter.md for the pinned installation and build commands.")
  endif()
endforeach()

find_package(usd-exchange CONFIG REQUIRED
  PATHS "${_usdex_root}"
  NO_DEFAULT_PATH
)

if(NOT USDEX_USD_MONOLITHIC)
  message(FATAL_ERROR
    "cugeo-proj-usd ${PROJECT_VERSION} requires the pinned monolithic usd-minimal flavor")
endif()
find_library(CUGEO_PROJ_USD_OPENUSD_LIBRARY
  NAMES usd_usd_ms usd_ms
  PATHS "${USDEX_USD_ROOT}/lib"
  NO_DEFAULT_PATH
  REQUIRED
)
find_library(CUGEO_PROJ_USD_TBB_LIBRARY
  NAMES tbb
  PATHS "${USDEX_TBB_ROOT}/lib"
  NO_DEFAULT_PATH
  REQUIRED
)

if(CUGEO_PROJ_USD_ENABLE_CUDA)
  if(NOT DEFINED CMAKE_CUDA_COMPILER)
    if(DEFINED ENV{CUDACXX} AND EXISTS "$ENV{CUDACXX}")
      set(CMAKE_CUDA_COMPILER "$ENV{CUDACXX}" CACHE FILEPATH "CUDA compiler")
    elseif(DEFINED ENV{CUDA_HOME} AND EXISTS "$ENV{CUDA_HOME}/bin/nvcc")
      set(CMAKE_CUDA_COMPILER "$ENV{CUDA_HOME}/bin/nvcc" CACHE FILEPATH "CUDA compiler")
    elseif(DEFINED ENV{CUDA_PATH} AND EXISTS "$ENV{CUDA_PATH}/bin/nvcc")
      set(CMAKE_CUDA_COMPILER "$ENV{CUDA_PATH}/bin/nvcc" CACHE FILEPATH "CUDA compiler")
    else()
      find_program(_cugeo_proj_nvcc NAMES nvcc)
      if(_cugeo_proj_nvcc)
        set(CMAKE_CUDA_COMPILER "${_cugeo_proj_nvcc}" CACHE FILEPATH "CUDA compiler")
      elseif(EXISTS "/usr/local/cuda/bin/nvcc")
        set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc" CACHE FILEPATH "CUDA compiler")
      endif()
    endif()
  endif()
  set(_cugeo_proj_cuda_architectures_overridden FALSE)
  set(_cugeo_proj_requested_cuda_architectures "")
  if(DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(_cugeo_proj_cuda_architectures_overridden TRUE)
    set(_cugeo_proj_requested_cuda_architectures "${CMAKE_CUDA_ARCHITECTURES}")
    # Detect the compiler before applying a user-selected target. This keeps an
    # unsupported target from failing in CMake's compiler probe before the
    # canonical contract can issue its precise diagnostic.
    unset(CMAKE_CUDA_ARCHITECTURES)
    unset(CMAKE_CUDA_ARCHITECTURES CACHE)
  endif()
  enable_language(CUDA)
  include("${CMAKE_CURRENT_LIST_DIR}/CudaArchitectures.cmake")
  cugeo_proj_resolve_cuda_architectures(
    "${CUGEO_PROJ_SOURCE_ROOT}"
    "${CMAKE_CUDA_COMPILER_VERSION}"
    "${_cugeo_proj_requested_cuda_architectures}"
    _cugeo_proj_resolved_cuda_architectures
    _cugeo_proj_omitted_cuda_architectures)
  set(CMAKE_CUDA_ARCHITECTURES "${_cugeo_proj_resolved_cuda_architectures}"
    CACHE STRING "CUDA architectures selected by the cugeo-proj build contract" FORCE)
  if(_cugeo_proj_cuda_architectures_overridden)
    message(STATUS
      "cugeo-proj normalizes explicit CUDA architectures to ${CMAKE_CUDA_ARCHITECTURES}")
  elseif(_cugeo_proj_omitted_cuda_architectures)
    list(JOIN _cugeo_proj_omitted_cuda_architectures ", " _cuda_omitted_architectures_message)
    message(STATUS
      "CUDA ${CMAKE_CUDA_COMPILER_VERSION} omits unsupported default cugeo-proj target(s): ${_cuda_omitted_architectures_message}")
  endif()
  find_package(CUDAToolkit REQUIRED)
endif()
