# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.24)

file(READ "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" CUGEO_PROJ_USD_VERSION)
string(STRIP "${CUGEO_PROJ_USD_VERSION}" CUGEO_PROJ_USD_VERSION)
project(cugeo_proj_usd VERSION "${CUGEO_PROJ_USD_VERSION}" LANGUAGES CXX)

include(CTest)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

find_package(Threads REQUIRED)

option(CUGEO_PROJ_USD_ENABLE_CUDA "Build the CUDA point-tile export path" ON)

get_filename_component(CUGEO_PROJ_SOURCE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
file(READ "${CUGEO_PROJ_SOURCE_ROOT}/config/cuda-build-contract.json" _cuda_build_contract)
string(JSON _cuda_build_contract_schema GET "${_cuda_build_contract}" schema)
if(NOT _cuda_build_contract_schema STREQUAL "cugeo.proj.cuda-build-contract.v1")
  message(FATAL_ERROR "Unsupported cugeo-proj CUDA build contract")
endif()
configure_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/src/Version.h.in"
  "${CMAKE_CURRENT_BINARY_DIR}/generated/cugeo_proj_usd/Version.h"
  @ONLY
)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/dependency-lock.json" _dependency_lock)
string(JSON CUGEO_PROJ_USDEX_VERSION GET "${_dependency_lock}" usd_exchange version)
string(JSON CUGEO_PROJ_OPENUSD_VERSION GET "${_dependency_lock}" openusd version)
string(JSON CUGEO_PROJ_USDEX_FLAVOR GET "${_dependency_lock}" usd_exchange flavor)
string(REPLACE "." "" CUGEO_PROJ_OPENUSD_PXR_VERSION "${CUGEO_PROJ_OPENUSD_VERSION}")

set(
  CUGEO_PROJ_USDEX_DEPS_ROOT
  "${CUGEO_PROJ_SOURCE_ROOT}/.deps/usdex/${CUGEO_PROJ_USDEX_VERSION}-${CUGEO_PROJ_USDEX_FLAVOR}-${CUGEO_PROJ_OPENUSD_VERSION}/staging/target-deps"
  CACHE PATH
  "Directory containing the usd-exchange, usd, tbb, and materialx dependency trees"
)
set(
  CUGEO_PROJ_USD_RUNTIME_ROOT
  "${CUGEO_PROJ_SOURCE_ROOT}/.deps/usdex/${CUGEO_PROJ_USDEX_VERSION}-${CUGEO_PROJ_USDEX_FLAVOR}-${CUGEO_PROJ_OPENUSD_VERSION}/runtime"
  CACHE PATH
  "Assembled OpenUSD Exchange runtime produced by install_usdex"
)
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/Dependencies.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/Library.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/Tests.cmake")
if(CUGEO_PROJ_USD_ENABLE_CUDA)
  include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/Benchmarks.cmake")
  include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/Install.cmake")
endif()

if(UNIX AND NOT APPLE)
  set_target_properties(
    cugeo_proj_usd_smoke
    cugeo_proj_usd_curve_authoring
    cugeo_proj_usd_point_instancer_authoring
    cugeo_proj_usd_ellipsoid_patch_tessellation
    PROPERTIES
    BUILD_RPATH
      "${CUGEO_PROJ_USD_RUNTIME_ROOT}/lib;${CUGEO_PROJ_CORE_RUNTIME_DIR}"
  )
endif()

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/TestRegistration.cmake")
