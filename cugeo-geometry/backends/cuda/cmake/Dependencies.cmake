# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# CUDA and CCCL compatibility policy for ordinary and reproducible builds.
#
# Ordinary builds accept CUDA 13.x and CCCL >=3.3,<4, matching the minimum
# accepted by the RAPIDS 26.12 RMM dependency. They record the exact selected
# headers in the build identity, but do not reject a compatible minor release.
# Qualification can additionally supply an expected closure digest.
if(NOT CUDAToolkit_VERSION_MAJOR EQUAL 13)
  message(FATAL_ERROR
    "cugeo-geometry-cuda supports CUDA Toolkit 13.x; found ${CUDAToolkit_VERSION}")
endif()

set(CUGEO_GEOMETRY_CUDA_CCCL_ROOT "" CACHE PATH
  "Optional unpacked CCCL >=3.3,<4 source tree or flattened include directory")
option(CUGEO_GEOMETRY_CUDA_FETCH_DEPS
  "Fetch the locked CCCL floor archive when no installed package/root is supplied" OFF)
set(CUGEO_GEOMETRY_CUDA_CCCL_EXPECTED_SHA256 "" CACHE STRING
  "Optional exact CCCL header-closure digest for reproducible qualification")
mark_as_advanced(CUGEO_GEOMETRY_CUDA_CCCL_EXPECTED_SHA256)

file(READ "${CMAKE_CURRENT_LIST_DIR}/../contracts/dependencies.json" _cccl_policy)

if(CUGEO_GEOMETRY_CUDA_FETCH_DEPS AND CUGEO_GEOMETRY_CUDA_CCCL_ROOT)
  message(FATAL_ERROR "Choose either CUGEO_GEOMETRY_CUDA_FETCH_DEPS or CUGEO_GEOMETRY_CUDA_CCCL_ROOT, not both")
endif()
if(CUGEO_GEOMETRY_CUDA_FETCH_DEPS)
  include(FetchContent)
  string(JSON _url GET "${_cccl_policy}" qualification_lock archive_url)
  string(JSON _sha GET "${_cccl_policy}" qualification_lock archive_sha256)
  FetchContent_Declare(spatial_cccl URL "${_url}" URL_HASH "SHA256=${_sha}")
  FetchContent_GetProperties(spatial_cccl)
  if(NOT spatial_cccl_POPULATED)
    FetchContent_Populate(spatial_cccl)
  endif()
  set(CUGEO_GEOMETRY_CUDA_CCCL_ROOT "${spatial_cccl_SOURCE_DIR}")
endif()

if(CUGEO_GEOMETRY_CUDA_CCCL_ROOT)
  get_filename_component(CUGEO_GEOMETRY_CUDA_CCCL_ROOT "${CUGEO_GEOMETRY_CUDA_CCCL_ROOT}" REALPATH)
  add_library(cugeo_geometry_cuda_cccl_headers INTERFACE)
  set(CUGEO_GEOMETRY_CUDA_CCCL_TARGET cugeo_geometry_cuda_cccl_headers)
  if(EXISTS "${CUGEO_GEOMETRY_CUDA_CCCL_ROOT}/libcudacxx/include/cuda")
    set(CUGEO_GEOMETRY_CUDA_CCCL_INCLUDES
      "${CUGEO_GEOMETRY_CUDA_CCCL_ROOT}/cub"
      "${CUGEO_GEOMETRY_CUDA_CCCL_ROOT}/thrust"
      "${CUGEO_GEOMETRY_CUDA_CCCL_ROOT}/libcudacxx/include")
    set(_roots "cub/cub" "thrust/thrust" "libcudacxx/include/cuda" "libcudacxx/include/nv")
    set(_cub_version_header "${CUGEO_GEOMETRY_CUDA_CCCL_ROOT}/cub/cub/version.cuh")
  else()
    set(CUGEO_GEOMETRY_CUDA_CCCL_INCLUDES "${CUGEO_GEOMETRY_CUDA_CCCL_ROOT}")
    set(_roots cub thrust cuda nv)
    set(_cub_version_header "${CUGEO_GEOMETRY_CUDA_CCCL_ROOT}/cub/version.cuh")
  endif()
  target_include_directories(cugeo_geometry_cuda_cccl_headers INTERFACE ${CUGEO_GEOMETRY_CUDA_CCCL_INCLUDES})
  if(NOT EXISTS "${_cub_version_header}")
    message(FATAL_ERROR "CCCL root has no public CUB version header: ${CUGEO_GEOMETRY_CUDA_CCCL_ROOT}")
  endif()
  file(STRINGS "${_cub_version_header}" _cub_version_line
    REGEX "^#define CUB_VERSION [0-9]+")
  if(NOT _cub_version_line MATCHES "^#define CUB_VERSION ([0-9]+)")
    message(FATAL_ERROR "Could not read the CCCL version from ${_cub_version_header}")
  endif()
  set(_cub_version_number "${CMAKE_MATCH_1}")
  math(EXPR _cccl_major "${_cub_version_number} / 100000")
  math(EXPR _cccl_minor "(${_cub_version_number} / 100) % 1000")
  math(EXPR _cccl_patch "${_cub_version_number} % 100")
  set(CCCL_VERSION "${_cccl_major}.${_cccl_minor}.${_cccl_patch}")
  set(CUGEO_GEOMETRY_CUDA_CCCL_PROVENANCE "explicit-root-${CCCL_VERSION}")
else()
  # CCCL's package targets avoid collisions with nvcc's implicit toolkit
  # headers and also support independently installed newer 3.x releases.
  find_package(CCCL 3.3 CONFIG REQUIRED
    HINTS "${CUDAToolkit_LIBRARY_DIR}/cmake/cccl")
  set(CUGEO_GEOMETRY_CUDA_CCCL_TARGET CCCL::CCCL)
  get_target_property(_cccl_include_candidates _CUB_CUB INTERFACE_INCLUDE_DIRECTORIES)
  foreach(_candidate IN LISTS _cccl_include_candidates)
    if(EXISTS "${_candidate}/cub/version.cuh"
        AND EXISTS "${_candidate}/thrust/version.h"
        AND EXISTS "${_candidate}/cuda"
        AND EXISTS "${_candidate}/nv")
      set(CUGEO_GEOMETRY_CUDA_CCCL_ROOT "${_candidate}")
      break()
    endif()
  endforeach()
  if(NOT CUGEO_GEOMETRY_CUDA_CCCL_ROOT)
    message(FATAL_ERROR "CCCL::CCCL did not expose a complete public header root")
  endif()
  set(CUGEO_GEOMETRY_CUDA_CCCL_INCLUDES "${CUGEO_GEOMETRY_CUDA_CCCL_ROOT}")
  set(_roots cub thrust cuda nv)
  set(CUGEO_GEOMETRY_CUDA_CCCL_PROVENANCE "cmake-package-${CCCL_VERSION}")
endif()

if(CCCL_VERSION VERSION_LESS 3.3 OR NOT CCCL_VERSION VERSION_LESS 4.0)
  message(FATAL_ERROR "cugeo-geometry-cuda requires CCCL >=3.3,<4; found ${CCCL_VERSION}")
endif()

# Retain a complete normalized closure digest in every build identity.
include("${CMAKE_CURRENT_LIST_DIR}/CcclHeaderDigest.cmake")
cugeo_geometry_cuda_cccl_header_digest(CUGEO_GEOMETRY_CUDA_CCCL_SHA256 CUGEO_GEOMETRY_CUDA_DEPENDENCY_FILES _records
  ROOT "${CUGEO_GEOMETRY_CUDA_CCCL_ROOT}" PARTS ${_roots} CONFIGURE_DEPENDS)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/cccl-header-manifest.txt" "${_records}")

set(CUGEO_GEOMETRY_CUDA_CCCL_LOCK_VERIFIED false)
if(CUGEO_GEOMETRY_CUDA_CCCL_EXPECTED_SHA256)
  string(LENGTH "${CUGEO_GEOMETRY_CUDA_CCCL_EXPECTED_SHA256}" _expected_sha_length)
  if(NOT _expected_sha_length EQUAL 64
      OR CUGEO_GEOMETRY_CUDA_CCCL_EXPECTED_SHA256 MATCHES "[^0-9a-f]")
    message(FATAL_ERROR "CUGEO_GEOMETRY_CUDA_CCCL_EXPECTED_SHA256 must be a lowercase SHA-256")
  endif()
  if(NOT CUGEO_GEOMETRY_CUDA_CCCL_SHA256 STREQUAL CUGEO_GEOMETRY_CUDA_CCCL_EXPECTED_SHA256)
    message(FATAL_ERROR
      "CCCL closure mismatch: ${CUGEO_GEOMETRY_CUDA_CCCL_SHA256}; expected ${CUGEO_GEOMETRY_CUDA_CCCL_EXPECTED_SHA256}")
  endif()
  set(CUGEO_GEOMETRY_CUDA_CCCL_LOCK_VERIFIED true)
endif()

set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CUGEO_GEOMETRY_CUDA_DEPENDENCY_FILES})
message(STATUS
  "cugeo-geometry-cuda CCCL: ${CUGEO_GEOMETRY_CUDA_CCCL_PROVENANCE} ${CUGEO_GEOMETRY_CUDA_CCCL_SHA256} (${CUGEO_GEOMETRY_CUDA_CCCL_ROOT})")
