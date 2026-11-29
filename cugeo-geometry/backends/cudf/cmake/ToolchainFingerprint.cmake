# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The toolchain's identity. Sets CUGEO_GEOMETRY_CUDF_EFFECTIVE_<lang>_FLAGS, the C,
# C++, CUDA and shared linker flags of CMAKE_BUILD_TYPE, and the real path and
# SHA-256 of the C, C++ and CUDA compilers, the CUDA host compiler, linker,
# archiver, ranlib, compiler launchers, toolchain file and CMake
# (CUGEO_GEOMETRY_CUDF_<tool>_PATH and _SHA256, CUGEO_GEOMETRY_CUDF_TOOLCHAIN_FILE and
# _SHA256), each "unavailable" where none is configured. A configured tool or
# toolchain file that is missing is a configure error.
include_guard(GLOBAL)

string(TOUPPER "${CMAKE_BUILD_TYPE}" _cugeo_geometry_cudf_config_upper)
set(CUGEO_GEOMETRY_CUDF_EFFECTIVE_C_FLAGS
    "${CMAKE_C_FLAGS} ${CMAKE_C_FLAGS_${_cugeo_geometry_cudf_config_upper}}")
set(CUGEO_GEOMETRY_CUDF_EFFECTIVE_CXX_FLAGS
    "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_cugeo_geometry_cudf_config_upper}}")
set(CUGEO_GEOMETRY_CUDF_EFFECTIVE_CUDA_FLAGS
    "${CMAKE_CUDA_FLAGS} ${CMAKE_CUDA_FLAGS_${_cugeo_geometry_cudf_config_upper}}")
set(CUGEO_GEOMETRY_CUDF_EFFECTIVE_SHARED_LINKER_FLAGS
    "${CMAKE_SHARED_LINKER_FLAGS} ${CMAKE_SHARED_LINKER_FLAGS_${_cugeo_geometry_cudf_config_upper}}")
get_filename_component(CUGEO_GEOMETRY_CUDF_C_COMPILER_PATH "${CMAKE_C_COMPILER}" REALPATH)
get_filename_component(CUGEO_GEOMETRY_CUDF_CXX_COMPILER_PATH "${CMAKE_CXX_COMPILER}" REALPATH)
file(SHA256 "${CUGEO_GEOMETRY_CUDF_C_COMPILER_PATH}" CUGEO_GEOMETRY_CUDF_C_COMPILER_SHA256)
file(SHA256 "${CUGEO_GEOMETRY_CUDF_CXX_COMPILER_PATH}" CUGEO_GEOMETRY_CUDF_CXX_COMPILER_SHA256)
_cugeo_geometry_cudf_track_identity_file("${CUGEO_GEOMETRY_CUDF_C_COMPILER_PATH}")
_cugeo_geometry_cudf_track_identity_file("${CUGEO_GEOMETRY_CUDF_CXX_COMPILER_PATH}")
function(_cugeo_geometry_cudf_fingerprint_tool value output_path output_sha256)
  if(NOT value)
    set(${output_path} "unavailable" PARENT_SCOPE)
    set(${output_sha256} "unavailable" PARENT_SCOPE)
    return()
  endif()
  set(_command ${value})
  list(GET _command 0 _executable)
  if(NOT IS_ABSOLUTE "${_executable}")
    find_program(_executable_path NAMES "${_executable}" REQUIRED NO_CACHE)
  else()
    set(_executable_path "${_executable}")
  endif()
  if(NOT EXISTS "${_executable_path}" OR IS_DIRECTORY "${_executable_path}")
    message(FATAL_ERROR "toolchain executable is missing: ${_executable_path}")
  endif()
  get_filename_component(_real "${_executable_path}" REALPATH)
  file(SHA256 "${_real}" _sha256)
  _cugeo_geometry_cudf_track_identity_file("${_real}")
  set(${output_path} "${_real}" PARENT_SCOPE)
  set(${output_sha256} "${_sha256}" PARENT_SCOPE)
endfunction()
_cugeo_geometry_cudf_fingerprint_tool("${CMAKE_LINKER}"
  CUGEO_GEOMETRY_CUDF_LINKER_PATH CUGEO_GEOMETRY_CUDF_LINKER_SHA256)
_cugeo_geometry_cudf_fingerprint_tool("${CMAKE_AR}"
  CUGEO_GEOMETRY_CUDF_AR_PATH CUGEO_GEOMETRY_CUDF_AR_SHA256)
_cugeo_geometry_cudf_fingerprint_tool("${CMAKE_RANLIB}"
  CUGEO_GEOMETRY_CUDF_RANLIB_PATH CUGEO_GEOMETRY_CUDF_RANLIB_SHA256)
_cugeo_geometry_cudf_fingerprint_tool("${CMAKE_C_COMPILER_LAUNCHER}"
  CUGEO_GEOMETRY_CUDF_C_LAUNCHER_PATH CUGEO_GEOMETRY_CUDF_C_LAUNCHER_SHA256)
_cugeo_geometry_cudf_fingerprint_tool("${CMAKE_CXX_COMPILER_LAUNCHER}"
  CUGEO_GEOMETRY_CUDF_CXX_LAUNCHER_PATH CUGEO_GEOMETRY_CUDF_CXX_LAUNCHER_SHA256)
_cugeo_geometry_cudf_fingerprint_tool("${CMAKE_CUDA_COMPILER_LAUNCHER}"
  CUGEO_GEOMETRY_CUDF_CUDA_LAUNCHER_PATH CUGEO_GEOMETRY_CUDF_CUDA_LAUNCHER_SHA256)
_cugeo_geometry_cudf_fingerprint_tool("${CMAKE_CUDA_HOST_COMPILER}"
  CUGEO_GEOMETRY_CUDF_CUDA_HOST_COMPILER_PATH CUGEO_GEOMETRY_CUDF_CUDA_HOST_COMPILER_SHA256)
if(CMAKE_CUDA_COMPILER)
  get_filename_component(CUGEO_GEOMETRY_CUDF_CUDA_COMPILER_PATH "${CMAKE_CUDA_COMPILER}" REALPATH)
  file(SHA256 "${CUGEO_GEOMETRY_CUDF_CUDA_COMPILER_PATH}" CUGEO_GEOMETRY_CUDF_CUDA_COMPILER_SHA256)
else()
  set(CUGEO_GEOMETRY_CUDF_CUDA_COMPILER_PATH "unavailable")
  set(CUGEO_GEOMETRY_CUDF_CUDA_COMPILER_SHA256 "unavailable")
endif()
if(CMAKE_TOOLCHAIN_FILE)
  get_filename_component(CUGEO_GEOMETRY_CUDF_TOOLCHAIN_FILE "${CMAKE_TOOLCHAIN_FILE}" REALPATH)
  if(NOT EXISTS "${CUGEO_GEOMETRY_CUDF_TOOLCHAIN_FILE}")
    message(FATAL_ERROR "CMAKE_TOOLCHAIN_FILE does not exist: ${CMAKE_TOOLCHAIN_FILE}")
  endif()
  file(SHA256 "${CUGEO_GEOMETRY_CUDF_TOOLCHAIN_FILE}" CUGEO_GEOMETRY_CUDF_TOOLCHAIN_SHA256)
  _cugeo_geometry_cudf_track_identity_file("${CUGEO_GEOMETRY_CUDF_TOOLCHAIN_FILE}")
else()
  set(CUGEO_GEOMETRY_CUDF_TOOLCHAIN_FILE "unavailable")
  set(CUGEO_GEOMETRY_CUDF_TOOLCHAIN_SHA256 "unavailable")
endif()
get_filename_component(CUGEO_GEOMETRY_CUDF_CMAKE_PATH "${CMAKE_COMMAND}" REALPATH)
file(SHA256 "${CUGEO_GEOMETRY_CUDF_CMAKE_PATH}" CUGEO_GEOMETRY_CUDF_CMAKE_SHA256)
