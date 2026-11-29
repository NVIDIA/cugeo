# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# cugeo_geometry_cuda_source_identity(<root> <sha> <sources> <inputs>): the package
# source identity. <sha> is the SHA-256 over one "relative-path:sha256\n"
# record per file under src/, include/, contracts/ and cmake/ and of
# CMakeLists.txt, identity.cpp.in and contract.json, in list(SORT) order of
# their absolute paths; <sources> the JSON object of relative path to sha256;
# <inputs> the hashed files. As a script,
# `cmake -DSOURCE_ROOT=<root> -P SourceIdentity.cmake` prints
# "SOURCE=<sha>" to stderr; a missing root fails.
function(cugeo_geometry_cuda_source_identity root sha_var sources_var inputs_var)
  set(_depends CONFIGURE_DEPENDS)
  if(CMAKE_SCRIPT_MODE_FILE)
    set(_depends "")
  endif()
  file(GLOB_RECURSE _inputs ${_depends} LIST_DIRECTORIES false
    "${root}/src/*" "${root}/include/*" "${root}/contracts/*" "${root}/cmake/*")
  list(APPEND _inputs "${root}/CMakeLists.txt" "${root}/identity.cpp.in" "${root}/contract.json")
  list(SORT _inputs)
  set(_sources "{}")
  set(_records "")
  foreach(_input IN LISTS _inputs)
    file(RELATIVE_PATH _relative "${root}" "${_input}")
    file(SHA256 "${_input}" _sha)
    string(APPEND _records "${_relative}:${_sha}\n")
    string(JSON _sources SET "${_sources}" "${_relative}" "\"${_sha}\"")
  endforeach()
  string(SHA256 _sha "${_records}")
  set(${sha_var} "${_sha}" PARENT_SCOPE)
  set(${sources_var} "${_sources}" PARENT_SCOPE)
  set(${inputs_var} "${_inputs}" PARENT_SCOPE)
endfunction()

if(CMAKE_SCRIPT_MODE_FILE STREQUAL CMAKE_CURRENT_LIST_FILE)
  if(NOT IS_DIRECTORY "${SOURCE_ROOT}")
    message(FATAL_ERROR "SOURCE_ROOT is not a directory: '${SOURCE_ROOT}'")
  endif()
  cugeo_geometry_cuda_source_identity("${SOURCE_ROOT}" _sha _sources _inputs)
  message(NOTICE "SOURCE=${_sha}")
endif()
