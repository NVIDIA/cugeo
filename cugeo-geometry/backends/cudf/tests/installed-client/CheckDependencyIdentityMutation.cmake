# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(NOT DEFINED WORK_DIR OR NOT DEFINED IDENTITY_MODULE OR NOT DEFINED GENERATOR)
  message(FATAL_ERROR "WORK_DIR, IDENTITY_MODULE, and GENERATOR are required")
endif()

file(REMOVE_RECURSE "${WORK_DIR}")
set(_source "${WORK_DIR}/source")
set(_build "${WORK_DIR}/build")
file(MAKE_DIRECTORY "${_source}/dependency/include/nested" "${_source}/dependency/lib")
file(WRITE "${_source}/dependency/include/sentinel.hpp" "sentinel-v1\n")
file(WRITE "${_source}/dependency/include/nested/non_sentinel.hpp" "header-v1\n")
file(WRITE "${_source}/dependency/lib/libfixture.so" "artifact-v1\n")
file(TO_CMAKE_PATH "${IDENTITY_MODULE}" _module)
file(WRITE "${_source}/CMakeLists.txt" [=[
cmake_minimum_required(VERSION 3.28)
project(identity_mutation NONE)
include("@MODULE@")
_cugeo_geometry_cudf_identity_tree("${CMAKE_CURRENT_SOURCE_DIR}/dependency/include" COUNT TREE)
set(ARTIFACT "${CMAKE_CURRENT_SOURCE_DIR}/dependency/lib/libfixture.so")
_cugeo_geometry_cudf_track_identity_file("${ARTIFACT}")
file(SHA256 "${ARTIFACT}" ARTIFACT_SHA)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/identity.txt" "count=${COUNT}\ntree=${TREE}\nartifact=${ARTIFACT_SHA}\n")
add_custom_target(identity ALL COMMAND "${CMAKE_COMMAND}" -E true)
]=])
file(READ "${_source}/CMakeLists.txt" _project)
string(REPLACE "@MODULE@" "${_module}" _project "${_project}")
file(WRITE "${_source}/CMakeLists.txt" "${_project}")

set(_generator_options "")
if(MAKE_PROGRAM)
  list(APPEND _generator_options "-DCMAKE_MAKE_PROGRAM=${MAKE_PROGRAM}")
endif()
execute_process(COMMAND "${CMAKE_COMMAND}" -G "${GENERATOR}" -S "${_source}" -B "${_build}"
                ${_generator_options} RESULT_VARIABLE _status
                OUTPUT_VARIABLE _stdout ERROR_VARIABLE _stderr)
if(NOT _status EQUAL 0)
  message(FATAL_ERROR "identity mutation configure failed:\n${_stdout}\n${_stderr}")
endif()
file(READ "${_build}/identity.txt" _original)

# Make's configure-dependency checks compare filesystem timestamps.  Ensure each
# mutation is strictly newer even on filesystems with one-second granularity.
execute_process(COMMAND "${CMAKE_COMMAND}" -E sleep 1)
file(WRITE "${_source}/dependency/include/nested/non_sentinel.hpp" "header-v2\n")
execute_process(COMMAND "${CMAKE_COMMAND}" --build "${_build}" RESULT_VARIABLE _status
                OUTPUT_VARIABLE _stdout ERROR_VARIABLE _stderr)
if(NOT _status EQUAL 0)
  message(FATAL_ERROR "header mutation build failed:\n${_stdout}\n${_stderr}")
endif()
file(READ "${_build}/identity.txt" _after_header)
if(_after_header STREQUAL _original)
  message(FATAL_ERROR "non-sentinel dependency header mutation left identity stale")
endif()

execute_process(COMMAND "${CMAKE_COMMAND}" -E sleep 1)
file(WRITE "${_source}/dependency/lib/libfixture.so" "artifact-v2\n")
execute_process(COMMAND "${CMAKE_COMMAND}" --build "${_build}" RESULT_VARIABLE _status
                OUTPUT_VARIABLE _stdout ERROR_VARIABLE _stderr)
if(NOT _status EQUAL 0)
  message(FATAL_ERROR "artifact mutation build failed:\n${_stdout}\n${_stderr}")
endif()
file(READ "${_build}/identity.txt" _after_artifact)
if(_after_artifact STREQUAL _after_header)
  message(FATAL_ERROR "dependency library/tool artifact mutation left identity stale")
endif()
