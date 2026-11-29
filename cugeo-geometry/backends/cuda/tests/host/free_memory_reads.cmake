# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# cmake -DSOURCE_DIR=<cugeo-geometry-cuda source root> -P free_memory_reads.cmake
#
# Source check by text: the SDK's product sources query free device memory
# only through the authority, src/runtime/device_free_memory.cpp and
# src/runtime/device_free_memory.hpp. Any occurrence of the text MemGetInfo
# (cuMemGetInfo, cudaMemGetInfo and their _v2 forms, in code, comments and
# literals alike) in any regular file under SOURCE_DIR/src, of any extension,
# other than those two fails, naming the file and line. A name built by token
# pasting or line splicing is outside its reach. Fails closed: when src/
# holds no file, or the authority's .cpp holds no MemGetInfo text.
if(NOT DEFINED SOURCE_DIR)
  message(FATAL_ERROR "SOURCE_DIR is required")
endif()
set(_authority "src/runtime/device_free_memory.cpp")
set(_authority_header "src/runtime/device_free_memory.hpp")
file(GLOB_RECURSE _files LIST_DIRECTORIES false RELATIVE "${SOURCE_DIR}" "${SOURCE_DIR}/src/*")
list(LENGTH _files _count)
if(_count EQUAL 0)
  message(FATAL_ERROR "no files under ${SOURCE_DIR}/src")
endif()
set(_report "")
set(_authority_queries 0)
foreach(_file IN LISTS _files)
  file(READ "${SOURCE_DIR}/${_file}" _text)
  string(FIND "${_text}" "MemGetInfo" _at)
  if(_at EQUAL -1)
    continue()
  endif()
  if(_file STREQUAL _authority)
    set(_authority_queries 1)
    continue()
  endif()
  if(_file STREQUAL _authority_header)
    continue()
  endif()
  set(_line 1)
  while(NOT _at EQUAL -1)
    string(SUBSTRING "${_text}" 0 ${_at} _before)
    string(REGEX REPLACE "[^\n]" "" _newlines "${_before}")
    string(LENGTH "${_newlines}" _skipped)
    math(EXPR _line "${_line} + ${_skipped}")
    string(FIND "${_before}" "\n" _start REVERSE)
    math(EXPR _start "${_start} + 1")
    string(SUBSTRING "${_text}" ${_start} -1 _text)
    string(REGEX MATCH "^[^\n]*" _text_line "${_text}")
    string(STRIP "${_text_line}" _text_line)
    string(APPEND _report "\n${_file}:${_line}: ${_text_line}")
    string(FIND "${_text}" "\n" _end)
    if(_end EQUAL -1)
      break()
    endif()
    math(EXPR _end "${_end} + 1")
    string(SUBSTRING "${_text}" ${_end} -1 _text)
    math(EXPR _line "${_line} + 1")
    string(FIND "${_text}" "MemGetInfo" _at)
  endwhile()
endforeach()
if(NOT _authority_queries)
  message(FATAL_ERROR "${_authority} holds no MemGetInfo text: nothing compared")
endif()
if(_report)
  message(FATAL_ERROR "MemGetInfo outside ${_authority} and ${_authority_header}; read through "
    "cugeo_geometry_cuda::runtime::read_free_memory, and name the query in words in comments:${_report}")
endif()
message(STATUS "free-memory queries: ${_count} files checked, MemGetInfo appears only in ${_authority} and ${_authority_header}")
