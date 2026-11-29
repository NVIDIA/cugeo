# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Checks _cugeo_geometry_cudf_require_published_libcudf (cmake/VerifyNativeDependencies.cmake)
# against a libcudf install and a package record listing its published bytes:
# it accepts the published install, and refuses, naming the cause, a changed
# header, a header the package does not list, a changed library and a record
# that lists no libcudf files.
#
#   cmake -DWORK_DIR=<scratch> -DVERIFY_MODULE=<VerifyNativeDependencies.cmake>
#         -P CheckStockLibcudf.cmake
if(NOT DEFINED WORK_DIR OR NOT DEFINED VERIFY_MODULE)
  message(FATAL_ERROR "WORK_DIR and VERIFY_MODULE are required")
endif()

set(_refusal "CUGEO_GEOMETRY_CUDF_STOCK_CUDF requires an unpatched libcudf, but")
set(_cases
  "accepted||"
  "changed header|header|differs from the published libcudf package"
  "unlisted header|extra|is not a file of the published libcudf package"
  "changed library|library|differs from the published libcudf package"
  "no package files|nofiles|lists no libcudf files checked")
set(_index 0)
foreach(_case IN LISTS _cases)
  string(REPLACE "|" ";" _fields "${_case}")
  list(GET _fields 0 _name)
  list(LENGTH _fields _count)
  set(_change "")
  set(_expected "")
  if(_count GREATER 1)
    list(GET _fields 1 _change)
  endif()
  if(_count GREATER 2)
    list(GET _fields 2 _expected)
  endif()
  set(_root "${WORK_DIR}/case-${_index}")
  math(EXPR _index "${_index} + 1")
  file(REMOVE_RECURSE "${_root}")
  file(WRITE "${_root}/include/cudf/column/column_device_view.cuh" "class column_device_view;\n")
  file(WRITE "${_root}/include/cudf/version_config.hpp" "#define CUDF_VERSION_MAJOR 26\n")
  file(WRITE "${_root}/lib/libcudf.so" "libcudf\n")
  set(_files "{}")
  foreach(_relative IN ITEMS include/cudf/column/column_device_view.cuh
                             include/cudf/version_config.hpp lib/libcudf.so)
    file(SHA256 "${_root}/${_relative}" _sha)
    string(JSON _files SET "${_files}" "${_relative}" "\"${_sha}\"")
  endforeach()
  file(SHA256 "${_root}/lib/libcudf.so" _library_sha)
  if(_change STREQUAL "header")
    file(APPEND "${_root}/include/cudf/column/column_device_view.cuh"
         "void create_with_resource();\n")
  elseif(_change STREQUAL "extra")
    file(WRITE "${_root}/include/cudf/detail/added.hpp" "#pragma once\n")
  elseif(_change STREQUAL "library")
    set(_library_sha "0000000000000000000000000000000000000000000000000000000000000000")
  elseif(_change STREQUAL "nofiles")
    set(_files "{}")
  endif()
  set(_record "{\"packages\": [{\"name\": \"librmm\", \"files\": {}}, \
{\"name\": \"libcudf\", \"files\": ${_files}}]}")
  file(WRITE "${_root}/check.cmake" "
include(\"${VERIFY_MODULE}\")
_cugeo_geometry_cudf_require_published_libcudf([==[${_record}]==] \"${_root}/record.json\"
                                 \"${_root}\" \"${_root}/lib/libcudf.so\" \"${_library_sha}\")
message(STATUS \"published libcudf accepted\")
")
  execute_process(
    COMMAND "${CMAKE_COMMAND}" -P "${_root}/check.cmake"
    RESULT_VARIABLE _status OUTPUT_VARIABLE _stdout ERROR_VARIABLE _stderr)
  set(_output "${_stdout}\n${_stderr}")
  string(REGEX REPLACE "[ \t\r\n]+" " " _flat "${_output}")
  if(_expected STREQUAL "")
    string(FIND "${_flat}" "published libcudf accepted" _at)
    if(NOT _status EQUAL 0 OR _at LESS 0)
      message(FATAL_ERROR "[${_name}] the published libcudf was refused:\n${_output}")
    endif()
  else()
    if(_status EQUAL 0)
      message(FATAL_ERROR "[${_name}] a changed libcudf was accepted:\n${_output}")
    endif()
    string(FIND "${_flat}" "${_refusal}" _refused)
    string(FIND "${_flat}" "${_expected}" _at)
    if(_refused LESS 0 OR _at LESS 0)
      message(FATAL_ERROR "[${_name}] refused for another reason:\n${_output}")
    endif()
  endif()
  message(STATUS "[${_name}] ok")
endforeach()
