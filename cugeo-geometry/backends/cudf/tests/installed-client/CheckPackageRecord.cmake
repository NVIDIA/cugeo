# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Checks _cugeo_geometry_cudf_verify_package_record (cmake/VerifyNativeDependencies.cmake)
# against a package record, the install records it cites and a conda explicit
# lock: it accepts the record as generated, with and without a required lock,
# and refuses, naming the cause, a package listed twice, a changed install
# record, an install record naming another build, a stock record without a
# lock, a changed lock, and a package the lock does not hold.
#
#   cmake -DWORK_DIR=<scratch> -DVERIFY_MODULE=<VerifyNativeDependencies.cmake>
#         -P CheckPackageRecord.cmake
cmake_minimum_required(VERSION 3.28)
if(NOT DEFINED WORK_DIR OR NOT DEFINED VERIFY_MODULE)
  message(FATAL_ERROR "WORK_DIR and VERIFY_MODULE are required")
endif()

set(_cases
  "accepted with lock|none|1|"
  "accepted without lock|none|0|"
  "package listed twice|duplicate|0|lists package librmm more than once"
  "changed install record|meta|0|librmm install record digest mismatch"
  "install record of another build|build|0|with build 'cuda13_0', but its install record"
  "stock without lock|nolock|1|names no lock"
  "changed lock|lockbytes|1|package lock digest mismatch"
  "package outside the lock|unlocked|1|which is not an entry of the lock")
set(_index 0)
foreach(_case IN LISTS _cases)
  string(REPLACE "|" ";" _fields "${_case}")
  list(GET _fields 0 _name)
  list(GET _fields 1 _change)
  list(GET _fields 2 _require_lock)
  list(LENGTH _fields _count)
  set(_expected "")
  if(_count GREATER 3)
    list(GET _fields 3 _expected)
  endif()
  set(_root "${WORK_DIR}/case-${_index}")
  math(EXPR _index "${_index} + 1")
  file(REMOVE_RECURSE "${_root}")
  set(_packages "")
  set(_lock_lines "@EXPLICIT\n")
  foreach(_package IN ITEMS "libcudf|26.08.01|1111" "librmm|26.08.00|2222")
    string(REPLACE "|" ";" _parts "${_package}")
    list(GET _parts 0 _pname)
    list(GET _parts 1 _pversion)
    list(GET _parts 2 _digit)
    string(REPEAT "${_digit}" 16 _archive)
    set(_build "cuda13_0")
    set(_meta "${_root}/conda-meta/${_pname}-${_pversion}-${_build}.json")
    set(_meta_build "${_build}")
    if(_change STREQUAL "build" AND _pname STREQUAL "librmm")
      set(_meta_build "cuda13_1")
    endif()
    file(WRITE "${_meta}"
         "{\"name\": \"${_pname}\", \"version\": \"${_pversion}\", \"build\": \"${_meta_build}\", "
         "\"sha256\": \"${_archive}\"}")
    file(SHA256 "${_meta}" _meta_sha)
    if(_change STREQUAL "meta" AND _pname STREQUAL "librmm")
      file(APPEND "${_meta}" "\n")
    endif()
    string(APPEND _packages
           "{\"name\": \"${_pname}\", \"version\": \"${_pversion}\", \"build\": \"${_build}\", "
           "\"sha256\": \"${_archive}\", \"record\": {\"path\": \"${_meta}\", "
           "\"sha256\": \"${_meta_sha}\"}, \"files\": {}},")
    if(NOT (_change STREQUAL "unlocked" AND _pname STREQUAL "librmm"))
      string(APPEND _lock_lines
             "https://conda.anaconda.org/rapidsai/linux-64/${_pname}-${_pversion}-${_build}"
             ".conda#${_archive}\n")
    endif()
  endforeach()
  if(_change STREQUAL "duplicate")
    string(REPEAT "9" 64 _other)
    string(APPEND _packages
           "{\"name\": \"librmm\", \"version\": \"26.08.00\", \"build\": \"other\", "
           "\"sha256\": \"${_other}\", \"record\": {\"path\": \"${_meta}\", "
           "\"sha256\": \"${_meta_sha}\"}, \"files\": {}},")
  endif()
  string(REGEX REPLACE ",$" "" _packages "${_packages}")
  file(WRITE "${_root}/env.lock" "${_lock_lines}")
  file(SHA256 "${_root}/env.lock" _lock_sha)
  if(_change STREQUAL "lockbytes")
    file(APPEND "${_root}/env.lock" "# edited\n")
  endif()
  set(_lock "{\"path\": \"${_root}/env.lock\", \"sha256\": \"${_lock_sha}\"}")
  if(_change STREQUAL "nolock")
    set(_lock "null")
  endif()
  set(_record "{\"packages\": [${_packages}], \"lock\": ${_lock}}")
  file(WRITE "${_root}/check.cmake" "
cmake_minimum_required(VERSION 3.28)
include(\"${VERIFY_MODULE}\")
set(_CUGEO_GEOMETRY_CUDF_FORBIDDEN_CUDF_ROOT \"${WORK_DIR}/cudf-checkout\")
_cugeo_geometry_cudf_verify_package_record([==[${_record}]==] \"${_root}/record.json\" ${_require_lock})
")
  execute_process(
    COMMAND "${CMAKE_COMMAND}" -P "${_root}/check.cmake"
    RESULT_VARIABLE _status OUTPUT_VARIABLE _stdout ERROR_VARIABLE _stderr)
  set(_output "${_stdout}\n${_stderr}")
  string(REGEX REPLACE "[ \t\r\n]+" " " _flat "${_output}")
  if(_expected STREQUAL "")
    if(NOT _status EQUAL 0)
      message(FATAL_ERROR "[${_name}] the generated record was refused:\n${_output}")
    endif()
  else()
    if(_status EQUAL 0)
      message(FATAL_ERROR "[${_name}] a changed record was accepted:\n${_output}")
    endif()
    string(FIND "${_flat}" "${_expected}" _at)
    if(_at LESS 0)
      message(FATAL_ERROR "[${_name}] refused for another reason:\n${_output}")
    endif()
  endif()
  message(STATUS "[${_name}] ok")
endforeach()
