# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Checks _cugeo_geometry_cudf_verify_provenance (cmake/VerifyNativeDependencies.cmake)
# against an install and a package record naming the packages that published
# its CUDA files: it accepts the published install and returns the publishing
# packages, and refuses, naming the cause, a changed file, a file the named
# package does not list, a file configure resolved that the provenance does
# not name, a record without the component's provenance, and a record that
# lists a publishing package twice.
#
#   cmake -DWORK_DIR=<scratch> -DVERIFY_MODULE=<VerifyNativeDependencies.cmake>
#         -P CheckPrebuiltProvenance.cmake
cmake_minimum_required(VERSION 3.28)
if(NOT DEFINED WORK_DIR OR NOT DEFINED VERIFY_MODULE)
  message(FATAL_ERROR "WORK_DIR and VERIFY_MODULE are required")
endif()

set(_refusal "the cuda provenance of")
set(_cases
  "accepted||"
  "changed file|changed|differs from the published cuda-nvcc-tools package"
  "unlisted file|unlisted|which the record does not list as a file of that package"
  "resolved file not named|unnamed|which configure resolved"
  "no provenance|absent|names no files"
  "package listed twice|duplicate|lists package cuda-nvcc-tools more than once")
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
  file(WRITE "${_root}/bin/nvcc" "nvcc\n")
  file(WRITE "${_root}/targets/x86_64-linux/lib/libcudart.so.13.0.96" "cudart\n")
  file(SHA256 "${_root}/bin/nvcc" _nvcc_sha)
  file(SHA256 "${_root}/targets/x86_64-linux/lib/libcudart.so.13.0.96" _cudart_sha)
  set(_nvcc_files "{\"bin/nvcc\": \"${_nvcc_sha}\"}")
  set(_cudart_files
      "{\"targets/x86_64-linux/lib/libcudart.so.13.0.96\": \"${_cudart_sha}\"}")
  set(_provenance "{\"cuda\": {\"version\": \"13.0.88\", \"files\": {\
\"bin/nvcc\": \"cuda-nvcc-tools\", \
\"targets/x86_64-linux/lib/libcudart.so.13.0.96\": \"cuda-cudart_linux-64\"}}}")
  set(_required "bin/nvcc;targets/x86_64-linux/lib/libcudart.so.13.0.96")
  if(_change STREQUAL "changed")
    file(APPEND "${_root}/bin/nvcc" "patched\n")
  elseif(_change STREQUAL "unlisted")
    set(_nvcc_files "{}")
  elseif(_change STREQUAL "unnamed")
    file(WRITE "${_root}/targets/x86_64-linux/include/cuda_runtime.h" "header\n")
    list(APPEND _required "targets/x86_64-linux/include/cuda_runtime.h")
  elseif(_change STREQUAL "absent")
    set(_provenance "{}")
  endif()
  set(_extra "")
  if(_change STREQUAL "duplicate")
    file(WRITE "${_root}/bin/nvcc" "patched nvcc\n")
    file(SHA256 "${_root}/bin/nvcc" _patched_sha)
    set(_extra ", {\"name\": \"cuda-nvcc-tools\", \"version\": \"13.0.88\", \
\"build\": \"other\", \"sha256\": \"9999\", \"files\": {\"bin/nvcc\": \"${_patched_sha}\"}}")
  endif()
  set(_record "{\"packages\": [\
{\"name\": \"cuda-nvcc-tools\", \"version\": \"13.0.88\", \"build\": \"he02047a_0\", \
\"sha256\": \"1111\", \"files\": ${_nvcc_files}}, \
{\"name\": \"cuda-cudart_linux-64\", \"version\": \"13.0.96\", \"build\": \"h376f20c_0\", \
\"sha256\": \"2222\", \"files\": ${_cudart_files}}${_extra}], \
\"provenance\": ${_provenance}}")
  file(WRITE "${_root}/check.cmake" "
cmake_minimum_required(VERSION 3.28)
include(\"${VERIFY_MODULE}\")
_cugeo_geometry_cudf_verify_provenance([==[${_record}]==] \"${_root}/record.json\" \"${_root}\" cuda
                         \"${_required}\" _published)
file(WRITE \"${_root}/published.json\" \"\${_published}\")
")
  execute_process(
    COMMAND "${CMAKE_COMMAND}" -P "${_root}/check.cmake"
    RESULT_VARIABLE _status OUTPUT_VARIABLE _stdout ERROR_VARIABLE _stderr)
  set(_output "${_stdout}\n${_stderr}")
  string(REGEX REPLACE "[ \t\r\n]+" " " _flat "${_output}")
  if(_expected STREQUAL "")
    if(NOT _status EQUAL 0)
      message(FATAL_ERROR "[${_name}] the published install was refused:\n${_output}")
    endif()
    file(READ "${_root}/published.json" _published)
    set(_got "")
    string(JSON _length LENGTH "${_published}")
    math(EXPR _last "${_length} - 1")
    foreach(_at RANGE ${_last})
      foreach(_field IN ITEMS name version build sha256)
        string(JSON _value GET "${_published}" ${_at} ${_field})
        list(APPEND _got "${_value}")
      endforeach()
    endforeach()
    set(_want cuda-nvcc-tools 13.0.88 he02047a_0 1111
              cuda-cudart_linux-64 13.0.96 h376f20c_0 2222)
    if(NOT _got STREQUAL _want)
      message(FATAL_ERROR "[${_name}] publishing packages ${_got}, want ${_want}")
    endif()
  else()
    if(_status EQUAL 0)
      message(FATAL_ERROR "[${_name}] a changed install was accepted:\n${_output}")
    endif()
    string(FIND "${_flat}" "${_refusal}" _refused)
    string(FIND "${_flat}" "${_expected}" _at)
    if(_refused LESS 0 OR _at LESS 0)
      message(FATAL_ERROR "[${_name}] refused for another reason:\n${_output}")
    endif()
  endif()
  message(STATUS "[${_name}] ok")
endforeach()
