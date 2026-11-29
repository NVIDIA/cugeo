# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Checks _cugeo_geometry_cudf_require_one_cccl_root (cmake/VerifyNativeDependencies.cmake)
# against two CCCL installs laid out as RAPIDS installs them: it accepts CUB,
# Thrust and libcudacxx targets and packages from one install, and refuses,
# naming the mismatch, CUB or Thrust targets that reach the other install's
# headers, and a CUB_DIR or Thrust_DIR from the other install.
#
#   cmake -DWORK_DIR=<scratch> -DVERIFY_MODULE=<VerifyNativeDependencies.cmake>
#         -P CheckCcclRoots.cmake
if(NOT DEFINED WORK_DIR OR NOT DEFINED VERIFY_MODULE)
  message(FATAL_ERROR "WORK_DIR and VERIFY_MODULE are required")
endif()
file(REMOVE_RECURSE "${WORK_DIR}")
foreach(_install IN ITEMS verified other)
  set(_prefix "${WORK_DIR}/${_install}")
  file(WRITE "${_prefix}/include/rapids/cub/version.cuh" "// ${_install}\n")
  file(WRITE "${_prefix}/include/rapids/thrust/version.h" "// ${_install}\n")
  file(WRITE "${_prefix}/include/rapids/cuda/version" "// ${_install}\n")
  file(WRITE "${_prefix}/include/rapids/nv/target" "// ${_install}\n")
  foreach(_package IN ITEMS cccl cub thrust libcudacxx)
    file(MAKE_DIRECTORY "${_prefix}/lib/rapids/cmake/${_package}")
  endforeach()
endforeach()

# Each case: the install CUB's headers, Thrust's headers, CUB_DIR and
# Thrust_DIR come from, and the text a refusal must contain ("" accepts).
set(_cases
  "accepted|verified|verified|verified|verified|"
  "cub headers|other|verified|verified|verified|CCCL::CUB finds cub/version.cuh in"
  "thrust headers|verified|other|verified|verified|CCCL::CUB finds cub/version.cuh in"
  "cub package|verified|verified|other|verified|CUB_DIR is"
  "thrust package|verified|verified|verified|other|Thrust_DIR is")
set(_index 0)
foreach(_case IN LISTS _cases)
  string(REPLACE "|" ";" _fields "${_case}")
  list(GET _fields 0 _name)
  list(GET _fields 1 _cub)
  list(GET _fields 2 _thrust)
  list(GET _fields 3 _cub_dir)
  list(GET _fields 4 _thrust_dir)
  list(LENGTH _fields _count)
  set(_expected "")
  if(_count GREATER 5)
    list(GET _fields 5 _expected)
  endif()
  set(_project "${WORK_DIR}/case-${_index}")
  math(EXPR _index "${_index} + 1")
  file(WRITE "${_project}/CMakeLists.txt" "
cmake_minimum_required(VERSION 3.28)
project(cccl_roots LANGUAGES NONE)
set(CCCL_DIR \"${WORK_DIR}/verified/lib/rapids/cmake/cccl\")
set(CUB_DIR \"${WORK_DIR}/${_cub_dir}/lib/rapids/cmake/cub\")
set(Thrust_DIR \"${WORK_DIR}/${_thrust_dir}/lib/rapids/cmake/thrust\")
set(libcudacxx_DIR \"${WORK_DIR}/verified/lib/rapids/cmake/libcudacxx\")
add_library(_libcudacxx_libcudacxx INTERFACE IMPORTED)
target_include_directories(_libcudacxx_libcudacxx INTERFACE \"${WORK_DIR}/verified/include/rapids\")
add_library(_CUB_CUB INTERFACE IMPORTED)
target_include_directories(_CUB_CUB INTERFACE \"${WORK_DIR}/${_cub}/include/rapids\")
add_library(_Thrust_Thrust INTERFACE IMPORTED)
target_include_directories(_Thrust_Thrust INTERFACE \"${WORK_DIR}/${_thrust}/include/rapids\")
add_library(CCCL::libcudacxx ALIAS _libcudacxx_libcudacxx)
add_library(CCCL::CUB INTERFACE IMPORTED)
target_link_libraries(CCCL::CUB INTERFACE _CUB_CUB _Thrust_Thrust)
add_library(CCCL::Thrust INTERFACE IMPORTED)
target_link_libraries(CCCL::Thrust INTERFACE _Thrust_Thrust \"\\$<LINK_ONLY:CCCL::libcudacxx>\")
target_link_libraries(_libcudacxx_libcudacxx INTERFACE CCCL::CUB)
include(\"${VERIFY_MODULE}\")
_cugeo_geometry_cudf_require_one_cccl_root(_root)
message(STATUS \"CCCL root: \${_root}\")
")
  execute_process(
    COMMAND "${CMAKE_COMMAND}" -S "${_project}" -B "${_project}/build"
    RESULT_VARIABLE _status OUTPUT_VARIABLE _stdout ERROR_VARIABLE _stderr)
  set(_output "${_stdout}\n${_stderr}")
  string(REGEX REPLACE "[ \t\r\n]+" " " _flat "${_output}")
  if(_expected STREQUAL "")
    string(FIND "${_flat}" "CCCL root: ${WORK_DIR}/verified/include/rapids" _at)
    if(NOT _status EQUAL 0 OR _at LESS 0)
      message(FATAL_ERROR "[${_name}] one CCCL install was refused:\n${_output}")
    endif()
  else()
    if(_status EQUAL 0)
      message(FATAL_ERROR "[${_name}] a second CCCL install was accepted:\n${_output}")
    endif()
    string(FIND "${_flat}" "CCCL mismatch: ${_expected}" _at)
    if(_at LESS 0)
      message(FATAL_ERROR "[${_name}] refused for another reason:\n${_output}")
    endif()
  endif()
  message(STATUS "[${_name}] ok")
endforeach()
