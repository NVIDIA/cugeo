# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Installs the built SDK, which must be a BUILD_TESTING build, into a fresh
# prefix under WORK_DIR and configures tests/installed/capabilities against
# it. Passing cases: every listed capability; every capability and
# test_support, which must define cugeo::geometry_cuda_test_support; the prefix moved
# to another path; the same prefix found twice; the header capabilities alone
# while a test-support header is edited or test_support is not installed.
# Each failing case must stop find_package with the package's named reason:
# an unknown capability, a stale extra header, a changed header, a missing
# header, a missing header inventory, an inventory that lists no header
# (empty or never set), the stale, changed, missing-inventory and empty-
# inventory faults in the test-support headers when test_support is
# required, test_support not installed, a capability absent from the package
# list while its header still declares it, and a second prefix after
# cugeo::geometry_cuda exists, including one that shares this prefix's
# include directory but links its own library.
# cmake -DBUILD_DIR=<sdk build> -DWORK_DIR=<scratch> -DCONSUMER_DIR=<dir>
#       -DCAPABILITIES=<a|b|...> -DCUDA_TOOLKIT_ROOT=<toolkit> [-DCONFIG=<config>]
#       -P CheckInstalledInterface.cmake
foreach(_var IN ITEMS BUILD_DIR WORK_DIR CONSUMER_DIR CAPABILITIES CUDA_TOOLKIT_ROOT)
  if(NOT ${_var})
    message(FATAL_ERROR "${_var} is required")
  endif()
endforeach()
set(_prefix "${WORK_DIR}/prefix")
file(REMOVE_RECURSE "${WORK_DIR}")
set(_config_args "")
if(CONFIG)
  set(_config_args --config "${CONFIG}")
endif()
execute_process(COMMAND "${CMAKE_COMMAND}" --install "${BUILD_DIR}" --prefix "${_prefix}" ${_config_args}
  RESULT_VARIABLE _result OUTPUT_VARIABLE _output ERROR_VARIABLE _output)
if(NOT _result EQUAL 0)
  message(FATAL_ERROR "SDK install failed: ${_output}")
endif()

file(GLOB _package_dir LIST_DIRECTORIES true "${_prefix}/lib*/cmake/cugeo_geometry_cuda")
list(LENGTH _package_dir _package_dirs)
if(NOT _package_dirs EQUAL 1)
  message(FATAL_ERROR "installed interface: the install holds ${_package_dirs} cugeo_geometry_cuda package directories")
endif()
set(_inventory "${_package_dir}/cugeo_geometry_cudaHeaders.cmake")
set(_package_config "${_package_dir}/cugeo_geometry_cudaConfig.cmake")

set(_case 0)
# _consume(<required> <expected failure regex or ""> [<prefix found first>|selected|default])
# selected/default configure execution fixtures rather than capability witnesses.
function(_consume required expected)
  math(EXPR _index "${_case} + 1")
  set(_case ${_index} PARENT_SCOPE)
  set(_first "")
  set(_consumer "${CONSUMER_DIR}")
  if(ARGC GREATER 2 AND ARGV2 MATCHES "^(selected|default)$")
    get_filename_component(_consumer "${CONSUMER_DIR}/.." ABSOLUTE)
    if(ARGV2 STREQUAL "selected")
      set(_first "-DCUGEO_GEOMETRY_CUDA_TEST_SELECTED_REGION_PAIRS=ON")
    endif()
  elseif(ARGC GREATER 2)
    set(_first "-DCUGEO_GEOMETRY_CUDA_FIRST_PREFIX=${ARGV2}")
  endif()
  execute_process(COMMAND "${CMAKE_COMMAND}" -S "${_consumer}" -B "${WORK_DIR}/consumer-${_index}"
      "-DCMAKE_PREFIX_PATH=${_prefix}" "-DCUGEO_GEOMETRY_CUDA_PREFIX=${_prefix}"
      "-DCUDAToolkit_ROOT=${CUDA_TOOLKIT_ROOT}"
      "-DCUGEO_GEOMETRY_CUDA_REQUIRED_CAPABILITIES=${required}" ${_first}
    RESULT_VARIABLE _result OUTPUT_VARIABLE _output ERROR_VARIABLE _output)
  file(REMOVE_RECURSE "${WORK_DIR}/consumer-${_index}")
  string(REGEX REPLACE "[ \t\r\n]+" " " _flat "${_output}")
  if(expected STREQUAL "")
    if(NOT _result EQUAL 0)
      message(FATAL_ERROR "case ${_index}: requiring ${required} failed:\n${_output}")
    endif()
  elseif(_result EQUAL 0)
    message(FATAL_ERROR "case ${_index}: requiring ${required} succeeded; expected: ${expected}")
  elseif(NOT _flat MATCHES "${expected}")
    message(FATAL_ERROR "case ${_index}: requiring ${required} failed without '${expected}':\n${_output}")
  endif()
endfunction()

_consume("${CAPABILITIES}" "")

_consume("${CAPABILITIES}|not_an_sdk_capability"
  "lacks the required capability: not_an_sdk_capability \\(it provides: ")

set(_stale "${_prefix}/include/cugeo/geometry/cuda/cuda_interop/stale.h")
file(WRITE "${_stale}" "enum { CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY = 1u << 1 };\n")
_consume("${CAPABILITIES}"
  "include/cugeo/geometry/cuda/cuda_interop/stale.h is not a file this package installed")
file(REMOVE "${_stale}")

set(_retired "${_prefix}/include/cugeo/geometry/cuda/query.h")
file(WRITE "${_retired}" "#pragma once\n")
_consume("${CAPABILITIES}"
  "include/cugeo/geometry/cuda/query.h is not a file this package installed; install the SDK into a fresh prefix")
file(REMOVE "${_retired}")

set(_api "${_prefix}/include/cugeo/geometry/cuda/api.h")
file(READ "${_api}" _api_text)
file(APPEND "${_api}" "/* edited */\n")
_consume("${CAPABILITIES}" "include/cugeo/geometry/cuda/api.h differs from the header this package installed")
file(WRITE "${_api}" "${_api_text}")

set(_digest "${_prefix}/include/cugeo/geometry/cuda/contract_digest.h")
file(READ "${_digest}" _digest_text)
file(APPEND "${_digest}" "/* edited */\n")
_consume("contract_digest" "include/cugeo/geometry/cuda/contract_digest.h differs from the header this package installed")
file(WRITE "${_digest}" "${_digest_text}")
file(RENAME "${_digest}" "${WORK_DIR}/contract_digest.h")
_consume("contract_digest" "include/cugeo/geometry/cuda/contract_digest.h is missing")
file(RENAME "${WORK_DIR}/contract_digest.h" "${_digest}")

set(_part "${_prefix}/include/cugeo/geometry/cuda/cuda_interop/leases.h")
file(RENAME "${_part}" "${WORK_DIR}/leases.h")
_consume("${CAPABILITIES}" "include/cugeo/geometry/cuda/cuda_interop/leases.h is missing")
file(RENAME "${WORK_DIR}/leases.h" "${_part}")

file(RENAME "${_inventory}" "${WORK_DIR}/cugeo_geometry_cudaHeaders.cmake")
_consume("${CAPABILITIES}" "cugeo_geometry_cudaHeaders.cmake is missing")
file(RENAME "${WORK_DIR}/cugeo_geometry_cudaHeaders.cmake" "${_inventory}")
file(READ "${_inventory}" _inventory_text)
file(WRITE "${_inventory}" "set(cugeo_geometry_cuda_HEADER_INVENTORY \"\")\n")
_consume("${CAPABILITIES}" "cugeo_geometry_cudaHeaders.cmake lists no header")
file(WRITE "${_inventory}" "# sets nothing\n")
_consume("${CAPABILITIES}" "cugeo_geometry_cudaHeaders.cmake lists no header")
file(WRITE "${_inventory}" "${_inventory_text}")

# test_support lives in its own directory with its own inventory, is no entry
# of the capability list, and is checked only when a consumer requires it.
if(CAPABILITIES MATCHES "(^|\\|)test_support(\\||$)")
  message(FATAL_ERROR "the capability list names test_support: ${CAPABILITIES}")
endif()
file(GLOB _test_support LIST_DIRECTORIES true "${_prefix}/*/cugeo-geometry-cuda/test-support")
if(NOT IS_DIRECTORY "${_test_support}")
  message(FATAL_ERROR "the install has no cugeo-geometry-cuda/test-support directory")
endif()
_consume("${CAPABILITIES}|test_support" "")
set(_gate "${_test_support}/include/cugeo_geometry_cuda_test_support/stream_gate.hpp")
file(READ "${_gate}" _gate_text)
file(APPEND "${_gate}" "// edited\n")
_consume("test_support" "cugeo_geometry_cuda_test_support/stream_gate.hpp differs from the header this package installed")
_consume("${CAPABILITIES}" "")
file(WRITE "${_gate}" "${_gate_text}")
file(WRITE "${_test_support}/include/cugeo_geometry_cuda_test_support/stale.hpp" "#pragma once\n")
_consume("test_support" "cugeo_geometry_cuda_test_support/stale.hpp is not a file this package installed")
file(REMOVE "${_test_support}/include/cugeo_geometry_cuda_test_support/stale.hpp")
set(_test_inventory "${_test_support}/cmake/cugeo_geometry_cudaTestSupportHeaders.cmake")
file(RENAME "${_test_inventory}" "${WORK_DIR}/cugeo_geometry_cudaTestSupportHeaders.cmake")
_consume("test_support" "cugeo_geometry_cudaTestSupportHeaders.cmake is missing")
file(RENAME "${WORK_DIR}/cugeo_geometry_cudaTestSupportHeaders.cmake" "${_test_inventory}")
file(READ "${_test_inventory}" _test_inventory_text)
file(WRITE "${_test_inventory}" "set(cugeo_geometry_cuda_HEADER_INVENTORY \"\")\n")
_consume("test_support" "cugeo_geometry_cudaTestSupportHeaders.cmake lists no header")
file(WRITE "${_test_inventory}" "${_test_inventory_text}")
file(RENAME "${_test_support}" "${WORK_DIR}/test-support")
_consume("test_support" "test_support is not installed")
_consume("" "" default)
_consume("" "test_support is not installed" selected)
_consume("${CAPABILITIES}" "")
file(RENAME "${WORK_DIR}/test-support" "${_test_support}")

# An SDK whose package list lacks a capability fails even though its installed
# headers still declare the capability's witness.
string(REPLACE "|" ";" _capabilities "${CAPABILITIES}")
foreach(_dropped IN LISTS _capabilities)
file(READ "${_package_config}" _config_text)
string(REGEX MATCH "set\\(cugeo_geometry_cuda_CAPABILITIES \"[^\"]*\"\\)" _line "${_config_text}")
if(NOT _line MATCHES "[\";]${_dropped}[\";]")
  message(FATAL_ERROR "the installed package does not list ${_dropped}: ${_line}")
endif()
string(REGEX REPLACE "([\";])${_dropped};?" "\\1" _reduced "${_line}")
string(REPLACE "${_line}" "${_reduced}" _reduced_config "${_config_text}")
file(WRITE "${_package_config}" "${_reduced_config}")
_consume("${_dropped}" "lacks the required capability: ${_dropped} ")
if(_dropped STREQUAL "selected_region_pairs")
  _consume("" "lacks the required capability: selected_region_pairs " selected)
endif()
file(WRITE "${_package_config}" "${_config_text}")
endforeach()

# The package resolves its include directory relative to its own location.
set(_installed "${WORK_DIR}/installed")
file(RENAME "${_prefix}" "${_installed}")
set(_prefix "${WORK_DIR}/moved")
file(RENAME "${_installed}" "${_prefix}")
_consume("${CAPABILITIES}" "")

_consume("${CAPABILITIES}" "" "${_prefix}")

# A second prefix holding the same SDK: the target the first find_package
# created points at the first prefix, so the second must refuse.
set(_first_prefix "${WORK_DIR}/first")
file(COPY "${_prefix}/include" DESTINATION "${_first_prefix}")
file(GLOB _library_dirs LIST_DIRECTORIES true RELATIVE "${_prefix}" "${_prefix}/lib*")
foreach(_library_dir IN LISTS _library_dirs)
  file(CREATE_LINK "${_prefix}/${_library_dir}" "${_first_prefix}/${_library_dir}" SYMBOLIC)
endforeach()
_consume("${CAPABILITIES}" "cugeo::geometry_cuda already exists with include directories" "${_first_prefix}")

# A prefix whose include directory is this prefix's, through a symlink, but
# whose library is its own file: the existing target links that library.
set(_shared_include_prefix "${WORK_DIR}/shared-include")
file(MAKE_DIRECTORY "${_shared_include_prefix}")
file(CREATE_LINK "${_prefix}/include" "${_shared_include_prefix}/include" SYMBOLIC)
foreach(_library_dir IN LISTS _library_dirs)
  execute_process(COMMAND cp -al "${_prefix}/${_library_dir}" "${_shared_include_prefix}/${_library_dir}"
    RESULT_VARIABLE _result)
  if(NOT _result EQUAL 0)
    message(FATAL_ERROR "could not link ${_library_dir} into ${_shared_include_prefix}")
  endif()
endforeach()
_consume("${CAPABILITIES}" "cugeo::geometry_cuda already exists with IMPORTED_LOCATION"
  "${_shared_include_prefix}")

file(REMOVE_RECURSE "${WORK_DIR}")
message(STATUS "installed interface: ${_case} consumer configurations behaved as expected")
