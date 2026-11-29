# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Installs the built SDK into a fresh prefix under WORK_DIR, configures and
# builds the installed-consumer project (PROJECT, tests/installed/CMakeLists.txt)
# against that prefix with the SDK build's generator, compilers and CUDA toolkit
# (CUDA_TOOLKIT_ROOT, the root holding the nvcc the SDK build found), then runs
# the consumer tests CASES names on the GPU. The consumers link and run against
# the shared libraries the SDK build's library (LIBRARY) resolves its
# dependencies to, through links in WORK_DIR/dependencies, and run with
# LD_LIBRARY_PATH holding only the prefix's library directory and that
# directory, so no other copy of the SDK is loaded. It fails when a dependency
# of LIBRARY does not resolve, when the install, the
# package (a missing installed file or an invalid header inventory), the
# compile or link, or a consumer program fails, when CASES is empty, and when
# the consumer project's ctest selects other tests than CASES or reports one
# that did not pass: a skip is a failure. The last line names each selected
# test and each that passed.
# cmake -DBUILD_DIR=<sdk build> -DWORK_DIR=<scratch> -DPROJECT=<CMakeLists.txt>
#       -DCASES=<a|b|...> -DGENERATOR=<generator> -DMAKE_PROGRAM=<program>
#       -DC_COMPILER=<cc> -DCXX_COMPILER=<c++> -DCUDA_TOOLKIT_ROOT=<toolkit>
#       -DCTEST=<ctest> -DLIBRARY=<built library>
#       -DOBJDUMP=<objdump> [-DCONFIG=<config>] [-DCONFIGURE_ARGS=<arg|arg|...>]
#       -P CheckInstalledConsumers.cmake
foreach(_var IN ITEMS BUILD_DIR WORK_DIR PROJECT CASES GENERATOR C_COMPILER CXX_COMPILER CUDA_TOOLKIT_ROOT CTEST
                      LIBRARY OBJDUMP)
  if(NOT ${_var})
    message(FATAL_ERROR "${_var} is required")
  endif()
endforeach()
string(REPLACE "|" ";" _cases "${CASES}")
list(SORT _cases)
foreach(_name IN LISTS _cases)
  if(NOT _name MATCHES "^[A-Za-z0-9_]+$")
    message(FATAL_ERROR "consumer test name cannot be selected exactly: '${_name}'")
  endif()
endforeach()
get_filename_component(_source "${PROJECT}" DIRECTORY)
set(_prefix "${WORK_DIR}/prefix")
set(_build "${WORK_DIR}/consumers")
set(_dependencies "${WORK_DIR}/dependencies")
file(REMOVE_RECURSE "${WORK_DIR}")
set(_config_args "")
set(_ctest_config_args "")
if(CONFIG)
  set(_config_args --config "${CONFIG}")
  set(_ctest_config_args -C "${CONFIG}")
endif()

# _run(<step> <command>...): runs the command and stops the check with its
# output, naming the step, when it exits nonzero.
function(_run step)
  execute_process(COMMAND ${ARGN} RESULT_VARIABLE _result OUTPUT_VARIABLE _output ERROR_VARIABLE _output)
  if(NOT _result EQUAL 0)
    message(FATAL_ERROR "installed consumers: ${step} failed (${_result}):\n${_output}")
  endif()
endfunction()

_run("SDK install" "${CMAKE_COMMAND}" --install "${BUILD_DIR}" --prefix "${_prefix}" ${_config_args})
file(GLOB _package_dir LIST_DIRECTORIES true "${_prefix}/lib*/cmake/cugeo_geometry_cuda")
list(LENGTH _package_dir _package_dirs)
if(NOT _package_dirs EQUAL 1)
  message(FATAL_ERROR "installed consumers: the install holds ${_package_dirs} cugeo_geometry_cuda package directories")
endif()
get_filename_component(_library_dir "${_package_dir}/../.." ABSOLUTE)

# One link per dependency, to the file the loader resolves for the built library,
# so neither the linker nor the loader picks another copy of the same name from
# a directory searched earlier.
set(CMAKE_GET_RUNTIME_DEPENDENCIES_PLATFORM linux+elf)
set(CMAKE_GET_RUNTIME_DEPENDENCIES_TOOL objdump)
set(CMAKE_GET_RUNTIME_DEPENDENCIES_COMMAND "${OBJDUMP}")
file(GET_RUNTIME_DEPENDENCIES LIBRARIES "${LIBRARY}"
  RESOLVED_DEPENDENCIES_VAR _resolved UNRESOLVED_DEPENDENCIES_VAR _unresolved)
if(_unresolved OR NOT _resolved)
  message(FATAL_ERROR "installed consumers: ${LIBRARY} resolves [${_resolved}], leaves unresolved [${_unresolved}]")
endif()
file(MAKE_DIRECTORY "${_dependencies}")
foreach(_dependency IN LISTS _resolved)
  get_filename_component(_name "${_dependency}" NAME)
  file(CREATE_LINK "${_dependency}" "${_dependencies}/${_name}" SYMBOLIC)
endforeach()

set(_make_program "")
if(MAKE_PROGRAM)
  set(_make_program "-DCMAKE_MAKE_PROGRAM=${MAKE_PROGRAM}")
endif()
string(REPLACE "|" ";" _configure_args "${CONFIGURE_ARGS}")
_run("consumer configure" "${CMAKE_COMMAND}" -S "${_source}" -B "${_build}" -G "${GENERATOR}" ${_make_program}
  "-DCMAKE_C_COMPILER=${C_COMPILER}" "-DCMAKE_CXX_COMPILER=${CXX_COMPILER}" "-DCUDAToolkit_ROOT=${CUDA_TOOLKIT_ROOT}"
  "-DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath-link,${_dependencies}"
  ${_configure_args}
  "-Dcugeo_geometry_cuda_DIR:PATH=${_package_dir}" -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF)
file(STRINGS "${_build}/CMakeCache.txt" _found REGEX "^cugeo_geometry_cuda_DIR:")
if(NOT _found STREQUAL "cugeo_geometry_cuda_DIR:PATH=${_package_dir}")
  message(FATAL_ERROR "installed consumers: the project found '${_found}', not ${_package_dir}")
endif()
_run("consumer build" "${CMAKE_COMMAND}" --build "${_build}" ${_config_args})

list(JOIN _cases "|" _alternatives)
set(_junit "${WORK_DIR}/consumers.junit.xml")
execute_process(COMMAND "${CMAKE_COMMAND}" -E env "LD_LIBRARY_PATH=${_library_dir}:${_dependencies}"
    "${CTEST}" --test-dir "${_build}" ${_ctest_config_args} -R "^(${_alternatives})$" --no-tests=error
    --output-on-failure --output-junit "${_junit}"
  RESULT_VARIABLE _result OUTPUT_VARIABLE _output ERROR_VARIABLE _output)
message("${_output}")
if(NOT EXISTS "${_junit}")
  message(FATAL_ERROR "installed consumers: ctest wrote no result file (${_result})")
endif()
file(READ "${_junit}" _xml)
string(REGEX MATCHALL "<testcase [^>]*>" _testcases "${_xml}")
set(_selected "")
set(_passed "")
foreach(_testcase IN LISTS _testcases)
  if(NOT _testcase MATCHES " name=\"([^\"]*)\"")
    message(FATAL_ERROR "installed consumers: unreadable result: ${_testcase}")
  endif()
  set(_name "${CMAKE_MATCH_1}")
  list(APPEND _selected "${_name}")
  if(_testcase MATCHES " status=\"run\"")
    list(APPEND _passed "${_name}")
  endif()
endforeach()
list(SORT _selected)
list(SORT _passed)
list(JOIN _selected ", " _selected_text)
list(JOIN _passed ", " _passed_text)
if(NOT _selected STREQUAL _cases)
  message(FATAL_ERROR "installed consumers: selected [${_selected_text}], expected [${CASES}]")
endif()
if(NOT _result EQUAL 0 OR NOT _passed STREQUAL _cases)
  message(FATAL_ERROR "installed consumers: ctest exited ${_result}; selected [${_selected_text}], passed [${_passed_text}]")
endif()
file(REMOVE_RECURSE "${WORK_DIR}")
message(STATUS "installed consumers: selected [${_selected_text}], passed [${_passed_text}]")
