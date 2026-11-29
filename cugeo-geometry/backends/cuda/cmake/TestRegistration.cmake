# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Registration of cugeo-geometry-cuda's test executables, examples and ctest entries.
#
# Owns: how a test or example executable is built (its sources, language
# standards, CUDA architectures and runtime, include directories, definitions,
# compile options and link closure) and how its ctest entries are registered
# with their labels, timeout, serialization, environment and skip code. Does
# not own: an entry's tier, which its labels give (TestTiers.cmake), or the
# sanitizer command and its skip stub (ComputeSanitizer.cmake).
include_guard(GLOBAL)

# CUGEO_GEOMETRY_CUDA_GEOMETRY_PROJECT is TRUE when BUILD_TESTING is on and ../..
# is the cugeo-geometry project: its pyproject.toml declares that name.
# Registrations that read that project's fixtures register only then, so a
# standalone or vendored SDK configures without them; inside the project a
# missing fixture stays an error.
set(CUGEO_GEOMETRY_CUDA_GEOMETRY_PROJECT FALSE)
set(_geometry_pyproject "${CMAKE_CURRENT_SOURCE_DIR}/../../pyproject.toml")
if(BUILD_TESTING AND EXISTS "${_geometry_pyproject}")
  file(STRINGS "${_geometry_pyproject}" _geometry_name REGEX "^name = \"cugeo-geometry\"$")
  if(_geometry_name)
    set(CUGEO_GEOMETRY_CUDA_GEOMETRY_PROJECT TRUE)
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_geometry_pyproject}")
endif()

# cugeo_geometry_cuda_add_test([NAME <test>] [TARGET <executable>]
#   [SOURCES <source>... [LANGUAGE <C|CXX|CUDA>...] [INCLUDES <dir>...]
#    [DEFINITIONS <definition>...] [SOURCE_DIR] [SDK_OPTIONS] [OPTIONS <option>...]
#    [LINK <item>...] [PROPERTIES <property> <value>...]]
#   [NO_TEST | [SANITIZERS <tool>... [LEAK_CHECK] [EXTERNAL_DEFECTS <defect>...]
#               | CASES <case>... [REGISTRATION <registration>]]
#    [LAUNCHER <argument>...] [ARGS <argument>...] [LABELS <label>...] [TIMEOUT <seconds>]
#    [RUN_SERIAL] [SKIP_RETURN_CODE <code>] [ENVIRONMENT <entry>...]])
# cugeo_geometry_cuda_add_test(NAME <test> COMMAND <command>... <entry options>)
#
# <executable> defaults to cugeo_geometry_cuda_<test>.
#
# With SOURCES the call builds <executable> from <source>... (object libraries
# as $<TARGET_OBJECTS:...>). Each LANGUAGE requires its standard: C c_std_11,
# CXX cxx_std_17, CUDA cuda_std_17; without LANGUAGE the compiler's default
# standard applies. CUDA also sets CUDA_ARCHITECTURES to
# CUGEO_GEOMETRY_CUDA_ARCHITECTURES, the shared CUDA runtime, and links
# ${CUGEO_GEOMETRY_CUDA_CCCL_TARGET} after <item>... unless LINK names it. A .cu
# source without LANGUAGE CUDA is a configure error. INCLUDES, DEFINITIONS and
# LINK are PRIVATE; SOURCE_DIR defines CUGEO_GEOMETRY_CUDA_SOURCE_DIR as this
# directory after <definition>...; SDK_OPTIONS adds cugeo_geometry_cuda's compile
# options before <option>...; PROPERTIES sets further target properties.
# Without SOURCES the call registers entries of an existing <executable>.
# Without BUILD_TESTING the call builds and registers nothing, as an example
# needs.
#
# The call registers, unless NO_TEST (which builds only):
# - COMMAND: ctest <test> running <command>..., for an entry whose command
#   the other forms do not write; it takes no other build or command keyword;
# - plain: ctest <test> running <launcher>... <executable> <argument>...;
# - SANITIZERS: <test>_<tool> for each tool, running <executable>
#   <argument>... under ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool <tool>
#   --error-exitcode 9, with --leak-check full after them for memcheck under
#   LEAK_CHECK, labelled `sanitizer` after the other non-tier labels and run
#   serially; EXTERNAL_DEFECTS names external defects declared by
#   cugeo_geometry_cuda_sanitizer_external_defect, at most one per tool and each of
#   a listed tool, and the entry of that tool matches its output against the defect
#   (ComputeSanitizer.cmake) and gets SKIP_RETURN_CODE 77;
# - CASES: <test>_<case> running <launcher>... <executable> <case> for each
#   case, and with REGISTRATION ctest <registration> running <executable>
#   --registered <case>..., which fails when the program defines a case the
#   list does not name; it takes TIMEOUT 120.
# Each entry gets the LABELS, TIMEOUT, RUN_SERIAL, SKIP_RETURN_CODE and
# ENVIRONMENT given, and no property that is not given.
function(cugeo_geometry_cuda_add_test)
  set(_lists SOURCES LANGUAGE INCLUDES DEFINITIONS OPTIONS LINK PROPERTIES SANITIZERS EXTERNAL_DEFECTS CASES LAUNCHER
    ARGS LABELS ENVIRONMENT COMMAND)
  cmake_parse_arguments(PARSE_ARGV 0 arg "SOURCE_DIR;SDK_OPTIONS;NO_TEST;LEAK_CHECK;RUN_SERIAL"
    "NAME;TARGET;TIMEOUT;SKIP_RETURN_CODE;REGISTRATION" "${_lists}")
  _cugeo_geometry_cuda_count_registration_call()
  set(_call "cugeo_geometry_cuda_add_test(${arg_NAME})")
  if(DEFINED arg_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR "${_call}: unknown arguments: ${arg_UNPARSED_ARGUMENTS}")
  endif()
  set(_build_keywords LANGUAGE INCLUDES DEFINITIONS SOURCE_DIR SDK_OPTIONS OPTIONS LINK PROPERTIES)
  if(DEFINED arg_COMMAND)
    foreach(_keyword TARGET SOURCES ${_build_keywords} NO_TEST SANITIZERS EXTERNAL_DEFECTS CASES REGISTRATION LEAK_CHECK
             LAUNCHER ARGS)
      if(arg_${_keyword})
        message(FATAL_ERROR "${_call}: COMMAND takes no ${_keyword}")
      endif()
    endforeach()
    if(NOT DEFINED arg_NAME OR NOT arg_COMMAND)
      message(FATAL_ERROR "${_call}: COMMAND needs NAME and a command")
    endif()
    if(BUILD_TESTING)
      add_test(NAME ${arg_NAME} COMMAND ${arg_COMMAND})
      _cugeo_geometry_cuda_test_properties(${arg_NAME})
    endif()
    return()
  endif()
  if(NOT DEFINED arg_TARGET)
    if(NOT DEFINED arg_NAME)
      message(FATAL_ERROR "cugeo_geometry_cuda_add_test: needs NAME or TARGET")
    endif()
    set(arg_TARGET "cugeo_geometry_cuda_${arg_NAME}")
  endif()
  if(DEFINED arg_SOURCES)
    _cugeo_geometry_cuda_build_test("${_call}")
  else()
    foreach(_keyword IN LISTS _build_keywords)
      if(arg_${_keyword})
        message(FATAL_ERROR "${_call}: ${_keyword} needs SOURCES; without them the call registers "
          "entries of the existing target ${arg_TARGET}")
      endif()
    endforeach()
  endif()
  if(arg_NO_TEST)
    foreach(_keyword NAME SANITIZERS EXTERNAL_DEFECTS CASES LAUNCHER ARGS LABELS TIMEOUT RUN_SERIAL SKIP_RETURN_CODE
             ENVIRONMENT)
      if(arg_${_keyword})
        message(FATAL_ERROR "${_call}: NO_TEST registers no entry, so it takes no ${_keyword}")
      endif()
    endforeach()
    return()
  endif()
  if(NOT DEFINED arg_NAME)
    message(FATAL_ERROR "cugeo_geometry_cuda_add_test(TARGET ${arg_TARGET}): needs NAME, or NO_TEST")
  endif()
  if(arg_SANITIZERS AND (arg_CASES OR arg_LAUNCHER))
    message(FATAL_ERROR "${_call}: SANITIZERS takes neither CASES nor LAUNCHER")
  endif()
  if(arg_LEAK_CHECK AND NOT "memcheck" IN_LIST arg_SANITIZERS)
    message(FATAL_ERROR "${_call}: LEAK_CHECK needs SANITIZERS memcheck")
  endif()
  set(_defect_tools "")
  foreach(_defect IN LISTS arg_EXTERNAL_DEFECTS)
    get_property(_tool GLOBAL PROPERTY "CUGEO_GEOMETRY_CUDA_EXTERNAL_DEFECT_${_defect}_TOOL")
    if(NOT _tool OR NOT _tool IN_LIST arg_SANITIZERS OR _tool IN_LIST _defect_tools)
      message(FATAL_ERROR "${_call}: EXTERNAL_DEFECTS ${_defect} is no declared defect of a SANITIZERS tool, "
        "or a second one of its tool")
    endif()
    list(APPEND _defect_tools ${_tool})
    set(_defect_of_${_tool} ${_defect})
  endforeach()
  if(arg_CASES AND arg_ARGS OR DEFINED arg_REGISTRATION AND NOT arg_CASES)
    message(FATAL_ERROR "${_call}: CASES takes no ARGS, and REGISTRATION needs CASES")
  endif()
  if(NOT BUILD_TESTING)
    return()
  endif()
  set(_program "$<TARGET_FILE:${arg_TARGET}>")
  if(arg_SANITIZERS)
    set(_labels "")
    set(_tiers "")
    foreach(_label IN LISTS arg_LABELS)
      if(_label MATCHES "^tier:")
        list(APPEND _tiers "${_label}")
      else()
        list(APPEND _labels "${_label}")
      endif()
    endforeach()
    set(arg_LABELS ${_labels} sanitizer ${_tiers})
    set(arg_RUN_SERIAL TRUE)
    foreach(_tool IN LISTS arg_SANITIZERS)
      set(_leaks "")
      if(arg_LEAK_CHECK AND _tool STREQUAL "memcheck")
        set(_leaks --leak-check full)
      endif()
      set(_command ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND})
      set(_command_SKIPS FALSE)
      if(_tool IN_LIST _defect_tools)
        cugeo_geometry_cuda_sanitizer_command(_command EXTERNAL_DEFECT ${_defect_of_${_tool}} TOOL ${_tool})
      endif()
      add_test(NAME ${arg_NAME}_${_tool}
        COMMAND ${_command} --tool ${_tool} --error-exitcode 9 ${_leaks} ${_program} ${arg_ARGS})
      _cugeo_geometry_cuda_test_properties(${arg_NAME}_${_tool})
      if(_command_SKIPS)
        set_tests_properties(${arg_NAME}_${_tool} PROPERTIES SKIP_RETURN_CODE 77)
      endif()
    endforeach()
  elseif(arg_CASES)
    foreach(_case IN LISTS arg_CASES)
      add_test(NAME ${arg_NAME}_${_case} COMMAND ${arg_LAUNCHER} ${_program} ${_case})
      _cugeo_geometry_cuda_test_properties(${arg_NAME}_${_case})
    endforeach()
    if(DEFINED arg_REGISTRATION)
      add_test(NAME ${arg_REGISTRATION} COMMAND ${_program} --registered ${arg_CASES})
      set(arg_TIMEOUT 120)
      _cugeo_geometry_cuda_test_properties(${arg_REGISTRATION})
    endif()
  else()
    add_test(NAME ${arg_NAME} COMMAND ${arg_LAUNCHER} ${_program} ${arg_ARGS})
    _cugeo_geometry_cuda_test_properties(${arg_NAME})
  endif()
endfunction()

# Builds arg_TARGET for cugeo_geometry_cuda_add_test, whose arguments are in scope;
# <call> names the call in errors.
macro(_cugeo_geometry_cuda_build_test call)
  set(_features "")
  foreach(_language IN LISTS arg_LANGUAGE)
    if(_language STREQUAL "C")
      list(APPEND _features c_std_11)
    elseif(_language STREQUAL "CXX")
      list(APPEND _features cxx_std_17)
    elseif(_language STREQUAL "CUDA")
      list(APPEND _features cuda_std_17)
    else()
      message(FATAL_ERROR "${call}: LANGUAGE is C, CXX or CUDA, not '${_language}'")
    endif()
  endforeach()
  if(arg_SOURCES MATCHES "\\.cu(;|$)" AND NOT "CUDA" IN_LIST arg_LANGUAGE)
    message(FATAL_ERROR "${call}: a .cu source needs LANGUAGE CUDA: ${arg_SOURCES}")
  endif()
  add_executable(${arg_TARGET} ${arg_SOURCES})
  if(_features)
    target_compile_features(${arg_TARGET} PRIVATE ${_features})
  endif()
  if(arg_INCLUDES)
    target_include_directories(${arg_TARGET} PRIVATE ${arg_INCLUDES})
  endif()
  if(arg_SOURCE_DIR)
    list(APPEND arg_DEFINITIONS CUGEO_GEOMETRY_CUDA_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  endif()
  if(arg_DEFINITIONS)
    target_compile_definitions(${arg_TARGET} PRIVATE ${arg_DEFINITIONS})
  endif()
  if(arg_SDK_OPTIONS)
    list(PREPEND arg_OPTIONS "$<TARGET_PROPERTY:cugeo_geometry_cuda,COMPILE_OPTIONS>")
  endif()
  if(arg_OPTIONS)
    target_compile_options(${arg_TARGET} PRIVATE ${arg_OPTIONS})
  endif()
  if("CUDA" IN_LIST arg_LANGUAGE)
    set_target_properties(${arg_TARGET} PROPERTIES
      CUDA_ARCHITECTURES "${CUGEO_GEOMETRY_CUDA_ARCHITECTURES}" CUDA_RUNTIME_LIBRARY Shared)
    if(NOT "${CUGEO_GEOMETRY_CUDA_CCCL_TARGET}" IN_LIST arg_LINK)
      list(APPEND arg_LINK ${CUGEO_GEOMETRY_CUDA_CCCL_TARGET})
    endif()
  endif()
  if(arg_LINK)
    target_link_libraries(${arg_TARGET} PRIVATE ${arg_LINK})
  endif()
  if(arg_PROPERTIES)
    set_target_properties(${arg_TARGET} PROPERTIES ${arg_PROPERTIES})
  endif()
endmacro()

# Sets the test properties cugeo_geometry_cuda_add_test was given, whose arguments
# are in scope, on <test>.
macro(_cugeo_geometry_cuda_test_properties test)
  if(arg_LABELS)
    set_tests_properties(${test} PROPERTIES LABELS "${arg_LABELS}")
  endif()
  if(DEFINED arg_TIMEOUT)
    set_tests_properties(${test} PROPERTIES TIMEOUT ${arg_TIMEOUT})
  endif()
  if(arg_RUN_SERIAL)
    set_tests_properties(${test} PROPERTIES RUN_SERIAL TRUE)
  endif()
  if(DEFINED arg_SKIP_RETURN_CODE)
    set_tests_properties(${test} PROPERTIES SKIP_RETURN_CODE ${arg_SKIP_RETURN_CODE})
  endif()
  if(arg_ENVIRONMENT)
    set_tests_properties(${test} PROPERTIES ENVIRONMENT "${arg_ENVIRONMENT}")
  endif()
endmacro()

# cugeo_geometry_cuda_include_registrations(<directory>)
#
# Includes <directory>/*.cmake, relative to this directory, in sorted order,
# each in a function scope of its own, so a variable one file sets does not
# reach another. A file holds the cugeo_geometry_cuda_add_test calls of one test
# executable. A file that executes no cugeo_geometry_cuda_add_test or
# cugeo_geometry_cuda_registration_skipped call, and a directory without a file, is a
# configure error. The glob is CONFIGURE_DEPENDS: a file added or removed
# reconfigures the build.
function(cugeo_geometry_cuda_include_registrations directory)
  file(GLOB _files CONFIGURE_DEPENDS LIST_DIRECTORIES false "${CMAKE_CURRENT_SOURCE_DIR}/${directory}/*.cmake")
  list(SORT _files)
  if(NOT _files)
    message(FATAL_ERROR "${directory} holds no registration file")
  endif()
  foreach(_file IN LISTS _files)
    get_property(_before GLOBAL PROPERTY CUGEO_GEOMETRY_CUDA_REGISTRATION_CALLS)
    _cugeo_geometry_cuda_include_registration("${_file}")
    get_property(_after GLOBAL PROPERTY CUGEO_GEOMETRY_CUDA_REGISTRATION_CALLS)
    if("${_before}" STREQUAL "${_after}")
      message(FATAL_ERROR "${_file} executes no cugeo_geometry_cuda_add_test call")
    endif()
  endforeach()
endfunction()

function(_cugeo_geometry_cuda_include_registration file)
  include("${file}")
endfunction()

# cugeo_geometry_cuda_registration_skipped(<reason>)
#
# A registration file calls it where it registers nothing on this platform or
# outside the cugeo-geometry project, which counts as its registration.
function(cugeo_geometry_cuda_registration_skipped reason)
  _cugeo_geometry_cuda_count_registration_call()
  message(STATUS "test registration skipped: ${reason}")
endfunction()

macro(_cugeo_geometry_cuda_count_registration_call)
  get_property(_calls GLOBAL PROPERTY CUGEO_GEOMETRY_CUDA_REGISTRATION_CALLS)
  set_property(GLOBAL PROPERTY CUGEO_GEOMETRY_CUDA_REGISTRATION_CALLS "${_calls};call")
endmacro()

# cugeo_geometry_cuda_require_registered_sources(<directory>... [EXEMPT <source>...])
#
# Every .c, .cpp and .cu file under each <directory>, relative to this
# directory and nested directories included, is a source of a target of this
# directory's build; one that is not is a configure error. Call it after every
# target exists. EXEMPT names the sources no target of this build compiles,
# each with the reason beside the call; an exemption that does not exist or
# that a target compiles is an error, as is a directory without a source. The
# glob is CONFIGURE_DEPENDS: a source added reconfigures the build.
function(cugeo_geometry_cuda_require_registered_sources)
  cmake_parse_arguments(PARSE_ARGV 0 arg "" "" "EXEMPT")
  _spatial_buildsystem_targets("${CMAKE_CURRENT_SOURCE_DIR}" _targets)
  set(_built "")
  foreach(_target IN LISTS _targets)
    get_target_property(_type "${_target}" TYPE)
    if(_type STREQUAL "INTERFACE_LIBRARY" OR _type STREQUAL "UTILITY")
      continue()
    endif()
    get_target_property(_sources "${_target}" SOURCES)
    foreach(_source IN LISTS _sources)
      if(NOT _source MATCHES "^\\$<")
        cmake_path(ABSOLUTE_PATH _source BASE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" NORMALIZE)
        list(APPEND _built "${_source}")
      endif()
    endforeach()
  endforeach()
  set(_exempt "")
  foreach(_source IN LISTS arg_EXEMPT)
    cmake_path(ABSOLUTE_PATH _source BASE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" NORMALIZE)
    if(NOT EXISTS "${_source}" OR _source IN_LIST _built)
      message(FATAL_ERROR "EXEMPT ${_source} does not exist or is compiled by a target")
    endif()
    list(APPEND _exempt "${_source}")
  endforeach()
  foreach(_directory IN LISTS arg_UNPARSED_ARGUMENTS)
    file(GLOB_RECURSE _sources CONFIGURE_DEPENDS LIST_DIRECTORIES false "${CMAKE_CURRENT_SOURCE_DIR}/${_directory}/*.c"
      "${CMAKE_CURRENT_SOURCE_DIR}/${_directory}/*.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/${_directory}/*.cu")
    if(NOT _sources)
      message(FATAL_ERROR "${_directory} holds no source")
    endif()
    foreach(_source IN LISTS _sources)
      if(NOT _source IN_LIST _built AND NOT _source IN_LIST _exempt)
        message(FATAL_ERROR "${_source} is compiled by no target of this build")
      endif()
    endforeach()
  endforeach()
endfunction()
