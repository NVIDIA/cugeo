# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include_guard(GLOBAL)
include_directories("${CMAKE_CURRENT_BINARY_DIR}/include")

if(NOT CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  function(_cugeo_geometry_cudf_native_test_link_closure target)
    # Some native tests link runtime objects directly, including the mapper.
    target_link_libraries(${target} PRIVATE cugeo::geometry_metadata cugeo_geometry_cudf_interop_headers
      cugeo::geometry_cuda_test_support kvikio::kvikio)
    if(TARGET cugeo::proj)
      target_link_libraries(${target} PRIVATE cugeo::proj)
    endif()
    cugeo_geometry_cudf_link_nanoarrow_ipc(${target} cugeo_geometry_cudf_nanoarrow_ipc)
    target_link_options(${target} PRIVATE
      "LINKER:-rpath-link,${_phase0_candidate_root}/${CMAKE_INSTALL_LIBDIR}"
      "LINKER:-rpath-link,${_phase0_runtime_root}/${CMAKE_INSTALL_LIBDIR}"
      "LINKER:-rpath-link,${_phase0_spatial_root}/${CMAKE_INSTALL_LIBDIR}")
    set_property(TARGET ${target} PROPERTY BUILD_RPATH
      "${_phase0_candidate_root}/${CMAKE_INSTALL_LIBDIR};${_phase0_runtime_root}/${CMAKE_INSTALL_LIBDIR};${_phase0_spatial_root}/${CMAKE_INSTALL_LIBDIR}")
  endfunction()
endif()

# Sets <var> to its value written as a quoted argument that evaluates to it.
macro(_cugeo_geometry_cudf_quote var)
  string(REPLACE "\\" "\\\\" ${var} "${${var}}")
  string(REPLACE "\"" "\\\"" ${var} "${${var}}")
  string(REPLACE "$" "\\$" ${var} "${${var}}")
  set(${var} "\"${${var}}\"")
endmacro()

# Sets <out> to the arguments of the calling function from index <first> on
# that follow <keyword>, up to the next argument named in the list
# <keywords-var>, each quoted by _cugeo_geometry_cudf_quote after a space, and
# <out>_COUNT to their number. A macro, so that ARGV<n> are the calling
# function's arguments, read one by one: the list cmake_parse_arguments gives
# joins an argument that ends in a backslash with the next.
macro(_cugeo_geometry_cudf_quoted_values out keyword keywords_var first argc)
  set(${out} "")
  set(${out}_COUNT 0)
  set(_cugeo_geometry_cudf_quoting FALSE)
  if(${first} LESS ${argc})
    math(EXPR _cugeo_geometry_cudf_last "${argc} - 1")
    foreach(_cugeo_geometry_cudf_index RANGE ${first} ${_cugeo_geometry_cudf_last})
      set(_cugeo_geometry_cudf_value "${ARGV${_cugeo_geometry_cudf_index}}")
      if(_cugeo_geometry_cudf_value IN_LIST ${keywords_var})
        set(_cugeo_geometry_cudf_quoting FALSE)
        if(_cugeo_geometry_cudf_value STREQUAL "${keyword}")
          set(_cugeo_geometry_cudf_quoting TRUE)
        endif()
      elseif(_cugeo_geometry_cudf_quoting)
        _cugeo_geometry_cudf_quote(_cugeo_geometry_cudf_value)
        string(APPEND ${out} " ${_cugeo_geometry_cudf_value}")
        math(EXPR ${out}_COUNT "${${out}_COUNT} + 1")
      endif()
    endforeach()
  endif()
endmacro()

# Registers ctest entry <name> running the quoted arguments in <command-var>
# and setting the <property> <value> pairs quoted in <properties-var>, as
# _cugeo_geometry_cudf_quoted_values gives them, and the arg_LABELS, arg_TIMEOUT,
# arg_RUN_SERIAL, arg_ENVIRONMENT and arg_SKIP_RETURN_CODE of the calling
# function. Each quoted argument reaches add_test or set_tests_properties as
# that argument written in a call.
#
# An entry whose command carries --leak-check full runs with
# LIBCUDF_PINNED_POOL_SIZE=0 and LIBCUDF_PINNED_POOL_MAX_SIZE=0 added to its
# environment. libcudf's default pinned resource holds its pool through a
# pointer it never deletes and offers no call that releases it, so a nonzero
# pool's reservation is reported leaked at exit (README.md, the stock libcudf
# defects); a zero pool reserves nothing and serves each pinned allocation
# from cudaHostAlloc and frees it with cudaFreeHost. Setting either variable on
# such an entry, arg_DEFAULT_PINNED_POOL's included, is a configure error.
# arg_DEFAULT_PINNED_POOL keeps libcudf's pool for checks that require its
# reservation and expect its known leak; their command must run
# tests/cudf_pinned_pool_memcheck.py --expect-pool-leak.
macro(_cugeo_geometry_cudf_add_entry name command_var properties_var)
  math(EXPR _cugeo_geometry_cudf_entry_property_odd "${${properties_var}_COUNT} % 2")
  if(_cugeo_geometry_cudf_entry_property_odd)
    message(FATAL_ERROR "${name}: TEST_PROPERTIES takes <property> <value> pairs; got "
      "${${properties_var}_COUNT} arguments:${${properties_var}}")
  endif()
  string(FIND "${${command_var}} " " \"--leak-check\" \"full\" " _cugeo_geometry_cudf_entry_leak_pair)
  string(FIND "${${command_var}} " " \"--leak-check=full\" " _cugeo_geometry_cudf_entry_leak_joined)
  set(_cugeo_geometry_cudf_entry_leaks FALSE)
  if(_cugeo_geometry_cudf_entry_leak_pair GREATER -1 OR _cugeo_geometry_cudf_entry_leak_joined GREATER -1)
    set(_cugeo_geometry_cudf_entry_leaks TRUE)
  endif()
  if(_cugeo_geometry_cudf_entry_leaks)
    foreach(_cugeo_geometry_cudf_entry_variable IN LISTS arg_ENVIRONMENT)
      if(_cugeo_geometry_cudf_entry_variable MATCHES "^LIBCUDF_PINNED_POOL_(MAX_)?SIZE=")
        message(FATAL_ERROR "${name}: a --leak-check full entry gets its libcudf pinned pool sizes "
          "from _cugeo_geometry_cudf_add_entry; remove ${_cugeo_geometry_cudf_entry_variable}")
      endif()
    endforeach()
  endif()
  if(arg_DEFAULT_PINNED_POOL)
    string(FIND "${${command_var}}" "/tests/cudf_pinned_pool_memcheck.py\" \"--expect-pool-leak\""
      _cugeo_geometry_cudf_entry_expects_leak)
    if(NOT _cugeo_geometry_cudf_entry_leaks OR _cugeo_geometry_cudf_entry_expects_leak EQUAL -1)
      message(FATAL_ERROR "${name}: DEFAULT_PINNED_POOL is only for a --leak-check full entry run by "
        "tests/cudf_pinned_pool_memcheck.py --expect-pool-leak:${${command_var}}")
    endif()
  elseif(_cugeo_geometry_cudf_entry_leaks)
    list(APPEND arg_ENVIRONMENT LIBCUDF_PINNED_POOL_SIZE=0 LIBCUDF_PINNED_POOL_MAX_SIZE=0)
  endif()
  set(_cugeo_geometry_cudf_entry_name "${name}")
  _cugeo_geometry_cudf_quote(_cugeo_geometry_cudf_entry_name)
  cmake_language(EVAL CODE "add_test(NAME ${_cugeo_geometry_cudf_entry_name} COMMAND${${command_var}})")
  string(REGEX MATCHALL "\"[^\"]*\\.py\"" _cugeo_geometry_cudf_entry_scripts "${${command_var}}")
  string(REPLACE "\"" "" _cugeo_geometry_cudf_entry_scripts "${_cugeo_geometry_cudf_entry_scripts}")
  set_property(GLOBAL APPEND PROPERTY CUGEO_GEOMETRY_CUDF_TEST_SCRIPTS ${_cugeo_geometry_cudf_entry_scripts})
  if(arg_LABELS)
    set_tests_properties(${name} PROPERTIES LABELS "${arg_LABELS}")
  endif()
  if(arg_RUN_SERIAL)
    set_tests_properties(${name} PROPERTIES RUN_SERIAL TRUE)
  endif()
  if(DEFINED arg_TIMEOUT)
    set_tests_properties(${name} PROPERTIES TIMEOUT ${arg_TIMEOUT})
  endif()
  if(arg_ENVIRONMENT)
    set_tests_properties(${name} PROPERTIES ENVIRONMENT "${arg_ENVIRONMENT}")
  endif()
  if(DEFINED arg_SKIP_RETURN_CODE)
    set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE ${arg_SKIP_RETURN_CODE})
  endif()
  if(${properties_var}_COUNT)
    cmake_language(EVAL CODE
      "set_tests_properties(${_cugeo_geometry_cudf_entry_name} PROPERTIES${${properties_var}})")
  endif()
endmacro()

set(_cugeo_geometry_cudf_entry_options RUN_SERIAL DEFAULT_PINNED_POOL)
set(_cugeo_geometry_cudf_entry_values TIMEOUT SKIP_RETURN_CODE)
set(_cugeo_geometry_cudf_entry_lists LABELS ENVIRONMENT TEST_PROPERTIES)

# cugeo_geometry_cudf_add_test_command(<name> COMMAND <command> [<arg>...]
#                               [LABELS <label>...] [TIMEOUT <seconds>] [RUN_SERIAL]
#                               [ENVIRONMENT <var>=<value>...] [SKIP_RETURN_CODE <code>]
#                               [DEFAULT_PINNED_POOL] [TEST_PROPERTIES <property> <value>...])
#
# Registers ctest entry <name> running <command>. Each argument reaches the
# command as written, an empty one included; each label and each environment
# entry is one argument. TEST_PROPERTIES sets any further test property, such
# as FIXTURES_SETUP, FIXTURES_CLEANUP, FIXTURES_REQUIRED, DEPENDS or
# RESOURCE_LOCK, each value one argument ("a;b" for a list); an odd count is
# a configure error. A property that is a keyword of the call (LABELS,
# TIMEOUT, RUN_SERIAL, ENVIRONMENT, SKIP_RETURN_CODE) goes through that
# keyword, which would otherwise end the TEST_PROPERTIES list. A
# --leak-check full command runs with libcudf's pinned pool sizes 0 unless
# DEFAULT_PINNED_POOL (_cugeo_geometry_cudf_add_entry states both).
function(cugeo_geometry_cudf_add_test_command name)
  cmake_parse_arguments(PARSE_ARGV 1 arg "${_cugeo_geometry_cudf_entry_options}"
    "${_cugeo_geometry_cudf_entry_values}" "COMMAND;${_cugeo_geometry_cudf_entry_lists}")
  set(_keywords COMMAND ${_cugeo_geometry_cudf_entry_options} ${_cugeo_geometry_cudf_entry_values}
    ${_cugeo_geometry_cudf_entry_lists})
  _cugeo_geometry_cudf_quoted_values(_command COMMAND _keywords 1 ${ARGC})
  _cugeo_geometry_cudf_quoted_values(_properties TEST_PROPERTIES _keywords 1 ${ARGC})
  if(DEFINED arg_UNPARSED_ARGUMENTS OR NOT _command_COUNT)
    message(FATAL_ERROR "cugeo_geometry_cudf_add_test_command(${name}): needs COMMAND and takes "
      "only entry options; got '${arg_UNPARSED_ARGUMENTS}'")
  endif()
  _cugeo_geometry_cudf_add_entry(${name} _command _properties)
endfunction()

# cugeo_geometry_cudf_add_test(<target> <source>...
#                       [RUNTIME] [OBJECTS <name>...]
#                       [INCLUDES <dir>...] [GENERATED_INCLUDES <dir>...]
#                       [LINK <item>...] [NATIVE] [NANOARROW]
#                       [CUDA | CUDA_ARCHITECTURES] [PROPERTIES <property> <value>...]
#                       [CXX_FLAGS [<flag>...]] [DEFINITIONS <definition>...]
#                       [BUILD_DEPENDS <target>...]
#                       [NO_TEST | LIVE_STAGE | [ARGS <arg>...] <entry options>])
#
# Builds test executable <target> from <source>... and the objects of each
# OBJECTS library cugeo_geometry_cudf_<name>, as C++20 without extensions, and
# registers ctest entry <target> running it.
# - RUNTIME: an executable over the stage runtime, the objects of api_common,
#   runtime and record_core linked with libcudf, RMM, cugeo-geometry-cuda and the
#   CUDA driver and runtime, with NATIVE. It takes no OBJECTS or LINK.
#   The runtime objects, by RUNTIME or OBJECTS, add
#   CUGEO_GEOMETRY_CUDF_RUNTIME_OBJECT_LINK.
# - INCLUDES: PRIVATE include directories relative to this directory;
#   GENERATED_INCLUDES: relative to the build directory, after them.
# - LINK: PRIVATE link items. NATIVE then adds the native test link closure:
#   metadata, cudf-interop, the SDK's test support and the vendored
#   nanoarrow, with the dependency roots as link and build rpaths. NANOARROW
#   adds the vendored nanoarrow alone.
# - CUDA: CUDA 20 without extensions for CUGEO_GEOMETRY_CUDF_CUDA_ARCHITECTURES;
#   CUDA_ARCHITECTURES sets the architectures alone. PROPERTIES sets further
#   target properties, each value one argument.
# - CXX_FLAGS: the C++ compile flags under GNU and Clang, in place of
#   -UNDEBUG -Wall -Wextra -Werror -pedantic-errors; with no flag, none.
# - DEFINITIONS: PRIVATE compile definitions. BUILD_DEPENDS: targets built first.
# - NO_TEST registers no entry. LIVE_STAGE registers the entries of the
#   binary's section groups (cugeo_geometry_cudf_add_live_stage_test). Otherwise
#   ARGS are the entry's arguments, and the entry options are those of
#   cugeo_geometry_cudf_add_test_command.
function(cugeo_geometry_cudf_add_test target)
  set(_options RUNTIME NATIVE NANOARROW CUDA CUDA_ARCHITECTURES NO_TEST LIVE_STAGE
    ${_cugeo_geometry_cudf_entry_options})
  set(_lists OBJECTS INCLUDES GENERATED_INCLUDES LINK PROPERTIES CXX_FLAGS DEFINITIONS
    BUILD_DEPENDS ARGS ${_cugeo_geometry_cudf_entry_lists})
  cmake_parse_arguments(PARSE_ARGV 1 arg "${_options}" "${_cugeo_geometry_cudf_entry_values}" "${_lists}")
  set(_entry_given FALSE)
  foreach(_option IN LISTS _cugeo_geometry_cudf_entry_options)
    if(arg_${_option})
      set(_entry_given TRUE)
    endif()
  endforeach()
  foreach(_option IN LISTS _cugeo_geometry_cudf_entry_values _cugeo_geometry_cudf_entry_lists ITEMS ARGS)
    if(DEFINED arg_${_option})
      set(_entry_given TRUE)
    endif()
  endforeach()
  if(NOT arg_UNPARSED_ARGUMENTS OR (arg_NO_TEST AND arg_LIVE_STAGE) OR
     ((arg_NO_TEST OR arg_LIVE_STAGE) AND _entry_given) OR
     (arg_RUNTIME AND (DEFINED arg_OBJECTS OR DEFINED arg_LINK)) OR
     (arg_CUDA AND arg_CUDA_ARCHITECTURES))
    message(FATAL_ERROR "cugeo_geometry_cudf_add_test(${target}): needs sources; takes one of NO_TEST, "
      "LIVE_STAGE and entry options, no OBJECTS or LINK with RUNTIME, and one of CUDA and "
      "CUDA_ARCHITECTURES")
  endif()
  set(_objects ${arg_OBJECTS})
  set(_link ${arg_LINK})
  if(arg_RUNTIME)
    set(_objects api_common runtime record_core)
    set(_link cudf::cudf rmm::rmm cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart
      ${CMAKE_DL_LIBS})
    set(arg_NATIVE TRUE)
  endif()
  if("runtime" IN_LIST _objects)
    list(APPEND _link ${CUGEO_GEOMETRY_CUDF_RUNTIME_OBJECT_LINK})
  endif()
  list(TRANSFORM _objects REPLACE "^(.+)$" "$<TARGET_OBJECTS:cugeo_geometry_cudf_\\1>")
  add_executable(${target} ${arg_UNPARSED_ARGUMENTS} ${_objects})

  set(_includes)
  foreach(_directory IN LISTS arg_INCLUDES)
    list(APPEND _includes "${CMAKE_CURRENT_SOURCE_DIR}/${_directory}")
  endforeach()
  foreach(_directory IN LISTS arg_GENERATED_INCLUDES)
    list(APPEND _includes "${CMAKE_CURRENT_BINARY_DIR}/${_directory}")
  endforeach()
  if(_includes)
    target_include_directories(${target} PRIVATE ${_includes})
  endif()
  if(_link)
    target_link_libraries(${target} PRIVATE ${_link})
  endif()
  if(arg_NATIVE)
    _cugeo_geometry_cudf_native_test_link_closure(${target})
  endif()
  if(arg_NANOARROW)
    cugeo_geometry_cudf_link_nanoarrow_ipc(${target} cugeo_geometry_cudf_nanoarrow_ipc)
  endif()

  set_target_properties(${target} PROPERTIES
    CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO ${arg_PROPERTIES})
  if(arg_CUDA)
    set_target_properties(${target} PROPERTIES
      CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES CUDA_EXTENSIONS NO)
  endif()
  if(arg_CUDA OR arg_CUDA_ARCHITECTURES)
    set_target_properties(${target} PROPERTIES
      CUDA_ARCHITECTURES "${CUGEO_GEOMETRY_CUDF_CUDA_ARCHITECTURES}")
  endif()
  set(_flags -UNDEBUG -Wall -Wextra -Werror -pedantic-errors)
  if(DEFINED arg_CXX_FLAGS)
    set(_flags ${arg_CXX_FLAGS})
  elseif("CXX_FLAGS" IN_LIST arg_KEYWORDS_MISSING_VALUES)
    set(_flags)
  endif()
  if(_flags)
    target_compile_options(${target} PRIVATE
      "$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:${_flags}>")
  endif()
  if(arg_DEFINITIONS)
    target_compile_definitions(${target} PRIVATE ${arg_DEFINITIONS})
  endif()
  if(arg_BUILD_DEPENDS)
    add_dependencies(${target} ${arg_BUILD_DEPENDS})
  endif()

  if(arg_LIVE_STAGE)
    cugeo_geometry_cudf_add_live_stage_test(${target})
  elseif(NOT arg_NO_TEST)
    set(_keywords ${_options} ${_cugeo_geometry_cudf_entry_values} ${_lists})
    _cugeo_geometry_cudf_quoted_values(_arguments ARGS _keywords 1 ${ARGC})
    _cugeo_geometry_cudf_quoted_values(_properties TEST_PROPERTIES _keywords 1 ${ARGC})
    set(_command "${target}")
    _cugeo_geometry_cudf_quote(_command)
    string(PREPEND _command " ")
    string(APPEND _command "${_arguments}")
    _cugeo_geometry_cudf_add_entry(${target} _command _properties)
  endif()
endfunction()

# cugeo_geometry_cudf_include_registrations(<kind>)
#
# Includes, in sorted path order, each registration file
# <dir>/<stem>.<kind>.cmake of this directory's tests/ and tools/. Configure
# fails on a file with no test source <dir>/<stem>.cpp, .cu or .py beside it
# and on one that adds no target and no test when included.
# A macro: an included file sets variables in the caller's scope.
macro(cugeo_geometry_cudf_include_registrations kind)
  set(_cugeo_geometry_cudf_registrations)
  foreach(_cugeo_geometry_cudf_directory IN ITEMS tests tools)
    file(GLOB _cugeo_geometry_cudf_found CONFIGURE_DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/${_cugeo_geometry_cudf_directory}/*.${kind}.cmake")
    list(APPEND _cugeo_geometry_cudf_registrations ${_cugeo_geometry_cudf_found})
  endforeach()
  list(SORT _cugeo_geometry_cudf_registrations)
  foreach(_cugeo_geometry_cudf_registration IN LISTS _cugeo_geometry_cudf_registrations)
    cmake_path(GET _cugeo_geometry_cudf_registration PARENT_PATH _cugeo_geometry_cudf_directory)
    cmake_path(GET _cugeo_geometry_cudf_registration FILENAME _cugeo_geometry_cudf_stem)
    string(REGEX REPLACE "\\.${kind}\\.cmake$" "" _cugeo_geometry_cudf_stem "${_cugeo_geometry_cudf_stem}")
    set(_cugeo_geometry_cudf_source)
    foreach(_cugeo_geometry_cudf_extension IN ITEMS cpp cu py)
      if(EXISTS "${_cugeo_geometry_cudf_directory}/${_cugeo_geometry_cudf_stem}.${_cugeo_geometry_cudf_extension}")
        set(_cugeo_geometry_cudf_source TRUE)
      endif()
    endforeach()
    if(NOT _cugeo_geometry_cudf_source)
      message(FATAL_ERROR "${_cugeo_geometry_cudf_registration}: no test source "
        "${_cugeo_geometry_cudf_stem}.cpp, .cu or .py beside it")
    endif()
    _cugeo_geometry_cudf_registered_count(_cugeo_geometry_cudf_before)
    include("${_cugeo_geometry_cudf_registration}")
    _cugeo_geometry_cudf_registered_count(_cugeo_geometry_cudf_after)
    if(_cugeo_geometry_cudf_after EQUAL _cugeo_geometry_cudf_before)
      message(FATAL_ERROR "${_cugeo_geometry_cudf_registration}: adds no target and no test")
    endif()
  endforeach()
endmacro()

# The number of targets and tests of this directory.
function(_cugeo_geometry_cudf_registered_count result)
  get_property(_targets DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" PROPERTY BUILDSYSTEM_TARGETS)
  get_property(_tests DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" PROPERTY TESTS)
  list(LENGTH _targets _target_count)
  list(LENGTH _tests _test_count)
  math(EXPR _count "${_target_count} + ${_test_count}")
  set(${result} ${_count} PARENT_SCOPE)
endfunction()

# cugeo_geometry_cudf_check_test_sources_registered(
#   [EXEMPT <source>...] [EXEMPT_DIRECTORIES <directory>...])
#
# Fails configure on a .c, .cpp, .cu or .py file under tests/ or tools/,
# nested directories included, that no target of this directory or of a
# directory below it compiles and that no entry registered through
# _cugeo_geometry_cudf_add_entry names as a command argument, unless it is EXEMPT or
# under an EXEMPT_DIRECTORIES directory (paths relative to this directory).
# An exemption that does not exist, that a target compiles or that an entry
# runs, or a directory holding such a source, is an error.
function(cugeo_geometry_cudf_check_test_sources_registered)
  cmake_parse_arguments(PARSE_ARGV 0 arg "" "" "EXEMPT;EXEMPT_DIRECTORIES")
  set(_pending "${CMAKE_CURRENT_SOURCE_DIR}")
  set(_registered)
  while(_pending)
    list(POP_FRONT _pending _directory)
    get_property(_children DIRECTORY "${_directory}" PROPERTY SUBDIRECTORIES)
    list(APPEND _pending ${_children})
    get_property(_targets DIRECTORY "${_directory}" PROPERTY BUILDSYSTEM_TARGETS)
    foreach(_target IN LISTS _targets)
      get_target_property(_type ${_target} TYPE)
      if(NOT _type STREQUAL "INTERFACE_LIBRARY" AND NOT _type STREQUAL "UTILITY")
        get_target_property(_sources ${_target} SOURCES)
        get_target_property(_base ${_target} SOURCE_DIR)
        foreach(_source IN LISTS _sources)
          if(NOT _source MATCHES "^\\$<")
            cmake_path(ABSOLUTE_PATH _source BASE_DIRECTORY "${_base}" NORMALIZE)
            list(APPEND _registered "${_source}")
          endif()
        endforeach()
      endif()
    endforeach()
  endwhile()
  get_property(_scripts GLOBAL PROPERTY CUGEO_GEOMETRY_CUDF_TEST_SCRIPTS)
  foreach(_script IN LISTS _scripts)
    cmake_path(ABSOLUTE_PATH _script BASE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" NORMALIZE)
    list(APPEND _registered "${_script}")
  endforeach()

  set(_exempt)
  foreach(_path IN LISTS arg_EXEMPT)
    cmake_path(ABSOLUTE_PATH _path BASE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" NORMALIZE)
    if(NOT EXISTS "${_path}" OR _path IN_LIST _registered)
      message(FATAL_ERROR "EXEMPT ${_path} does not exist or is registered")
    endif()
    list(APPEND _exempt "${_path}")
  endforeach()
  set(_exempt_directories)
  foreach(_path IN LISTS arg_EXEMPT_DIRECTORIES)
    cmake_path(ABSOLUTE_PATH _path BASE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" NORMALIZE)
    if(NOT IS_DIRECTORY "${_path}")
      message(FATAL_ERROR "EXEMPT_DIRECTORIES ${_path} does not exist")
    endif()
    foreach(_source IN LISTS _registered)
      cmake_path(IS_PREFIX _path "${_source}" NORMALIZE _inside)
      if(_inside)
        message(FATAL_ERROR "EXEMPT_DIRECTORIES ${_path} holds the registered ${_source}")
      endif()
    endforeach()
    list(APPEND _exempt_directories "${_path}")
  endforeach()

  set(_unregistered)
  foreach(_directory IN ITEMS tests tools)
    file(GLOB_RECURSE _sources LIST_DIRECTORIES false CONFIGURE_DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/${_directory}/*.c" "${CMAKE_CURRENT_SOURCE_DIR}/${_directory}/*.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/${_directory}/*.cu" "${CMAKE_CURRENT_SOURCE_DIR}/${_directory}/*.py")
    foreach(_source IN LISTS _sources)
      set(_covered FALSE)
      foreach(_path IN LISTS _exempt_directories)
        cmake_path(IS_PREFIX _path "${_source}" NORMALIZE _inside)
        if(_inside)
          set(_covered TRUE)
        endif()
      endforeach()
      if(NOT _covered AND NOT _source IN_LIST _registered AND NOT _source IN_LIST _exempt)
        cmake_path(RELATIVE_PATH _source BASE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
        list(APPEND _unregistered "${_source}")
      endif()
    endforeach()
  endforeach()
  if(_unregistered)
    list(JOIN _unregistered "\n  " _names)
    message(FATAL_ERROR "test sources that no target compiles and no test runs:\n  ${_names}")
  endif()
endfunction()
