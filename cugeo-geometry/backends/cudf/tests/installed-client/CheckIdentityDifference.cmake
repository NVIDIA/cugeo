# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(NOT DEFINED SOURCE_DIR OR NOT DEFINED WORK_DIR OR NOT DEFINED GENERATOR)
  message(FATAL_ERROR "SOURCE_DIR, WORK_DIR, and GENERATOR are required")
endif()

# The configures share one cargo target for the semantic identities
# generator (cmake/SemanticIdentities.cmake), which compiles it once; its
# output does not depend on the build's flags.
set(_shared_target "${WORK_DIR}/semantic-identities-target")
file(MAKE_DIRECTORY "${_shared_target}")

function(configure_identity name build_type release_flags output)
  set(_directory "${WORK_DIR}/${name}")
  set(_target "${_directory}/semantic-identities-target")
  if(NOT IS_SYMLINK "${_target}")
    file(REMOVE_RECURSE "${_target}")
    file(MAKE_DIRECTORY "${_directory}")
    file(CREATE_LINK "${_shared_target}" "${_target}" SYMBOLIC)
  endif()
  set(_generator_options "")
  if(MAKE_PROGRAM)
    list(APPEND _generator_options "-DCMAKE_MAKE_PROGRAM=${MAKE_PROGRAM}")
  endif()
  execute_process(
    COMMAND "${CMAKE_COMMAND}" -G "${GENERATOR}"
      -S "${SOURCE_DIR}" -B "${_directory}"
      ${_generator_options}
      -DCUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY=ON
      -DCUGEO_GEOMETRY_CUDF_BUILD_TESTS=OFF
      -DCMAKE_BUILD_TYPE=${build_type}
      "-DCMAKE_CXX_FLAGS_RELEASE=${release_flags}"
    RESULT_VARIABLE _status OUTPUT_VARIABLE _stdout ERROR_VARIABLE _stderr)
  if(NOT _status EQUAL 0)
    message(FATAL_ERROR "${name} identity configure failed:\n${_stdout}\n${_stderr}")
  endif()
  file(READ "${_directory}/cugeo-geometry-cudf-build-identity.json" _identity)
  string(JSON _digest GET "${_identity}" build_identity_sha256)
  string(JSON _flags GET "${_identity}" build cxx_flags)
  file(READ "${_directory}/include/cugeo/geometry/cudf/build_identity.h" _header)
  string(REGEX MATCH
    "CUGEO_GEOMETRY_CUDF_BUILD_IDENTITY_SHA256 \"([0-9a-f]+)\"" _header_match
    "${_header}")
  set(_header_digest "${CMAKE_MATCH_1}")
  if(NOT "${_header_digest}" STREQUAL "${_digest}")
    message(FATAL_ERROR "${name} manifest/header identity mismatch")
  endif()
  if(name STREQUAL "release_o3" AND NOT _flags MATCHES "-O3")
    message(FATAL_ERROR "Release identity omitted effective -O3 flags: ${_flags}")
  endif()
  if(name STREQUAL "release_o0" AND NOT _flags MATCHES "-O0")
    message(FATAL_ERROR "O0 identity omitted effective -O0 flags: ${_flags}")
  endif()
  if(name STREQUAL "control_chars")
    string(ASCII 8 _backspace)
    string(ASCII 9 _tab)
    string(ASCII 12 _formfeed)
    foreach(_control IN ITEMS "${_backspace}" "${_tab}" "${_formfeed}")
      string(FIND "${_flags}" "${_control}" _position)
      if(_position EQUAL -1)
        message(FATAL_ERROR "control-character flags did not survive JSON round trip")
      endif()
    endforeach()
    string(JSON _component_count LENGTH "${_identity}" components)
    math(EXPR _last_component "${_component_count} - 1")
    set(_architecture_flags "")
    foreach(_component RANGE 0 ${_last_component})
      string(JSON _kind GET "${_identity}" components ${_component} kind)
      if(_kind EQUAL 8)
        string(JSON _property_count LENGTH "${_identity}" components ${_component} properties)
        math(EXPR _last_property "${_property_count} - 1")
        foreach(_property RANGE 0 ${_last_property})
          string(JSON _key GET "${_identity}" components ${_component} properties ${_property} key)
          if(_key STREQUAL "cxx.flags")
            string(JSON _architecture_flags GET "${_identity}" components ${_component}
                   properties ${_property} value)
          endif()
        endforeach()
      endif()
    endforeach()
    if(NOT _architecture_flags STREQUAL _flags)
      message(FATAL_ERROR "architecture component/manifest control-character mismatch")
    endif()
  endif()
  set(${output} "${_digest}" PARENT_SCOPE)
endfunction()

configure_identity(release_o3 Release "-O3 -DNDEBUG" _release_o3)
configure_identity(release_o0 Release "-O0 -DNDEBUG" _release_o0)
configure_identity(debug Debug "-O3 -DNDEBUG" _debug)
string(ASCII 8 _backspace)
string(ASCII 9 _tab)
string(ASCII 12 _formfeed)
configure_identity(control_chars Release
  "-O0${_tab}-DJSON_TAB=1${_backspace}-DJSON_BS=1${_formfeed}-DJSON_FF=1" _control)
if(_release_o3 STREQUAL _release_o0 OR _release_o3 STREQUAL _debug OR
   _release_o0 STREQUAL _debug)
  message(FATAL_ERROR
    "build identity failed to distinguish Release/O3, Release/O0, and Debug")
endif()
