# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Writes private/semantic_identities.hpp and private/semantic_type_fixtures.hpp
# with cugeo-geometry-plan's semantic_identities example, whose inputs the source
# closure hashes. A copy of either header under src/ or tests/ would shadow the
# generated one for its includers and fails configure.
foreach(_semantic_copy IN ITEMS src/semantic_identities.hpp tests/semantic_type_fixtures.hpp)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_semantic_copy}")
    message(FATAL_ERROR "${_semantic_copy}: a generated header is checked in; the build writes it")
  endif()
endforeach()
find_program(CUGEO_GEOMETRY_CUDF_CARGO cargo REQUIRED)
get_filename_component(_semantic_workspace "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
foreach(_semantic_mode IN ITEMS identities type-fixture)
  if(_semantic_mode STREQUAL "identities")
    set(_semantic_arguments "")
    set(_semantic_output "${CMAKE_CURRENT_BINARY_DIR}/private/semantic_identities.hpp")
  else()
    set(_semantic_arguments -- type-fixture)
    set(_semantic_output "${CMAKE_CURRENT_BINARY_DIR}/private/semantic_type_fixtures.hpp")
  endif()
  execute_process(
    COMMAND "${CUGEO_GEOMETRY_CUDF_CARGO}" run --locked -p cugeo-geometry-plan
            --example semantic_identities
            --target-dir "${CMAKE_CURRENT_BINARY_DIR}/semantic-identities-target"
            ${_semantic_arguments}
    WORKING_DIRECTORY "${_semantic_workspace}"
    OUTPUT_VARIABLE _semantic_header
    ERROR_VARIABLE _semantic_error
    RESULT_VARIABLE _semantic_status)
  if(NOT _semantic_status EQUAL 0)
    message(FATAL_ERROR "semantic ${_semantic_mode} generation failed: ${_semantic_error}")
  endif()
  set(_semantic_previous "")
  if(EXISTS "${_semantic_output}")
    file(READ "${_semantic_output}" _semantic_previous)
  endif()
  if(NOT _semantic_header STREQUAL _semantic_previous)
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/private")
    file(WRITE "${_semantic_output}" "${_semantic_header}")
  endif()
endforeach()
