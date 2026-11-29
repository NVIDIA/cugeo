# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.28)
project(cugeo_geometry_cudf_installed_client LANGUAGES C CXX)
include(CTest)

if(NOT TARGET cugeo::geometry_cudf)
  find_package(cugeo_geometry_cudf 0.1.0 EXACT CONFIG REQUIRED)
endif()

if(CUGEO_GEOMETRY_CUDF_BUILD_MODE STREQUAL "native-context")
  set(_expected_operational 1)
  set(_expected_operational_json ON)
elseif(CUGEO_GEOMETRY_CUDF_BUILD_MODE STREQUAL "descriptor-validation")
  set(_expected_operational 0)
  set(_expected_operational_json OFF)
else()
  message(FATAL_ERROR "unknown cugeo-geometry-cudf build mode: ${CUGEO_GEOMETRY_CUDF_BUILD_MODE}")
endif()
if(NOT "${CUGEO_GEOMETRY_CUDF_OPERATIONAL_BACKEND}" STREQUAL "${_expected_operational}")
  message(FATAL_ERROR "cugeo-geometry-cudf operational flag disagrees with its build mode")
endif()
file(READ "${CUGEO_GEOMETRY_CUDF_BUILD_IDENTITY_FILE}" _identity)
string(JSON _mode GET "${_identity}" build_mode)
string(JSON _operational GET "${_identity}" operational_backend)
string(JSON _qualification GET "${_identity}" qualification)
string(JSON _operational_type TYPE "${_identity}" operational_backend)
string(JSON _qualification_type TYPE "${_identity}" qualification)
if(NOT _mode STREQUAL CUGEO_GEOMETRY_CUDF_BUILD_MODE OR
   NOT _operational_type STREQUAL "BOOLEAN" OR
   NOT _qualification_type STREQUAL "BOOLEAN" OR
   NOT _operational STREQUAL _expected_operational_json OR
   NOT _qualification STREQUAL "OFF")
  message(FATAL_ERROR "cugeo-geometry-cudf JSON capability or qualification disagrees with its build mode")
endif()

set(CUGEO_GEOMETRY_CUDF_EXPECT_OPERATIONAL_BACKEND "" CACHE STRING
    "If set, require the installed package operational-backend flag to match 0 or 1")
if(NOT CUGEO_GEOMETRY_CUDF_EXPECT_OPERATIONAL_BACKEND STREQUAL "")
  if(NOT "${CUGEO_GEOMETRY_CUDF_OPERATIONAL_BACKEND}" STREQUAL
         "${CUGEO_GEOMETRY_CUDF_EXPECT_OPERATIONAL_BACKEND}")
    message(FATAL_ERROR
      "installed cugeo-geometry-cudf operational flag is ${CUGEO_GEOMETRY_CUDF_OPERATIONAL_BACKEND}; "
      "expected ${CUGEO_GEOMETRY_CUDF_EXPECT_OPERATIONAL_BACKEND}")
  endif()
endif()

add_executable(cugeo_geometry_cudf_installed_c_client client.c)
set_target_properties(cugeo_geometry_cudf_installed_c_client PROPERTIES
                      C_STANDARD 99 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
target_compile_options(cugeo_geometry_cudf_installed_c_client PRIVATE
  $<$<COMPILE_LANG_AND_ID:C,GNU,Clang,AppleClang>:-Wall;-Wextra;-Werror;-pedantic-errors>)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_link_libraries(cugeo_geometry_cudf_installed_c_client PRIVATE
    "-Wl,--no-as-needed" cugeo::geometry_cudf "-Wl,--as-needed" dl)
else()
  target_link_libraries(cugeo_geometry_cudf_installed_c_client PRIVATE cugeo::geometry_cudf)
endif()

add_executable(cugeo_geometry_cudf_installed_cxx_client client.cpp)
foreach(_client IN ITEMS cugeo_geometry_cudf_installed_c_client cugeo_geometry_cudf_installed_cxx_client)
  target_compile_definitions(${_client} PRIVATE
    CUGEO_GEOMETRY_CUDF_EXPECT_OPERATIONAL_BACKEND=${_expected_operational}
    CUGEO_GEOMETRY_CUDF_EXPECT_BUILD_MODE="${CUGEO_GEOMETRY_CUDF_BUILD_MODE}")
endforeach()
set_target_properties(cugeo_geometry_cudf_installed_cxx_client PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)
target_compile_options(cugeo_geometry_cudf_installed_cxx_client PRIVATE
  $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-Wall;-Wextra;-Werror;-pedantic-errors>)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_link_libraries(cugeo_geometry_cudf_installed_cxx_client PRIVATE
    "-Wl,--no-as-needed" cugeo::geometry_cudf "-Wl,--as-needed" dl)
else()
  target_link_libraries(cugeo_geometry_cudf_installed_cxx_client PRIVATE cugeo::geometry_cudf)
endif()

if(CUGEO_GEOMETRY_CUDF_BUILD_MODE STREQUAL "native-context")
  target_compile_definitions(cugeo_geometry_cudf_installed_c_client PRIVATE
    CUGEO_GEOMETRY_CUDF_HAS_NATIVE_AUTHORITY=1)
  target_compile_definitions(cugeo_geometry_cudf_installed_cxx_client PRIVATE
    CUGEO_GEOMETRY_CUDF_HAS_NATIVE_AUTHORITY=1)
endif()

if(BUILD_TESTING)
  add_test(NAME cugeo_geometry_cudf_installed_c_client COMMAND cugeo_geometry_cudf_installed_c_client)
  add_test(NAME cugeo_geometry_cudf_installed_cxx_client COMMAND cugeo_geometry_cudf_installed_cxx_client)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_READELF)
    foreach(_client IN ITEMS cugeo_geometry_cudf_installed_c_client
                             cugeo_geometry_cudf_installed_cxx_client)
      add_test(NAME ${_client}_needed
        COMMAND "${CMAKE_COMMAND}" -DREADELF=${CMAKE_READELF}
          -DEXECUTABLE=$<TARGET_FILE:${_client}>
          -P ${CMAKE_CURRENT_SOURCE_DIR}/CheckNeeded.cmake)
    endforeach()
  endif()
endif()

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cuda/cmake/TestTiers.cmake")
spatial_assign_test_tiers("${CMAKE_CURRENT_SOURCE_DIR}")
