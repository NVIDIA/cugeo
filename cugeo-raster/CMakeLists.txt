# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.24)

file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" CUGEO_RASTER_PROJECT_VERSION
  LIMIT_COUNT 1)
project(cugeo-raster-native-package VERSION "${CUGEO_RASTER_PROJECT_VERSION}" LANGUAGES NONE)

include(CMakePackageConfigHelpers)
if(NOT DEFINED CMAKE_INSTALL_LIBDIR)
  set(CMAKE_INSTALL_LIBDIR "lib" CACHE PATH "Object code libraries")
endif()
include(GNUInstallDirs)

set(CUGEO_RASTER_LIBRARY_FILE "" CACHE FILEPATH
  "Absolute path to a Cargo-built libcugeo_raster shared library")
if(NOT IS_ABSOLUTE "${CUGEO_RASTER_LIBRARY_FILE}" OR
   NOT EXISTS "${CUGEO_RASTER_LIBRARY_FILE}")
  message(FATAL_ERROR
    "CUGEO_RASTER_LIBRARY_FILE must name an existing absolute Cargo-built shared library")
endif()

get_filename_component(CUGEO_RASTER_INSTALL_LIBRARY_NAME
  "${CUGEO_RASTER_LIBRARY_FILE}" NAME)

install(FILES "${CUGEO_RASTER_LIBRARY_FILE}"
  DESTINATION "${CMAKE_INSTALL_LIBDIR}")
set(CUGEO_RASTER_PHYSICAL_LIBRARY_FILE "" CACHE FILEPATH
  "Optional separately built libcugeo_sentinel2_physical.so")
if(NOT CUGEO_RASTER_PHYSICAL_LIBRARY_FILE STREQUAL "")
  get_filename_component(_physical_name "${CUGEO_RASTER_PHYSICAL_LIBRARY_FILE}" NAME)
  if(NOT IS_ABSOLUTE "${CUGEO_RASTER_PHYSICAL_LIBRARY_FILE}" OR
     NOT EXISTS "${CUGEO_RASTER_PHYSICAL_LIBRARY_FILE}" OR
     NOT _physical_name STREQUAL "libcugeo_sentinel2_physical.so")
    message(FATAL_ERROR "CUGEO_RASTER_PHYSICAL_LIBRARY_FILE must name an existing absolute physical artifact")
  endif()
  install(FILES "${CUGEO_RASTER_PHYSICAL_LIBRARY_FILE}" DESTINATION "${CMAKE_INSTALL_LIBDIR}")
  install(FILES extensions/sentinel2/physical/native/math/ERFA-LICENSE
    DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/cugeo-raster/sentinel2-physical")
endif()
install(FILES extensions/sentinel2/physical/NOTICE extensions/sentinel2/physical/LICENSE
  DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/cugeo-raster/sentinel2-physical")
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/config/production-build.txt" _cugeo_raster_headers REGEX "^headers=")
list(LENGTH _cugeo_raster_headers _cugeo_raster_header_lines)
if(NOT _cugeo_raster_header_lines EQUAL 1)
  message(FATAL_ERROR "production contract requires exactly one header inventory")
endif()
string(REGEX REPLACE "^headers=" "" _cugeo_raster_headers "${_cugeo_raster_headers}")
string(REPLACE "\\;" ";" _cugeo_raster_headers "${_cugeo_raster_headers}")
foreach(_cugeo_raster_header IN LISTS _cugeo_raster_headers)
  if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/include/${_cugeo_raster_header}")
    message(FATAL_ERROR "missing authoritative header: ${_cugeo_raster_header}")
  endif()
  get_filename_component(_cugeo_raster_header_dir "${_cugeo_raster_header}" DIRECTORY)
  install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/include/${_cugeo_raster_header}"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/${_cugeo_raster_header_dir}")
endforeach()

file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/config/production-build.txt" _cugeo_raster_licenses REGEX "^package\\.license\\.files=")
list(LENGTH _cugeo_raster_licenses _cugeo_raster_license_lines)
if(NOT _cugeo_raster_license_lines EQUAL 1)
  message(FATAL_ERROR "production contract requires exactly one license inventory")
endif()
string(REGEX REPLACE "^package\\.license\\.files=" "" _cugeo_raster_licenses "${_cugeo_raster_licenses}")
string(REPLACE "\\;" ";" _cugeo_raster_licenses "${_cugeo_raster_licenses}")
if(_cugeo_raster_licenses STREQUAL "")
  message(FATAL_ERROR "production contract license inventory is empty")
endif()
foreach(_cugeo_raster_license IN LISTS _cugeo_raster_licenses)
  install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/${_cugeo_raster_license}"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/cugeo-raster")
endforeach()

set(_cugeo_raster_package_dir "${CMAKE_INSTALL_LIBDIR}/cmake/cugeo_raster")
configure_package_config_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/cugeo_raster-config.cmake.in"
  "${CMAKE_CURRENT_BINARY_DIR}/cugeo_raster-config.cmake"
  INSTALL_DESTINATION "${_cugeo_raster_package_dir}"
)
configure_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/cugeo_raster-targets.cmake.in"
  "${CMAKE_CURRENT_BINARY_DIR}/cugeo_raster-targets.cmake"
  @ONLY
)
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/cugeo_raster-config-version.cmake"
  VERSION "${PROJECT_VERSION}"
  COMPATIBILITY SameMajorVersion
)
install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/cugeo_raster-config.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/cugeo_raster-config-version.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/cugeo_raster-targets.cmake"
  DESTINATION "${_cugeo_raster_package_dir}"
)
