# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.24)

file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" CUGEO_PROJ_PROJECT_VERSION
  LIMIT_COUNT 1)
project(cugeo-proj-native-package VERSION "${CUGEO_PROJ_PROJECT_VERSION}" LANGUAGES NONE)

include(CMakePackageConfigHelpers)
if(NOT DEFINED CMAKE_INSTALL_LIBDIR)
  set(CMAKE_INSTALL_LIBDIR "lib" CACHE PATH "Object code libraries")
endif()
include(GNUInstallDirs)

set(CUGEO_PROJ_LIBRARY_FILE "" CACHE FILEPATH
  "Absolute path to a Cargo-built libcugeo_proj shared library")
if(NOT IS_ABSOLUTE "${CUGEO_PROJ_LIBRARY_FILE}" OR
   NOT EXISTS "${CUGEO_PROJ_LIBRARY_FILE}")
  message(FATAL_ERROR
    "CUGEO_PROJ_LIBRARY_FILE must name an existing absolute Cargo-built shared library")
endif()

get_filename_component(CUGEO_PROJ_INSTALL_LIBRARY_NAME
  "${CUGEO_PROJ_LIBRARY_FILE}" NAME)

install(FILES "${CUGEO_PROJ_LIBRARY_FILE}"
  DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/include/"
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  FILES_MATCHING PATTERN "*.h" PATTERN "*.hpp" PATTERN "*.cuh")

set(_cugeo_proj_package_dir "${CMAKE_INSTALL_LIBDIR}/cmake/cugeo_proj")
configure_package_config_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/cugeo_proj-config.cmake.in"
  "${CMAKE_CURRENT_BINARY_DIR}/cugeo_proj-config.cmake"
  INSTALL_DESTINATION "${_cugeo_proj_package_dir}"
)
configure_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/cugeo_proj-targets.cmake.in"
  "${CMAKE_CURRENT_BINARY_DIR}/cugeo_proj-targets.cmake"
  @ONLY
)
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/cugeo_proj-config-version.cmake"
  VERSION "${PROJECT_VERSION}"
  COMPATIBILITY SameMajorVersion
)
install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/cugeo_proj-config.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/cugeo_proj-config-version.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/cugeo_proj-targets.cmake"
  DESTINATION "${_cugeo_proj_package_dir}"
)
