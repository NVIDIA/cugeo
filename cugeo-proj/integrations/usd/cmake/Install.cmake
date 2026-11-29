# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Install and package-config ownership for cugeo-proj-usd.

install(TARGETS cugeo_proj_usd
  EXPORT cugeo-proj-usd-targets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  INCLUDES DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
)
install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/include/cugeo_proj_usd"
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
)
install(FILES
  "${CMAKE_CURRENT_SOURCE_DIR}/adapter-cuda-manifest.json"
  "${CMAKE_CURRENT_SOURCE_DIR}/adapter-cuda-manifest-schema.json"
  "${CMAKE_CURRENT_SOURCE_DIR}/dependency-lock.json"
  "${CMAKE_CURRENT_SOURCE_DIR}/benchmark-schema.json"
  "${CMAKE_CURRENT_SOURCE_DIR}/point-strategy-benchmark-schema.json"
  "${CMAKE_CURRENT_SOURCE_DIR}/curve-metadata-schema.json"
  "${CMAKE_CURRENT_SOURCE_DIR}/ellipsoid-patch-metadata-schema.json"
  "${CMAKE_CURRENT_SOURCE_DIR}/metadata-schema.json"
  "${CMAKE_CURRENT_SOURCE_DIR}/mesh-metadata-schema.json"
  "${CMAKE_CURRENT_SOURCE_DIR}/point-instancer-metadata-schema.json"
  "${CMAKE_CURRENT_SOURCE_DIR}/root-metadata-schema.json"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/cugeo-proj-usd"
)
configure_package_config_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/cugeo-proj-usd-config.cmake.in"
  "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-config.cmake"
  INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/cugeo-proj-usd"
)
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-config-version.cmake"
  VERSION "${PROJECT_VERSION}"
  COMPATIBILITY SameMajorVersion
)
install(EXPORT cugeo-proj-usd-targets
  FILE cugeo-proj-usd-targets.cmake
  NAMESPACE cugeo::
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/cugeo-proj-usd"
)
install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-config.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-config-version.cmake"
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/cugeo-proj-usd"
)
