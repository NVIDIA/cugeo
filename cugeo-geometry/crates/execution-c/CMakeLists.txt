# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Builds the cugeo-geometry-execution-c static library with Cargo for an embedding
# CMake project (add_subdirectory) and exposes it as cugeo::geometry_execution_c,
# which links cugeo::geometry_execution_c_headers (cmake/headers.cmake) and the
# native libraries rustc reports for the archive (--print native-static-libs).
# Release, RelWithDebInfo and MinSizeRel build Cargo's release profile; other
# configurations build its dev profile. Cargo runs on every build: the build
# scripts' rerun-if-changed lines, not CMake, track the generated mirrors'
# inputs, so Cargo decides what is stale. Requires on PATH cargo and the build
# prerequisites in README.md (uv, Python 3.12 or newer, libclang, CMake); reads
# Cargo.lock with --locked.
include("${CMAKE_CURRENT_LIST_DIR}/cmake/headers.cmake")
get_filename_component(CUGEO_GEOMETRY_EXECUTION_C_REPO "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
find_program(CARGO cargo REQUIRED)
set(CUGEO_GEOMETRY_EXECUTION_C_CARGO_JOBS "" CACHE STRING
  "Parallel jobs for the cugeo-geometry-execution-c cargo build; empty uses cargo's default")
set(CUGEO_GEOMETRY_EXECUTION_C_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/cargo")
set(CUGEO_GEOMETRY_EXECUTION_C_ARCHIVE "libcugeo_geometry_execution_c.a")
set(optimized "$<CONFIG:Release,RelWithDebInfo,MinSizeRel>")
set(CUGEO_GEOMETRY_EXECUTION_C_LIBRARY
  "${CUGEO_GEOMETRY_EXECUTION_C_TARGET_DIR}/$<IF:${optimized},release,debug>/${CUGEO_GEOMETRY_EXECUTION_C_ARCHIVE}")
set(jobs)
if(CUGEO_GEOMETRY_EXECUTION_C_CARGO_JOBS)
  set(jobs --jobs "${CUGEO_GEOMETRY_EXECUTION_C_CARGO_JOBS}")
endif()
add_custom_target(cugeo_geometry_execution_c_cargo
  COMMAND ${CARGO} build --locked "$<IF:${optimized},--release,--profile=dev>" ${jobs}
    --manifest-path "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml" --target-dir "${CUGEO_GEOMETRY_EXECUTION_C_TARGET_DIR}"
  BYPRODUCTS "${CUGEO_GEOMETRY_EXECUTION_C_LIBRARY}"
  WORKING_DIRECTORY "${CUGEO_GEOMETRY_EXECUTION_C_REPO}" VERBATIM)
add_library(cugeo_geometry_execution_c STATIC IMPORTED GLOBAL)
# Configurations without their own location (Debug, none, custom) use the dev
# profile's archive, matching the profile the cargo target builds for them.
set_target_properties(cugeo_geometry_execution_c PROPERTIES
  IMPORTED_LOCATION "${CUGEO_GEOMETRY_EXECUTION_C_TARGET_DIR}/debug/${CUGEO_GEOMETRY_EXECUTION_C_ARCHIVE}"
  IMPORTED_LOCATION_RELEASE "${CUGEO_GEOMETRY_EXECUTION_C_TARGET_DIR}/release/${CUGEO_GEOMETRY_EXECUTION_C_ARCHIVE}"
  IMPORTED_LOCATION_RELWITHDEBINFO "${CUGEO_GEOMETRY_EXECUTION_C_TARGET_DIR}/release/${CUGEO_GEOMETRY_EXECUTION_C_ARCHIVE}"
  IMPORTED_LOCATION_MINSIZEREL "${CUGEO_GEOMETRY_EXECUTION_C_TARGET_DIR}/release/${CUGEO_GEOMETRY_EXECUTION_C_ARCHIVE}"
  INTERFACE_LINK_LIBRARIES "cugeo::geometry_execution_c_headers;gcc_s;util;rt;pthread;m;dl")
add_dependencies(cugeo_geometry_execution_c cugeo_geometry_execution_c_cargo)
add_library(cugeo::geometry_execution_c ALIAS cugeo_geometry_execution_c)
