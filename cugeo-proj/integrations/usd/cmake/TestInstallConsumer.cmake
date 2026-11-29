# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(NOT DEFINED ADAPTER_BUILD_DIR OR NOT DEFINED CONSUMER_SOURCE_DIR OR
   NOT DEFINED CORE_PREFIX OR NOT DEFINED CORE_RUNTIME_DIR OR
   NOT DEFINED TEST_ROOT OR NOT DEFINED USDEX_DEPS_ROOT OR
   NOT DEFINED USDEX_RUNTIME_ROOT OR NOT DEFINED SOURCE_ROOT OR
   NOT DEFINED TILE_A OR NOT DEFINED TILE_B OR NOT DEFINED USDCHECKER OR
   NOT DEFINED USDCHECKER_SCRIPT)
  message(FATAL_ERROR "install-consumer test is missing a required path")
endif()

file(REMOVE_RECURSE "${TEST_ROOT}")
file(MAKE_DIRECTORY "${TEST_ROOT}")
set(_install "${TEST_ROOT}/install")
set(_build "${TEST_ROOT}/build")
set(_asset "${TEST_ROOT}/external-consumer-root.usdc")

execute_process(
  COMMAND "${CMAKE_COMMAND}" --install "${ADAPTER_BUILD_DIR}" --prefix "${_install}"
  RESULT_VARIABLE _install_result
  OUTPUT_VARIABLE _install_output
  ERROR_VARIABLE _install_error
)
if(NOT _install_result EQUAL 0)
  message(FATAL_ERROR "cugeo-proj-usd install failed:\n${_install_output}\n${_install_error}")
endif()

foreach(_required_install IN ITEMS
    "${_install}/include/cugeo_proj_usd/curve_tile_exporter.h"
    "${_install}/include/cugeo_proj_usd/existing_asset_policy.h"
    "${_install}/include/cugeo_proj_usd/ellipsoid_patch_exporter.h"
    "${_install}/include/cugeo_proj_usd/feature_metadata.h"
    "${_install}/include/cugeo_proj_usd/mesh_tile_exporter.h"
    "${_install}/include/cugeo_proj_usd/overlay_presentation.h"
    "${_install}/include/cugeo_proj_usd/point_asset_assembler.h"
    "${_install}/include/cugeo_proj_usd/point_instancer_tile_exporter.h"
    "${_install}/include/cugeo_proj_usd/point_tile_exporter.h"
    "${_install}/include/cugeo_proj_usd/point_tile_pipeline.h"
    "${_install}/include/cugeo_proj_usd/publication_durability.h"
    "${_install}/lib/libcugeo_proj_usd.a"
    "${_install}/lib/cmake/cugeo-proj-usd/cugeo-proj-usd-config.cmake"
    "${_install}/lib/cmake/cugeo-proj-usd/cugeo-proj-usd-config-version.cmake"
    "${_install}/lib/cmake/cugeo-proj-usd/cugeo-proj-usd-targets.cmake"
    "${_install}/share/cugeo-proj-usd/adapter-cuda-manifest.json"
    "${_install}/share/cugeo-proj-usd/adapter-cuda-manifest-schema.json"
    "${_install}/share/cugeo-proj-usd/benchmark-schema.json"
    "${_install}/share/cugeo-proj-usd/point-strategy-benchmark-schema.json"
    "${_install}/share/cugeo-proj-usd/curve-metadata-schema.json"
    "${_install}/share/cugeo-proj-usd/dependency-lock.json"
    "${_install}/share/cugeo-proj-usd/ellipsoid-patch-metadata-schema.json"
    "${_install}/share/cugeo-proj-usd/metadata-schema.json"
    "${_install}/share/cugeo-proj-usd/mesh-metadata-schema.json"
    "${_install}/share/cugeo-proj-usd/point-instancer-metadata-schema.json"
    "${_install}/share/cugeo-proj-usd/root-metadata-schema.json")
  if(NOT EXISTS "${_required_install}")
    message(FATAL_ERROR "cugeo-proj-usd install omitted ${_required_install}")
  endif()
endforeach()

file(GLOB_RECURSE _installed_cmake_files "${_install}/*.cmake")
foreach(_installed_cmake IN LISTS _installed_cmake_files)
  file(READ "${_installed_cmake}" _installed_cmake_contents)
  string(FIND "${_installed_cmake_contents}" "${SOURCE_ROOT}" _source_path_index)
  if(NOT _source_path_index EQUAL -1)
    message(FATAL_ERROR
      "installed CMake metadata contains the source-tree path: ${_installed_cmake}")
  endif()
endforeach()

execute_process(
  COMMAND "${CMAKE_COMMAND}"
    -S "${CONSUMER_SOURCE_DIR}"
    -B "${_build}"
    "-DCMAKE_BUILD_TYPE=Release"
    "-DCMAKE_PREFIX_PATH=${_install};${CORE_PREFIX}"
    "-DCUGEO_PROJ_USDEX_DEPS_ROOT=${USDEX_DEPS_ROOT}"
  RESULT_VARIABLE _configure_result
  OUTPUT_VARIABLE _configure_output
  ERROR_VARIABLE _configure_error
)
if(NOT _configure_result EQUAL 0)
  message(FATAL_ERROR
    "installed cugeo-proj-usd consumer configure failed:\n${_configure_output}\n${_configure_error}")
endif()

set(_mismatch_deps "${TEST_ROOT}/mismatched-deps")
file(MAKE_DIRECTORY
  "${_mismatch_deps}/usd-exchange/release/include/usdex/core")
file(CREATE_LINK
  "${USDEX_DEPS_ROOT}/usd-exchange/release/lib"
  "${_mismatch_deps}/usd-exchange/release/lib"
  SYMBOLIC)
foreach(_dependency IN ITEMS usd tbb materialx)
  file(CREATE_LINK
    "${USDEX_DEPS_ROOT}/${_dependency}"
    "${_mismatch_deps}/${_dependency}"
    SYMBOLIC)
endforeach()
set(_mismatch_version_header
  "${_mismatch_deps}/usd-exchange/release/include/usdex/core/Version.h")
file(COPY_FILE
  "${USDEX_DEPS_ROOT}/usd-exchange/release/include/usdex/core/Version.h"
  "${_mismatch_version_header}")
file(READ "${_mismatch_version_header}" _mismatch_version_contents)
string(REPLACE
  "#define USDEX_VERSION_STRING \"3.0.0\""
  "#define USDEX_VERSION_STRING \"9.9.9\""
  _mismatch_version_contents
  "${_mismatch_version_contents}")
file(WRITE "${_mismatch_version_header}" "${_mismatch_version_contents}")
execute_process(
  COMMAND "${CMAKE_COMMAND}"
    -S "${CONSUMER_SOURCE_DIR}"
    -B "${TEST_ROOT}/mismatched-build"
    "-DCMAKE_PREFIX_PATH=${_install};${CORE_PREFIX}"
    "-DCUGEO_PROJ_USDEX_DEPS_ROOT=${_mismatch_deps}"
  RESULT_VARIABLE _mismatch_result
  OUTPUT_VARIABLE _mismatch_output
  ERROR_VARIABLE _mismatch_error
)
if(_mismatch_result EQUAL 0 OR
   NOT "${_mismatch_output}\n${_mismatch_error}" MATCHES
       "requires OpenUSD Exchange SDK 3\\.0\\.0")
  message(FATAL_ERROR
    "installed package accepted a mismatched Exchange SDK:\n"
    "${_mismatch_output}\n${_mismatch_error}")
endif()

execute_process(
  COMMAND "${CMAKE_COMMAND}" --build "${_build}" --parallel
  RESULT_VARIABLE _build_result
  OUTPUT_VARIABLE _build_output
  ERROR_VARIABLE _build_error
)
if(NOT _build_result EQUAL 0)
  message(FATAL_ERROR
    "installed cugeo-proj-usd consumer build failed:\n${_build_output}\n${_build_error}")
endif()

execute_process(
  COMMAND "${CMAKE_COMMAND}" -E env
    "LD_LIBRARY_PATH=${_install}/lib:${CORE_RUNTIME_DIR}:${USDEX_RUNTIME_ROOT}/lib:/usr/local/cuda/lib64"
    "PXR_PLUGINPATH_NAME=${USDEX_RUNTIME_ROOT}/lib/usd"
    "${_build}/cugeo_proj_usd_install_consumer"
    "${_asset}"
    "${TILE_A}"
    "${TILE_B}"
  RESULT_VARIABLE _run_result
  OUTPUT_VARIABLE _run_output
  ERROR_VARIABLE _run_error
)
if(NOT _run_result EQUAL 0 OR NOT _run_output MATCHES "cugeo-proj-usd/0\\.1\\.0")
  message(FATAL_ERROR
    "installed cugeo-proj-usd consumer run failed:\n${_run_output}\n${_run_error}")
endif()

execute_process(
  COMMAND "${CMAKE_COMMAND}"
    "-DUSDCHECKER=${USDCHECKER}"
    "-DASSET=${_asset}"
    "-DUSD_LIBRARY_PATH=${USDEX_DEPS_ROOT}/usd/release/lib:${USDEX_DEPS_ROOT}/tbb/release/lib:${USDEX_DEPS_ROOT}/materialx/release/lib"
    "-DUSD_PLUGIN_PATH=${USDEX_DEPS_ROOT}/usd/release/lib/usd"
    "-DRESULT_PATH=${TEST_ROOT}/external-consumer-usdchecker.txt"
    -P "${USDCHECKER_SCRIPT}"
  RESULT_VARIABLE _checker_result
  OUTPUT_VARIABLE _checker_output
  ERROR_VARIABLE _checker_error
)
if(NOT _checker_result EQUAL 0)
  message(FATAL_ERROR
    "installed consumer asset validation failed:\n${_checker_output}\n${_checker_error}")
endif()
