# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.28)
if(NOT CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY AND CMAKE_VERSION VERSION_LESS 4.0)
  message(FATAL_ERROR
    "cugeo-geometry-cudf needs CMake 4.0 or newer to load libcudf and RMM, whose package "
    "configs require 4.0; this is CMake ${CMAKE_VERSION}. "
    "-DCUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY=ON loads neither and needs 3.28.")
endif()
project(cugeo_geometry_cudf VERSION 0.1.0 LANGUAGES C CXX)

include(CMakePackageConfigHelpers)
include(GNUInstallDirs)
include(cmake/IdentityInputs.cmake)
include(cmake/SourceClosureIdentity.cmake)
include(cmake/SemanticIdentities.cmake)
get_filename_component(_cugeo_geometry_cudf_contract_helper
  "${CMAKE_CURRENT_SOURCE_DIR}/../cuda/cmake/ContractDigest.cmake" REALPATH)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${_cugeo_geometry_cudf_contract_helper}" "${CMAKE_CURRENT_SOURCE_DIR}/include/cugeo/geometry/cudf/api.h")
execute_process(COMMAND "${CMAKE_COMMAND}"
  "-DSOURCE_ROOT=${CMAKE_CURRENT_SOURCE_DIR}" -DCONTRACT=cugeo-geometry-cudf
  "-DOUTPUT_HEADER=${CMAKE_CURRENT_BINARY_DIR}/include/cugeo/geometry/cudf/contract_digest.h"
  -P "${_cugeo_geometry_cudf_contract_helper}"
  RESULT_VARIABLE _cugeo_geometry_cudf_contract_status ERROR_VARIABLE _cugeo_geometry_cudf_contract_output)
if(NOT _cugeo_geometry_cudf_contract_status EQUAL 0)
  message(FATAL_ERROR "CUGEO_GEOMETRY_CUDF contract generation failed: ${_cugeo_geometry_cudf_contract_output}")
endif()


option(CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY
       "Build a non-operational package for descriptor and install validation" OFF)
option(CUGEO_GEOMETRY_CUDF_BUILD_PROBES "Build the historical Phase 0 feasibility probes" OFF)
option(CUGEO_GEOMETRY_CUDF_BUILD_TESTS "Build package tests" OFF)
# The descriptor-validation build executes no program, so its default is OFF.
if(CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY)
  set(_cugeo_geometry_cudf_with_cugeo_proj_default OFF)
else()
  set(_cugeo_geometry_cudf_with_cugeo_proj_default ON)
endif()
option(CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ
       "Execute ST_Transform through the installed cugeo::proj package; without it a program \
with a TRANSFORM call is not executable" ${_cugeo_geometry_cudf_with_cugeo_proj_default})
message(STATUS "CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ: ${CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ}")
if(CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ AND CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY)
  message(FATAL_ERROR "CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ needs the native build; "
    "the descriptor-validation build executes no program")
endif()
set(CUGEO_GEOMETRY_METADATA_BUILD_TESTS ${CUGEO_GEOMETRY_CUDF_BUILD_TESTS} CACHE BOOL "Shared metadata checks" FORCE)
if(NOT TARGET cugeo::geometry_metadata)
  add_subdirectory("${_CUGEO_GEOMETRY_CUDF_SHARED_METADATA_ROOT}" metadata)
endif()
# cudf-interop: the header-only failure classes and SDK lifecycle owners in
# every build, and its compiled library once the native dependencies are
# found (below).
add_library(cugeo_geometry_cudf_interop_headers INTERFACE)
target_include_directories(cugeo_geometry_cudf_interop_headers INTERFACE
  "${_CUGEO_GEOMETRY_CUDF_SHARED_INTEROP_ROOT}/include")
# The status mappers (status_classes.hpp, included from src/), cudf-interop's
# failure classes for builds that do not add cudf-interop, the LP64 pins of
# api.h and its enumerations' declared values (cugeo_geometry_cudf_enumerations.hpp),
# generated from the C headers and the status-class tables by
# tools/abi_mirrors.py, which writes the depfile.
find_package(Python3 3.12 COMPONENTS Interpreter REQUIRED)
set(CUGEO_GEOMETRY_CUDF_GENERATED_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(_cugeo_geometry_cudf_generated status_classes.hpp cugeo/geometry/cudf_interop/contracts/status_classes.hpp
  cugeo_geometry_cudf_layout_pins.c cugeo_geometry_cudf_enumerations.hpp)
list(TRANSFORM _cugeo_geometry_cudf_generated PREPEND "${CUGEO_GEOMETRY_CUDF_GENERATED_DIR}/"
  OUTPUT_VARIABLE _cugeo_geometry_cudf_generated_paths)
add_custom_command(OUTPUT ${_cugeo_geometry_cudf_generated_paths}
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../../tools/abi_mirrors.py"
    "${CUGEO_GEOMETRY_CUDF_GENERATED_DIR}" ${_cugeo_geometry_cudf_generated}
    --depfile "${CUGEO_GEOMETRY_CUDF_GENERATED_DIR}/abi_mirrors.d"
  DEPFILE "${CUGEO_GEOMETRY_CUDF_GENERATED_DIR}/abi_mirrors.d"
  COMMENT "Generating cugeo-geometry-cudf's status mappers and ABI pins" VERBATIM)
add_custom_target(cugeo_geometry_cudf_generated DEPENDS ${_cugeo_geometry_cudf_generated_paths})
add_dependencies(cugeo_geometry_cudf_interop_headers cugeo_geometry_cudf_generated)
target_include_directories(cugeo_geometry_cudf_interop_headers INTERFACE "${CUGEO_GEOMETRY_CUDF_GENERATED_DIR}")
option(CUGEO_GEOMETRY_CUDF_STOCK_CUDF
       "Require stock libcudf, whose temporaries may use the RMM current device resource; \
stock mode is also selected when the manifest lacks the explicit-resource libcudf patches" OFF)
set(CUGEO_GEOMETRY_CUDF_PHASE0_CANDIDATE_MANIFEST "" CACHE FILEPATH
    "Dependency manifest whose declared files and hashes must match the selected build")
set(CUGEO_GEOMETRY_CUDF_LIVE_PARQUET_SOURCE "" CACHE PATH
    "Optional Parquet file or directory for the native projected-read test")
set(CUGEO_GEOMETRY_CUDA_PREFIX "" CACHE PATH
    "Installed cugeo-geometry-cuda 0.1.x SDK; defaults to the manifest's SDK root")
# The adjacent mutable cuDF checkout sits beside the main checkout. A linked
# git worktree may live elsewhere (for example <checkout>/.worktrees/<lane>),
# so when the path relative to this source tree is absent, resolve it beside
# the directory that owns the shared git metadata instead.
get_filename_component(_CUGEO_GEOMETRY_CUDF_FORBIDDEN_CUDF_ROOT
  "${CMAKE_CURRENT_SOURCE_DIR}/../../../../cudf" REALPATH)
if(NOT EXISTS "${_CUGEO_GEOMETRY_CUDF_FORBIDDEN_CUDF_ROOT}")
  find_package(Git QUIET)
  if(GIT_FOUND)
    execute_process(
      COMMAND "${GIT_EXECUTABLE}" rev-parse --path-format=absolute --git-common-dir
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
      RESULT_VARIABLE _cugeo_geometry_cudf_git_status
      OUTPUT_VARIABLE _cugeo_geometry_cudf_git_common_dir
      OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(_cugeo_geometry_cudf_git_status EQUAL 0 AND _cugeo_geometry_cudf_git_common_dir)
      get_filename_component(_cugeo_geometry_cudf_main_checkout "${_cugeo_geometry_cudf_git_common_dir}" DIRECTORY)
      get_filename_component(_cugeo_geometry_cudf_common_cudf_root
        "${_cugeo_geometry_cudf_main_checkout}/../cudf" REALPATH)
      if(EXISTS "${_cugeo_geometry_cudf_common_cudf_root}")
        set(_CUGEO_GEOMETRY_CUDF_FORBIDDEN_CUDF_ROOT "${_cugeo_geometry_cudf_common_cudf_root}")
      endif()
    endif()
  endif()
endif()
set(CUGEO_GEOMETRY_CUDF_PATCH_CONTRACT_SOURCE_DIR "${_CUGEO_GEOMETRY_CUDF_FORBIDDEN_CUDF_ROOT}" CACHE PATH
    "cuDF git checkout the 26.12 contract tests read the pinned commit from; never used as native build headers")
# The contract tests read cuDF at the commit the 26.12 patch series is based on,
# through git, so the checkout's HEAD and work tree do not change their result.
set(_CUGEO_GEOMETRY_CUDF_CUDF_PATCH_MANIFEST "${CMAKE_CURRENT_SOURCE_DIR}/../velox/patches/manifest.json")
_cugeo_geometry_cudf_track_identity_file("${_CUGEO_GEOMETRY_CUDF_CUDF_PATCH_MANIFEST}")
file(READ "${_CUGEO_GEOMETRY_CUDF_CUDF_PATCH_MANIFEST}" _cugeo_geometry_cudf_cudf_patch_manifest)
string(JSON CUGEO_GEOMETRY_CUDF_PATCH_CONTRACT_COMMIT GET "${_cugeo_geometry_cudf_cudf_patch_manifest}" cudf commit)
set(CUGEO_GEOMETRY_CUDF_NATIVE_DEPENDENCY_VERIFIER
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/VerifyNativeDependencies.cmake")
_cugeo_geometry_cudf_track_identity_file("${CUGEO_GEOMETRY_CUDF_NATIVE_DEPENDENCY_VERIFIER}")
file(SHA256 "${CUGEO_GEOMETRY_CUDF_NATIVE_DEPENDENCY_VERIFIER}"
     CUGEO_GEOMETRY_CUDF_NATIVE_DEPENDENCY_VERIFIER_SHA256)
set(CUGEO_GEOMETRY_CUDF_SOURCE_INVENTORY_VERIFIER
    "${CMAKE_CURRENT_SOURCE_DIR}/../../tools/native/source_inventory.py")
_cugeo_geometry_cudf_track_identity_file("${CUGEO_GEOMETRY_CUDF_SOURCE_INVENTORY_VERIFIER}")
file(SHA256 "${CUGEO_GEOMETRY_CUDF_SOURCE_INVENTORY_VERIFIER}"
     CUGEO_GEOMETRY_CUDF_SOURCE_INVENTORY_VERIFIER_SHA256)
file(SHA256 "${CUGEO_GEOMETRY_CUDF_VELOX_VALIDATOR}" CUGEO_GEOMETRY_CUDF_VELOX_VALIDATOR_SHA256)
set(CUGEO_GEOMETRY_CUDF_PATCH_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/patches")
set(CUGEO_GEOMETRY_CUDF_VELOX_PATCH_MANIFEST "${_CUGEO_GEOMETRY_CUDF_CUDF_PATCH_MANIFEST}" CACHE FILEPATH
    "Ordered Velox cuDF patch authority for a prepared candidate")

# The sources call the libcudf and RMM 26.10 API. libcudf 26.10.00 sizes a
# cudf::hash_join table in power-of-two slot counts and adds an
# 8-byte-per-build-row temporary: for a 60,000,000-row build (an SF10 trip
# self-join on t_custkey) 2,330,612,736 bytes are live during construction,
# against 960,000,256 in 26.10.02, which can push an EQUI_JOIN past a
# device-memory limit 26.10.02 fits.
set(CUGEO_GEOMETRY_CUDF_LIBCUDF_VERSION_MIN "26.10.02")
set(CUGEO_GEOMETRY_CUDF_LIBCUDF_VERSION_MAX_EXCLUSIVE "27.0.0")
set(CUGEO_GEOMETRY_CUDF_RMM_VERSION_MIN "26.10.0")
set(CUGEO_GEOMETRY_CUDF_RMM_VERSION_MAX_EXCLUSIVE "27.0.0")
set(CUGEO_GEOMETRY_CUDF_CCCL_VERSION_MIN "3.3.0")
set(CUGEO_GEOMETRY_CUDF_CCCL_VERSION_MAX_EXCLUSIVE "4.0.0")
set(CUGEO_GEOMETRY_CUDF_CUDA_VERSION_MIN "13.0")
set(CUGEO_GEOMETRY_CUDF_CUDA_VERSION_MAX_EXCLUSIVE "14.0")
set(CUGEO_GEOMETRY_CUDF_CUGEO_GEOMETRY_CUDA_VERSION_MIN "0.1.0")
set(CUGEO_GEOMETRY_CUDF_CUGEO_GEOMETRY_CUDA_VERSION_MAX_EXCLUSIVE "0.2.0")
# The installed SDK's header capabilities this library compiles against
# (find_package COMPONENTS; backends/cuda/cmake/InstalledInterface.cmake).
set(CUGEO_GEOMETRY_CUDF_CUGEO_GEOMETRY_CUDA_CAPABILITIES ewkb_effective_srids contract_digest filegdb_decode filegdb_admit_rejected wkb_decode_dimensions wkb_hex_input wkb_row_states
    wkb_declared_family wkb_explicit_srid wkb_admit_rejected
    geoarrow_declared_type geoarrow_stream_ordered geometry_export_wkt index_retained_host_bytes geometry_storage_evidence
    region_pairs_device selected_region_pairs geometry_gather_region_layout geometry_gather_point_layout geometry_relabel_device geometry_to_geography_device geometry_source_label device_free_memory
    host_memory geometry_wkb_storage geometry_constructors_device geometry_gather_wkb_mixed make_valid_device
    geometry_derive_unary_union geometry_perimeter geometry_box_measure ring_classification collection_extract_stream_ordered geometry_union_groups geometry_collect_groups geometry_make_line
    geometry_derive_intersects_operand point_geography_distance
    per_pair_geography_distance geometry_derive_convex_hull geometry_derive_boundary
    point_pair_metric_sphere)
# The package tests also use the SDK's shared test support, a package
# component that is no header capability.
set(CUGEO_GEOMETRY_CUDF_CUGEO_GEOMETRY_CUDA_TEST_COMPONENTS "")
if(CUGEO_GEOMETRY_CUDF_BUILD_TESTS)
  set(CUGEO_GEOMETRY_CUDF_CUGEO_GEOMETRY_CUDA_TEST_COMPONENTS test_support)
endif()
set(CUGEO_GEOMETRY_CUDF_AUTHORIZED_ARROW_BOOL_PATCH_SHA256S
    "84bbf39ecfec5850a4d1413668a0787c8e93d4552d876dc9dd80692249a000c9")
set(CUGEO_GEOMETRY_CUDF_ARROW_BOOL_PATCH_AUTHORIZED 0)
# A libcudf carrying every one of these patches allocates the temporaries of
# each libcudf call cugeo-geometry-cudf makes on the resources passed to that call.
set(CUGEO_GEOMETRY_CUDF_STRICT_ROUTING_PATCH_IDS
    arrow_bool_explicit_temporary_resource
    cudf_26_12_streaming_explicit_resources
    cudf_26_12_streaming_gather_explicit_temporary
    cudf_26_12_concatenate_explicit_resources
    q5_partition_sort_resources_and_bounded_join
    cudf_26_12_row_preprocessing_explicit_resources)
set(CUGEO_GEOMETRY_CUDF_STRICT_TEMPORARY_ROUTING 0)

if(CMAKE_CONFIGURATION_TYPES)
  message(FATAL_ERROR
    "cugeo-geometry-cudf v0.1 requires a single-config generator so one installed artifact "
    "has one unambiguous build identity")
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build configuration" FORCE)
endif()

if(CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY)
  set(CUGEO_GEOMETRY_CUDF_BUILD_MODE "descriptor-validation")
  set(CUGEO_GEOMETRY_CUDF_OPERATIONAL_BACKEND 0)
  set(CUGEO_GEOMETRY_CUDF_OPERATIONAL_BACKEND_JSON false)
  if(CUGEO_GEOMETRY_CUDF_BUILD_PROBES)
    message(FATAL_ERROR
      "CUGEO_GEOMETRY_CUDF_BUILD_PROBES requires the exact native dependency closure; "
      "descriptor validation mode is deliberately non-operational")
  endif()
  set(CUGEO_GEOMETRY_CUDF_DEPENDENCY_IDENTITY_SHA256 "unavailable-descriptor-validation")
  set(CUGEO_GEOMETRY_CUDF_RESOLVED_LIBCUDF_VERSION "unavailable")
  set(CUGEO_GEOMETRY_CUDF_RESOLVED_RMM_VERSION "unavailable")
  set(CUGEO_GEOMETRY_CUDF_RESOLVED_CCCL_VERSION "unavailable")
  set(CUGEO_GEOMETRY_CUDF_RESOLVED_CUDA_VERSION "unavailable")
  set(CUGEO_GEOMETRY_CUDF_RESOLVED_CUGEO_GEOMETRY_CUDA_VERSION "unavailable")
  set(CUGEO_GEOMETRY_CUDF_CCCL_PROVENANCE_JSON "null")
  set(CUGEO_GEOMETRY_CUDF_CUDA_PROVENANCE_JSON "null")
else()
  set(CUGEO_GEOMETRY_CUDF_BUILD_MODE "native-context")
  set(CUGEO_GEOMETRY_CUDF_OPERATIONAL_BACKEND 1)
  set(CUGEO_GEOMETRY_CUDF_OPERATIONAL_BACKEND_JSON true)
  if(NOT CMAKE_BUILD_TYPE STREQUAL "Release")
    message(FATAL_ERROR
      "The retained Phase-0 native dependency closure contains Release artifacts only; "
      "native cugeo-geometry-cudf builds must use CMAKE_BUILD_TYPE=Release")
  endif()
  include(cmake/NativeCandidate.cmake)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  enable_language(CUDA)
  include("${CMAKE_CURRENT_SOURCE_DIR}/../cuda/cmake/CudaArchitectures.cmake")
  cugeo_geometry_cuda_default_architectures(CUGEO_GEOMETRY_CUDF_CUDA_ARCHITECTURES)
  include(cmake/VerifyNativeDependencies.cmake)
  cugeo_geometry_cudf_verify_native_dependencies()
  find_package(kvikio CONFIG REQUIRED)
  # Before the build identity, which records the package it resolves.
  if(CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ)
    find_package(cugeo_proj CONFIG)
    if(NOT cugeo_proj_FOUND)
      message(FATAL_ERROR "CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ is ON and no installed cugeo_proj package "
        "was found: set cugeo_proj_DIR to <prefix>/lib/cmake/cugeo_proj (tools/build_native.sh "
        "builds and selects one), or configure -DCUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ=OFF")
    endif()
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
      # A GNU ld without a native search path, such as the conda toolchain's,
      # reads neither a dependency's DT_RUNPATH nor the system directories, so
      # every link against libcugeo_proj.so names the directories in which the
      # dynamic loader finds its dependencies (PROJ, libtiff). Its run path
      # names no CUDA runtime, so the loader searches the configured
      # runtime's directory first, as the image's run path does, and neither
      # the loader cache nor an empty loader path chooses libcudart.
      get_target_property(_cugeo_proj_library cugeo::proj IMPORTED_LOCATION)
      get_target_property(_cudart CUDA::cudart IMPORTED_LOCATION)
      get_filename_component(_ldd_path "${_cudart}" DIRECTORY)
      if(NOT "$ENV{LD_LIBRARY_PATH}" STREQUAL "")
        string(APPEND _ldd_path ":$ENV{LD_LIBRARY_PATH}")
      endif()
      execute_process(COMMAND "${CMAKE_COMMAND}" -E env "LD_LIBRARY_PATH=${_ldd_path}"
        ldd "${_cugeo_proj_library}" RESULT_VARIABLE _ldd_status
        OUTPUT_VARIABLE _ldd ERROR_VARIABLE _ldd_error)
      if(NOT _ldd_status EQUAL 0 OR _ldd MATCHES "=> not found")
        message(FATAL_ERROR "the dynamic loader does not resolve every dependency of "
          "${_cugeo_proj_library}:\n${_ldd}${_ldd_error}")
      endif()
      string(REGEX MATCHALL "=> /[^\n]*/[^/\n]+ \\(0x" _ldd_resolved "${_ldd}")
      set(_cugeo_proj_dependency_dirs)
      foreach(_ldd_entry IN LISTS _ldd_resolved)
        string(REGEX REPLACE "^=> (.*)/[^/]+ \\(0x$" "\\1" _ldd_entry "${_ldd_entry}")
        file(REAL_PATH "${_ldd_entry}" _ldd_entry)
        list(APPEND _cugeo_proj_dependency_dirs "${_ldd_entry}")
      endforeach()
      list(REMOVE_DUPLICATES _cugeo_proj_dependency_dirs)
      list(JOIN _cugeo_proj_dependency_dirs ":" _cugeo_proj_dependency_path)
      set_property(TARGET cugeo::proj APPEND PROPERTY INTERFACE_LINK_OPTIONS
        "LINKER:-rpath-link,${_cugeo_proj_dependency_path}")
    endif()
  endif()
endif()

add_compile_definitions(
  CUGEO_GEOMETRY_CUDF_STRICT_TEMPORARY_ROUTING=${CUGEO_GEOMETRY_CUDF_STRICT_TEMPORARY_ROUTING})

file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/include/cugeo/geometry/cudf/api.h"
     CUGEO_GEOMETRY_CUDF_API_HEADER_SHA256)
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/include/cugeo/geometry/cudf/arrow_c_abi.h"
     CUGEO_GEOMETRY_CUDF_ARROW_HEADER_SHA256)
# Inside the source closure, so source.tree_sha256 covers it.
set(CUGEO_GEOMETRY_CUDF_SDK_IDENTITY_GENERATOR
    "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_sdk_identity.py")
set(CUGEO_GEOMETRY_CUDF_SPATIAL_CAPABILITIES_SHA256 "unavailable")
if(NOT CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY)
  set(CUGEO_GEOMETRY_CUDF_SPATIAL_CAPABILITIES
      "${_phase0_spatial_root}/share/cugeo-geometry-cuda/contracts/capabilities.json")
  if(NOT EXISTS "${CUGEO_GEOMETRY_CUDF_SPATIAL_CAPABILITIES}" OR
     IS_DIRECTORY "${CUGEO_GEOMETRY_CUDF_SPATIAL_CAPABILITIES}")
    message(FATAL_ERROR
      "installed CugeoGeometryCuda capability contract is missing: ${CUGEO_GEOMETRY_CUDF_SPATIAL_CAPABILITIES}")
  endif()
  file(SHA256 "${CUGEO_GEOMETRY_CUDF_SPATIAL_CAPABILITIES}"
       CUGEO_GEOMETRY_CUDF_SPATIAL_CAPABILITIES_SHA256)
  _cugeo_geometry_cudf_track_identity_file("${CUGEO_GEOMETRY_CUDF_SPATIAL_CAPABILITIES}")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
               "${CUGEO_GEOMETRY_CUDF_SPATIAL_CAPABILITIES}")
endif()
set(CUGEO_GEOMETRY_CUDF_NANOARROW_ARCHIVE_SHA256 "unavailable")
if(NOT CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY)
  include(cmake/SourceArchives.cmake)
  cugeo_geometry_cudf_add_nanoarrow_ipc(cugeo_geometry_cudf_nanoarrow_ipc
                                 CUGEO_GEOMETRY_CUDF_NANOARROW_ARCHIVE_SHA256)
endif()
include(cmake/ToolchainFingerprint.cmake)
set(CUGEO_GEOMETRY_CUDF_ID_GEOGRAPHY_CRS_RUNTIME 0)
set(CUGEO_GEOMETRY_CUDF_ID_PROJ_LIBRARY_SHA256 "unavailable")
set(CUGEO_GEOMETRY_CUDF_ID_PROJ_API_SHA256 "unavailable")
if(CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ)
  set(CUGEO_GEOMETRY_CUDF_ID_GEOGRAPHY_CRS_RUNTIME 1)
  get_target_property(_cugeo_geometry_cudf_proj_library cugeo::proj IMPORTED_LOCATION)
  get_target_property(_cugeo_geometry_cudf_proj_include cugeo::proj INTERFACE_INCLUDE_DIRECTORIES)
  file(SHA256 "${_cugeo_geometry_cudf_proj_library}" CUGEO_GEOMETRY_CUDF_ID_PROJ_LIBRARY_SHA256)
  file(SHA256 "${_cugeo_geometry_cudf_proj_include}/cugeo/proj/crs.h" CUGEO_GEOMETRY_CUDF_ID_PROJ_API_SHA256)
  _cugeo_geometry_cudf_track_identity_file("${_cugeo_geometry_cudf_proj_library}")
  _cugeo_geometry_cudf_track_identity_file("${_cugeo_geometry_cudf_proj_include}/cugeo/proj/crs.h")
endif()
include(cmake/DependencyIdentity.cmake)
include(cmake/GenerateBuildIdentity.cmake)
cugeo_geometry_cudf_generate_build_identity()

set(CUGEO_GEOMETRY_CUDF_GENERATED_IDENTITY_PINS "")
if(NOT CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY)
  set(CUGEO_GEOMETRY_CUDF_INTEROP_WITH_CUGEO_PROJ ${CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ} CACHE BOOL
      "Build cugeo::geometry_cudf_interop_coordinates over the installed cugeo::proj" FORCE)
  add_subdirectory("${_CUGEO_GEOMETRY_CUDF_SHARED_INTEROP_ROOT}" cudf-interop)
  target_link_libraries(cugeo_geometry_cudf_interop_headers INTERFACE cugeo::geometry_cudf_interop)
  include(cmake/SdkIdentity.cmake)
endif()

cugeo_geometry_cudf_write_build_identity()
include(cmake/ValidateExportAllowlist.cmake)
cugeo_geometry_cudf_validate_export_allowlist(
  "${CMAKE_CURRENT_SOURCE_DIR}/include/cugeo/geometry/cudf/api.h"
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/exports.map")
cugeo_geometry_cudf_validate_export_allowlist(
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_support.h"
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/test-exports.map"
  CUGEO_GEOMETRY_CUDF_TEST_API)

# cugeo-geometry-cudf's CPU-only program admission, also compiled by
# crates/cases/build.rs: its src/stage_plan/ sources join the native
# runtime (and the stage program builder test), the others the record core.
file(STRINGS cmake/cpu-admission-sources.txt _cugeo_geometry_cudf_cpu_admission_sources REGEX "^src/")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS cmake/cpu-admission-sources.txt)
set(_cugeo_geometry_cudf_cpu_admission_stage_plan_sources ${_cugeo_geometry_cudf_cpu_admission_sources})
list(FILTER _cugeo_geometry_cudf_cpu_admission_stage_plan_sources INCLUDE REGEX "^src/stage_plan/")
set(_cugeo_geometry_cudf_cpu_admission_record_sources ${_cugeo_geometry_cudf_cpu_admission_sources})
list(FILTER _cugeo_geometry_cudf_cpu_admission_record_sources EXCLUDE REGEX "^src/stage_plan/")
set(_cugeo_geometry_cudf_record_core_sources
  ${_cugeo_geometry_cudf_cpu_admission_record_sources}
  src/arrow_schema_metadata.cpp
  src/build_identity.cpp
  src/external_owner.cpp
  src/geoarrow_result_schema.cpp
  src/geoarrow_schema.cpp
  src/parquet_source_descriptor.cpp
  src/program_digest.cpp
  src/result_records.cpp
  src/table_copy.cpp)
if(CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY)
  set(_cugeo_geometry_cudf_runtime_source src/descriptor_runtime.cpp)
else()
  set(_cugeo_geometry_cudf_runtime_source
    src/checked_gather.cpp
    src/checked_gather_native.cpp
    src/checked_gather.cu
    src/cudf_compat.cu
    src/date_trunc.cu
    src/execute_preflight.cpp
    src/result_plan.cpp
    src/execution_binding.cpp
    src/geometry_literal_materialization.cpp
    src/arrow_table_import.cpp
    src/arrow_table_import_kernels.cu
    src/geometry_occurrence_rows.cu
    src/geoarrow_ingest.cpp
    src/geoparquet_writer.cpp
    src/wkb_dimension_scan.cu
    src/exact_aggregate_arithmetic.cpp
    src/grouped_spatial_aggregate.cpp
    src/grouped_spatial_average_kernels.cu
    src/grouped_point_member_bucket.cu
    src/prepared_point_region_count_consumer.cpp
    src/literal_materialization_kernels.cu
    src/device_allocator_resource.cpp
    src/spatial_child_allocator.cpp
    src/device_memory_limit.cpp
    src/device_memory_pool.cpp
    src/device_memory_router.cpp
    src/host_allocator_resource.cpp
    src/pinned_staging_router.cpp
    src/memory_coordinator.cpp
    src/memory_coordinator_state.cpp
    src/memory_coordinator_inputs.cpp
    src/memory_coordinator_results.cpp
    src/memory_reservations.cpp
    src/memory_result_reservations.cpp
    src/native_authority.cpp
    src/native_arrow_interop.cpp
    src/native_arrow_export.cpp
    src/native_context_state.cpp
    src/pinned_host_fallback.cpp
    src/pinned_host_process.cpp
    src/native_result_state.cpp
    src/result_export.cpp
    src/result_export_kernels.cu
    src/result_geoarrow.cpp
    src/result_geoarrow_repeat.cu
    src/scalar_region_point_count.cpp
    src/spill_store.cpp
    src/streamed_input.cpp
    src/partitioned_input.cpp
    src/partition_cache.cpp
    src/streamed_key_disjointness.cu
    src/streamed_key_duplicates.cu
    src/native_table_state.cpp
    src/native_table_admission.cpp
    src/native_bound_field_resolver.cpp
    src/ordered_limit.cpp
    src/streaming_ordered_limit.cpp
    src/streaming_ordered_limit_kernels.cu
    src/parquet_column_view.cpp
    src/parquet_decimal.cpp
    src/parquet_decimal_range.cu
    src/geojson_properties.cu
    src/geojson_source.cpp
    src/block_device_facts.cpp
    src/kvikio_setup.cpp
    src/parquet_read_ahead.cpp
    src/parquet_source.cpp
    src/prepared_geometry.cpp
    src/parquet_arrow_schema.cpp
    src/parquet_geo_metadata.cpp
    src/parquet_geoarrow.cpp
    src/parquet_source_read.cpp
    src/parquet_source_complete_read.cpp
    src/parquet_timestamp_rounding.cu
    src/parquet_source_filtered_read.cpp
    src/parquet_table_access.cpp
    src/dbf_format.cpp
    src/dbf_columns.cu
    src/shapefile_source.cpp
    src/filegdb_format.cpp
    src/filegdb_catalog.cpp
    src/filegdb_columns.cu
    src/filegdb_variable.cu
    src/source_geometry_export.cpp
    src/source_columns_table.cpp
    src/source_metadata.cpp
    src/filegdb_spans.cu
    src/kml_catalog.cpp
    src/kml_columns.cu
    src/kml_structure.cu
    src/kml_source.cpp
    src/geopackage_plan.cpp
    src/geopackage_decode.cu
    src/geopackage_source.cpp
    src/osm_pbf_format.cpp
    src/osm_pbf_decode.cu
    src/osm_pbf_assemble.cu
    src/osm_pbf_output.cu
    src/osm_pbf_source.cpp
    src/filegdb_source.cpp
    src/fgb_format.cpp
    src/fgb_properties.cu
    src/flatgeobuf_source.cpp
    src/csv_source.cpp
    src/decode_rejections.cpp
    src/wkb_record_errors.cpp
    src/wkb_statistics.cpp
    src/point_metric_pages.cpp
    src/point_pair_metric.cpp
    src/point_region_knn_average_top_k.cpp
    src/point_region_knn_average_top_k_branch.cpp
    src/point_region_knn_average_top_k_drain.cpp
    src/point_region_knn_average_top_k_execute.cpp
    src/point_region_knn_average_top_k_kernels.cu
    src/point_region_knn_exact_average.cu
    src/point_region_knn_extremum.cu
    src/point_region_knn_groups.cu
    src/flat_key_groups.cu
    src/point_row_geometry.cu
    src/host_group_keys.cpp
    src/cugeo_geometry_cuda_table_adapter.cpp
    src/stage_executor.cpp
    src/result_stream.cpp
    ${_cugeo_geometry_cudf_cpu_admission_stage_plan_sources}
    src/stage_plan/stage_binding.cpp
    src/stage_plan/stage_runtime.cpp
    src/stage_plan/stage_runtime_joins.cpp
    src/stage_plan/stage_runtime_breakers.cpp
    src/stage_plan/stage_frame_ops.cpp
    src/stage_plan/stage_window.cpp
    src/stage_plan/stage_window_aggregates.cpp
    src/stage_plan/stage_window_exact.cpp
    src/stage_plan/stage_window_kernels.cu
    src/stage_plan/stage_window_range.cu
    src/stage_plan/stage_window_blocks.cu
    src/stage_plan/stage_values.cpp
    src/stage_plan/stage_values_frame.cpp
    src/stage_plan/stage_values_geometry.cpp
    src/stage_plan/stage_distance_pairs.cpp
    src/stage_plan/stage_values_scalar.cpp
    src/stage_plan/stage_geometry_functions.cpp
    src/stage_plan/stage_transform.cpp
    src/stage_plan/stage_transform_kernels.cu
    src/coordinate_transforms.cpp
    src/stage_plan/stage_geometry_rows.cpp
    src/stage_plan/stage_geometry_overlay.cpp
    src/stage_plan/stage_set_srid.cpp
    src/stage_plan/stage_geography.cu
    src/stage_plan/stage_geometry_output.cpp
    src/stage_plan/stage_extract.cu
    src/stage_plan/stage_wkb_emptiness.cpp
    src/stage_plan/stage_wkb_decode.cpp
    src/stage_plan/stage_carried_geometry.cpp
    src/stage_plan/stage_arithmetic.cpp
    src/stage_plan/stage_arithmetic.cu
    src/stage_plan/stage_segment_run.cpp
    src/stage_plan/stage_calendar.cu
    src/stage_plan/stage_kernels.cu
    src/stage_plan/stage_device_columns.cu
    src/stage_plan/stage_numeric_keys.cu
    src/stage_plan/stage_ordered_float8.cu
    src/stage_plan/stage_exact_float8.cu
    src/stage_plan/stage_exact_arithmetic.cpp
    src/stage_plan/stage_exact_arithmetic.cu
    src/stage_plan/stage_text.cpp
    src/stage_plan/stage_exact_numeric.cu
    src/stage_plan/stage_exact_sums.cu
    src/stage_plan/stage_keyless_reductions.cu
    src/stage_plan/stage_keyless_sum.cu
    src/stage_plan/stage_numeric_group_keys.cu
    src/stage_plan/stage_exact_limbs.cu
    src/stage_plan/stage_guarded_eval.cpp
    src/stage_plan/stage_row_errors.cpp
    src/stage_plan/stage_column_errors.cpp
    src/stage_plan/stage_match_errors.cpp
    src/stage_plan/stage_pair_demand.cpp
    src/stage_plan/stage_aggregate.cpp
    src/stage_plan/stage_ordered_groups.cpp
    src/stage_plan/stage_aggregate_finish.cpp
    src/stage_plan/stage_partitioned_region.cpp
    src/stage_plan/stage_region_point_count.cpp
    src/stage_plan/stage_region_reduction.cpp
    src/stage_plan/stage_join.cpp
    src/stage_plan/stage_equi_join.cpp
    src/stage_plan/stage_merge_spool.cpp
    src/stage_plan/stage_hull_vertices.cpp
    src/stage_plan/stage_member_grouping.cpp
    src/stage_plan/stage_geometry_aggregate.cpp
    src/stage_plan/stage_keyed_spool.cpp
    src/stage_plan/stage_spool_set.cpp
    src/stage_plan/stage_knn_join.cpp
    src/stage_plan/stage_knn_candidates.cpp
    src/stage_plan/stage_knn_partitions.cpp
    src/stage_plan/stage_knn_fill.cu
    src/stage_plan/stage_point_pair_metric.cpp
    src/stage_plan/stage_knn_group_bound.cpp
    src/stage_plan/stage_knn_group_bound_fast.cpp
    src/stage_plan/stage_knn_group_bound_replay.cpp
    src/stage_plan/stage_region_index.cpp
    src/stage_plan/stage_join_rows.cu
    src/stage_plan/stage_join_search.cu
    src/stage_plan/stage_join_residual.cpp
    src/stage_plan/stage_join_source.cpp
    src/stage_plan/stage_region_pair_source.cpp
    src/stage_plan/stage_region_predicates.cpp
    src/stage_plan/stage_point_join.cpp
    src/stage_plan/stage_match_state.cu
    src/stage_plan/stage_key_dictionary.cpp
    src/stage_plan/stage_key_levels.cpp
    src/stage_plan/stage_key_merge.cpp
    src/table_materialization_ops.cpp
    src/table_validity.cu
    src/text_offsets.cu
    src/timestamp_subtract_kernels.cu
    src/result_handle.cpp
    src/native_runtime.cpp)
  if(CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ)
    list(APPEND _cugeo_geometry_cudf_runtime_source src/coordinate_transforms_proj.cpp)
  else()
    list(APPEND _cugeo_geometry_cudf_runtime_source src/coordinate_transforms_unavailable.cpp)
  endif()
endif()
set(_cugeo_geometry_cudf_allocation_policy_sources
  ${_cugeo_geometry_cudf_record_core_sources}
  src/api_boundary.hpp
  src/arrow_schema_metadata.hpp
  src/checked.hpp
  src/date_trunc.hpp
  src/date_trunc_calendar.hpp
  src/date_trunc_kernels.hpp
  src/timestamp_interval.hpp
  src/context_core.hpp
  src/execute_preflight.hpp
  src/result_plan.hpp
  src/execution_binding.hpp
  src/exact_aggregate_arithmetic.hpp
  src/arrow_table_import.hpp
  src/geoarrow_schema.hpp
  src/geoarrow_ingest.hpp
  src/parquet_geoarrow.hpp
  src/grouped_spatial_aggregate.hpp
  src/grouped_spatial_average_kernels.hpp
  src/interval_average_core.hpp
  src/grouped_point_member_bucket.hpp
  src/scalar_region_point_count.hpp
  src/spill_store.hpp
  src/stage_executor.hpp
  src/streamed_input.hpp
  src/streamed_key_disjointness.hpp
  src/streamed_key_duplicates.hpp
  src/streamed_merge.hpp
  src/prepared_point_region_count_consumer.hpp
  src/zeroing_device_resource.hpp
  src/handles.hpp
  src/program_records.hpp
  src/ordered_limit.hpp
  src/streaming_ordered_limit.hpp
  src/streaming_ordered_limit_kernels.hpp
  src/point_metric_pages.hpp
  src/point_pair_metric.hpp
  src/point_region_knn_average_top_k.hpp
  src/point_region_knn_average_top_k_internal.hpp
  src/point_region_knn_average_top_k_kernels.hpp
  src/point_region_knn_exact_average.hpp
  src/flat_key_groups.hpp
  src/point_row_geometry.hpp
  src/program_execution_schema.hpp
  src/result_records.hpp
  src/process_identity.hpp
  src/provider_lifecycle.hpp
  src/ref_counted.hpp
  src/native_authority.hpp
  src/native_arrow_interop.hpp
  src/native_arrow_export.hpp
  src/native_bound_field_resolver.hpp
  src/pinned_host_fallback.hpp
  src/pinned_host_process.hpp
  src/native_result_state.hpp
  src/geojson_properties.hpp
  src/geojson_source.hpp
  src/parquet_source.hpp
  src/shapefile_source.hpp
  src/flatgeobuf_source.hpp
  src/csv_source.hpp
  src/source_geometry_decode.hpp
  src/parquet_bbox_prune.hpp
  src/parquet_column_view.hpp
  src/parquet_decimal.hpp
  src/parquet_source_descriptor.hpp
  src/literal_materialization_kernels.hpp
  src/result_export.hpp
  src/result_export_kernels.hpp
  src/result_handle.hpp
  src/result_stream.hpp
  src/runtime_bridge.hpp
  src/spatial_status.hpp
  src/table_records.hpp
  src/table_validation.hpp
  src/timestamp_subtract_kernels.hpp
  src/verified_geometry.hpp
  src/test_support.cpp
  src/test_support_host_copy_failures.cpp
  src/test_support_result_failures.cpp)
list(JOIN _cugeo_geometry_cudf_allocation_policy_sources "|"
  _cugeo_geometry_cudf_allocation_policy_sources_arg)
add_custom_target(cugeo_geometry_cudf_verify_source_identity
  COMMAND "${CMAKE_COMMAND}" -P "${CMAKE_CURRENT_BINARY_DIR}/VerifySourceClosure.cmake"
  VERBATIM)
add_library(cugeo_geometry_cudf_record_core OBJECT ${_cugeo_geometry_cudf_record_core_sources})
if(NOT CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY)
  target_sources(cugeo_geometry_cudf_record_core PRIVATE "${_cugeo_geometry_cudf_native_authority_source}")
endif()
set_target_properties(cugeo_geometry_cudf_record_core PROPERTIES POSITION_INDEPENDENT_CODE YES)
add_dependencies(cugeo_geometry_cudf_record_core cugeo_geometry_cudf_verify_source_identity cugeo_geometry_cudf_generated)
target_compile_definitions(cugeo_geometry_cudf_record_core PRIVATE CUGEO_GEOMETRY_CUDF_BUILDING_LIBRARY=1)
target_compile_options(cugeo_geometry_cudf_record_core PRIVATE
  $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-Wall;-Wextra;-Werror;-pedantic-errors>)
target_include_directories(cugeo_geometry_cudf_record_core PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
  "${CMAKE_CURRENT_BINARY_DIR}/include"
  "${CMAKE_CURRENT_BINARY_DIR}/private"
  "${CUGEO_GEOMETRY_CUDF_GENERATED_DIR}")
# Native builds append the loaded-SDK provider/profile records to
# cugeo_geometry_cudf_get_build_identity; descriptor-only builds have no SDK.
if(CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY)
  set(CUGEO_GEOMETRY_CUDF_HAS_SPATIAL_SDK_IDENTITY 0)
else()
  set(CUGEO_GEOMETRY_CUDF_HAS_SPATIAL_SDK_IDENTITY 1)
endif()
target_compile_definitions(cugeo_geometry_cudf_record_core PRIVATE
  CUGEO_GEOMETRY_CUDF_HAS_SPATIAL_SDK_IDENTITY=${CUGEO_GEOMETRY_CUDF_HAS_SPATIAL_SDK_IDENTITY})
set_target_properties(cugeo_geometry_cudf_record_core PROPERTIES
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)

add_library(cugeo_geometry_cudf_api_common OBJECT src/api_common.cpp)
set_target_properties(cugeo_geometry_cudf_api_common PROPERTIES POSITION_INDEPENDENT_CODE YES)
add_dependencies(cugeo_geometry_cudf_api_common cugeo_geometry_cudf_verify_source_identity)
target_compile_definitions(cugeo_geometry_cudf_api_common PRIVATE CUGEO_GEOMETRY_CUDF_BUILDING_LIBRARY=1)
target_compile_options(cugeo_geometry_cudf_api_common PRIVATE
  $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-Wall;-Wextra;-Werror;-pedantic-errors>)
target_include_directories(cugeo_geometry_cudf_api_common PRIVATE
  "${CMAKE_CURRENT_BINARY_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/src")
set_target_properties(cugeo_geometry_cudf_api_common PROPERTIES
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)

add_library(cugeo_geometry_cudf_runtime OBJECT ${_cugeo_geometry_cudf_runtime_source})
target_link_libraries(cugeo_geometry_cudf_runtime PRIVATE cugeo::geometry_metadata cugeo_geometry_cudf_interop_headers)
set_target_properties(cugeo_geometry_cudf_runtime PROPERTIES POSITION_INDEPENDENT_CODE YES)
add_dependencies(cugeo_geometry_cudf_runtime cugeo_geometry_cudf_verify_source_identity)
target_compile_definitions(cugeo_geometry_cudf_runtime PRIVATE CUGEO_GEOMETRY_CUDF_BUILDING_LIBRARY=1)
target_compile_definitions(cugeo_geometry_cudf_runtime PRIVATE
  CUGEO_GEOMETRY_CUDF_ARROW_BOOL_PATCH_AUTHORIZED=${CUGEO_GEOMETRY_CUDF_ARROW_BOOL_PATCH_AUTHORIZED})
target_compile_options(cugeo_geometry_cudf_runtime PRIVATE
  $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-Wall;-Wextra;-Werror;-pedantic-errors>)
target_include_directories(cugeo_geometry_cudf_runtime PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
  "${CMAKE_CURRENT_BINARY_DIR}/include"
  "${CMAKE_CURRENT_BINARY_DIR}/private")
set_target_properties(cugeo_geometry_cudf_runtime PROPERTIES
  CXX_VISIBILITY_PRESET hidden CUDA_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)
if(NOT CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY)
  set_source_files_properties(src/osm_pbf_decode.cu src/osm_pbf_assemble.cu src/osm_pbf_output.cu
    PROPERTIES COMPILE_OPTIONS "-Xptxas=-v")
  # boundary() (src/api_boundary.hpp) classifies CUDA errors here.
  target_compile_definitions(cugeo_geometry_cudf_runtime PRIVATE
    CUGEO_GEOMETRY_CUDF_BOUNDARY_CUDA_ERRORS=1 CCCL_DISABLE_WARPSPEED_SCAN)
  target_link_libraries(cugeo_geometry_cudf_runtime PRIVATE
    cudf::cudf rmm::rmm cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart kvikio::kvikio)
  # What every image of the runtime objects ($<TARGET_OBJECTS:cugeo_geometry_cudf_runtime>) links
  # beyond the runtime's own closure: the library, test executables and test modules.
  set(CUGEO_GEOMETRY_CUDF_RUNTIME_OBJECT_LINK)
  if(CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ)
    set(CUGEO_GEOMETRY_CUDF_RUNTIME_OBJECT_LINK cugeo::geometry_cudf_interop_coordinates)
    target_link_libraries(cugeo_geometry_cudf_runtime PRIVATE cugeo::geometry_cudf_interop_coordinates cugeo::proj)
    target_compile_definitions(cugeo_geometry_cudf_runtime PRIVATE CUGEO_GEOMETRY_CUDF_HAS_PROJ=1)
  endif()
  cugeo_geometry_cudf_link_nanoarrow_ipc(cugeo_geometry_cudf_runtime cugeo_geometry_cudf_nanoarrow_ipc)
  set_target_properties(cugeo_geometry_cudf_runtime PROPERTIES
    CUDA_ARCHITECTURES "${CUGEO_GEOMETRY_CUDF_CUDA_ARCHITECTURES}"
    CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES CUDA_EXTENSIONS NO)
endif()

add_library(cugeo_geometry_cudf SHARED
  $<TARGET_OBJECTS:cugeo_geometry_cudf_record_core>
  $<TARGET_OBJECTS:cugeo_geometry_cudf_api_common>
  $<TARGET_OBJECTS:cugeo_geometry_cudf_runtime>)
add_library(cugeo::geometry_cudf ALIAS cugeo_geometry_cudf)
target_link_libraries(cugeo_geometry_cudf PRIVATE cugeo::geometry_metadata cugeo_geometry_cudf_interop_headers)
target_include_directories(cugeo_geometry_cudf PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
set_target_properties(cugeo_geometry_cudf PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES
  EXPORT_NAME geometry_cudf
  OUTPUT_NAME cugeo_geometry_cudf
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED YES
  CXX_EXTENSIONS NO)
add_dependencies(cugeo_geometry_cudf cugeo_geometry_cudf_verify_source_identity)
if(NOT CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY)
  # Register kernels with the shared libcudart.so.13 that libcugeo_geometry_cuda also
  # uses. rmm::rmm's interface still adds libcudart_static.a to the link line;
  # CUDA::cudart precedes it, so no static member is pulled in.
  # tests/dso_residency_test.cpp enforces that no static runtime is embedded.
  set_target_properties(cugeo_geometry_cudf PROPERTIES
                        CUDA_ARCHITECTURES "${CUGEO_GEOMETRY_CUDF_CUDA_ARCHITECTURES}"
                        CUDA_RUNTIME_LIBRARY Shared)
  target_link_libraries(cugeo_geometry_cudf PRIVATE
    cudf::cudf rmm::rmm cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart kvikio::kvikio
    ${CMAKE_DL_LIBS})
  target_link_libraries(cugeo_geometry_cudf PRIVATE ${CUGEO_GEOMETRY_CUDF_RUNTIME_OBJECT_LINK})
  cugeo_geometry_cudf_link_nanoarrow_ipc(cugeo_geometry_cudf cugeo_geometry_cudf_nanoarrow_ipc)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # dlclose must not unmap this image: CUDA 13.1's shared runtime keeps
    # stale registrations for never-used kernels of an unloaded image. This is
    # the link-time layer of the design in backends/cuda/README.md
    # "Image residency"; the Rust loaders add RTLD_NODELETE
    # (cugeo_geometry_cuda::open_resident_image). libcudf and librmm are already
    # resident (STB_GNU_UNIQUE symbols).
    target_link_options(cugeo_geometry_cudf PRIVATE "LINKER:-z,nodelete")
  endif()
  # GNU ld must locate the private DT_NEEDED closure while linking a consumer
  # even though those libraries do not form part of cugeo-geometry-cudf's public ABI.
  # Keep the dependency targets private and expose only the frozen closure's
  # link-time lookup directories through the exported target.
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # The equality mask helper is a private patched-dependency contract. Do not
    # permit a product DSO with that (or any other) dependency symbol unresolved;
    # host-only unit stubs are linked only into their explicit test executables.
    target_link_options(cugeo_geometry_cudf PRIVATE "LINKER:-z,defs")
    file(RELATIVE_PATH _phase0_candidate_from_install
      "${CMAKE_INSTALL_PREFIX}" "${_phase0_candidate_root}")
    file(RELATIVE_PATH _phase0_runtime_from_install
      "${CMAKE_INSTALL_PREFIX}" "${_phase0_runtime_root}")
    file(RELATIVE_PATH _phase0_spatial_from_install
      "${CMAKE_INSTALL_PREFIX}" "${_phase0_spatial_root}")
    file(RELATIVE_PATH _phase0_candidate_lib_from_installed_library
      "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}"
      "${_phase0_candidate_root}/${CMAKE_INSTALL_LIBDIR}")
    file(RELATIVE_PATH _phase0_runtime_lib_from_installed_library
      "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}"
      "${_phase0_runtime_root}/${CMAKE_INSTALL_LIBDIR}")
    file(RELATIVE_PATH _phase0_spatial_lib_from_installed_library
      "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}"
      "${_phase0_spatial_root}/${CMAKE_INSTALL_LIBDIR}")
    set_property(TARGET cugeo_geometry_cudf PROPERTY INSTALL_RPATH
      "\$ORIGIN;\$ORIGIN/${_phase0_candidate_lib_from_installed_library};\$ORIGIN/${_phase0_runtime_lib_from_installed_library};\$ORIGIN/${_phase0_spatial_lib_from_installed_library}")
    if(CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ)
      get_target_property(_cugeo_proj_library cugeo::proj IMPORTED_LOCATION)
      get_filename_component(_cugeo_proj_library_dir "${_cugeo_proj_library}" DIRECTORY)
      file(RELATIVE_PATH _cugeo_proj_lib_from_installed_library
        "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}" "${_cugeo_proj_library_dir}")
      set_property(TARGET cugeo_geometry_cudf APPEND PROPERTY INSTALL_RPATH
        "\$ORIGIN/${_cugeo_proj_lib_from_installed_library}")
      target_link_options(cugeo_geometry_cudf INTERFACE
        "$<BUILD_INTERFACE:LINKER:-rpath-link,${_cugeo_proj_library_dir}>")
    endif()
    target_link_options(cugeo_geometry_cudf INTERFACE
      "$<BUILD_INTERFACE:LINKER:-rpath-link,${_phase0_candidate_root}/${CMAKE_INSTALL_LIBDIR}>"
      "$<BUILD_INTERFACE:LINKER:-rpath-link,${_phase0_runtime_root}/${CMAKE_INSTALL_LIBDIR}>"
      "$<BUILD_INTERFACE:LINKER:-rpath-link,${_phase0_spatial_root}/${CMAKE_INSTALL_LIBDIR}>"
      "$<INSTALL_INTERFACE:LINKER:-rpath-link,$<INSTALL_PREFIX>/${_phase0_candidate_from_install}/${CMAKE_INSTALL_LIBDIR}>"
      "$<INSTALL_INTERFACE:LINKER:-rpath-link,$<INSTALL_PREFIX>/${_phase0_runtime_from_install}/${CMAKE_INSTALL_LIBDIR}>"
      "$<INSTALL_INTERFACE:LINKER:-rpath-link,$<INSTALL_PREFIX>/${_phase0_spatial_from_install}/${CMAKE_INSTALL_LIBDIR}>")
    if(CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ)
      # The image's run path locates libcugeo_proj.so. The directories in
      # which the dynamic loader found its dependencies outside the frozen
      # closure follow the closure's, whose libraries come first.
      set(_cugeo_proj_external_dirs ${_cugeo_proj_dependency_dirs})
      foreach(_closure_dir IN ITEMS
          "${_phase0_candidate_root}/${CMAKE_INSTALL_LIBDIR}"
          "${_phase0_runtime_root}/${CMAKE_INSTALL_LIBDIR}"
          "${_phase0_spatial_root}/${CMAKE_INSTALL_LIBDIR}")
        file(REAL_PATH "${_closure_dir}" _closure_dir)
        list(REMOVE_ITEM _cugeo_proj_external_dirs "${_closure_dir}")
      endforeach()
      if(_cugeo_proj_external_dirs)
        list(JOIN _cugeo_proj_external_dirs ":" _cugeo_proj_external_path)
        target_link_options(cugeo_geometry_cudf INTERFACE "LINKER:-rpath-link,${_cugeo_proj_external_path}")
      endif()
    endif()
    set(_phase0_cuda_driver_stub "${CUGEO_GEOMETRY_CUDF_CUDA_DRIVER_STUB}")
    file(RELATIVE_PATH _phase0_cuda_driver_stub_from_install
      "${CMAKE_INSTALL_PREFIX}" "${_phase0_cuda_driver_stub}")
    target_link_libraries(cugeo_geometry_cudf INTERFACE
      "$<BUILD_INTERFACE:${_phase0_cuda_driver_stub}>"
      "$<INSTALL_INTERFACE:$<INSTALL_PREFIX>/${_phase0_cuda_driver_stub_from_install}>")
  endif()
endif()
if(UNIX AND NOT APPLE)
  target_link_options(cugeo_geometry_cudf PRIVATE
    "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/cmake/exports.map")
  set_property(TARGET cugeo_geometry_cudf APPEND PROPERTY LINK_DEPENDS
               "${CMAKE_CURRENT_SOURCE_DIR}/cmake/exports.map")
endif()

# PostgreSQL interval AVG deliberately uses binary64 division followed by the
# active FE_TONEAREST rint contract. Do not let optimized native builds replace
# it with fast-math rounding.
set_property(SOURCE src/exact_aggregate_arithmetic.cpp APPEND PROPERTY
  COMPILE_OPTIONS
    "$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-frounding-math>"
    "$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-fno-fast-math>")

if(CUGEO_GEOMETRY_CUDF_BUILD_TESTS)
  include(CTest)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  # cudf-interop's shared cuDF-level test support, header-only, in every build.
  add_library(cugeo_geometry_cudf_shared_test_support INTERFACE)
  target_include_directories(cugeo_geometry_cudf_shared_test_support INTERFACE
    "${_CUGEO_GEOMETRY_CUDF_SHARED_INTEROP_ROOT}/tests/support")
  target_link_libraries(cugeo_geometry_cudf_shared_test_support INTERFACE cugeo_geometry_cudf_interop_headers)
  if(NOT CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY AND NOT TARGET cugeo::geometry_cuda_test_support)
    message(FATAL_ERROR "the cugeo-geometry-cudf tests need cugeo::geometry_cuda_test_support: "
      "use an SDK built and installed with BUILD_TESTING")
  endif()
  include(cmake/CugeoGeometryCudfTest.cmake)
  include(cmake/CugeoGeometryCudfHostTests.cmake)
  if(NOT CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY)
    # librmm and libcudf copy with cudaMemcpyBatchAsync on non-default
    # streams, whose writes compute-sanitizer records from 2026.3 on; older
    # versions report the copied bytes uninitialized, so initcheck needs 2026.3.
    include("${CMAKE_CURRENT_SOURCE_DIR}/../cuda/cmake/ComputeSanitizer.cmake")
    cugeo_geometry_cuda_sanitizer_command(CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND MIN_VERSION 2026.3)
    set(CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP)
    if(CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND_SKIPS)
      set(CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP SKIP_RETURN_CODE 77)
    endif()
    set(CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP)
    if(CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND_SKIPS)
      set(CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP SKIP_RETURN_CODE 77)
    endif()
    find_program(CUGEO_GEOMETRY_CUDF_GEOPACKAGE_PYTHON NAMES python3 PATHS /usr/bin NO_DEFAULT_PATH)
    if(NOT CUGEO_GEOMETRY_CUDF_GEOPACKAGE_PYTHON)
      set(CUGEO_GEOMETRY_CUDF_GEOPACKAGE_PYTHON "${Python3_EXECUTABLE}")
    endif()
    include(cmake/CugeoGeometryCudfNativeTests.cmake)
    include(cmake/CugeoGeometryCudfSanitizerTests.cmake)
    include(cmake/CugeoGeometryCudfNativeRuntimeTests.cmake)
    include("${CMAKE_CURRENT_SOURCE_DIR}/../cuda/cmake/CudaLibrariesTest.cmake")
    cugeo_geometry_cuda_add_cuda_libraries_test(cugeo_geometry_cudf_cuda_libraries $<TARGET_FILE:cugeo_geometry_cudf>)
  endif()
  include(cmake/CugeoGeometryCudfLibraryTests.cmake)
endif()
if(CUGEO_GEOMETRY_CUDF_BUILD_PROBES)
  include(cmake/CugeoGeometryCudfProbes.cmake)
endif()
if(CUGEO_GEOMETRY_CUDF_BUILD_TESTS)
  set(CUGEO_GEOMETRY_CUDF_BUILD_IDENTITY_FILE "${CMAKE_CURRENT_BINARY_DIR}/cugeo-geometry-cudf-build-identity.json")
  add_subdirectory(tests/installed-client build-tree-client)
  if(NOT CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY)
    cugeo_geometry_cudf_check_test_sources_registered(
      EXEMPT
        # Python modules the registered scripts import or read.
        tests/router_coverage_paths.py
        tests/support/python_executable.py
        # GDAL fixture/oracle helpers imported by the public GeoPackage suite.
        tests/geopackage/oracle.py
        tests/geopackage/geometry_rejections.py
        # Run by hand: the GeoParquet validator.
        tests/validate_geoparquet.py
        # Build tools: the manifest, the pinned-cuDF reader and the identity generator.
        tools/generate_phase0_manifest.py
        tools/generate_sdk_identity.py
        tools/pinned_cudf.py
      EXEMPT_DIRECTORIES
        # Generators that rewrite the stored fixtures.
        tests/fixtures/arrow_schema_pairs
        tests/fixtures/date_trunc_oracle
        tests/fixtures/exact_wide
        tests/fixtures/geoparquet_bbox_dataset
        tests/fixtures/parquet_narrow_types
        tests/fixtures/parquet_text
        tests/fixtures/timestamp_interval_oracle
        # The stage oracle's cases and unittest suites, which tools/run_all_suites.sh
        # runs as python-stage-oracle.
        tests/fixtures/stage_oracle
        )
  endif()
endif()

install(TARGETS cugeo_geometry_cudf EXPORT CugeoGeometryCudfTargets
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
install(FILES
  "${CMAKE_CURRENT_SOURCE_DIR}/include/cugeo/geometry/cudf/api.h"
  "${CMAKE_CURRENT_SOURCE_DIR}/include/cugeo/geometry/cudf/arrow_c_abi.h"
  "${CMAKE_CURRENT_BINARY_DIR}/include/cugeo/geometry/cudf/build_identity.h"
  "${CMAKE_CURRENT_BINARY_DIR}/include/cugeo/geometry/cudf/contract_digest.h"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/cugeo/geometry/cudf")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/cugeo-geometry-cudf-build-identity.json"
        DESTINATION "${CMAKE_INSTALL_DATADIR}/cugeo-geometry-cudf")
if(NOT CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY)
  install(FILES "${_cugeo_geometry_cudf_native_authority_header}"
          DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/cugeo/geometry/cudf")
endif()

configure_package_config_file(
  cmake/CugeoGeometryCudfConfig.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/cugeo_geometry_cudfConfig.cmake"
  INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/cugeo_geometry_cudf"
  PATH_VARS CMAKE_INSTALL_DATADIR)
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/cugeo_geometry_cudfConfigVersion.cmake"
  VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(EXPORT CugeoGeometryCudfTargets NAMESPACE cugeo::
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/cugeo_geometry_cudf")
install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/cugeo_geometry_cudfConfig.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/cugeo_geometry_cudfConfigVersion.cmake"
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/cugeo_geometry_cudf")

include("${CMAKE_CURRENT_SOURCE_DIR}/../cuda/cmake/TestTiers.cmake")
spatial_assign_test_tiers("${CMAKE_CURRENT_SOURCE_DIR}")
