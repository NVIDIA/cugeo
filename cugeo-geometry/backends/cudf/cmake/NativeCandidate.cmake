# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Selection of a native build's dependency candidate from
# CUGEO_GEOMETRY_CUDF_PHASE0_CANDIDATE_MANIFEST, included once in a native build
# before enable_language(CUDA).
#
# Checks the manifest's applied patches, its candidate origin, a source
# build's libcudf CMake cache, and that the CUDA host compiler is the selected
# C++ compiler; a failed check is a configure error.
# Sets CUGEO_GEOMETRY_CUDF_RESOLVED_PATCHES, CUGEO_GEOMETRY_CUDF_APPLIED_PATCH_IDS and CUGEO_GEOMETRY_CUDF_APPLIED_PATCH_SHA256S,
# CUGEO_GEOMETRY_CUDF_ARROW_BOOL_PATCH_AUTHORIZED, CUGEO_GEOMETRY_CUDF_CANDIDATE_ORIGIN,
# CUGEO_GEOMETRY_CUDF_STRICT_TEMPORARY_ROUTING (1 when every
# CUGEO_GEOMETRY_CUDF_STRICT_ROUTING_PATCH_IDS patch is applied and
# CUGEO_GEOMETRY_CUDF_STOCK_CUDF is off) and the _phase0_*_root directories, and
# forces the package, CUDA and compiler cache entries to the candidate's.
include_guard(GLOBAL)

if(NOT CUGEO_GEOMETRY_CUDF_PHASE0_CANDIDATE_MANIFEST OR
   NOT EXISTS "${CUGEO_GEOMETRY_CUDF_PHASE0_CANDIDATE_MANIFEST}")
  message(FATAL_ERROR
    "CUGEO_GEOMETRY_CUDF_PHASE0_CANDIDATE_MANIFEST is required for native builds. "
    "Use CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY=ON for dependency-free CPU CI.")
endif()
find_package(Python3 REQUIRED COMPONENTS Interpreter)
include("${CMAKE_CURRENT_LIST_DIR}/VerifyNativeDependencies.cmake")
_cugeo_geometry_cudf_verify_manifest_schema("${CUGEO_GEOMETRY_CUDF_PHASE0_CANDIDATE_MANIFEST}" phase0)
_cugeo_geometry_cudf_track_identity_file("${CUGEO_GEOMETRY_CUDF_PHASE0_CANDIDATE_MANIFEST}")
file(READ "${CUGEO_GEOMETRY_CUDF_PHASE0_CANDIDATE_MANIFEST}" _phase0_preflight_json)
set(CUGEO_GEOMETRY_CUDF_ARROW_BOOL_PATCH_AUTHORIZED 0)
set(CUGEO_GEOMETRY_CUDF_APPLIED_PATCH_IDS "")
set(CUGEO_GEOMETRY_CUDF_APPLIED_PATCH_SHA256S "")
_cugeo_geometry_cudf_verify_applied_patches("${CUGEO_GEOMETRY_CUDF_PHASE0_CANDIDATE_MANIFEST}")
string(JSON _phase0_applied_patch_count LENGTH "${CUGEO_GEOMETRY_CUDF_RESOLVED_PATCHES}" patches)
set(_phase0_arrow_bool_patch_matches 0)
if(_phase0_applied_patch_count GREATER 0)
  math(EXPR _phase0_applied_patch_last "${_phase0_applied_patch_count} - 1")
  foreach(_phase0_patch_index RANGE 0 ${_phase0_applied_patch_last})
    string(JSON _phase0_patch_file GET "${CUGEO_GEOMETRY_CUDF_RESOLVED_PATCHES}"
           patches ${_phase0_patch_index} file)
    _cugeo_geometry_cudf_track_identity_file("${_phase0_patch_file}")
    string(JSON _phase0_patch_id ERROR_VARIABLE _phase0_named_patch
           GET "${CUGEO_GEOMETRY_CUDF_RESOLVED_PATCHES}" patches ${_phase0_patch_index} id)
    if(_phase0_named_patch)
      continue()
    endif()
    string(JSON _phase0_patch_sha GET "${CUGEO_GEOMETRY_CUDF_RESOLVED_PATCHES}"
           patches ${_phase0_patch_index} sha256)
    list(APPEND CUGEO_GEOMETRY_CUDF_APPLIED_PATCH_IDS "${_phase0_patch_id}")
    list(APPEND CUGEO_GEOMETRY_CUDF_APPLIED_PATCH_SHA256S "${_phase0_patch_sha}")
    if(_phase0_patch_id STREQUAL "arrow_bool_explicit_temporary_resource" AND
       _phase0_patch_sha IN_LIST CUGEO_GEOMETRY_CUDF_AUTHORIZED_ARROW_BOOL_PATCH_SHA256S)
      math(EXPR _phase0_arrow_bool_patch_matches
           "${_phase0_arrow_bool_patch_matches} + 1")
    endif()
  endforeach()
endif()
string(JSON _phase0_provenance_type TYPE "${_phase0_preflight_json}"
       sources_and_patches applied_patches)
if(_phase0_provenance_type STREQUAL "OBJECT")
  string(JSON _phase0_identity_path GET "${_phase0_preflight_json}"
         sources_and_patches applied_patches prepared_identity path)
  _cugeo_geometry_cudf_track_identity_file("${_phase0_identity_path}")
  _cugeo_geometry_cudf_track_identity_file("${CUGEO_GEOMETRY_CUDF_VELOX_PATCH_MANIFEST}")
  _cugeo_geometry_cudf_track_identity_file(
    "${CMAKE_CURRENT_LIST_DIR}/../../velox/tools/prepare-velox.py")
endif()
if(_phase0_arrow_bool_patch_matches EQUAL 1)
  set(CUGEO_GEOMETRY_CUDF_ARROW_BOOL_PATCH_AUTHORIZED 1)
elseif(_phase0_arrow_bool_patch_matches GREATER 1)
  message(FATAL_ERROR
    "Trusted Phase-0 manifest repeats the Arrow BOOL resource patch identity")
endif()
set(_phase0_missing_strict_patches "")
foreach(_strict_patch IN LISTS CUGEO_GEOMETRY_CUDF_STRICT_ROUTING_PATCH_IDS)
  if(NOT _strict_patch IN_LIST CUGEO_GEOMETRY_CUDF_APPLIED_PATCH_IDS)
    list(APPEND _phase0_missing_strict_patches "${_strict_patch}")
  endif()
endforeach()
if(CUGEO_GEOMETRY_CUDF_STOCK_CUDF)
  if(_phase0_applied_patch_count GREATER 0)
    message(FATAL_ERROR
      "cugeo-geometry-cudf: CUGEO_GEOMETRY_CUDF_STOCK_CUDF requires an unpatched libcudf, but the "
      "manifest records applied patches (count ${_phase0_applied_patch_count})")
  endif()
  message(STATUS "cugeo-geometry-cudf: stock libcudf mode selected explicitly")
elseif(_phase0_missing_strict_patches)
  message(STATUS
    "cugeo-geometry-cudf: libcudf current-resource temporary routing; the manifest lacks ${_phase0_missing_strict_patches}")
else()
  set(CUGEO_GEOMETRY_CUDF_STRICT_TEMPORARY_ROUTING 1)
endif()
string(JSON _phase0_candidate_root GET "${_phase0_preflight_json}"
       build_and_install candidate_install root)
string(JSON _phase0_runtime_root GET "${_phase0_preflight_json}"
       dependencies runtime_and_transitive installed_prefix root)
string(JSON _phase0_spatial_root GET "${_phase0_preflight_json}"
       cugeo_geometry_cuda_sdk root)
string(JSON _phase0_cccl_dir GET "${_phase0_preflight_json}"
       toolchain cmake_cache_values CCCL_DIR)
string(JSON _phase0_cuda_compiler GET "${_phase0_preflight_json}"
       toolchain cmake_cache_values CMAKE_CUDA_COMPILER)
string(JSON _phase0_cxx_compiler GET "${_phase0_preflight_json}"
       toolchain cmake_cache_values CMAKE_CXX_COMPILER)
# A source-built candidate names its libcudf CMake cache; a prebuilt package
# (for example a conda or pixi environment) has none, so its CUDA host
# compiler is the manifest's selected C++ compiler.
string(JSON CUGEO_GEOMETRY_CUDF_CANDIDATE_ORIGIN ERROR_VARIABLE _phase0_origin_error
       GET "${_phase0_preflight_json}" candidate_origin)
if(_phase0_origin_error)
  set(CUGEO_GEOMETRY_CUDF_CANDIDATE_ORIGIN "source-build")
endif()
if(NOT CUGEO_GEOMETRY_CUDF_CANDIDATE_ORIGIN MATCHES "^(source-build|prebuilt-package)$")
  message(FATAL_ERROR
    "Phase-0 manifest has unknown candidate_origin '${CUGEO_GEOMETRY_CUDF_CANDIDATE_ORIGIN}'")
endif()
if(CUGEO_GEOMETRY_CUDF_CANDIDATE_ORIGIN STREQUAL "prebuilt-package")
  set(_phase0_cuda_host_compiler "${_phase0_cxx_compiler}")
else()
  string(JSON _phase0_build_cache_path GET "${_phase0_preflight_json}"
         build_and_install cmake_cache path)
  string(JSON _phase0_build_cache_sha GET "${_phase0_preflight_json}"
         build_and_install cmake_cache sha256)
  if(NOT EXISTS "${_phase0_build_cache_path}")
    message(FATAL_ERROR "Trusted Phase-0 CMake cache is missing: ${_phase0_build_cache_path}")
  endif()
  file(SHA256 "${_phase0_build_cache_path}" _phase0_build_cache_actual_sha)
  _cugeo_geometry_cudf_track_identity_file("${_phase0_build_cache_path}")
  if(NOT _phase0_build_cache_actual_sha STREQUAL _phase0_build_cache_sha)
    message(FATAL_ERROR
      "Trusted Phase-0 CMake cache digest mismatch: expected ${_phase0_build_cache_sha}, "
      "got ${_phase0_build_cache_actual_sha}")
  endif()
  file(STRINGS "${_phase0_build_cache_path}" _phase0_cuda_host_lines
       REGEX "^CMAKE_CUDA_HOST_COMPILER:[^=]*=")
  list(LENGTH _phase0_cuda_host_lines _phase0_cuda_host_count)
  if(NOT _phase0_cuda_host_count EQUAL 1)
    message(FATAL_ERROR
      "Trusted Phase-0 CMake cache must declare exactly one CUDA host compiler")
  endif()
  list(GET _phase0_cuda_host_lines 0 _phase0_cuda_host_entry)
  string(REGEX REPLACE "^[^=]*=" "" _phase0_cuda_host_compiler
         "${_phase0_cuda_host_entry}")
endif()
get_filename_component(_phase0_cuda_host_real "${_phase0_cuda_host_compiler}" REALPATH)
get_filename_component(_phase0_cxx_real "${_phase0_cxx_compiler}" REALPATH)
if(NOT _phase0_cuda_host_real STREQUAL _phase0_cxx_real)
  message(FATAL_ERROR
    "Trusted Phase-0 CUDA host compiler does not match its selected C++ compiler")
endif()
# A native build accepts any installed cugeo-geometry-cuda 0.1.x SDK: its ABI and
# capabilities are checked at configure time and at context creation, not its
# bytes.
if(CUGEO_GEOMETRY_CUDA_PREFIX)
  get_filename_component(_phase0_spatial_root "${CUGEO_GEOMETRY_CUDA_PREFIX}" ABSOLUTE)
else()
  set(CUGEO_GEOMETRY_CUDA_PREFIX "${_phase0_spatial_root}")
endif()
# Resolve the retained closure before CUDA or any dependency config can select
# the bundled CUDA CCCL 2.8 tree or an adjacent development checkout.
set(CMAKE_PREFIX_PATH
    "${_phase0_candidate_root};${_phase0_runtime_root};${_phase0_spatial_root}"
    CACHE STRING "Trusted Phase-0 native package roots" FORCE)
set(cudf_DIR "${_phase0_candidate_root}/lib/cmake/cudf"
    CACHE PATH "Trusted Phase-0 cudf package" FORCE)
set(rmm_DIR "${_phase0_runtime_root}/lib/cmake/rmm"
    CACHE PATH "Trusted Phase-0 RMM package" FORCE)
set(cugeo_geometry_cuda_DIR "${_phase0_spatial_root}/lib/cmake/cugeo_geometry_cuda"
    CACHE PATH "Selected cugeo-geometry-cuda package" FORCE)
set(CCCL_DIR "${_phase0_cccl_dir}"
    CACHE PATH "Manifest-selected Phase-0 CCCL package" FORCE)
set(CUDAToolkit_ROOT "${_phase0_runtime_root}"
    CACHE PATH "Trusted Phase-0 CUDA Toolkit" FORCE)
set(CMAKE_CUDA_COMPILER "${_phase0_cuda_compiler}"
    CACHE FILEPATH "Trusted Phase-0 CUDA compiler" FORCE)
set(CMAKE_CUDA_HOST_COMPILER "${_phase0_cuda_host_compiler}"
    CACHE FILEPATH "Trusted Phase-0 CUDA host compiler" FORCE)
