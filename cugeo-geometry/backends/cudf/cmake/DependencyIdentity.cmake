# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The resolved dependencies' identity: the CUGEO_GEOMETRY_CUDF_ID_* values the build
# identity components read (GenerateBuildIdentity.cmake). For libcudf, RMM,
# CCCL, the CUDA runtime, driver and compiler, and cugeo-geometry-cuda: each
# library's real path, SHA-256 and SONAME, and each CMake and include tree's
# file count and digest (_cugeo_geometry_cudf_identity_tree); and the applied
# patches in order; and, in a build with CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ, the
# cugeo-proj package's version, library and include tree. A value not
# resolved, each in a descriptor-validation build and each cugeo-proj value
# in a build without it, is "unavailable" and a count 0. Also sets the language and launcher
# values, and in a descriptor-validation build
# CUGEO_GEOMETRY_CUDF_DEPENDENCY_IDENTITY_SHA256.
include_guard(GLOBAL)

function(_cugeo_geometry_cudf_imported_location target output)
  # CMake resolves configuration mapping and uses the import library for a stub.
  get_target_property(_location "${target}" "LOCATION_${CMAKE_BUILD_TYPE}")
  if(NOT _location OR NOT EXISTS "${_location}")
    set(${output} "unavailable" PARENT_SCOPE)
  else()
    get_filename_component(_real "${_location}" REALPATH)
    set(${output} "${_real}" PARENT_SCOPE)
  endif()
endfunction()

function(_cugeo_geometry_cudf_artifact artifact output_sha output_soname)
  if(NOT EXISTS "${artifact}" OR artifact STREQUAL "unavailable")
    set(${output_sha} "unavailable" PARENT_SCOPE)
    set(${output_soname} "unavailable" PARENT_SCOPE)
    return()
  endif()
  file(SHA256 "${artifact}" _sha)
  _cugeo_geometry_cudf_track_identity_file("${artifact}")
  execute_process(COMMAND "${CMAKE_READELF}" -d "${artifact}"
                  OUTPUT_VARIABLE _dynamic RESULT_VARIABLE _result)
  if(_result EQUAL 0 AND _dynamic MATCHES "SONAME[^[]*\\[([^]]+)\\]")
    set(_soname "${CMAKE_MATCH_1}")
  else()
    set(_soname "unavailable")
  endif()
  set(${output_sha} "${_sha}" PARENT_SCOPE)
  set(${output_soname} "${_soname}" PARENT_SCOPE)
endfunction()

foreach(_variable IN ITEMS
    CUGEO_GEOMETRY_CUDF_ID_LIBCUDF_LIBRARY_REALPATH CUGEO_GEOMETRY_CUDF_ID_LIBCUDF_LIBRARY_SHA256
    CUGEO_GEOMETRY_CUDF_ID_LIBCUDF_CMAKE_TREE_SHA256 CUGEO_GEOMETRY_CUDF_ID_LIBCUDF_INCLUDE_TREE_SHA256
    CUGEO_GEOMETRY_CUDF_ID_RMM_LIBRARY_REALPATH CUGEO_GEOMETRY_CUDF_ID_RMM_LIBRARY_SHA256
    CUGEO_GEOMETRY_CUDF_ID_RMM_CMAKE_TREE_SHA256 CUGEO_GEOMETRY_CUDF_ID_RMM_INCLUDE_TREE_SHA256
    CUGEO_GEOMETRY_CUDF_ID_CCCL_CMAKE_TREE_SHA256 CUGEO_GEOMETRY_CUDF_ID_CCCL_INCLUDE_TREE_SHA256
    CUGEO_GEOMETRY_CUDF_ID_CUDART_REALPATH CUGEO_GEOMETRY_CUDF_ID_CUDART_SONAME CUGEO_GEOMETRY_CUDF_ID_CUDART_SHA256
    CUGEO_GEOMETRY_CUDF_ID_CUDA_DRIVER_REALPATH CUGEO_GEOMETRY_CUDF_ID_CUDA_DRIVER_SONAME CUGEO_GEOMETRY_CUDF_ID_CUDA_DRIVER_SHA256
    CUGEO_GEOMETRY_CUDF_ID_CUDA_ROOT CUGEO_GEOMETRY_CUDF_ID_NVCC_REALPATH CUGEO_GEOMETRY_CUDF_ID_NVCC_SHA256
    CUGEO_GEOMETRY_CUDF_ID_CUDA_INCLUDE_TREE_SHA256 CUGEO_GEOMETRY_CUDF_ID_SPATIAL_LIBRARY_REALPATH
    CUGEO_GEOMETRY_CUDF_ID_SPATIAL_LIBRARY_SONAME CUGEO_GEOMETRY_CUDF_ID_SPATIAL_LIBRARY_SHA256
    CUGEO_GEOMETRY_CUDF_ID_SPATIAL_API_SHA256 CUGEO_GEOMETRY_CUDF_ID_SPATIAL_INCLUDE_TREE_SHA256
    CUGEO_GEOMETRY_CUDF_ID_CUGEO_PROJ_VERSION CUGEO_GEOMETRY_CUDF_ID_CUGEO_PROJ_LIBRARY_REALPATH
    CUGEO_GEOMETRY_CUDF_ID_CUGEO_PROJ_LIBRARY_SONAME CUGEO_GEOMETRY_CUDF_ID_CUGEO_PROJ_LIBRARY_SHA256
    CUGEO_GEOMETRY_CUDF_ID_CUGEO_PROJ_INCLUDE_TREE_SHA256)
  set(${_variable} "unavailable")
endforeach()
foreach(_variable IN ITEMS CUGEO_GEOMETRY_CUDF_ID_LIBCUDF_CMAKE_FILE_COUNT
    CUGEO_GEOMETRY_CUDF_ID_LIBCUDF_INCLUDE_FILE_COUNT CUGEO_GEOMETRY_CUDF_ID_RMM_CMAKE_FILE_COUNT
    CUGEO_GEOMETRY_CUDF_ID_RMM_INCLUDE_FILE_COUNT CUGEO_GEOMETRY_CUDF_ID_CCCL_CMAKE_FILE_COUNT
    CUGEO_GEOMETRY_CUDF_ID_CCCL_INCLUDE_FILE_COUNT CUGEO_GEOMETRY_CUDF_ID_CUDA_INCLUDE_FILE_COUNT
    CUGEO_GEOMETRY_CUDF_ID_SPATIAL_INCLUDE_FILE_COUNT CUGEO_GEOMETRY_CUDF_ID_PATCH_COUNT CUGEO_GEOMETRY_CUDF_ID_CUGEO_PROJ_INCLUDE_FILE_COUNT)
  set(${_variable} "0")
endforeach()
if(CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ)
  set(CUGEO_GEOMETRY_CUDF_ID_WITH_CUGEO_PROJ "ON")
else()
  set(CUGEO_GEOMETRY_CUDF_ID_WITH_CUGEO_PROJ "OFF")
endif()
set(CUGEO_GEOMETRY_CUDF_ID_CXX_STANDARD "20")
set(CUGEO_GEOMETRY_CUDF_ID_CXX_EXTENSIONS "OFF")
set(CUGEO_GEOMETRY_CUDF_ID_HIDDEN_VISIBILITY "ON")
if(CUGEO_GEOMETRY_CUDF_STRICT_TEMPORARY_ROUTING)
  set(CUGEO_GEOMETRY_CUDF_ID_STRICT_TEMPORARY_ROUTING "ON")
else()
  set(CUGEO_GEOMETRY_CUDF_ID_STRICT_TEMPORARY_ROUTING "OFF")
endif()
foreach(_launcher IN ITEMS C CXX CUDA)
  if(CMAKE_${_launcher}_COMPILER_LAUNCHER)
    set(CUGEO_GEOMETRY_CUDF_ID_${_launcher}_LAUNCHER_COMMAND "${CMAKE_${_launcher}_COMPILER_LAUNCHER}")
  else()
    set(CUGEO_GEOMETRY_CUDF_ID_${_launcher}_LAUNCHER_COMMAND "unavailable")
  endif()
endforeach()
if(CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY)
  set(CUGEO_GEOMETRY_CUDF_ID_CUDA_COMPILER_ID "unavailable")
  set(CUGEO_GEOMETRY_CUDF_ID_CUDA_COMPILER_VERSION "unavailable")
  set(CUGEO_GEOMETRY_CUDF_ID_CUDA_HOST_ID "unavailable")
  set(CUGEO_GEOMETRY_CUDF_ID_CUDA_HOST_VERSION "unavailable")
  string(SHA256 CUGEO_GEOMETRY_CUDF_DEPENDENCY_IDENTITY_SHA256
         "spatial-cudf/descriptor-validation/no-candidate")
else()
  set(CUGEO_GEOMETRY_CUDF_ID_CUDA_COMPILER_ID "${CMAKE_CUDA_COMPILER_ID}")
  set(CUGEO_GEOMETRY_CUDF_ID_CUDA_COMPILER_VERSION "${CMAKE_CUDA_COMPILER_VERSION}")
  set(CUGEO_GEOMETRY_CUDF_ID_CUDA_HOST_ID "${CMAKE_CUDA_HOST_COMPILER_ID}")
  set(CUGEO_GEOMETRY_CUDF_ID_CUDA_HOST_VERSION "${CMAKE_CUDA_HOST_COMPILER_VERSION}")
  _cugeo_geometry_cudf_imported_location(cudf::cudf CUGEO_GEOMETRY_CUDF_ID_LIBCUDF_LIBRARY_REALPATH)
  _cugeo_geometry_cudf_artifact("${CUGEO_GEOMETRY_CUDF_ID_LIBCUDF_LIBRARY_REALPATH}"
                         CUGEO_GEOMETRY_CUDF_ID_LIBCUDF_LIBRARY_SHA256 _unused_soname)
  _cugeo_geometry_cudf_identity_tree("${cudf_DIR}" CUGEO_GEOMETRY_CUDF_ID_LIBCUDF_CMAKE_FILE_COUNT
                              CUGEO_GEOMETRY_CUDF_ID_LIBCUDF_CMAKE_TREE_SHA256)
  _cugeo_geometry_cudf_identity_tree("${_phase0_candidate_root}/include/cudf"
                              CUGEO_GEOMETRY_CUDF_ID_LIBCUDF_INCLUDE_FILE_COUNT
                              CUGEO_GEOMETRY_CUDF_ID_LIBCUDF_INCLUDE_TREE_SHA256)
  _cugeo_geometry_cudf_imported_location(rmm::rmm CUGEO_GEOMETRY_CUDF_ID_RMM_LIBRARY_REALPATH)
  _cugeo_geometry_cudf_artifact("${CUGEO_GEOMETRY_CUDF_ID_RMM_LIBRARY_REALPATH}"
                         CUGEO_GEOMETRY_CUDF_ID_RMM_LIBRARY_SHA256 _unused_soname)
  _cugeo_geometry_cudf_identity_tree("${rmm_DIR}" CUGEO_GEOMETRY_CUDF_ID_RMM_CMAKE_FILE_COUNT
                              CUGEO_GEOMETRY_CUDF_ID_RMM_CMAKE_TREE_SHA256)
  # RMM's public headers include nvtx3 and rapids_logger, and so do libcudf's.
  _cugeo_geometry_cudf_identity_tree("${_phase0_runtime_root}/include"
                              CUGEO_GEOMETRY_CUDF_ID_RMM_INCLUDE_FILE_COUNT CUGEO_GEOMETRY_CUDF_ID_RMM_INCLUDE_TREE_SHA256
                              PARTS rmm nvtx3 rapids_logger)
  _cugeo_geometry_cudf_identity_tree("${CCCL_DIR}" CUGEO_GEOMETRY_CUDF_ID_CCCL_CMAKE_FILE_COUNT
                              CUGEO_GEOMETRY_CUDF_ID_CCCL_CMAKE_TREE_SHA256)
  _cugeo_geometry_cudf_identity_tree("${_phase0_runtime_root}/include/rapids"
                              CUGEO_GEOMETRY_CUDF_ID_CCCL_INCLUDE_FILE_COUNT CUGEO_GEOMETRY_CUDF_ID_CCCL_INCLUDE_TREE_SHA256)
  _cugeo_geometry_cudf_imported_location(CUDA::cudart CUGEO_GEOMETRY_CUDF_ID_CUDART_REALPATH)
  _cugeo_geometry_cudf_artifact("${CUGEO_GEOMETRY_CUDF_ID_CUDART_REALPATH}" CUGEO_GEOMETRY_CUDF_ID_CUDART_SHA256 CUGEO_GEOMETRY_CUDF_ID_CUDART_SONAME)
  _cugeo_geometry_cudf_imported_location(CUDA::cuda_driver CUGEO_GEOMETRY_CUDF_ID_CUDA_DRIVER_REALPATH)
  _cugeo_geometry_cudf_artifact("${CUGEO_GEOMETRY_CUDF_ID_CUDA_DRIVER_REALPATH}"
                         CUGEO_GEOMETRY_CUDF_ID_CUDA_DRIVER_SHA256 CUGEO_GEOMETRY_CUDF_ID_CUDA_DRIVER_SONAME)
  get_filename_component(CUGEO_GEOMETRY_CUDF_ID_CUDA_ROOT "${_phase0_runtime_root}" REALPATH)
  get_filename_component(CUGEO_GEOMETRY_CUDF_ID_NVCC_REALPATH "${CMAKE_CUDA_COMPILER}" REALPATH)
  file(SHA256 "${CUGEO_GEOMETRY_CUDF_ID_NVCC_REALPATH}" CUGEO_GEOMETRY_CUDF_ID_NVCC_SHA256)
  _cugeo_geometry_cudf_track_identity_file("${CUGEO_GEOMETRY_CUDF_ID_NVCC_REALPATH}")
  cugeo_geometry_cudf_cuda_target_dir(_phase0_cuda_target)
  _cugeo_geometry_cudf_identity_tree("${_phase0_runtime_root}/targets/${_phase0_cuda_target}/include"
                              CUGEO_GEOMETRY_CUDF_ID_CUDA_INCLUDE_FILE_COUNT CUGEO_GEOMETRY_CUDF_ID_CUDA_INCLUDE_TREE_SHA256)
  _cugeo_geometry_cudf_imported_location(cugeo::geometry_cuda CUGEO_GEOMETRY_CUDF_ID_SPATIAL_LIBRARY_REALPATH)
  _cugeo_geometry_cudf_artifact("${CUGEO_GEOMETRY_CUDF_ID_SPATIAL_LIBRARY_REALPATH}"
                         CUGEO_GEOMETRY_CUDF_ID_SPATIAL_LIBRARY_SHA256 CUGEO_GEOMETRY_CUDF_ID_SPATIAL_LIBRARY_SONAME)
  file(SHA256 "${_phase0_spatial_root}/include/cugeo/geometry/cuda/api.h" CUGEO_GEOMETRY_CUDF_ID_SPATIAL_API_SHA256)
  _cugeo_geometry_cudf_track_identity_file("${_phase0_spatial_root}/include/cugeo/geometry/cuda/api.h")
  _cugeo_geometry_cudf_identity_tree("${_phase0_spatial_root}/include"
                              CUGEO_GEOMETRY_CUDF_ID_SPATIAL_INCLUDE_FILE_COUNT
                              CUGEO_GEOMETRY_CUDF_ID_SPATIAL_INCLUDE_TREE_SHA256)
  string(JSON CUGEO_GEOMETRY_CUDF_ID_PATCH_COUNT LENGTH "${CUGEO_GEOMETRY_CUDF_RESOLVED_PATCHES}" patches)
  if(CUGEO_GEOMETRY_CUDF_ID_PATCH_COUNT GREATER 0)
    math(EXPR _last_patch "${CUGEO_GEOMETRY_CUDF_ID_PATCH_COUNT} - 1")
    foreach(_index RANGE 0 ${_last_patch})
      math(EXPR CUGEO_GEOMETRY_CUDF_ID_PATCH_${_index}_ORDER "${_index} + 1")
      string(JSON CUGEO_GEOMETRY_CUDF_ID_PATCH_${_index}_ID ERROR_VARIABLE _named_patch
             GET "${CUGEO_GEOMETRY_CUDF_RESOLVED_PATCHES}" patches ${_index} id)
      if(_named_patch)
        set(CUGEO_GEOMETRY_CUDF_ID_PATCH_${_index}_ID "unavailable")
      endif()
      string(JSON CUGEO_GEOMETRY_CUDF_ID_PATCH_${_index}_SHA256
             GET "${CUGEO_GEOMETRY_CUDF_RESOLVED_PATCHES}" patches ${_index} sha256)
    endforeach()
  endif()
endif()
if(CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ)
  set(CUGEO_GEOMETRY_CUDF_ID_CUGEO_PROJ_VERSION "${cugeo_proj_VERSION}")
  _cugeo_geometry_cudf_imported_location(cugeo::proj CUGEO_GEOMETRY_CUDF_ID_CUGEO_PROJ_LIBRARY_REALPATH)
  _cugeo_geometry_cudf_artifact("${CUGEO_GEOMETRY_CUDF_ID_CUGEO_PROJ_LIBRARY_REALPATH}"
                         CUGEO_GEOMETRY_CUDF_ID_CUGEO_PROJ_LIBRARY_SHA256 CUGEO_GEOMETRY_CUDF_ID_CUGEO_PROJ_LIBRARY_SONAME)
  get_target_property(_cugeo_proj_includes cugeo::proj INTERFACE_INCLUDE_DIRECTORIES)
  list(GET _cugeo_proj_includes 0 _cugeo_proj_include)
  _cugeo_geometry_cudf_identity_tree("${_cugeo_proj_include}" CUGEO_GEOMETRY_CUDF_ID_CUGEO_PROJ_INCLUDE_FILE_COUNT
                              CUGEO_GEOMETRY_CUDF_ID_CUGEO_PROJ_INCLUDE_TREE_SHA256)
endif()
