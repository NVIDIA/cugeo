# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The installed cugeo-geometry-cuda SDK's native authority, in a native build after
# cugeo_geometry_cudf_generate_build_identity(): runs tools/generate_sdk_identity.py
# over the SDK library its SONAME names, its capability contract and its
# component digest, which writes include/cugeo/geometry/cudf/native_authority.h and
# private/native_authority_data.cpp in the build directory, and appends
# "<path>|<sha256>" of each to CUGEO_GEOMETRY_CUDF_GENERATED_IDENTITY_PINS. A missing
# SONAME image or a failed generator is a configure error.
include_guard(GLOBAL)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
get_filename_component(_cugeo_geometry_cudf_spatial_library_dir
                       "${CUGEO_GEOMETRY_CUDF_ID_SPATIAL_LIBRARY_REALPATH}" DIRECTORY)
get_filename_component(_cugeo_geometry_cudf_mapped_spatial_library
                       "${_cugeo_geometry_cudf_spatial_library_dir}/${CUGEO_GEOMETRY_CUDF_ID_SPATIAL_LIBRARY_SONAME}"
                       REALPATH)
if(NOT EXISTS "${_cugeo_geometry_cudf_mapped_spatial_library}")
  message(FATAL_ERROR
    "cugeo-geometry-cuda SONAME image is absent: ${_cugeo_geometry_cudf_mapped_spatial_library}")
endif()
set(_cugeo_geometry_cudf_native_authority_header
    "${CMAKE_CURRENT_BINARY_DIR}/include/cugeo/geometry/cudf/native_authority.h")
set(_cugeo_geometry_cudf_native_authority_source
    "${CMAKE_CURRENT_BINARY_DIR}/private/native_authority_data.cpp")
execute_process(
  COMMAND "${Python3_EXECUTABLE}"
    "${CUGEO_GEOMETRY_CUDF_SDK_IDENTITY_GENERATOR}"
    --expected-contract-digest "${cugeo_geometry_cuda_CONTRACT_DIGEST}"
    --spatial-library "${_cugeo_geometry_cudf_mapped_spatial_library}"
    --spatial-capabilities "${CUGEO_GEOMETRY_CUDF_SPATIAL_CAPABILITIES}"
    --spatial-component-digest "${CUGEO_GEOMETRY_CUDF_SPATIAL_COMPONENT_SHA256}"
    --header "${_cugeo_geometry_cudf_native_authority_header}"
    --source "${_cugeo_geometry_cudf_native_authority_source}"
  RESULT_VARIABLE _cugeo_geometry_cudf_sdk_identity_result
  OUTPUT_VARIABLE _cugeo_geometry_cudf_sdk_identity_stdout
  ERROR_VARIABLE _cugeo_geometry_cudf_sdk_identity_stderr)
if(NOT _cugeo_geometry_cudf_sdk_identity_result EQUAL 0)
  message(FATAL_ERROR
    "cugeo-geometry-cuda SDK identity generation failed (${_cugeo_geometry_cudf_sdk_identity_result})\n"
    "${_cugeo_geometry_cudf_sdk_identity_stdout}${_cugeo_geometry_cudf_sdk_identity_stderr}")
endif()
# VerifySourceClosure re-hashes these at build time.
foreach(_generated IN ITEMS "${_cugeo_geometry_cudf_native_authority_header}"
                            "${_cugeo_geometry_cudf_native_authority_source}")
  file(SHA256 "${_generated}" _generated_sha256)
  list(APPEND CUGEO_GEOMETRY_CUDF_GENERATED_IDENTITY_PINS "${_generated}|${_generated_sha256}")
endforeach()
