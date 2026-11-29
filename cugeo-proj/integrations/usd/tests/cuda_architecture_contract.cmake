# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

get_filename_component(CUGEO_PROJ_SOURCE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
include("${CMAKE_CURRENT_LIST_DIR}/../cmake/CudaArchitectures.cmake")

if(CASE STREQUAL "default-12.7")
  cugeo_proj_resolve_cuda_architectures(
    "${CUGEO_PROJ_SOURCE_ROOT}" "12.7" "" resolved omitted)
  if(NOT resolved STREQUAL "75-real;89-real;90-real;75-virtual")
    message(FATAL_ERROR "unexpected CUDA 12.7 defaults: ${resolved}")
  endif()
  if(NOT omitted STREQUAL "sm_100")
    message(FATAL_ERROR "unexpected CUDA 12.7 omissions: ${omitted}")
  endif()
elseif(CASE STREQUAL "explicit-89")
  cugeo_proj_resolve_cuda_architectures(
    "${CUGEO_PROJ_SOURCE_ROOT}" "12.7" "89" resolved omitted)
  if(NOT resolved STREQUAL "89-real;89-virtual")
    message(FATAL_ERROR "explicit target did not retain its PTX fallback: ${resolved}")
  endif()
  if(omitted)
    message(FATAL_ERROR "explicit target unexpectedly omitted: ${omitted}")
  endif()
elseif(CASE STREQUAL "explicit-89-90")
  cugeo_proj_resolve_cuda_architectures(
    "${CUGEO_PROJ_SOURCE_ROOT}" "12.7" "89;90" resolved omitted)
  if(NOT resolved STREQUAL "89-real;90-real;89-virtual")
    message(FATAL_ERROR "explicit target order did not retain first-target PTX: ${resolved}")
  endif()
elseif(CASE STREQUAL "incompatible-100")
  cugeo_proj_resolve_cuda_architectures(
    "${CUGEO_PROJ_SOURCE_ROOT}" "12.2" "100" resolved omitted)
else()
  message(FATAL_ERROR "unknown CUDA architecture contract test case: ${CASE}")
endif()
