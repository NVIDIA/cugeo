# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Sets a component's default without changing CMAKE_CUDA_ARCHITECTURES or
# targets created by its dependencies. Explicit component overrides are opaque.
function(cugeo_geometry_cuda_default_architectures variable)
  if(DEFINED ${variable})
    return()
  endif()
  execute_process(COMMAND "${CMAKE_CUDA_COMPILER}" --list-gpu-code
    RESULT_VARIABLE _status OUTPUT_VARIABLE _codes ERROR_VARIABLE _error)
  if(NOT _status EQUAL 0)
    message(FATAL_ERROR "Cannot query CUDA targets: ${_error}; set ${variable} explicitly")
  endif()
  string(REPLACE "\r" "" _codes "${_codes}")
  string(REPLACE "\n" ";" _supported "${_codes}")
  # The SDK's warp reductions use __reduce_*_sync, available from SM 80.
  if(NOT "sm_80" IN_LIST _supported)
    message(FATAL_ERROR "CUDA compiler lacks the default minimum SM 80; set ${variable} explicitly")
  endif()
  set(_targets 80-virtual)
  foreach(_arch IN ITEMS 80 86 89 90 100 120)
    if("sm_${_arch}" IN_LIST _supported)
      list(APPEND _targets "${_arch}-real")
    endif()
  endforeach()
  set(${variable} "${_targets}" CACHE STRING
    "CUDA architecture targets; compilation does not grant hardware qualification")
endfunction()
