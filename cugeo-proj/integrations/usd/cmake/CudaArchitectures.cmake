# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Resolve cugeo-proj CUDA targets from the canonical build contract.

function(cugeo_proj_resolve_cuda_architectures
    source_root compiler_version requested_architectures output_architectures
    output_omitted_architectures)
  file(READ "${source_root}/config/cuda-build-contract.json" _cuda_build_contract)
  string(JSON _cuda_schema GET "${_cuda_build_contract}" schema)
  if(NOT _cuda_schema STREQUAL "cugeo.proj.cuda-build-contract.v1")
    message(FATAL_ERROR "Unsupported cugeo-proj CUDA build contract")
  endif()
  string(JSON _cuda_ptx_policy GET "${_cuda_build_contract}" architectures ptx_policy)
  if(NOT _cuda_ptx_policy STREQUAL "first configured architecture")
    message(FATAL_ERROR "Unsupported cugeo-proj CUDA build contract PTX policy")
  endif()
  string(JSON _cuda_default_policy GET "${_cuda_build_contract}" architectures unsupported_default_policy)
  if(NOT _cuda_default_policy STREQUAL "omit targets unsupported by the detected CUDA toolkit")
    message(FATAL_ERROR "Unsupported cugeo-proj CUDA build contract default target policy")
  endif()

  string(JSON _cuda_sass_count LENGTH "${_cuda_build_contract}" architectures default_sass)
  math(EXPR _cuda_sass_last "${_cuda_sass_count} - 1")
  set(_cuda_architecture_numbers)
  set(_cuda_omitted_architectures)
  if("${requested_architectures}" STREQUAL "")
    foreach(_cuda_arch_index RANGE 0 ${_cuda_sass_last})
      string(JSON _cuda_arch GET
        "${_cuda_build_contract}" architectures default_sass ${_cuda_arch_index})
      string(JSON _cuda_minimum_version GET
        "${_cuda_build_contract}" architectures minimum_toolkit_versions ${_cuda_arch})
      if("${compiler_version}" VERSION_GREATER_EQUAL "${_cuda_minimum_version}")
        string(REGEX REPLACE "^sm_" "" _cuda_arch_number "${_cuda_arch}")
        list(APPEND _cuda_architecture_numbers "${_cuda_arch_number}")
      else()
        list(APPEND _cuda_omitted_architectures "${_cuda_arch}")
      endif()
    endforeach()
  else()
    foreach(_cuda_requested_architecture IN LISTS requested_architectures)
      string(REGEX MATCH "^([0-9]+)(-(real|virtual))?$"
        _cuda_requested_match "${_cuda_requested_architecture}")
      if(NOT _cuda_requested_match)
        message(FATAL_ERROR
          "CMAKE_CUDA_ARCHITECTURES must be a semicolon-separated list of numeric CUDA architectures; got ${_cuda_requested_architecture}")
      endif()
      set(_cuda_arch_number "${CMAKE_MATCH_1}")
      list(FIND _cuda_architecture_numbers "${_cuda_arch_number}" _cuda_existing_index)
      if(_cuda_existing_index EQUAL -1)
        list(APPEND _cuda_architecture_numbers "${_cuda_arch_number}")
      endif()
    endforeach()
    foreach(_cuda_arch_index RANGE 0 ${_cuda_sass_last})
      string(JSON _cuda_arch GET
        "${_cuda_build_contract}" architectures default_sass ${_cuda_arch_index})
      string(REGEX REPLACE "^sm_" "" _cuda_arch_number "${_cuda_arch}")
      list(FIND _cuda_architecture_numbers "${_cuda_arch_number}" _cuda_selected_index)
      if(NOT _cuda_selected_index EQUAL -1)
        string(JSON _cuda_minimum_version GET
          "${_cuda_build_contract}" architectures minimum_toolkit_versions ${_cuda_arch})
        if("${compiler_version}" VERSION_LESS "${_cuda_minimum_version}")
          message(FATAL_ERROR
            "${_cuda_arch} requires CUDA toolkit ${_cuda_minimum_version} or newer; CMAKE_CUDA_COMPILER_VERSION is ${compiler_version}")
        endif()
      endif()
    endforeach()
  endif()

  if(NOT _cuda_architecture_numbers)
    message(FATAL_ERROR
      "CUDA ${compiler_version} supports no default cugeo-proj SASS targets; set CMAKE_CUDA_ARCHITECTURES explicitly or use a newer toolkit")
  endif()
  list(GET _cuda_architecture_numbers 0 _cuda_ptx_arch_number)
  set(_cuda_resolved_architectures)
  foreach(_cuda_arch_number IN LISTS _cuda_architecture_numbers)
    list(APPEND _cuda_resolved_architectures "${_cuda_arch_number}-real")
  endforeach()
  list(APPEND _cuda_resolved_architectures "${_cuda_ptx_arch_number}-virtual")
  set(${output_architectures} "${_cuda_resolved_architectures}" PARENT_SCOPE)
  set(${output_omitted_architectures} "${_cuda_omitted_architectures}" PARENT_SCOPE)
endfunction()
