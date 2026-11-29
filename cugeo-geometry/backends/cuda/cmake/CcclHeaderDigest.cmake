# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# cugeo_geometry_cuda_cccl_header_digest(<sha-var> <files-var> <records-var>
#                                 ROOT <dir> PARTS <part>... [CONFIGURE_DEPENDS])
#
# The identity of a CCCL header closure. For every file under <dir>/<part>,
# one record "<name>/<path below the part>:<file SHA-256>\n", where <name> is
# the part's last path component (cub, thrust, cuda or nv); the records sorted
# by path (list(SORT)) and concatenated are <records-var>, their SHA-256 is
# <sha-var>, and the files are <files-var>. A missing <dir>/<part> is a fatal
# error. CONFIGURE_DEPENDS re-globs the parts at build time.
#
# The cugeo-geometry-cuda build records <sha-var> as build_inputs.cccl_sha256 in
# share/cugeo-geometry-cuda/build-manifest.json and installs this file next to its
# package configuration, so that a consumer recomputes the digest with the
# same procedure (backends/cudf/cmake/VerifyNativeDependencies.cmake).
function(cugeo_geometry_cuda_cccl_header_digest sha_var files_var records_var)
  cmake_parse_arguments(PARSE_ARGV 3 _arg "CONFIGURE_DEPENDS" "ROOT" "PARTS")
  if(NOT _arg_ROOT OR NOT _arg_PARTS)
    message(FATAL_ERROR "cugeo_geometry_cuda_cccl_header_digest needs ROOT and PARTS")
  endif()
  set(_glob_flags "")
  if(_arg_CONFIGURE_DEPENDS)
    set(_glob_flags CONFIGURE_DEPENDS)
  endif()
  set(_relative_paths "")
  set(_files "")
  foreach(_part IN LISTS _arg_PARTS)
    get_filename_component(_name "${_part}" NAME)
    if(NOT IS_DIRECTORY "${_arg_ROOT}/${_part}")
      message(FATAL_ERROR "Incomplete CCCL closure: missing ${_part} in ${_arg_ROOT}")
    endif()
    file(GLOB_RECURSE _headers ${_glob_flags} LIST_DIRECTORIES false "${_arg_ROOT}/${_part}/*")
    foreach(_header IN LISTS _headers)
      file(RELATIVE_PATH _relative "${_arg_ROOT}/${_part}" "${_header}")
      file(SHA256 "${_header}" _sha)
      list(APPEND _relative_paths "${_name}/${_relative}")
      set("_header_sha_${_name}/${_relative}" "${_sha}")
      list(APPEND _files "${_header}")
    endforeach()
  endforeach()
  list(SORT _relative_paths)
  set(_records "")
  foreach(_relative IN LISTS _relative_paths)
    string(APPEND _records "${_relative}:${_header_sha_${_relative}}\n")
  endforeach()
  string(SHA256 _digest "${_records}")
  set("${sha_var}" "${_digest}" PARENT_SCOPE)
  set("${files_var}" "${_files}" PARENT_SCOPE)
  set("${records_var}" "${_records}" PARENT_SCOPE)
endfunction()
