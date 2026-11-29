# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

function(_cugeo_geometry_cudf_track_identity_file path)
  if(path AND EXISTS "${path}" AND NOT IS_DIRECTORY "${path}")
    get_filename_component(_identity_path "${path}" ABSOLUTE)
    set_property(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" APPEND PROPERTY
                 CMAKE_CONFIGURE_DEPENDS "${_identity_path}")
  endif()
endfunction()

# _cugeo_geometry_cudf_identity_tree(<root> <count-var> <digest-var> [PARTS <dir>...])
#
# The file count and digest of every regular file under <root>, or with PARTS
# under each <root>/<dir>, each named by its path relative to <root>. A missing
# <root> gives count 0 and digest "unavailable"; a missing part contributes no
# files. A symbolic link is a fatal error. Each file is a configure dependency.
function(_cugeo_geometry_cudf_identity_tree root output_count output_digest)
  cmake_parse_arguments(PARSE_ARGV 3 _arg "" "" "PARTS")
  if(NOT IS_DIRECTORY "${root}")
    set(${output_count} "0" PARENT_SCOPE)
    set(${output_digest} "unavailable" PARENT_SCOPE)
    return()
  endif()
  set(_patterns "${root}/*")
  if(_arg_PARTS)
    list(TRANSFORM _arg_PARTS PREPEND "${root}/" OUTPUT_VARIABLE _patterns)
    list(TRANSFORM _patterns APPEND "/*")
  endif()
  file(GLOB_RECURSE _files CONFIGURE_DEPENDS LIST_DIRECTORIES FALSE ${_patterns})
  list(SORT _files)
  if(_files)
    set_property(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" APPEND PROPERTY
                 CMAKE_CONFIGURE_DEPENDS ${_files})
  endif()
  list(LENGTH _files _count)
  set(_stream "spatial-cudf/file-tree\nfile-count=${_count}\n")
  foreach(_file IN LISTS _files)
    if(IS_SYMLINK "${_file}")
      message(FATAL_ERROR "identity tree contains symlink: ${_file}")
    endif()
    file(RELATIVE_PATH _relative "${root}" "${_file}")
    string(HEX "${_relative}" _relative_hex)
    string(TOLOWER "${_relative_hex}" _relative_hex)
    file(SHA256 "${_file}" _sha)
    string(APPEND _stream "file=${_relative_hex}:${_sha}\n")
  endforeach()
  string(SHA256 _digest "${_stream}")
  set(${output_count} "${_count}" PARENT_SCOPE)
  set(${output_digest} "${_digest}" PARENT_SCOPE)
endfunction()
