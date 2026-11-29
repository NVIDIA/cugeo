# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Source archives pinned by dependencies/source-archives.lock, and the static
# libraries built from them.
#
# CUGEO_GEOMETRY_CUDF_SOURCE_ARCHIVE_DIR holds the archives under their URL's file
# name; an absent archive is downloaded into it. An archive whose SHA-256
# differs from its pin is a fatal configure error, before or after download.

set(CUGEO_GEOMETRY_CUDF_SOURCE_ARCHIVE_DIR "${CMAKE_BINARY_DIR}/source-archives"
    CACHE PATH "Directory holding the archives of dependencies/source-archives.lock")

# cugeo_geometry_cudf_source_archive(<name> <root-var> <sha256-var> <version-var>)
#
# Sets <root-var> to the single top-level directory <name>'s verified archive
# extracts to under the build tree, <sha256-var> to the archive's SHA-256 and
# <version-var> to the version the lock pins, which must be
# <major>.<minor>.<patch> in decimal.
function(cugeo_geometry_cudf_source_archive name output_root output_sha256 output_version)
  set(_lock "${CMAKE_CURRENT_SOURCE_DIR}/dependencies/source-archives.lock")
  set_property(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" APPEND PROPERTY
               CMAKE_CONFIGURE_DEPENDS "${_lock}")
  file(STRINGS "${_lock}" _lines REGEX "^${name} ")
  list(LENGTH _lines _count)
  if(NOT _count EQUAL 1)
    message(FATAL_ERROR "${_lock} must pin ${name} exactly once")
  endif()
  string(REPLACE " " ";" _fields "${_lines}")
  list(LENGTH _fields _field_count)
  if(NOT _field_count EQUAL 4)
    message(FATAL_ERROR "${_lock}: ${name} needs <name> <version> <url> <sha256>")
  endif()
  list(GET _fields 1 _version)
  if(NOT _version MATCHES "^(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)$")
    message(FATAL_ERROR "${_lock}: ${name} version ${_version} is not <major>.<minor>.<patch>")
  endif()
  list(GET _fields 2 _url)
  list(GET _fields 3 _pinned)
  if(NOT _pinned MATCHES "^[0-9a-f]+$")
    message(FATAL_ERROR "${_lock}: ${name} SHA-256 is not lowercase hex")
  endif()
  string(LENGTH "${_pinned}" _pinned_length)
  if(NOT _pinned_length EQUAL 64)
    message(FATAL_ERROR "${_lock}: ${name} SHA-256 is not 64 hex digits")
  endif()
  get_filename_component(_file "${_url}" NAME)
  set(_archive "${CUGEO_GEOMETRY_CUDF_SOURCE_ARCHIVE_DIR}/${_file}")
  if(NOT EXISTS "${_archive}")
    file(MAKE_DIRECTORY "${CUGEO_GEOMETRY_CUDF_SOURCE_ARCHIVE_DIR}")
    set(_partial "${_archive}.partial")
    file(DOWNLOAD "${_url}" "${_partial}" STATUS _status LOG _download_log TLS_VERIFY ON)
    list(GET _status 0 _code)
    if(NOT _code EQUAL 0)
      file(REMOVE "${_partial}")
      string(REGEX MATCHALL "(^|\n)HTTP/[0-9.]+ [0-9][0-9][0-9]"
        _http_responses "${_download_log}")
      if(_http_responses)
        string(REPLACE "\n" "" _http_responses "${_http_responses}")
        list(JOIN _http_responses ", " _http_responses)
      else()
        set(_http_responses "unavailable")
      endif()
      message(FATAL_ERROR
        "downloading ${_url} failed: ${_status}; HTTP responses: ${_http_responses}")
    endif()
    file(SHA256 "${_partial}" _downloaded)
    if(NOT _downloaded STREQUAL _pinned)
      file(REMOVE "${_partial}")
      message(FATAL_ERROR
        "${_url} has SHA-256 ${_downloaded}; ${_lock} pins ${_pinned}")
    endif()
    file(RENAME "${_partial}" "${_archive}")
  endif()
  file(SHA256 "${_archive}" _actual)
  if(NOT _actual STREQUAL _pinned)
    message(FATAL_ERROR
      "${_archive} has SHA-256 ${_actual}; ${_lock} pins ${_pinned}")
  endif()
  set_property(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" APPEND PROPERTY
               CMAKE_CONFIGURE_DEPENDS "${_archive}")
  set(_destination "${CMAKE_BINARY_DIR}/source-trees/${name}-${_pinned}")
  set(_stamp "${_destination}.extracted")
  if(NOT EXISTS "${_stamp}")
    file(REMOVE_RECURSE "${_destination}")
    file(ARCHIVE_EXTRACT INPUT "${_archive}" DESTINATION "${_destination}")
    file(TOUCH "${_stamp}")
  endif()
  file(GLOB _top LIST_DIRECTORIES TRUE "${_destination}/*")
  list(LENGTH _top _top_count)
  if(NOT _top_count EQUAL 1 OR NOT IS_DIRECTORY "${_top}")
    message(FATAL_ERROR "${_archive} must hold one top-level directory")
  endif()
  set(${output_root} "${_top}" PARENT_SCOPE)
  set(${output_sha256} "${_actual}" PARENT_SCOPE)
  set(${output_version} "${_version}" PARENT_SCOPE)
endfunction()

# cugeo_geometry_cudf_add_nanoarrow_ipc(<target> <sha256-var>)
#
# <target>: a static library of nanoarrow's core and IPC decoder with the
# flatcc runtime its decoder needs, built from the pinned nanoarrow archive.
# Its C symbols carry the CugeoGeometryCudf prefix (NANOARROW_NAMESPACE) and hidden
# visibility, so they can neither be exported from a shared library that links
# it nor bind to the cudf-prefixed nanoarrow inside libcudf. It builds no
# compression codec.
function(cugeo_geometry_cudf_add_nanoarrow_ipc target output_sha256)
  cugeo_geometry_cudf_source_archive(nanoarrow _root _sha256 NANOARROW_VERSION)
  set(_config_dir "${CMAKE_CURRENT_BINARY_DIR}/nanoarrow-config")
  string(REPLACE "." ";" _parts "${NANOARROW_VERSION}")
  list(GET _parts 0 NANOARROW_VERSION_MAJOR)
  list(GET _parts 1 NANOARROW_VERSION_MINOR)
  list(GET _parts 2 NANOARROW_VERSION_PATCH)
  set(NANOARROW_NAMESPACE_DEFINE "#define NANOARROW_NAMESPACE CugeoGeometryCudf")
  configure_file("${_root}/src/nanoarrow/nanoarrow_config.h.in"
                 "${_config_dir}/nanoarrow/nanoarrow_config.h" @ONLY)
  add_library(${target} STATIC
    "${_root}/src/nanoarrow/common/array.c"
    "${_root}/src/nanoarrow/common/schema.c"
    "${_root}/src/nanoarrow/common/utils.c"
    "${_root}/src/nanoarrow/ipc/codecs.c"
    "${_root}/src/nanoarrow/ipc/decoder.c"
    "${_root}/src/nanoarrow/ipc/encoder.c"
    "${_root}/thirdparty/flatcc/src/runtime/builder.c"
    "${_root}/thirdparty/flatcc/src/runtime/emitter.c"
    "${_root}/thirdparty/flatcc/src/runtime/refmap.c"
    "${_root}/thirdparty/flatcc/src/runtime/verifier.c")
  set(_header_dirs "${_root}/src" "${_root}/thirdparty/flatcc/include")
  target_include_directories(${target} SYSTEM BEFORE PUBLIC ${_header_dirs})
  target_include_directories(${target} BEFORE PUBLIC "${_config_dir}")
  set_target_properties(${target} PROPERTIES
    CUGEO_GEOMETRY_CUDF_NANOARROW_CONFIG_DIR "${_config_dir}"
    CUGEO_GEOMETRY_CUDF_NANOARROW_HEADER_DIRS "${_header_dirs}")
  # An empty NANOARROW_DLL replaces nanoarrow's visibility("default").
  target_compile_definitions(${target} PUBLIC "NANOARROW_DLL=")
  set_target_properties(${target} PROPERTIES
    C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO
    C_VISIBILITY_PRESET hidden POSITION_INDEPENDENT_CODE YES)
  set(${output_sha256} "${_sha256}" PARENT_SCOPE)
endfunction()

# cugeo_geometry_cudf_link_nanoarrow_ipc(<consumer> <library>)
#
# Links <consumer> privately to <library>, a target of
# cugeo_geometry_cudf_add_nanoarrow_ipc, and puts <library>'s include directories
# before every include directory <consumer> inherits, whatever the link order.
# The generated nanoarrow_config.h directory is a non-system -I, which the
# compiler searches before any -isystem directory; the header directories stay
# system directories. A dependency's prefix may install another nanoarrow's
# headers, with another NANOARROW_NAMESPACE and no IPC header, beside its own.
function(cugeo_geometry_cudf_link_nanoarrow_ipc consumer library)
  get_target_property(_config_dir ${library} CUGEO_GEOMETRY_CUDF_NANOARROW_CONFIG_DIR)
  get_target_property(_header_dirs ${library} CUGEO_GEOMETRY_CUDF_NANOARROW_HEADER_DIRS)
  if(NOT _config_dir OR NOT _header_dirs)
    message(FATAL_ERROR "${library} is not a cugeo_geometry_cudf_add_nanoarrow_ipc target")
  endif()
  target_link_libraries(${consumer} PRIVATE ${library})
  target_include_directories(${consumer} SYSTEM BEFORE PRIVATE ${_header_dirs})
  target_include_directories(${consumer} BEFORE PRIVATE "${_config_dir}")
endfunction()
