# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Reads the facts about the libcudf behind cudf::cudf that decide the
# archive's ABI. Installed with the package, whose config compares them with
# the values recorded at build time.
#
# cugeo_geometry_cudf_interop_describe_cudf(<prefix>)
#   Sets in the caller's scope, from the headers on the include paths of
#   cudf::cudf and rmm::rmm:
#   <prefix>_CUDF_SERIES        libcudf major.minor, minor as two digits
#                               (cudf/version_config.hpp)
#   <prefix>_RMM_SERIES         RMM major.minor (rmm/version_config.hpp); the
#                               RAPIDS ABI namespace, such as rmm::_RMM_26_8
#   <prefix>_NULL_COUNT_RESOURCE 1 when cudf/null_mask.hpp declares the
#                               batch_null_count overload that takes a
#                               resource (cuGeo's patched libcudf), else 0
#   <prefix>_CUDF_HEADER        the version header read
#   Stops configuration when a header is missing.
#
# cugeo_geometry_cudf_interop_check_cudf()
#   Describes libcudf as CUGEO_GEOMETRY_CUDF_INTEROP and stops configuration unless it
#   is 26.08 to 26.x, the range src/interop/cudf_compat.hpp spells calls for.
function(_cugeo_geometry_cudf_interop_header target relative output)
  get_target_property(dirs ${target} INTERFACE_INCLUDE_DIRECTORIES)
  foreach(dir IN LISTS dirs)
    string(REGEX REPLACE "^\\$<(BUILD|INSTALL)_INTERFACE:(.*)>$" "\\2" dir "${dir}")
    if(EXISTS "${dir}/${relative}")
      set(${output} "${dir}/${relative}" PARENT_SCOPE)
      return()
    endif()
  endforeach()
  message(FATAL_ERROR "cudf-interop: no ${relative} on ${target}'s include path")
endfunction()
function(_cugeo_geometry_cudf_interop_series header name output)
  file(STRINGS "${header}" lines REGEX "^#define ${name}_VERSION_(MAJOR|MINOR) ")
  string(REGEX MATCH "${name}_VERSION_MAJOR ([0-9]+)" _ "${lines}")
  set(major "${CMAKE_MATCH_1}")
  string(REGEX MATCH "${name}_VERSION_MINOR ([0-9]+)" _ "${lines}")
  set(minor "${CMAKE_MATCH_1}")
  if(minor MATCHES "^[0-9]$")
    set(minor "0${minor}")
  endif()
  set(${output} "${major}.${minor}" PARENT_SCOPE)
endfunction()
function(cugeo_geometry_cudf_interop_describe_cudf prefix)
  _cugeo_geometry_cudf_interop_header(cudf::cudf cudf/version_config.hpp cudf_header)
  _cugeo_geometry_cudf_interop_header(rmm::rmm rmm/version_config.hpp rmm_header)
  _cugeo_geometry_cudf_interop_header(cudf::cudf cudf/null_mask.hpp null_mask)
  _cugeo_geometry_cudf_interop_series("${cudf_header}" CUDF cudf_series)
  _cugeo_geometry_cudf_interop_series("${rmm_header}" RMM rmm_series)
  file(READ "${null_mask}" declarations)
  if(declarations MATCHES "batch_null_count\\([^;{]*device_async_resource_ref[^;{]*\\);")
    set(null_count 1)
  else()
    set(null_count 0)
  endif()
  set(${prefix}_CUDF_SERIES "${cudf_series}" PARENT_SCOPE)
  set(${prefix}_RMM_SERIES "${rmm_series}" PARENT_SCOPE)
  set(${prefix}_NULL_COUNT_RESOURCE ${null_count} PARENT_SCOPE)
  set(${prefix}_CUDF_HEADER "${cudf_header}" PARENT_SCOPE)
endfunction()
macro(cugeo_geometry_cudf_interop_check_cudf)
  cugeo_geometry_cudf_interop_describe_cudf(CUGEO_GEOMETRY_CUDF_INTEROP)
  if(NOT CUGEO_GEOMETRY_CUDF_INTEROP_CUDF_SERIES MATCHES "^26\\.([0-9]+)$" OR CMAKE_MATCH_1 LESS 8)
    message(FATAL_ERROR "cudf-interop supports libcudf 26.08 to 26.x; "
      "${CUGEO_GEOMETRY_CUDF_INTEROP_CUDF_HEADER} is ${CUGEO_GEOMETRY_CUDF_INTEROP_CUDF_SERIES}")
  endif()
  message(STATUS "cudf-interop: libcudf ${CUGEO_GEOMETRY_CUDF_INTEROP_CUDF_SERIES}, RMM "
    "${CUGEO_GEOMETRY_CUDF_INTEROP_RMM_SERIES}, batch_null_count resource overload "
    "${CUGEO_GEOMETRY_CUDF_INTEROP_NULL_COUNT_RESOURCE}")
endmacro()
