# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Install step of cmake/InstalledInterface.cmake and
# cmake/TestSupportTargets.cmake. Inputs: _cugeo_geometry_cuda_headers (the installed header
# paths relative to the include directory), _cugeo_geometry_cuda_include_dir and
# _cugeo_geometry_cuda_package_dir (install directories, relative to the prefix or
# absolute), _cugeo_geometry_cuda_inventory_name (the file name to write). Writes
# <package dir>/<_cugeo_geometry_cuda_inventory_name> with the SHA-256 of each installed
# header and adds it to the install manifest.
set(_cugeo_geometry_cuda_root "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}")
foreach(_cugeo_geometry_cuda_var IN ITEMS _cugeo_geometry_cuda_include_dir _cugeo_geometry_cuda_package_dir)
  if(IS_ABSOLUTE "${${_cugeo_geometry_cuda_var}}")
    set(${_cugeo_geometry_cuda_var} "$ENV{DESTDIR}${${_cugeo_geometry_cuda_var}}")
  else()
    set(${_cugeo_geometry_cuda_var} "${_cugeo_geometry_cuda_root}/${${_cugeo_geometry_cuda_var}}")
  endif()
endforeach()
set(_cugeo_geometry_cuda_inventory "")
foreach(_cugeo_geometry_cuda_header IN LISTS _cugeo_geometry_cuda_headers)
  file(SHA256 "${_cugeo_geometry_cuda_include_dir}/${_cugeo_geometry_cuda_header}" _cugeo_geometry_cuda_sha)
  list(APPEND _cugeo_geometry_cuda_inventory "${_cugeo_geometry_cuda_header}|${_cugeo_geometry_cuda_sha}")
endforeach()
set(_cugeo_geometry_cuda_output "${_cugeo_geometry_cuda_package_dir}/${_cugeo_geometry_cuda_inventory_name}")
message(STATUS "Installing: ${_cugeo_geometry_cuda_output}")
file(WRITE "${_cugeo_geometry_cuda_output}" "set(cugeo_geometry_cuda_HEADER_INVENTORY \"${_cugeo_geometry_cuda_inventory}\")\n")
list(APPEND CMAKE_INSTALL_MANIFEST_FILES "${_cugeo_geometry_cuda_output}")
