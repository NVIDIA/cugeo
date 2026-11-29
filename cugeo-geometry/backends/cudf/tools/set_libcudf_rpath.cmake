# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Sets the run path of an installed libcudf to `$ORIGIN` followed by RUNPATH,
# for the libcudf builds of patches/build-patched-libcudf.md and
# backends/velox/tools/build-cudf.sh. libcudf's CMake sets its own
# INSTALL_RPATH to `$ORIGIN`, so CMAKE_INSTALL_RPATH never reaches it.
#
#   cmake -DLIBRARY=<libcudf.so> -DRUNPATH=<directory>[;<directory>...] -P set_libcudf_rpath.cmake
#
# Fails when LIBRARY is missing, RUNPATH is empty, or readelf does not read the
# run path back as set.
if(NOT EXISTS "${LIBRARY}" OR NOT RUNPATH)
  message(FATAL_ERROR "set_libcudf_rpath: LIBRARY must exist and RUNPATH must be set")
endif()
string(REPLACE ";" ":" _expected "\$ORIGIN;${RUNPATH}")
file(RPATH_SET FILE "${LIBRARY}" NEW_RPATH "${_expected}")
execute_process(COMMAND readelf -d "${LIBRARY}" OUTPUT_VARIABLE _dynamic RESULT_VARIABLE _status)
if(NOT _status EQUAL 0 OR NOT _dynamic MATCHES "\\((RUNPATH|RPATH)\\)[^\n]*\\[([^]\n]*)\\]")
  message(FATAL_ERROR "set_libcudf_rpath: readelf reads no run path from ${LIBRARY}")
endif()
if(NOT CMAKE_MATCH_2 STREQUAL _expected)
  message(FATAL_ERROR "set_libcudf_rpath: ${LIBRARY} has run path '${CMAKE_MATCH_2}', not '${_expected}'")
endif()
