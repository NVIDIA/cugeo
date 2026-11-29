# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# cmake -DNM=<nm> -DLIBRARY=<shared library> -DNANOARROW_INCLUDE=<dir> \
#       -P CheckNanoarrowBinding.cmake
#
# Passes only when LIBRARY binds nanoarrow to the CugeoGeometryCudf-prefixed copy of
# cugeo_geometry_cudf_nanoarrow_ipc linked into it. NANOARROW_INCLUDE is the pinned
# archive's src directory; the nanoarrow C API names are the names
# nanoarrow/nanoarrow.h and nanoarrow/nanoarrow_ipc.h pass to
# NANOARROW_SYMBOL(NANOARROW_NAMESPACE, <name>).
#
# Exit status:
#   0  bound to the CugeoGeometryCudf copy
#   1  an undefined dynamic symbol ends in a nanoarrow C API name, under any
#      namespace prefix or none: libcudf exports the cudf-prefixed ones, and
#      the linked copy must define the CugeoGeometryCudf ones. C++ mangled names
#      (_Z...) are skipped, since nanoarrow's API is extern "C"
#   2  nothing inspected: the library lists no undefined dynamic symbol
#   3  the symbol table does not define CugeoGeometryCudfArrowIpcDecoderInit
#   4  an argument, header or nm run failed, or the headers do not name
#      ArrowSchemaInit and ArrowIpcDecoderInit
# The diagnostic on stderr names each symbol of status 1.
function(_cugeo_geometry_cudf_nanoarrow_fail status text)
  message(NOTICE "CheckNanoarrowBinding: ${text}")
  cmake_language(EXIT ${status})
endfunction()

if(NOT DEFINED NM OR NOT DEFINED LIBRARY OR NOT DEFINED NANOARROW_INCLUDE)
  _cugeo_geometry_cudf_nanoarrow_fail(4 "NM, LIBRARY and NANOARROW_INCLUDE are required")
endif()

set(_api "")
foreach(_header IN ITEMS nanoarrow/nanoarrow.h nanoarrow/nanoarrow_ipc.h)
  if(NOT EXISTS "${NANOARROW_INCLUDE}/${_header}")
    _cugeo_geometry_cudf_nanoarrow_fail(4 "missing ${NANOARROW_INCLUDE}/${_header}")
  endif()
  file(READ "${NANOARROW_INCLUDE}/${_header}" _text)
  string(REGEX MATCHALL "NANOARROW_SYMBOL\\(NANOARROW_NAMESPACE, *[A-Za-z0-9_]+\\)"
         _uses "${_text}")
  foreach(_use IN LISTS _uses)
    string(REGEX REPLACE "^.*, *([A-Za-z0-9_]+)\\)$" "\\1" _name "${_use}")
    list(APPEND _api "${_name}")
  endforeach()
endforeach()
list(REMOVE_DUPLICATES _api)
foreach(_required IN ITEMS ArrowSchemaInit ArrowIpcDecoderInit)
  if(NOT _required IN_LIST _api)
    _cugeo_geometry_cudf_nanoarrow_fail(4 "the headers under ${NANOARROW_INCLUDE} do not name ${_required}")
  endif()
endforeach()

function(_cugeo_geometry_cudf_nanoarrow_symbols output)
  execute_process(
    COMMAND "${NM}" ${ARGN} --format=posix "${LIBRARY}"
    RESULT_VARIABLE _status OUTPUT_VARIABLE _symbols ERROR_VARIABLE _error)
  if(NOT _status EQUAL 0)
    _cugeo_geometry_cudf_nanoarrow_fail(4 "nm ${ARGN} failed on '${LIBRARY}': ${_error}")
  endif()
  string(REPLACE "\n" ";" _lines "${_symbols}")
  set(_names "")
  foreach(_line IN LISTS _lines)
    if(_line MATCHES "^([^ @]+)")
      list(APPEND _names "${CMAKE_MATCH_1}")
    endif()
  endforeach()
  set(${output} "${_names}" PARENT_SCOPE)
endfunction()

_cugeo_geometry_cudf_nanoarrow_symbols(_undefined -D --undefined-only)
if(NOT _undefined)
  _cugeo_geometry_cudf_nanoarrow_fail(2 "'${LIBRARY}' lists no undefined dynamic symbol; nothing was inspected")
endif()
list(JOIN _api "|" _api_alternation)
set(_foreign "")
foreach(_symbol IN LISTS _undefined)
  if(NOT _symbol MATCHES "^_Z" AND _symbol MATCHES "(${_api_alternation})$")
    list(APPEND _foreign "${_symbol}")
  endif()
endforeach()
if(_foreign)
  _cugeo_geometry_cudf_nanoarrow_fail(1
    "'${LIBRARY}' needs nanoarrow symbols from another library: ${_foreign}")
endif()

_cugeo_geometry_cudf_nanoarrow_symbols(_defined --defined-only)
if(NOT "CugeoGeometryCudfArrowIpcDecoderInit" IN_LIST _defined)
  _cugeo_geometry_cudf_nanoarrow_fail(3
    "'${LIBRARY}' does not define CugeoGeometryCudfArrowIpcDecoderInit in its symbol table")
endif()
message(STATUS "'${LIBRARY}': nanoarrow bound to the CugeoGeometryCudf copy")
