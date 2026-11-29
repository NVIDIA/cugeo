# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# cmake -DCHECK=<cmake/CheckNanoarrowBinding.cmake> -DNM=<nm>
#       -DNANOARROW_INCLUDE=<dir> -DFIXTURE_DIR=<dir>
#       -P nanoarrow_binding_check_cases.cmake
#
# Runs CHECK on each fixture library of tests/fixtures/nanoarrow_binding that
# cmake/CugeoGeometryCudfLibraryTests.cmake builds into FIXTURE_DIR as
# libcugeo_geometry_cudf_nanoarrow_fixture_<case>.so, and fails unless each exits
# with the status CHECK documents for it and, for status 1, names the foreign
# symbol.
foreach(_variable IN ITEMS CHECK NM NANOARROW_INCLUDE FIXTURE_DIR)
  if(NOT DEFINED ${_variable})
    message(FATAL_ERROR "${_variable} is required")
  endif()
endforeach()

# <case>|<status>|<foreign symbol status 1 must name>
set(_cases
  "foreign_cudf|1|cudfArrowSchemaInit"
  "foreign_underscore|1|other_ArrowSchemaInit"
  "foreign_unprefixed|1|ArrowSchemaInit"
  "unlinked_vendored|1|CugeoGeometryCudfArrowSchemaInit"
  "mangled|0|"
  "bound|0|"
  "no_undefined|2|"
  "no_vendored_copy|3|")

set(_failures "")
set(_ran 0)
foreach(_case IN LISTS _cases)
  string(REPLACE "|" ";" _fields "${_case}")
  list(GET _fields 0 _name)
  list(GET _fields 1 _expected)
  list(GET _fields 2 _symbol)
  set(_library "${FIXTURE_DIR}/libcugeo_geometry_cudf_nanoarrow_fixture_${_name}.so")
  execute_process(
    COMMAND "${CMAKE_COMMAND}" -DNM=${NM} -DLIBRARY=${_library}
            -DNANOARROW_INCLUDE=${NANOARROW_INCLUDE} -P "${CHECK}"
    RESULT_VARIABLE _status OUTPUT_VARIABLE _output ERROR_VARIABLE _error)
  math(EXPR _ran "${_ran} + 1")
  if(NOT _status STREQUAL _expected)
    list(APPEND _failures "${_name}: status ${_status}, expected ${_expected}: ${_error}")
  elseif(_symbol AND NOT _error MATCHES "[ :;]${_symbol}(;|\n|$)")
    list(APPEND _failures "${_name}: the diagnostic does not name ${_symbol}: ${_error}")
  else()
    message(STATUS "${_name}: status ${_status} as expected")
  endif()
endforeach()
list(LENGTH _cases _count)
if(_ran EQUAL 0 OR NOT _ran EQUAL _count)
  message(FATAL_ERROR "ran ${_ran} of ${_count} cases")
endif()
if(_failures)
  list(JOIN _failures "\n" _report)
  message(FATAL_ERROR "${_report}")
endif()
