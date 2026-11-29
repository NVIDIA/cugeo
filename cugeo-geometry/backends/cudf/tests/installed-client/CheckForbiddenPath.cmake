# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(CUGEO_GEOMETRY_CUDF_FORBIDDEN_PATH_CHILD)
  if(NOT DEFINED FORBIDDEN_ROOT OR NOT DEFINED VERIFY_MODULE)
    message(FATAL_ERROR "FORBIDDEN_ROOT and VERIFY_MODULE are required")
  endif()
  # Model a caller-provided cache override, then the normal variable established
  # by the package's top-level CMakeLists. The normal value must win.
  set(_CUGEO_GEOMETRY_CUDF_FORBIDDEN_CUDF_ROOT "/caller/cache/override" CACHE PATH "" FORCE)
  set(_CUGEO_GEOMETRY_CUDF_FORBIDDEN_CUDF_ROOT "${FORBIDDEN_ROOT}")
  include("${VERIFY_MODULE}")
  _cugeo_geometry_cudf_reject_development_path(
    "${FORBIDDEN_ROOT}/cpp/include" "negative-test include directory")
  message(FATAL_ERROR "forbidden adjacent cuDF path was accepted")
endif()

if(NOT DEFINED FORBIDDEN_ROOT OR NOT DEFINED VERIFY_MODULE)
  message(FATAL_ERROR "FORBIDDEN_ROOT and VERIFY_MODULE are required")
endif()
execute_process(
  COMMAND "${CMAKE_COMMAND}"
    -DCUGEO_GEOMETRY_CUDF_FORBIDDEN_PATH_CHILD=ON
    -D_CUGEO_GEOMETRY_CUDF_FORBIDDEN_CUDF_ROOT=/caller/cache/override
    -DFORBIDDEN_ROOT=${FORBIDDEN_ROOT}
    -DVERIFY_MODULE=${VERIFY_MODULE}
    -P "${CMAKE_CURRENT_LIST_FILE}"
  RESULT_VARIABLE _status OUTPUT_VARIABLE _stdout ERROR_VARIABLE _stderr)
if(_status EQUAL 0)
  message(FATAL_ERROR "forbidden adjacent cuDF path probe unexpectedly succeeded")
endif()
set(_output "${_stdout}\n${_stderr}")
if(NOT _output MATCHES "forbidden adjacent cuDF")
  message(FATAL_ERROR "forbidden-path probe failed for the wrong reason:\n${_output}")
endif()
