# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(NOT DEFINED READELF OR NOT DEFINED EXECUTABLE)
  message(FATAL_ERROR "READELF and EXECUTABLE are required")
endif()
execute_process(COMMAND "${READELF}" -d "${EXECUTABLE}"
  RESULT_VARIABLE _status OUTPUT_VARIABLE _dynamic ERROR_VARIABLE _error)
if(NOT _status EQUAL 0)
  message(FATAL_ERROR "failed to read dynamic section: ${_error}")
endif()
if(NOT _dynamic MATCHES "Shared library: \\[libcugeo_geometry_cudf\\.so\\]")
  message(FATAL_ERROR
    "${EXECUTABLE} has no DT_NEEDED entry for libcugeo_geometry_cudf.so:\n${_dynamic}")
endif()
