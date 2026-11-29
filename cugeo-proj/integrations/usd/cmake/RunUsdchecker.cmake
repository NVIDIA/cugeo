# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

foreach(_required IN ITEMS USDCHECKER ASSET USD_LIBRARY_PATH USD_PLUGIN_PATH RESULT_PATH)
  if(NOT DEFINED ${_required} OR "${${_required}}" STREQUAL "")
    message(FATAL_ERROR "RunUsdchecker.cmake requires -D${_required}=...")
  endif()
endforeach()

execute_process(
  COMMAND "${CMAKE_COMMAND}" -E env
    "LD_LIBRARY_PATH=${USD_LIBRARY_PATH}"
    "PXR_PLUGINPATH_NAME=${USD_PLUGIN_PATH}"
    "${USDCHECKER}" "${ASSET}"
  RESULT_VARIABLE _result
  OUTPUT_VARIABLE _stdout
  ERROR_VARIABLE _stderr
)

if(NOT _result EQUAL 0)
  message(FATAL_ERROR
    "usdchecker exited ${_result}\nstdout:\n${_stdout}\nstderr:\n${_stderr}")
endif()
if(NOT "${_stderr}" STREQUAL "")
  message(FATAL_ERROR "usdchecker emitted unexpected diagnostics:\n${_stderr}")
endif()
if(NOT _stdout MATCHES "Validation Result" OR NOT _stdout MATCHES "Success!")
  message(FATAL_ERROR "usdchecker did not report successful validation:\n${_stdout}")
endif()

file(WRITE "${RESULT_PATH}" "${_stdout}")
message(STATUS "${_stdout}")
