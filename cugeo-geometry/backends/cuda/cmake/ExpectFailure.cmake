# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Runs a command and fails unless it exits with EXPECT_EXIT and writes
# EXPECT_OUTPUT, a literal substring, to its output or error stream.
#
#   cmake -DEXPECT_EXIT=<status> -DEXPECT_OUTPUT=<text> -P ExpectFailure.cmake -- <command> [arguments...]
if(NOT DEFINED EXPECT_EXIT OR NOT DEFINED EXPECT_OUTPUT)
  message(FATAL_ERROR "expect_failure: EXPECT_EXIT and EXPECT_OUTPUT are required")
endif()
set(command)
set(collect FALSE)
math(EXPR last "${CMAKE_ARGC} - 1")
foreach(index RANGE ${last})
  if(collect)
    list(APPEND command "${CMAKE_ARGV${index}}")
  elseif(CMAKE_ARGV${index} STREQUAL "--")
    set(collect TRUE)
  endif()
endforeach()
if(NOT command)
  message(FATAL_ERROR "expect_failure: no command after --")
endif()
execute_process(COMMAND ${command} RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE output)
if(NOT status STREQUAL "${EXPECT_EXIT}")
  message(FATAL_ERROR "expect_failure: exited ${status}, expected ${EXPECT_EXIT}\n${output}")
endif()
string(FIND "${output}" "${EXPECT_OUTPUT}" found)
if(found EQUAL -1)
  message(FATAL_ERROR "expect_failure: output lacks \"${EXPECT_OUTPUT}\"\n${output}")
endif()
