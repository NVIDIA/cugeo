# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Runs one test under the late host-to-device write library
# (backends/cuda/tests/io/late_h2d_copies.cpp) and fails unless the
# library proves it delayed at least one write the test executable made or,
# with FORWARDER, at least one copy the shim forwarded.
#
#   cmake -DPRELOAD=<library> -DPROOF_DIR=<directory> [-DEXPECT_EXIT=<status>]
#         [-DSKIP_EXIT=<status>] [-DFORWARDER=<shim> -DFORWARDED=<origin>]
#         -P RunLateH2d.cmake -- <test> [arguments...]
#
# PRELOAD must exist. The test runs with LD_PRELOAD=PRELOAD and
# CUDA_MODULE_LOADING=EAGER, so a lazy module load cannot synchronize with a
# delayed write, and with CUGEO_GEOMETRY_CUDA_TEST_LATE_H2D_PROOF naming a file in a fresh
# directory under PROOF_DIR that no other invocation shares. Without
# EXPECT_EXIT the test must exit 0 and the proof must hold "delayed <n>" with
# n > 0, or with FORWARDER the line below; a preload the loader ignored
# writes no proof. With EXPECT_EXIT the
# test must exit with that status and no proof is read. The fresh directory is
# removed before the verdict.
#
# With SKIP_EXIT the test may declare a capability missing by exiting with
# that status after a line that starts with "SKIP ". The test's output is then
# held until it exits and printed after a first line of the script's own: that
# SKIP line when the test declared a skip, else "late_h2d: test exited
# <status>". Either way the script fails, a declared skip included, so ctest
# reports a skip only through the SKIP_REGULAR_EXPRESSION "^SKIP " that
# LateH2dTests.cmake registers with SKIP_EXIT, which no text of the test can
# reach. A skip ends the script with no proof read; any other run continues
# as without SKIP_EXIT. SKIP_EXIT and EXPECT_EXIT exclude each other.
#
# FORWARDER names a shim that forwards the copies of a library this library
# cannot interpose (late_h2d_copies.cpp, "Forwarded copies"); it is preloaded
# after PRELOAD and must exist. FORWARDED names the origin the shim reports,
# letters, digits and underscores. A run that exits 0 must then prove
# "forwarded <origin> <intercepted> <delayed>" with delayed > 0 in place of
# n > 0: a test linked against a static CUDA runtime, as RMM's targets link
# it, makes no write of its own this library sees. Each requires the other.
if(NOT DEFINED PRELOAD OR NOT DEFINED PROOF_DIR)
  message(FATAL_ERROR "late_h2d: PRELOAD and PROOF_DIR are required")
endif()
if(DEFINED SKIP_EXIT AND DEFINED EXPECT_EXIT)
  message(FATAL_ERROR "late_h2d: SKIP_EXIT and EXPECT_EXIT exclude each other")
endif()
if(NOT EXISTS "${PRELOAD}")
  message(FATAL_ERROR "late_h2d: preload library ${PRELOAD} does not exist")
endif()
if(DEFINED FORWARDER OR DEFINED FORWARDED)
  if(NOT DEFINED FORWARDER OR NOT DEFINED FORWARDED)
    message(FATAL_ERROR "late_h2d: FORWARDER and FORWARDED require each other")
  endif()
  if(NOT FORWARDED MATCHES "^[A-Za-z0-9_]+$")
    message(FATAL_ERROR "late_h2d: FORWARDED '${FORWARDED}' is not a name of letters, digits and underscores")
  endif()
  if(NOT EXISTS "${FORWARDER}")
    message(FATAL_ERROR "late_h2d: forwarding shim ${FORWARDER} does not exist")
  endif()
  set(preloads "${PRELOAD}:${FORWARDER}")
else()
  set(preloads "${PRELOAD}")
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
  message(FATAL_ERROR "late_h2d: no test command after --")
endif()

file(MAKE_DIRECTORY "${PROOF_DIR}")
execute_process(
  COMMAND mktemp -d "${PROOF_DIR}/run.XXXXXXXXXX"
  OUTPUT_VARIABLE run_directory OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE made)
if(NOT made STREQUAL "0" OR NOT IS_DIRECTORY "${run_directory}")
  message(FATAL_ERROR "late_h2d: cannot create a proof directory under ${PROOF_DIR}")
endif()
set(PROOF "${run_directory}/proof")
set(held)
if(DEFINED SKIP_EXIT)
  set(held OUTPUT_VARIABLE output ERROR_VARIABLE output)
endif()
execute_process(
  COMMAND "${CMAKE_COMMAND}" -E env "LD_PRELOAD=${preloads}" "CUGEO_GEOMETRY_CUDA_TEST_LATE_H2D_PROOF=${PROOF}"
          CUDA_MODULE_LOADING=EAGER ${command}
  RESULT_VARIABLE status ${held})
set(proof_found FALSE)
set(proof "")
if(EXISTS "${PROOF}")
  set(proof_found TRUE)
  file(READ "${PROOF}" proof)
endif()
file(REMOVE_RECURSE "${run_directory}")

if(DEFINED EXPECT_EXIT)
  if(NOT status STREQUAL "${EXPECT_EXIT}")
    message(FATAL_ERROR "late_h2d: test exited ${status}, expected ${EXPECT_EXIT}")
  endif()
  return()
endif()
if(DEFINED SKIP_EXIT)
  if(status STREQUAL "${SKIP_EXIT}" AND output MATCHES "(^|\n)(SKIP [^\n]+)")
    message(NOTICE "${CMAKE_MATCH_2}\n${output}")
    message(FATAL_ERROR "late_h2d: test skipped")
  endif()
  message(NOTICE "late_h2d: test exited ${status}\n${output}")
  if(status STREQUAL "${SKIP_EXIT}")
    message(FATAL_ERROR "late_h2d: test exited ${status} without a line that starts with \"SKIP \"")
  endif()
endif()
if(NOT status STREQUAL "0")
  message(FATAL_ERROR "late_h2d: test exited ${status}")
endif()
if(NOT proof_found)
  message(FATAL_ERROR "late_h2d: no proof; the preload was not loaded or saw no CUDA call")
endif()
if(DEFINED FORWARDED)
  if(NOT proof MATCHES "(^|\n)forwarded ${FORWARDED} [0-9]+ ([0-9]+)\n" OR CMAKE_MATCH_2 EQUAL 0)
    message(FATAL_ERROR "late_h2d: no copy forwarded from ${FORWARDED} was delayed:\n${proof}")
  endif()
elseif(NOT proof MATCHES "^delayed ([0-9]+)\n" OR CMAKE_MATCH_1 EQUAL 0)
  message(FATAL_ERROR "late_h2d: no write by the test executable was delayed:\n${proof}")
endif()
message(STATUS "late_h2d proof:\n${proof}")
