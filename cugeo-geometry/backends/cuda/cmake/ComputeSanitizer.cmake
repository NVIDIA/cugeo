# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The compute-sanitizer every sanitizer ctest runs, and the runner it runs
# under, for the SDK and for the components that build tests over it.
#
# CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER (cache, FILEPATH): the executable; found next
#   to the CUDA toolkit unless set.
# CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER_VERSION: its version as printed by
#   `--version` (for example 2025.4.1.0), or empty when it is absent. A found
#   sanitizer whose `--version` fails, or prints no "Version <x.y[.z...]>"
#   whose number ends at a space or the end of a line, fails the configure.
# CUGEO_GEOMETRY_CUDA_SANITIZER_FLOOR: the oldest version a sanitizer ctest runs.
#   Older versions report memcheck errors on correct cp.async.bulk copies with
#   cp_mask (fixed in 2026.2) and ignore_oob (fixed in 2026.2.1), which CUB's
#   scans issue on sm_100 and newer. Under an older sanitizer every sanitizer
#   ctest prints "SANITIZER VERSION REFUSED: <reason>" and fails.
# CUGEO_GEOMETRY_CUDA_SANITIZER_REFUSAL: empty, or, under the floor, the command
#   prefix of that refusal: a /bin/sh stub that prints it, exits 1 and ignores
#   the arguments after it. cugeo_geometry_cuda_sanitizer_command applies it. An entry
#   that runs the sanitizer by another command, or replaces it with a skip stub
#   of its own, puts ${CUGEO_GEOMETRY_CUDA_SANITIZER_REFUSAL} first in its COMMAND.
# CUGEO_GEOMETRY_CUDA_SANITIZER_RUNNER: run_compute_sanitizer.sh, which runs every
#   sanitizer ctest's sanitizer: `/bin/sh <runner> <sanitizer> <argument>...`.
# CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND: the command prefix of a sanitizer ctest, from
#   cugeo_geometry_cuda_sanitizer_command() without a minimum version;
#   CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND_SKIPS is TRUE when it is the skip stub.
#
# Sanitizer ctests are registered on every host. Without a usable sanitizer
# their command is a stub that prints "SKIP <reason>" and exits 77, and the
# test gets SKIP_RETURN_CODE 77, so the run reports a skip that
# tests/membership/skips/ must waive. The real sanitizer runs under the
# runner, which passes a run only on status 0 with one clean summary, repeats
# a run that failed to attach to the device once, and exits 75 when the repeat
# fails to attach too. A test that runs it has no skip code, and every
# non-zero exit, 77 included, fails it, unless the test names an external
# defect.
#
# An external defect is reproduced by a minimal program outside the repository.
# A named defect waives an entry only when its status and every signature match,
# every diagnostic is recognized, and the run's one summary, of its tool's kind,
# counts exactly the reports it printed. A clean entry passes. The gate accepts a skip
# only with the waiver line naming the declared defect.
include_guard(GLOBAL)

set(CUGEO_GEOMETRY_CUDA_SANITIZER_RUNNER "${CMAKE_CURRENT_LIST_DIR}/run_compute_sanitizer.sh" CACHE INTERNAL
  "run_compute_sanitizer.sh, the runner of every sanitizer ctest's sanitizer")

find_program(CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER compute-sanitizer
  HINTS "${CUDAToolkit_BIN_DIR}" "${CUDAToolkit_BIN_DIR}/../compute-sanitizer")
set(CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER_VERSION "")
if(CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER)
  execute_process(COMMAND "${CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER}" --version
    OUTPUT_VARIABLE _cugeo_geometry_cuda_sanitizer_version_text
    RESULT_VARIABLE _cugeo_geometry_cuda_sanitizer_version_result ERROR_QUIET)
  if(NOT _cugeo_geometry_cuda_sanitizer_version_result EQUAL 0)
    message(FATAL_ERROR "CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER=${CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER}: `--version` "
      "failed (${_cugeo_geometry_cuda_sanitizer_version_result}); repair it, or set CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER "
      "to a working compute-sanitizer")
  endif()
  if(NOT _cugeo_geometry_cuda_sanitizer_version_text MATCHES "Version ([0-9]+(\\.[0-9]+)+)([ \t\r\n]|$)")
    message(FATAL_ERROR "CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER=${CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER}: `--version` "
      "printed no \"Version <x.y[.z...]>\" line: ${_cugeo_geometry_cuda_sanitizer_version_text}; set "
      "CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER to a working compute-sanitizer")
  endif()
  set(CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER_VERSION "${CMAKE_MATCH_1}")
endif()
set(CUGEO_GEOMETRY_CUDA_SANITIZER_FLOOR 2026.2.1)
set(CUGEO_GEOMETRY_CUDA_SANITIZER_REFUSAL "")
if(CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER AND
   CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER_VERSION VERSION_LESS CUGEO_GEOMETRY_CUDA_SANITIZER_FLOOR)
  set(CUGEO_GEOMETRY_CUDA_SANITIZER_REFUSAL /bin/sh -c "echo \"SANITIZER VERSION REFUSED: ${CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER} is version ${CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER_VERSION}, and sanitizer ctests need ${CUGEO_GEOMETRY_CUDA_SANITIZER_FLOOR} or newer, set CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER to one\" && exit 1" refuse)
endif()

# cugeo_geometry_cuda_sanitizer_external_defect(<defect> TOOL <tool> EXIT <status>...
#   SIGNATURE <ere>...) declares the statuses the defect can exit with and the
# grep -E signatures of an entry's own output. Every diagnostic must match a
# signature, a benign line or a summary. Declaring a defect twice, or one
# status twice, is an error.
function(cugeo_geometry_cuda_sanitizer_external_defect defect)
  cmake_parse_arguments(PARSE_ARGV 1 _defect "" "TOOL" "EXIT;SIGNATURE")
  set(_call "cugeo_geometry_cuda_sanitizer_external_defect(${defect})")
  if(DEFINED _defect_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR "${_call}: unknown arguments: ${_defect_UNPARSED_ARGUMENTS}")
  endif()
  if(NOT defect MATCHES "^[a-z0-9][a-z0-9.-]*$")
    message(FATAL_ERROR "${_call}: a defect name is lower-case letters, digits, '.' and '-'")
  endif()
  foreach(_keyword TOOL EXIT SIGNATURE)
    if("${_defect_${_keyword}}" STREQUAL "")
      message(FATAL_ERROR "${_call}: needs ${_keyword}")
    endif()
  endforeach()
  if(NOT _defect_TOOL MATCHES "^(memcheck|racecheck|initcheck|synccheck)$")
    message(FATAL_ERROR "${_call}: TOOL is memcheck, racecheck, initcheck or synccheck, not ${_defect_TOOL}")
  endif()
  set(_statuses "")
  foreach(_status IN LISTS _defect_EXIT)
    if(NOT _status MATCHES "^[1-9][0-9]*$" OR _status GREATER 255)
      message(FATAL_ERROR "${_call}: EXIT is a status from 1 to 255, not ${_status}")
    endif()
    if(_status IN_LIST _statuses)
      message(FATAL_ERROR "${_call}: EXIT lists ${_status} twice")
    endif()
    list(APPEND _statuses "${_status}")
  endforeach()
  get_property(_declared GLOBAL PROPERTY CUGEO_GEOMETRY_CUDA_EXTERNAL_DEFECTS)
  if(defect IN_LIST _declared)
    message(FATAL_ERROR "${_call}: declared twice")
  endif()
  set_property(GLOBAL APPEND PROPERTY CUGEO_GEOMETRY_CUDA_EXTERNAL_DEFECTS "${defect}")
  set(_waiver --external-defect "${defect}")
  foreach(_status IN LISTS _statuses)
    list(APPEND _waiver --exit-status "${_status}")
  endforeach()
  foreach(_signature IN LISTS _defect_SIGNATURE)
    list(APPEND _waiver --signature "${_signature}")
  endforeach()
  set_property(GLOBAL PROPERTY "CUGEO_GEOMETRY_CUDA_EXTERNAL_DEFECT_${defect}_TOOL" "${_defect_TOOL}")
  set_property(GLOBAL PROPERTY "CUGEO_GEOMETRY_CUDA_EXTERNAL_DEFECT_${defect}_WAIVER" "${_waiver};--")
endfunction()

# compute-sanitizer 2026.4.0 racecheck reports a race in CUB's warpspeed
# (lookahead) DeviceScan on compute capability 10.x, for any element type, when
# a block reuses a shared-memory stage: the scan warps' stores to the stage
# against the next bulk copy into it. It is a false report: the stores reach
# the copy through bar.sync, the leader warp's fence.proxy.async and an
# mbarrier, and a proxy fence's cross-proxy effect composes with other
# synchronization (PTX ISA 9.5, 9.7.15.4), while the sanitizer asks for the
# fence in the storing thread. Remove when compute-sanitizer stops reporting
# the CUB-only reproducer kept outside the repository.
cugeo_geometry_cuda_sanitizer_external_defect(racecheck-cub-warpspeed-scan TOOL racecheck EXIT 9
  SIGNATURE
    [=[^========= Error: Race reported between Write access at void cuda::ptx::__[0-9]+::cp_async_bulk_ignore_oob<void>\(.*\)\+0x[0-9a-f]+ in cp_async_bulk\.h:[0-9]+$]=]
    [=[^=========     and Write access at void cub::_V_[0-9]+_SM(_[0-9]+)+::detail::warpspeed::squadStoreSmem<.*>\(cub::_V_[0-9]+_SM(_[0-9]+)+::detail::warpspeed::Squad, T1 \*, const T2 \(&\)\[T3\]\)\+0x[0-9a-f]+ in load_store\.cuh:[0-9]+ \[[0-9]+ hazards?\]$]=])

# cugeo_geometry_cuda_sanitizer_command(<out-var> [MIN_VERSION <version>]
#   [EXTERNAL_DEFECT <defect> TOOL <tool>]) sets <out-var> to
# `/bin/sh ${CUGEO_GEOMETRY_CUDA_SANITIZER_RUNNER} [<waiver> --] <sanitizer>`, or,
# when the sanitizer is absent or its version is older than <version>, to a
# /bin/sh stub that prints "SKIP <reason>", exits 77 and ignores the arguments
# after it. When the sanitizer is older than CUGEO_GEOMETRY_CUDA_SANITIZER_FLOOR, it
# is a stub that prints "SANITIZER VERSION REFUSED: <reason>" and exits 1.
# EXTERNAL_DEFECT adds the runner's waiver of <defect>, declared by
# cugeo_geometry_cuda_sanitizer_external_defect for <tool>, the --tool the caller
# passes after the command. It sets <out-var>_SKIPS to TRUE for the skip stub
# and for a waiver, and FALSE otherwise; give a test SKIP_RETURN_CODE 77 only
# when it is TRUE.
function(cugeo_geometry_cuda_sanitizer_command out)
  cmake_parse_arguments(PARSE_ARGV 1 _sanitizer "" "MIN_VERSION;EXTERNAL_DEFECT;TOOL" "")
  if(DEFINED _sanitizer_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR "cugeo_geometry_cuda_sanitizer_command: unknown arguments: ${_sanitizer_UNPARSED_ARGUMENTS}")
  endif()
  set(_waiver "")
  if(DEFINED _sanitizer_EXTERNAL_DEFECT OR DEFINED _sanitizer_TOOL)
    set(_defect "${_sanitizer_EXTERNAL_DEFECT}")
    get_property(_declared GLOBAL PROPERTY CUGEO_GEOMETRY_CUDA_EXTERNAL_DEFECTS)
    if(NOT _defect OR NOT _defect IN_LIST _declared)
      message(FATAL_ERROR "cugeo_geometry_cuda_sanitizer_command: EXTERNAL_DEFECT '${_defect}' is not declared by "
        "cugeo_geometry_cuda_sanitizer_external_defect")
    endif()
    get_property(_tool GLOBAL PROPERTY "CUGEO_GEOMETRY_CUDA_EXTERNAL_DEFECT_${_defect}_TOOL")
    if(NOT _sanitizer_TOOL STREQUAL _tool)
      message(FATAL_ERROR "cugeo_geometry_cuda_sanitizer_command: the external defect ${_defect} is a ${_tool} "
        "defect, not one of TOOL '${_sanitizer_TOOL}'")
    endif()
    get_property(_waiver GLOBAL PROPERTY "CUGEO_GEOMETRY_CUDA_EXTERNAL_DEFECT_${_defect}_WAIVER")
  endif()
  set(_reason "")
  if(NOT CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER)
    set(_reason "compute-sanitizer not found, set CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER")
  elseif(NOT CUGEO_GEOMETRY_CUDA_SANITIZER_REFUSAL STREQUAL "")
    set(${out} ${CUGEO_GEOMETRY_CUDA_SANITIZER_REFUSAL} PARENT_SCOPE)
    set(${out}_SKIPS FALSE PARENT_SCOPE)
    return()
  elseif(_sanitizer_MIN_VERSION AND
         NOT CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER_VERSION VERSION_GREATER_EQUAL _sanitizer_MIN_VERSION)
    set(_reason "${CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER} is version ${CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER_VERSION}, and this ctest needs ${_sanitizer_MIN_VERSION} or newer")
  endif()
  if(_reason)
    set(${out} /bin/sh -c "echo \"SKIP ${_reason}\" && exit 77" skip PARENT_SCOPE)
    set(${out}_SKIPS TRUE PARENT_SCOPE)
  else()
    set(${out} /bin/sh "${CUGEO_GEOMETRY_CUDA_SANITIZER_RUNNER}" ${_waiver} "${CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER}" PARENT_SCOPE)
    if(_waiver)
      set(${out}_SKIPS TRUE PARENT_SCOPE)
    else()
      set(${out}_SKIPS FALSE PARENT_SCOPE)
    endif()
  endif()
endfunction()
cugeo_geometry_cuda_sanitizer_command(CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND)

# cugeo_geometry_cuda_sanitizer_skips(<directory>): when CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND
# is the stub, gives every test labelled `sanitizer` in <directory> and its
# subdirectories SKIP_RETURN_CODE 77; otherwise it sets nothing. A test labelled
# `sanitizer` runs ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND}.
function(cugeo_geometry_cuda_sanitizer_skips directory)
  if(NOT CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND_SKIPS)
    return()
  endif()
  get_property(_tests DIRECTORY "${directory}" PROPERTY TESTS)
  foreach(_test IN LISTS _tests)
    get_test_property("${_test}" LABELS DIRECTORY "${directory}" _labels)
    if("sanitizer" IN_LIST _labels)
      set_tests_properties("${_test}" DIRECTORY "${directory}" PROPERTIES SKIP_RETURN_CODE 77)
    endif()
  endforeach()
  get_property(_subdirectories DIRECTORY "${directory}" PROPERTY SUBDIRECTORIES)
  foreach(_subdirectory IN LISTS _subdirectories)
    cugeo_geometry_cuda_sanitizer_skips("${_subdirectory}")
  endforeach()
endfunction()
