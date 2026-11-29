# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# cmake -DCHECK=<cmake/check_cuda_libraries.cmake> -DWORK_DIR=<dir>
#       -P check_cuda_libraries_cases.cmake
#
# Runs CHECK on one file through an ldd that prints each case's planted rows,
# over a planted toolkit, a planted libcuda of the loaded kernel module's
# version and a planted other toolkit and driver under WORK_DIR, and fails
# unless each case passes or fails as listed, and each failure names the
# planted row.
foreach(_variable IN ITEMS CHECK WORK_DIR)
  if(NOT DEFINED ${_variable})
    message(FATAL_ERROR "${_variable} is required")
  endif()
endforeach()
file(STRINGS /proc/driver/nvidia/version _version LIMIT_COUNT 1)
string(REGEX MATCH "[ \t]([0-9]+\\.[0-9]+(\\.[0-9]+)?)[ \t]" _match "${_version}")
if(NOT CMAKE_MATCH_1)
  message(FATAL_ERROR "no kernel module version in /proc/driver/nvidia/version")
endif()

file(REMOVE_RECURSE "${WORK_DIR}")
set(_toolkit "${WORK_DIR}/toolkit")
set(_driver "${WORK_DIR}/driver")
set(_other "${WORK_DIR}/other")
file(MAKE_DIRECTORY "${_toolkit}" "${_driver}" "${_other}")
file(TOUCH "${_toolkit}/libcudart.so.13" "${_other}/libcudart.so.13"
  "${_driver}/libcuda.so.${CMAKE_MATCH_1}" "${_other}/libcuda.so.1.0.0")
file(CREATE_LINK "libcuda.so.${CMAKE_MATCH_1}" "${_driver}/libcuda.so.1" SYMBOLIC)
file(CREATE_LINK "libcuda.so.1.0.0" "${_other}/libcuda.so.1" SYMBOLIC)

set(_vdso "\tlinux-vdso.so.1 (0x00007ffd5c3f1000)\n")
set(_cudart "\tlibcudart.so.13 => ${_toolkit}/libcudart.so.13 (0x00007f3a10000000)\n")
set(_cuda "\tlibcuda.so.1 => ${_driver}/libcuda.so.1 (0x00007f3a0e000000)\n")
set(_libc "\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x00007f3a0dc00000)\n")
set(_loader "\t/lib64/ld-linux-x86-64.so.2 (0x00007f3a12000000)\n")
set(_built "${_vdso}${_cudart}${_cuda}${_libc}${_loader}")

# Each case: its expected status (0 pass, 1 fail), its ldd rows and what a
# failure must name.
set(_cases built path_other_toolkit path_other_driver other_toolkit other_driver
  not_found unrecognized no_toolkit_library no_libcuda)
set(_built_expect 0)
set(_built_rows "${_built}")
set(_path_other_toolkit_expect 1)
set(_path_other_toolkit_rows "${_built}\t${_other}/libcudart.so.13 (0x00007f3a13000000)\n")
set(_path_other_toolkit_named "loads libcudart.so.13 from ${_other}/libcudart.so.13")
set(_path_other_driver_expect 1)
set(_path_other_driver_rows "${_built}\t${_other}/libcuda.so.1 (0x00007f3a13000000)\n")
set(_path_other_driver_named "loads libcuda.so.1 from ${_other}/libcuda.so.1")
set(_other_toolkit_expect 1)
set(_other_toolkit_rows "${_vdso}\tlibcudart.so.13 => ${_other}/libcudart.so.13 (0x00007f3a10000000)\n${_cuda}")
set(_other_toolkit_named "loads libcudart.so.13 from ${_other}/libcudart.so.13")
set(_other_driver_expect 1)
set(_other_driver_rows "${_vdso}${_cudart}\tlibcuda.so.1 => ${_other}/libcuda.so.1 (0x00007f3a0e000000)\n")
set(_other_driver_named "loads libcuda.so.1 from ${_other}/libcuda.so.1")
set(_not_found_expect 1)
set(_not_found_rows "${_built}\tlibcublas.so.13 => not found\n")
set(_not_found_named "finds no libcublas.so.13")
set(_unrecognized_expect 1)
set(_unrecognized_rows "${_built}\tlibcublas.so.13 (0x00007f3a13000000)\n")
set(_unrecognized_named "ldd row not recognized: \tlibcublas.so.13 (0x00007f3a13000000)")
set(_no_toolkit_library_expect 1)
set(_no_toolkit_library_rows "${_vdso}${_cuda}${_libc}")
set(_no_toolkit_library_named "resolves no library of the toolkit's ${_toolkit}")
set(_no_libcuda_expect 1)
set(_no_libcuda_rows "${_vdso}${_cudart}${_libc}")
set(_no_libcuda_named "no file resolves libcuda.so.1")

set(_failures)
set(_path "$ENV{PATH}")
foreach(_case IN LISTS _cases)
  set(_bin "${WORK_DIR}/${_case}")
  file(WRITE "${_bin}/rows" "${_${_case}_rows}")
  file(WRITE "${_bin}/ldd" "#!/bin/sh\ncat '${_bin}/rows'\n")
  file(CHMOD "${_bin}/ldd" PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE)
  set(ENV{PATH} "${_bin}:${_path}")
  execute_process(COMMAND "${CMAKE_COMMAND}" -DTOOLKIT=${_toolkit} -P "${CHECK}" -- "${_bin}/client"
    OUTPUT_VARIABLE _out ERROR_VARIABLE _err RESULT_VARIABLE _status)
  set(ENV{PATH} "${_path}")
  if(NOT _status EQUAL 0)
    set(_status 1)
  endif()
  if(NOT _status EQUAL _${_case}_expect)
    list(APPEND _failures "${_case}: exit ${_status}, expected ${_${_case}_expect}:\n${_out}${_err}")
  elseif(_status EQUAL 1)
    string(FIND "${_err}" "CUDA LIBRARY MISMATCH: " _mismatch)
    string(FIND "${_err}" "${_${_case}_named}" _named)
    if(_mismatch EQUAL -1 OR _named EQUAL -1)
      list(APPEND _failures "${_case}: no mismatch naming '${_${_case}_named}':\n${_err}")
    endif()
  endif()
endforeach()
if(_failures)
  string(REPLACE ";" "\n" _failures "${_failures}")
  message(FATAL_ERROR "check_cuda_libraries.cmake cases failed:\n${_failures}")
endif()
list(LENGTH _cases _count)
message("all ${_count} check_cuda_libraries.cmake cases hold")
