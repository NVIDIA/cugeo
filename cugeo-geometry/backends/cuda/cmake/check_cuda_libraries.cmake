# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# cmake -DTOOLKIT=<dir> -P check_cuda_libraries.cmake -- <file>...
#
# Whether each <file>, an executable or shared library, loads the CUDA
# libraries of the toolkit it was built with and the driver the kernel runs. In
# `ldd <file>`, each dependency is a "<name> => <path> (<address>)" row or,
# for the loader and a dependency named by absolute path, a "<path>
# (<address>)" row named by the path's file name. Every dependency whose name
# <dir> (the toolkit's targets/<arch>/lib) holds must resolve to that file,
# compared as resolved paths, and libcuda.so.1, which at least one <file>
# loads, must resolve to libcuda.so.<version>, where <version> is the loaded
# kernel module's (/proc/driver/nvidia/version): a forward-compatible libcuda,
# or another toolkit's runtime ahead of the build's on LD_LIBRARY_PATH, in the
# loader cache or named by path, fails.
#
# Prints each resolution it checked. Fails, after a line that starts "CUDA
# LIBRARY MISMATCH:" for each one that does not hold, also when ldd fails,
# prints a dependency it did not find or a row other than these and the vDSO
# row, a <file> resolves no library of the toolkit, no <file> resolves
# libcuda.so.1, or the kernel module's version cannot be read.
cmake_minimum_required(VERSION 3.28)

set(_files)
set(_after_separator FALSE)
math(EXPR _last "${CMAKE_ARGC} - 1")
foreach(_index RANGE ${_last})
  if(_after_separator)
    list(APPEND _files "${CMAKE_ARGV${_index}}")
  elseif(CMAKE_ARGV${_index} STREQUAL "--")
    set(_after_separator TRUE)
  endif()
endforeach()
if(NOT TOOLKIT OR NOT _files)
  message(FATAL_ERROR "usage: cmake -DTOOLKIT=<dir> -P check_cuda_libraries.cmake -- <file>...")
endif()

set(_mismatches)
set(_driver "")
if(EXISTS /proc/driver/nvidia/version)
  file(STRINGS /proc/driver/nvidia/version _version LIMIT_COUNT 1)
  string(REGEX MATCH "[ \t]([0-9]+\\.[0-9]+(\\.[0-9]+)?)[ \t]" _match "${_version}")
  set(_driver "${CMAKE_MATCH_1}")
endif()
if(_driver STREQUAL "")
  list(APPEND _mismatches "no kernel module version in /proc/driver/nvidia/version")
endif()

set(_cuda_files 0)
foreach(_file IN LISTS _files)
  execute_process(COMMAND ldd "${_file}" OUTPUT_VARIABLE _resolved ERROR_VARIABLE _error RESULT_VARIABLE _status)
  if(NOT _status EQUAL 0)
    list(APPEND _mismatches "ldd ${_file} failed: ${_error}")
    continue()
  endif()
  set(_toolkit_libraries 0)
  string(REGEX MATCHALL "[^\n]+" _lines "${_resolved}")
  foreach(_line IN LISTS _lines)
    if(_line MATCHES "^\t(linux-vdso|linux-gate)\\.so\\.1 \\(0x[0-9a-f]+\\)$")
      continue()
    elseif(_line MATCHES "^\t([^ ]+) => (/[^ ]+) \\(0x[0-9a-f]+\\)$")
      set(_name "${CMAKE_MATCH_1}")
      set(_path "${CMAKE_MATCH_2}")
    elseif(_line MATCHES "^\t(/[^ ]+) \\(0x[0-9a-f]+\\)$")
      set(_path "${CMAKE_MATCH_1}")
      get_filename_component(_name "${_path}" NAME)
    elseif(_line MATCHES "^\t([^ ]+) => not found$")
      list(APPEND _mismatches "${_file} finds no ${CMAKE_MATCH_1}")
      continue()
    else()
      list(APPEND _mismatches "${_file}: ldd row not recognized: ${_line}")
      continue()
    endif()
    if(_name STREQUAL "libcuda.so.1")
      math(EXPR _cuda_files "${_cuda_files} + 1")
      message("${_file}: ${_name} => ${_path}")
      file(REAL_PATH "${_path}" _real)
      get_filename_component(_real_name "${_real}" NAME)
      if(NOT _real_name STREQUAL "libcuda.so.${_driver}")
        list(APPEND _mismatches
          "${_file} loads ${_name} from ${_path}, not the libcuda.so.${_driver} of the loaded kernel module")
      endif()
    elseif(EXISTS "${TOOLKIT}/${_name}")
      math(EXPR _toolkit_libraries "${_toolkit_libraries} + 1")
      message("${_file}: ${_name} => ${_path}")
      file(REAL_PATH "${_path}" _real)
      file(REAL_PATH "${TOOLKIT}/${_name}" _expected)
      if(NOT _real STREQUAL _expected)
        list(APPEND _mismatches "${_file} loads ${_name} from ${_path}, not from the toolkit's ${TOOLKIT}")
      endif()
    endif()
  endforeach()
  if(_toolkit_libraries EQUAL 0)
    list(APPEND _mismatches "${_file} resolves no library of the toolkit's ${TOOLKIT}")
  endif()
endforeach()
if(_cuda_files EQUAL 0)
  list(APPEND _mismatches "no file resolves libcuda.so.1")
endif()

foreach(_mismatch IN LISTS _mismatches)
  message("CUDA LIBRARY MISMATCH: ${_mismatch}")
endforeach()
if(_mismatches)
  message(FATAL_ERROR "the CUDA libraries above do not resolve as built")
endif()
