# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# cugeo_geometry_cuda_add_cuda_libraries_test(<test> <file>...)
#
# Registers ctest <test>, labelled gpu and dependency with a 60 s timeout, which
# runs check_cuda_libraries.cmake on each <file>, a path or a generator
# expression such as $<TARGET_FILE:...>, against the toolkit library directory
# of the CUDA runtime the build links: the directory of CUDA_cudart_LIBRARY,
# resolved. The first <file> is a build output, as the native suite requires of
# a CMake script's client.
include_guard(GLOBAL)

function(cugeo_geometry_cuda_add_cuda_libraries_test test)
  file(REAL_PATH "${CUDA_cudart_LIBRARY}" _runtime)
  get_filename_component(_toolkit "${_runtime}" DIRECTORY)
  add_test(NAME ${test} COMMAND "${CMAKE_COMMAND}" -DTOOLKIT=${_toolkit}
    -P "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/check_cuda_libraries.cmake" -- ${ARGN})
  set_tests_properties(${test} PROPERTIES LABELS "gpu;dependency" TIMEOUT 60)
endfunction()
