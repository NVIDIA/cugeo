# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Compiles session_options_compile.cpp with CXX for each SESSION_OPTIONS_CASE.
# INCLUDES lists the include directories, separated by "|". Case 0 must
# compile without warnings; cases 1 to 4 must fail with a diagnostic naming
# semantic_profile.
string(REPLACE "|" ";" include_dirs "${INCLUDES}")
set(flags -std=c++20 -fsyntax-only)
foreach(dir IN LISTS include_dirs)
  list(APPEND flags "-I${dir}")
endforeach()
foreach(case RANGE 0 4)
  set(warnings "")
  if(case EQUAL 0)
    set(warnings -Wall -Wextra -Werror)
  endif()
  execute_process(COMMAND "${CXX}" ${flags} ${warnings} -DSESSION_OPTIONS_CASE=${case} "${SOURCE}"
    RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE output)
  if(case EQUAL 0)
    if(NOT status EQUAL 0)
      message(FATAL_ERROR "case 0, the designated form, does not compile:\n${output}")
    endif()
  elseif(status EQUAL 0)
    message(FATAL_ERROR "case ${case} compiles; it must not")
  elseif(NOT output MATCHES "semantic_profile")
    message(FATAL_ERROR "case ${case} fails for a reason other than its profile:\n${output}")
  endif()
endforeach()
message(STATUS "session_options: the designated form compiles; cases 1-4 do not")
