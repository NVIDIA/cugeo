# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# cugeo_geometry_cuda_late_h2d_test(<name> <target> [ARGS <argument>...] [EXPECT_EXIT <status>]
#   [SKIP_EXIT <status>] [FORWARDER <shim target> FORWARDED <origin>] [LABELS <label>...]
#   [ENVIRONMENT <entry>...] TIMEOUT <seconds>)
# registers ctest <name>: <target> runs with <arguments> under RunLateH2d.cmake
# beside it, preloading the cugeo_geometry_cuda_late_h2d_copies target, and <target>
# depends on every preloaded target. In a component built against an
# installed SDK, the first call defines that target from the source and export
# map test_support installs in ../src beside this file, so every preload is a
# build output of the tree that runs it. With SKIP_EXIT, ctest reports the
# entry skipped exactly when the test exits <status> after a line that starts
# with "SKIP ". FORWARDER preloads <shim target> as well, and the run must
# then prove that it delayed a copy forwarded from <origin> in place of a
# write of <target>'s own (RunLateH2d.cmake); each requires the other.
function(cugeo_geometry_cuda_late_h2d_test name target)
  cmake_parse_arguments(PARSE_ARGV 2 late "" "EXPECT_EXIT;SKIP_EXIT;TIMEOUT;FORWARDER;FORWARDED"
    "ARGS;LABELS;ENVIRONMENT")
  if(DEFINED late_FORWARDER AND NOT DEFINED late_FORWARDED OR
     DEFINED late_FORWARDED AND NOT DEFINED late_FORWARDER)
    message(FATAL_ERROR "cugeo_geometry_cuda_late_h2d_test(${name}): FORWARDER and FORWARDED require each other")
  endif()
  if(NOT TARGET cugeo_geometry_cuda_late_h2d_copies)
    set(installed "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src")
    add_library(cugeo_geometry_cuda_late_h2d_copies SHARED "${installed}/late_h2d_copies.cpp")
    target_compile_features(cugeo_geometry_cuda_late_h2d_copies PRIVATE cxx_std_17)
    target_link_libraries(cugeo_geometry_cuda_late_h2d_copies PRIVATE CUDA::cudart CUDA::cuda_driver
      ${CMAKE_DL_LIBS} cugeo::geometry_cuda_test_support)
    target_link_options(cugeo_geometry_cuda_late_h2d_copies PRIVATE
      "LINKER:--version-script=${installed}/injector-exports.map")
    set_property(TARGET cugeo_geometry_cuda_late_h2d_copies APPEND PROPERTY LINK_DEPENDS
      "${installed}/injector-exports.map")
  endif()
  add_dependencies(${target} cugeo_geometry_cuda_late_h2d_copies ${late_FORWARDER})
  set(expect)
  if(DEFINED late_EXPECT_EXIT)
    set(expect "-DEXPECT_EXIT=${late_EXPECT_EXIT}")
  endif()
  set(skip)
  if(DEFINED late_SKIP_EXIT)
    set(skip "-DSKIP_EXIT=${late_SKIP_EXIT}")
  endif()
  set(forward)
  set(required "$<TARGET_FILE:cugeo_geometry_cuda_late_h2d_copies>")
  if(DEFINED late_FORWARDER)
    set(forward "-DFORWARDER=$<TARGET_FILE:${late_FORWARDER}>" "-DFORWARDED=${late_FORWARDED}")
    list(APPEND required "$<TARGET_FILE:${late_FORWARDER}>")
  endif()
  add_test(NAME ${name}
    COMMAND "${CMAKE_COMMAND}" "-DPRELOAD=$<TARGET_FILE:cugeo_geometry_cuda_late_h2d_copies>"
            "-DPROOF_DIR=${CMAKE_CURRENT_BINARY_DIR}/late_h2d" ${expect} ${skip} ${forward}
            -P "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/RunLateH2d.cmake" -- $<TARGET_FILE:${target}> ${late_ARGS})
  set_tests_properties(${name} PROPERTIES LABELS "${late_LABELS}" RUN_SERIAL TRUE TIMEOUT ${late_TIMEOUT}
    REQUIRED_FILES "${required}"
    FAIL_REGULAR_EXPRESSION "cannot be preloaded"
    ENVIRONMENT "${late_ENVIRONMENT}")
  if(DEFINED late_SKIP_EXIT)
    set_tests_properties(${name} PROPERTIES SKIP_REGULAR_EXPRESSION "^SKIP ")
  endif()
endfunction()
