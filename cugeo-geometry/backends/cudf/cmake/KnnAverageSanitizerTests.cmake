# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ctest registration of the KNN AVG sanitizer entries.
#
# cugeo_geometry_cudf_knn_average_sanitizer_tests(CUDA_VERSION <version>
#                                          ARCHITECTURES <arch>...)
# registers cugeo_geometry_cudf_live_point_region_knn_average_<test>_test_<tool> for
# top_k and order under memcheck, racecheck and synccheck, and top_k_tolerance
# (the top_k binary with --tolerance) under memcheck, and
# cugeo_geometry_cudf_live_stage_knn_top_k_index_test_memcheck: the stage's fast-path
# target index held across frames (reuse, release on a new target, spill,
# finish, a prepared geometry object's target) under memcheck with
# --leak-check full. Each runs ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND}
# (ComputeSanitizer.cmake, included first) with --error-exitcode 9 over the
# targets cugeo_geometry_cudf_live_point_region_knn_average_top_k_test,
# cugeo_geometry_cudf_live_point_region_knn_average_order_test and
# cugeo_geometry_cudf_live_stage_knn_top_k_index_test, which must exist.
# <version> is the CUDA compiler's version and <arch> the CUDA architectures
# the binaries are built for.
#
# The entries cover the KNN AVG kernels, the libcudf and CUB passes around
# them and the SDK nearest and kNN-bound kernels, which share memory and use
# warp collectives; the tolerance entry runs the exact group fold of
# --tolerance. Tier: the TopK memcheck and synccheck, the order synccheck
# and the stage index memcheck every merge; the rest nightly, for cost (on
# an RTX 6000 Ada about 70 s for the TopK racecheck, 200 s for the order
# memcheck and 1,550 s for the order racecheck).
#
# compute-sanitizer memcheck stops cub::DeviceTopK with an illegal
# instruction in sm_103 code from nvcc 13.2 or newer, which carries the
# Blackwell BSYNC workaround; the code runs correctly without it. With
# <version> 13.2 or newer and an <arch> of 103, both memcheck entries of the
# top_k binary and the stage index memcheck, which runs the same kernel, are
# a stub that prints "SKIP <reason>" and exits 77, with SKIP_RETURN_CODE 77,
# unless the sanitizer is under CUGEO_GEOMETRY_CUDA_SANITIZER_FLOOR, when they fail
# with its refusal. Remove the stub when a compute-sanitizer without the
# defect is the gate's.
#
# cugeo_geometry_cudf_topk_memcheck_defect(<out> CUDA_VERSION <version>
#                                   ARCHITECTURES <arch>...)
# sets <out> TRUE in the caller's scope when that defect applies, <version>
# 13.2 or newer with an <arch> of 103, and FALSE otherwise.
include_guard(GLOBAL)
include("${CMAKE_CURRENT_LIST_DIR}/CugeoGeometryCudfTest.cmake")

function(cugeo_geometry_cudf_topk_memcheck_defect out)
  cmake_parse_arguments(PARSE_ARGV 1 _defect "" "CUDA_VERSION" "ARCHITECTURES")
  set(_applies FALSE)
  if(_defect_CUDA_VERSION VERSION_GREATER_EQUAL 13.2)
    foreach(_arch IN LISTS _defect_ARCHITECTURES)
      if(_arch MATCHES "^103")
        set(_applies TRUE)
      endif()
    endforeach()
  endif()
  set(${out} ${_applies} PARENT_SCOPE)
endfunction()

function(cugeo_geometry_cudf_knn_average_sanitizer_tests)
  cmake_parse_arguments(PARSE_ARGV 0 _knn "" "CUDA_VERSION" "ARCHITECTURES")
  cugeo_geometry_cudf_topk_memcheck_defect(_topk_memcheck_defect CUDA_VERSION "${_knn_CUDA_VERSION}"
                                    ARCHITECTURES ${_knn_ARCHITECTURES})
  foreach(_knn_test top_k order top_k_tolerance)
    set(_knn_tools memcheck racecheck synccheck)
    set(_knn_binary cugeo_geometry_cudf_live_point_region_knn_average_${_knn_test}_test)
    set(_knn_args)
    if(_knn_test STREQUAL "top_k_tolerance")
      set(_knn_tools memcheck)
      set(_knn_binary cugeo_geometry_cudf_live_point_region_knn_average_top_k_test)
      set(_knn_args --tolerance)
    endif()
    foreach(_tool IN LISTS _knn_tools)
      set(_name cugeo_geometry_cudf_live_point_region_knn_average_${_knn_test}_test_${_tool})
      if(_topk_memcheck_defect AND _tool STREQUAL "memcheck" AND
         _knn_binary STREQUAL "cugeo_geometry_cudf_live_point_region_knn_average_top_k_test")
        add_test(NAME ${_name} COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_REFUSAL} /bin/sh -c
          "echo \"SKIP compute-sanitizer memcheck stops cub::DeviceTopK with an illegal instruction on sm_103 code from nvcc ${_knn_CUDA_VERSION}\" && exit 77")
        set_tests_properties(${_name} PROPERTIES
          LABELS "gpu;q12;sanitizer" TIMEOUT 60 SKIP_RETURN_CODE 77)
        continue()
      endif()
      add_test(NAME ${_name}
        COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool ${_tool} --error-exitcode 9
                $<TARGET_FILE:${_knn_binary}> ${_knn_args})
      set_tests_properties(${_name} PROPERTIES
        LABELS "gpu;q12;sanitizer" RUN_SERIAL TRUE TIMEOUT 3600)
      if(CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND_SKIPS)
        set_tests_properties(${_name} PROPERTIES SKIP_RETURN_CODE 77)
      endif()
    endforeach()
  endforeach()
  # Through cugeo_geometry_cudf_add_test_command, which runs a --leak-check full
  # entry with libcudf's pinned pool sizes 0 (_cugeo_geometry_cudf_add_entry in
  # CugeoGeometryCudfTest.cmake).
  if(_topk_memcheck_defect)
    cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_knn_top_k_index_test_memcheck
      COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_REFUSAL} /bin/sh -c
        "echo \"SKIP compute-sanitizer memcheck stops cub::DeviceTopK with an illegal instruction on sm_103 code from nvcc ${_knn_CUDA_VERSION}\" && exit 77"
      LABELS gpu sanitizer TIMEOUT 60 SKIP_RETURN_CODE 77)
  else()
    set(_index_skip)
    if(CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND_SKIPS)
      set(_index_skip SKIP_RETURN_CODE 77)
    endif()
    cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_knn_top_k_index_test_memcheck
      COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full
              --error-exitcode 9 $<TARGET_FILE:cugeo_geometry_cudf_live_stage_knn_top_k_index_test>
      LABELS gpu sanitizer RUN_SERIAL TIMEOUT 900 ${_index_skip})
  endif()
  set_property(TEST cugeo_geometry_cudf_live_point_region_knn_average_top_k_test_racecheck
                    cugeo_geometry_cudf_live_point_region_knn_average_order_test_memcheck
                    cugeo_geometry_cudf_live_point_region_knn_average_order_test_racecheck
                    cugeo_geometry_cudf_live_point_region_knn_average_top_k_tolerance_test_memcheck
    APPEND PROPERTY LABELS tier:nightly)
endfunction()
