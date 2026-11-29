# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# compute-sanitizer memcheck stops cub::DeviceTopK::MaxKeys<double> with an
# illegal instruction in sm_103 code (CCCL 3.5, nvcc 13.4); the same call
# returns the right keys unsanitized. A CUDA and CCCL program without cuGeo
# code, kept outside the repository, reproduces it. The sticky error fails
# every later call, so the run prints one report for the failing call and one
# for each call after it, and their number follows the live allocations:
# every report is an illegal instruction (error 715) or the sticky error that
# follows it, and the host frames are free text. Remove when that program runs
# clean under memcheck.
cugeo_geometry_cuda_sanitizer_external_defect(cub-device-topk-memcheck TOOL memcheck EXIT 9
  SIGNATURE
    [=[^========= Program hit (cudaErrorIllegalInstruction|CUDA_ERROR_ILLEGAL_INSTRUCTION) \(error 715\) due to "an illegal instruction was encountered" on CUDA API call to [A-Za-z0-9_]+\.$]=]
    [=[^========= CUDA API Error: Sticky error detected$]=]
    [=[^=========     Saved host backtrace up to driver entry point at error$]=]
    [=[^=========         Host Frame: auto cub::(_V_[0-9]+_SM(_[0-9]+)+::)?detail::topk::dispatch<\(cub::(_V_[0-9]+_SM(_[0-9]+)+::)?detail::topk::select\)1, double const\*, .*\[0x[0-9a-f]+\] in cugeo_geometry_cudf_live_stage_knn_top_k_test$]=]
    [=[^=========         Host Frame: cudaError cub::(_V_[0-9]+_SM(_[0-9]+)+::)?DeviceTopK::MaxKeys<double const\*, .*\[0x[0-9a-f]+\] in cugeo_geometry_cudf_live_stage_knn_top_k_test$]=]
    [=[^=========         Host Frame: .* \[0x[0-9a-f]+\] in [^ ]+$]=]
    [=[^=========         Host Frame: +\[0x[0-9a-f]+\] in [^ ]+$]=]
    [=[^========= Error: process didn't terminate successfully$]=]
    [=[^========= Target application returned an error$]=]
)
cugeo_geometry_cuda_sanitizer_command(_target_partitions_memcheck
  EXTERNAL_DEFECT cub-device-topk-memcheck TOOL memcheck)
set(_target_partitions_memcheck_skip)
if(_target_partitions_memcheck_SKIPS)
  set(_target_partitions_memcheck_skip SKIP_RETURN_CODE 77)
endif()
# memcheck with leak checking over a KNN TopK chain's target partitions:
# each query frame's search of every partition, the selected pairs folded
# into the aggregate state, the target rows a target-column AVG reads, and
# a stream of no partition. About 2.5 minutes when clean, so nightly.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_knn_top_k_test_target_partitions_memcheck
  COMMAND ${_target_partitions_memcheck} --tool memcheck --leak-check full
          --error-exitcode 9 $<TARGET_FILE:cugeo_geometry_cudf_live_stage_knn_top_k_test>
          target_partitions_reduced
  LABELS gpu sanitizer tier:nightly TIMEOUT 1800
  ${_target_partitions_memcheck_skip})
# memcheck with leak checking over a constant (scalar) group key under the
# KNN_JOIN group bound, resident and streamed with its replay, every
# branch-and-bound attempt declined (its cub::DeviceTopK is the defect
# above): the key ids the certificate and the held rows' membership read
# stay backed by the materialized key column.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_knn_top_k_test_scalar_key_memcheck
  COMMAND ${_target_partitions_memcheck} --tool memcheck --leak-check full
          --error-exitcode 9 $<TARGET_FILE:cugeo_geometry_cudf_live_stage_knn_top_k_test>
          scalar_key_declined
  LABELS gpu sanitizer TIMEOUT 900
  ${_target_partitions_memcheck_skip})
