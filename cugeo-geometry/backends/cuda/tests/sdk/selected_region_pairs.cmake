# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_selected_region_pairs SOURCES tests/sdk/selected_region_pairs.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda cugeo::geometry_cuda_test_support CUDA::cuda_driver CUDA::cudart Threads::Threads
  ${CUGEO_GEOMETRY_CUDA_CCCL_TARGET} LABELS gpu sdk region-predicate RUN_SERIAL TIMEOUT 180)
cugeo_geometry_cuda_add_test(NAME sdk_selected_region_pairs_measure TARGET cugeo_geometry_cuda_sdk_selected_region_pairs
  ARGS --measure all LABELS gpu sdk region-predicate tier:on-demand RUN_SERIAL TIMEOUT 180)
cugeo_geometry_cuda_add_test(NAME sdk_selected_region_pairs_grid_wrap TARGET cugeo_geometry_cuda_sdk_selected_region_pairs
  LABELS gpu sdk region-predicate RUN_SERIAL TIMEOUT 180 ENVIRONMENT CUGEO_GEOMETRY_CUDA_TEST_REGION_PAIR_GRID_BLOCKS=1)
cugeo_geometry_cuda_add_test(NAME sdk_selected_region_pairs TARGET cugeo_geometry_cuda_sdk_selected_region_pairs
  SANITIZERS memcheck LEAK_CHECK ARGS --fixture LABELS gpu sdk region-predicate RUN_SERIAL TIMEOUT 900)
# The sanitizer's collection library faults during a queued CUB scan launch;
# whether the fault is SIGBUS (7) or SIGSEGV (11) follows the target's memory
# layout. Until the sanitizer is fixed, this synccheck entry checks nothing
# after the first such launch.
cugeo_geometry_cuda_sanitizer_external_defect(synccheck-queued-cccl-scans TOOL synccheck EXIT 7 11
  SIGNATURE "^========= Error: process didn't terminate successfully$"
            "^========= Target application returned an error$"
            "^========= ERROR SUMMARY: 0 errors$")
cugeo_geometry_cuda_add_test(NAME sdk_selected_region_pairs TARGET cugeo_geometry_cuda_sdk_selected_region_pairs
  SANITIZERS initcheck synccheck EXTERNAL_DEFECTS synccheck-queued-cccl-scans
  ARGS --fixture LABELS gpu sdk region-predicate RUN_SERIAL TIMEOUT 900)
cugeo_geometry_cuda_add_test(NAME sdk_selected_region_pairs TARGET cugeo_geometry_cuda_sdk_selected_region_pairs
  SANITIZERS racecheck ARGS --fixture LABELS gpu sdk region-predicate tier:nightly RUN_SERIAL TIMEOUT 900)
