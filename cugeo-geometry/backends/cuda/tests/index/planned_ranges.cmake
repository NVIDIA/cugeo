# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The region-pair cursor's held bytes, CAPACITY declines and warm time under
# each strategy at large left sides (benchmarks/index-traversal/
# planned_ranges.cpp). Tier: the smoke, a left side past one 2^20-query
# plan, every merge, no timing asserted; 1 and 10 Mi left rows and the
# largest left side that fits on demand.
cugeo_geometry_cuda_add_test(NAME index_planned_ranges_smoke TARGET cugeo_geometry_cuda_planned_ranges
  SOURCES benchmarks/index-traversal/planned_ranges.cpp LANGUAGE CXX SOURCE_DIR
  LINK cugeo::geometry_cuda CUDA::cuda_driver
  ARGS --smoke LABELS gpu index RUN_SERIAL TIMEOUT 300)
cugeo_geometry_cuda_add_test(NAME index_planned_ranges_timing TARGET cugeo_geometry_cuda_planned_ranges
  ARGS --q 1,10 --reps 5 LABELS gpu index benchmark tier:on-demand RUN_SERIAL TIMEOUT 1800)
cugeo_geometry_cuda_add_test(NAME index_planned_ranges_fit TARGET cugeo_geometry_cuda_planned_ranges
  ARGS --fit LABELS gpu index benchmark tier:on-demand RUN_SERIAL TIMEOUT 1800)
