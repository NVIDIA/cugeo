# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The region-pair candidate cost rows (benchmarks/index-traversal/
# candidate_cost_rows.cpp): every strategy the test knob forces, through the
# public SDK, with its telemetry and pair bags checked. Tier: the three-shape
# smoke under each allocator configuration, the pooled-device smoke under
# memcheck with its leak check, and the bound check every merge,
# no timing asserted; the crossing grid the build rule is checked on, under
# the pooled-device configuration it is graded on, on demand in one
# exclusive window.
cugeo_geometry_cuda_add_test(TARGET cugeo_geometry_cuda_candidate_cost_rows
  SOURCES benchmarks/index-traversal/candidate_cost_rows.cpp LANGUAGE CXX SOURCE_DIR
  LINK cugeo::geometry_cuda CUDA::cuda_driver NO_TEST)
cugeo_geometry_cuda_add_test(NAME index_candidate_cost_rows_smoke TARGET cugeo_geometry_cuda_candidate_cost_rows
  ARGS --grid smoke --allocators none LABELS gpu index RUN_SERIAL TIMEOUT 300)
cugeo_geometry_cuda_add_test(NAME index_candidate_cost_rows_smoke_pooled_device
  TARGET cugeo_geometry_cuda_candidate_cost_rows ARGS --grid smoke --allocators pooled-device
  LABELS gpu index RUN_SERIAL TIMEOUT 300)
cugeo_geometry_cuda_add_test(NAME index_candidate_cost_rows_smoke_pooled_device
  TARGET cugeo_geometry_cuda_candidate_cost_rows SANITIZERS memcheck LEAK_CHECK
  ARGS --grid smoke --allocators pooled-device LABELS gpu index TIMEOUT 900)
cugeo_geometry_cuda_add_test(NAME index_candidate_cost_rows_crossing TARGET cugeo_geometry_cuda_candidate_cost_rows
  ARGS --grid crossing --allocators pooled-device
  LABELS gpu index benchmark tier:on-demand RUN_SERIAL TIMEOUT 10800)
