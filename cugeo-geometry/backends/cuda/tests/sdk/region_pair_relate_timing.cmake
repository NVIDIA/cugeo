# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The relate timing benchmark: its smallest fixtures once every merge, so
# that it and its fixture answers cannot rot; the timed sizes on demand.
cugeo_geometry_cuda_add_test(NAME sdk_region_pair_relate_timing_smoke TARGET cugeo_geometry_cuda_sdk_region_pair_relate_timing
  SOURCES tests/sdk/region_pair_relate_timing.cpp LANGUAGE CXX LINK cugeo::geometry_cuda CUDA::cuda_driver
  ARGS --smoke LABELS gpu sdk region-predicate cursor RUN_SERIAL TIMEOUT 180)
cugeo_geometry_cuda_add_test(NAME sdk_region_pair_relate_timing ARGS --repetitions 5
  LABELS gpu sdk region-predicate cursor tier:on-demand RUN_SERIAL TIMEOUT 3600)
