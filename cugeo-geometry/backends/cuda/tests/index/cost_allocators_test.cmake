# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The pooled-device allocator's contract (benchmarks/index-traversal/
# cost_allocators_test.cpp). Tier: lifecycle, its available against the
# driver's reserve, the reserve released and the pool's bound, every merge;
# pressure, its idle reserve released when an allocation outside it would
# be refused and a request over the pool's bound refused, on demand, since
# it fills most of the device.
cugeo_geometry_cuda_add_test(TARGET cugeo_geometry_cuda_cost_allocators_test
  SOURCES benchmarks/index-traversal/cost_allocators_test.cpp LANGUAGE CXX SOURCE_DIR
  LINK cugeo::geometry_cuda CUDA::cuda_driver NO_TEST)
cugeo_geometry_cuda_add_test(NAME index_cost_allocators_lifecycle TARGET cugeo_geometry_cuda_cost_allocators_test
  ARGS lifecycle LABELS gpu index RUN_SERIAL TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME index_cost_allocators_pressure TARGET cugeo_geometry_cuda_cost_allocators_test
  ARGS pressure LABELS gpu index benchmark tier:on-demand RUN_SERIAL TIMEOUT 120)
