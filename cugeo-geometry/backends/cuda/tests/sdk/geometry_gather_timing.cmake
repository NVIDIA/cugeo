# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_geometry_gather_timing_smoke TARGET cugeo_geometry_cuda_geometry_gather_timing
  SOURCES benchmarks/geometry-gather/geometry_gather.cpp LANGUAGE CXX
  INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}"
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart
  ARGS --smoke LABELS gpu sdk benchmark RUN_SERIAL TIMEOUT 120)
cugeo_geometry_cuda_add_test(NAME sdk_geometry_gather_timing TARGET cugeo_geometry_cuda_geometry_gather_timing
  LABELS gpu sdk benchmark tier:on-demand RUN_SERIAL TIMEOUT 600)
cugeo_geometry_cuda_add_test(NAME sdk_geometry_gather_timing_mixed TARGET cugeo_geometry_cuda_geometry_gather_timing
  ARGS --mixed LABELS gpu sdk benchmark tier:on-demand RUN_SERIAL TIMEOUT 600)
