# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Wall time of convex hulls on few rows or groups of many vertices and on
# many small ones (benchmarks/hull-throughput). Tier: the smoke sizes every
# merge; the measured sizes on demand.
cugeo_geometry_cuda_add_test(NAME hull_throughput_smoke TARGET cugeo_geometry_cuda_hull_throughput
  SOURCES benchmarks/hull-throughput/hull_throughput.cpp LANGUAGE CXX
  INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/include"
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart
  ARGS --smoke LABELS gpu sdk point-hull RUN_SERIAL TIMEOUT 300)
cugeo_geometry_cuda_add_test(NAME hull_throughput_timing TARGET cugeo_geometry_cuda_hull_throughput
  ARGS --reps 7 LABELS gpu sdk point-hull tier:on-demand RUN_SERIAL TIMEOUT 1800)
