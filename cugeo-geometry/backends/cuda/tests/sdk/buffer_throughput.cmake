# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Wall time, peak memory and host reads of buffer calls on small,
# selected, large-magnitude, large and self-overlapping rows
# (benchmarks/buffer-throughput). Tier: the smoke sizes every merge; the
# measured sizes on demand.
cugeo_geometry_cuda_add_test(NAME buffer_throughput_smoke TARGET cugeo_geometry_cuda_buffer_throughput
  SOURCES benchmarks/buffer-throughput/buffer_throughput.cpp LANGUAGE CXX
  INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/include"
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart
  ARGS --smoke LABELS gpu sdk buffer RUN_SERIAL TIMEOUT 300)
cugeo_geometry_cuda_add_test(NAME buffer_throughput_timing TARGET cugeo_geometry_cuda_buffer_throughput
  ARGS --reps 7 LABELS gpu sdk buffer tier:on-demand RUN_SERIAL TIMEOUT 1800)
