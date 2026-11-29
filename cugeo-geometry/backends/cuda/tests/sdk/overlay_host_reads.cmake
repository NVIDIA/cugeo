# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Wall time of the buffer, overlay and region-pair-area calls over all, 1%
# and 8 selected rows (benchmarks/overlay-host-reads). Tier: the smoke
# sizes every merge; the measured sizes on demand.
cugeo_geometry_cuda_add_test(NAME overlay_host_reads_smoke TARGET cugeo_geometry_cuda_overlay_host_reads
  SOURCES benchmarks/overlay-host-reads/overlay_host_reads.cpp LANGUAGE CXX
  INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/include"
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart
  ARGS --smoke LABELS gpu sdk geometry RUN_SERIAL TIMEOUT 300)
cugeo_geometry_cuda_add_test(NAME overlay_host_reads_timing TARGET cugeo_geometry_cuda_overlay_host_reads
  ARGS --reps 7 LABELS gpu sdk geometry tier:on-demand RUN_SERIAL TIMEOUT 1200)
