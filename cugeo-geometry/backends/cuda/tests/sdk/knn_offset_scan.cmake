# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# A copy of the nearest assemble's one-block offset scan against a
# device-wide scan, both checked against a host exclusive sum
# (benchmarks/knn-offset-scan). The smoke sizes guard both scans every
# merge; the full sizes are the timing run.
cugeo_geometry_cuda_add_test(NAME sdk_knn_offset_scan_smoke TARGET cugeo_geometry_cuda_knn_offset_scan
  SOURCES benchmarks/knn-offset-scan/offset_scan.cu LANGUAGE CUDA LINK CUDA::cudart
  ARGS --smoke LABELS gpu sdk nearest RUN_SERIAL TIMEOUT 120)
cugeo_geometry_cuda_add_test(NAME sdk_knn_offset_scan_benchmark TARGET cugeo_geometry_cuda_knn_offset_scan
  LABELS gpu sdk nearest benchmark tier:on-demand RUN_SERIAL TIMEOUT 600)
cugeo_geometry_cuda_add_test(NAME sdk_knn_offset_scan_smoke TARGET cugeo_geometry_cuda_knn_offset_scan
  SANITIZERS memcheck ARGS --smoke --repetitions 1 LABELS gpu sdk nearest TIMEOUT 300)
