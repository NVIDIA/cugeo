# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_buffer_chunks SOURCES tests/sdk/buffer_chunks.cpp LANGUAGE CXX SOURCE_DIR
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart LABELS gpu sdk buffer RUN_SERIAL TIMEOUT 300)

cugeo_geometry_cuda_add_test(NAME sdk_buffer_chunks SANITIZERS memcheck LEAK_CHECK
  LABELS gpu sdk buffer tier:nightly TIMEOUT 900)
cugeo_geometry_cuda_add_test(NAME sdk_buffer_chunks SANITIZERS initcheck racecheck synccheck
  LABELS gpu sdk buffer tier:nightly TIMEOUT 900)
