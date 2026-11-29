# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_buffer_compacted_points SOURCES tests/sdk/buffer_compacted_points.cpp
  LANGUAGE CXX LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart LABELS gpu sdk buffer TIMEOUT 120)
cugeo_geometry_cuda_add_test(NAME sdk_buffer_compacted_points SANITIZERS memcheck LABELS gpu sdk buffer TIMEOUT 300)
