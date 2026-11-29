# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_memory_pool SOURCES tests/sdk/memory_pool.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart cugeo::geometry_cuda_test_support
  LABELS gpu sdk memory TIMEOUT 60)
