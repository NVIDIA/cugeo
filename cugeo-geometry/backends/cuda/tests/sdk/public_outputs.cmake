# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_public_outputs SOURCES tests/sdk/public_outputs.cu LANGUAGE CUDA
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart Threads::Threads cugeo::geometry_cuda_test_support
  LABELS gpu sdk RUN_SERIAL TIMEOUT 60)
