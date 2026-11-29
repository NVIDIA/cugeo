# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_concurrency SOURCES tests/sdk/concurrency.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda Threads::Threads CUDA::cuda_driver cugeo::geometry_cuda_test_support
  LABELS gpu sdk RUN_SERIAL TIMEOUT 60)
