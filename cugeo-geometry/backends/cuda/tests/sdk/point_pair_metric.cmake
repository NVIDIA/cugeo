# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_point_pair_metric SOURCES tests/sdk/point_pair_metric.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda CUDA::cuda_driver LABELS gpu sdk point-metric RUN_SERIAL TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME sdk_point_pair_metric SANITIZERS memcheck LEAK_CHECK
  LABELS gpu sdk point-metric TIMEOUT 60)
