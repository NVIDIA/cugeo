# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_region_pairs SOURCES tests/sdk/region_pairs.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda CUDA::cuda_driver LABELS gpu sdk region-predicate RUN_SERIAL TIMEOUT 300)
cugeo_geometry_cuda_add_test(NAME sdk_region_pairs SANITIZERS memcheck initcheck LEAK_CHECK
  LABELS gpu sdk region-predicate TIMEOUT 1800)
