# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_region_selection SOURCES tests/sdk/region_selection.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda CUDA::cuda_driver LABELS gpu sdk region-predicate RUN_SERIAL TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME sdk_region_selection SANITIZERS memcheck initcheck LEAK_CHECK
  LABELS gpu sdk region-predicate TIMEOUT 180)
