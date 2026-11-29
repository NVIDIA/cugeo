# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_region_pair_cursor_scale SOURCES tests/sdk/region_pair_cursor_scale.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda CUDA::cuda_driver Threads::Threads
  LABELS gpu sdk region-predicate cursor RUN_SERIAL TIMEOUT 180)
