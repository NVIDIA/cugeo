# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_direct_cpp17 TARGET cugeo_geometry_cuda_prepared_counts SOURCES examples/prepared_counts.cpp
  LANGUAGE CXX LINK cugeo::geometry_cuda CUDA::cuda_driver LABELS gpu sdk RUN_SERIAL TIMEOUT 60)
