# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_point_region_y_directory SOURCES tests/sdk/point_region_y_directory.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda CUDA::cuda_driver
  LABELS gpu sdk region-predicate preparation RUN_SERIAL TIMEOUT 240)
