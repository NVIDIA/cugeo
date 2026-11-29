# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_geometry_gather SOURCES tests/sdk/geometry_gather.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart cugeo::geometry_cuda_test_support
  PROPERTIES ENABLE_EXPORTS ON LABELS gpu sdk RUN_SERIAL TIMEOUT 120)
# The region-layout gather of Point and region sources and the Point-layout
# gather of region sources: their passes read rows of one layout as rows of
# the other into new device buffers. Tier: every merge.
cugeo_geometry_cuda_add_test(NAME sdk_geometry_gather SANITIZERS memcheck initcheck
  ARGS region_layout point_layout LABELS gpu sdk TIMEOUT 600)
