# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_dwithin_pairs_device SOURCES tests/sdk/dwithin_pairs_device.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart cugeo::geometry_cuda_test_support
  LABELS gpu sdk proximity RUN_SERIAL TIMEOUT 120)
# Tier: memcheck and synccheck (the pass's full-warp shuffles) every merge;
# the pass uses no shared memory, so racecheck goes nightly.
cugeo_geometry_cuda_add_test(NAME sdk_dwithin_pairs_device SANITIZERS memcheck racecheck synccheck
  LABELS gpu sdk proximity TIMEOUT 900)
set_property(TEST sdk_dwithin_pairs_device_racecheck APPEND PROPERTY LABELS "tier:nightly")
