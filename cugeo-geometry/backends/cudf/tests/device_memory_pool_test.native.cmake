# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_device_memory_pool_test tests/device_memory_pool_test.cpp
  src/device_memory_pool.cpp INCLUDES src tests
  LINK rmm::rmm CUDA::cuda_driver CUDA::cudart
  LABELS gpu TIMEOUT 120 SKIP_RETURN_CODE 77)
