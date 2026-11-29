# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_direct_device TARGET cugeo_geometry_cuda_direct_device SOURCES examples/direct_device.cu
  LANGUAGE CUDA LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart LABELS gpu sdk RUN_SERIAL TIMEOUT 60)
