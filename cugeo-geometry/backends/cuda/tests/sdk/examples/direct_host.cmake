# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_direct_c11 TARGET cugeo_geometry_cuda_direct_host SOURCES examples/direct_host.c
  LANGUAGE C LINK cugeo::geometry_cuda CUDA::cuda_driver LABELS gpu sdk RUN_SERIAL TIMEOUT 60)
