# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_timestamp_subtract_kernels_test
  tests/timestamp_subtract_kernels_test.cpp src/timestamp_subtract_kernels.cu
  INCLUDES include src LINK CUDA::cuda_driver CUDA::cudart CUDA
  LABELS gpu q10 TIMEOUT 120 RUN_SERIAL)
