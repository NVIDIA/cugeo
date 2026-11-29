# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_date_trunc_kernels_test tests/date_trunc_kernels_test.cpp
  src/date_trunc.cpp src/date_trunc.cu INCLUDES include src LINK CUDA::cuda_driver CUDA::cudart
  CUDA
  LABELS gpu q3 TIMEOUT 120 RUN_SERIAL)
