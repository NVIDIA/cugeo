# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_validity_kernels_test tests/validity_kernels_test.cpp
  src/table_validity.cu src/result_export_kernels.cu INCLUDES include src
  LINK rmm::rmm cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart CUDA
  LABELS gpu TIMEOUT 120 RUN_SERIAL)
