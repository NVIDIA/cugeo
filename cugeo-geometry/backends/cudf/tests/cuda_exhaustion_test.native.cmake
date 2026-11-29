# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_cuda_exhaustion_test tests/cuda_exhaustion_test.cpp
  src/point_region_knn_extremum.cu INCLUDES include src
  LINK cugeo_geometry_cudf_cuda_error_producer cudf::cudf rmm::rmm cugeo::geometry_cuda
    CUDA::cudart NATIVE CUDA_ARCHITECTURES DEFINITIONS CUGEO_GEOMETRY_CUDF_BOUNDARY_CUDA_ERRORS=1
  LABELS gpu TIMEOUT 60 RUN_SERIAL)
