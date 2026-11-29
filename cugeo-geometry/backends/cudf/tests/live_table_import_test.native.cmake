# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_table_import_test tests/live_table_import_test.cpp
  OBJECTS api_common runtime record_core
  INCLUDES include src GENERATED_INCLUDES include private
  LINK cudf::cudf rmm::rmm cugeo::geometry_cuda cugeo::geometry_cuda_test_support
    CUDA::cuda_driver CUDA::cudart ${CMAKE_DL_LIBS} NATIVE
  LABELS gpu TIMEOUT 120)
