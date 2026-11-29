# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_native_table_admission_test
  tests/native_table_admission_test.cpp OBJECTS runtime record_core
  INCLUDES include src GENERATED_INCLUDES include private
  LINK cudf::cudf rmm::rmm cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart
    ${CMAKE_DL_LIBS} NATIVE LABELS gpu)
