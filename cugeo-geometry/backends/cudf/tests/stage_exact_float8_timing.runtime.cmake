# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# A timing probe of grouped Float8 SUM strategies (not a ctest; run by hand).
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_stage_exact_float8_timing tests/stage_exact_float8_timing.cu
  RUNTIME INCLUDES include src GENERATED_INCLUDES include private CUDA_ARCHITECTURES CXX_FLAGS
  NO_TEST)
