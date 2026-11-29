# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_interval_average_kernels_test
  tests/interval_average_kernels_test.cpp src/exact_aggregate_arithmetic.cpp
  src/grouped_spatial_average_kernels.cu INCLUDES include src
  LINK CUDA::cuda_driver CUDA::cudart CUDA
  CXX_FLAGS -UNDEBUG -Wall -Wextra -Werror -pedantic-errors -frounding-math -fno-fast-math
  LABELS gpu q10 TIMEOUT 120 RUN_SERIAL)
