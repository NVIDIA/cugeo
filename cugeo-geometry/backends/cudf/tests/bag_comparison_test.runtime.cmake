# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The comparison-count step of the match-bag reduction
# (src/stage_plan/stage_bag_comparison.cuh) against a host SQL truth table,
# and the status class of an injected CUDA failure in it.
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_bag_comparison_test tests/bag_comparison_test.cu
  INCLUDES include src LINK cudf::cudf CUDA::cudart CUDA_ARCHITECTURES CXX_FLAGS
  LABELS gpu TIMEOUT 120)
