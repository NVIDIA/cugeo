# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The exact numeric value tiers (38 and 154 digits) on the host and the
# GPU against PostgreSQL 17 results (tests/fixtures/exact_wide).
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_exact_wide_number_test tests/exact_wide_number_test.cu
  INCLUDES src LINK cudf::cudf CUDA::cudart CUDA_ARCHITECTURES CXX_FLAGS
  DEFINITIONS
    CUGEO_GEOMETRY_CUDF_EXACT_WIDE_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/exact_wide/exact_wide_pg17.tsv"
  LABELS gpu TIMEOUT 300)
