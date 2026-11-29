# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_scalar_region_point_count_test
  tests/scalar_region_point_count_test.cpp RUNTIME
  INCLUDES include src GENERATED_INCLUDES include private
  LABELS gpu phase4 TIMEOUT 120)
