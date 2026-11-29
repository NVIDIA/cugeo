# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_point_metric_page_lifecycle_test
  tests/point_metric_page_lifecycle_test.cpp RUNTIME
  INCLUDES include src ../cudf-interop/tests/support
  PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=" TIMEOUT 60)
