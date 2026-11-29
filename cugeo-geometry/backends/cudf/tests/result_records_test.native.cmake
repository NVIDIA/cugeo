# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_result_records_test tests/result_records_test.cpp
  src/result_plan.cpp src/execution_binding.cpp OBJECTS record_core
  INCLUDES include src tests GENERATED_INCLUDES include private)
