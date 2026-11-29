# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_execute_preflight_test tests/execute_preflight_test.cpp
  src/execute_preflight.cpp src/execution_binding.cpp OBJECTS record_core
  INCLUDES include src tests GENERATED_INCLUDES private)
