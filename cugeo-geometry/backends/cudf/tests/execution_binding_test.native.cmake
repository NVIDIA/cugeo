# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_execution_binding_test tests/execution_binding_test.cpp
  tests/execution_binding_geometry_test.cpp src/execution_binding.cpp OBJECTS record_core
  INCLUDES include src GENERATED_INCLUDES private)
