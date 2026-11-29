# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The inner joins of src/cudf_compat.hpp against a host oracle, with each
# of their allocations failed in turn.
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_cudf_compat_join_test tests/cudf_compat_join_test.cpp
  RUNTIME INCLUDES include src GENERATED_INCLUDES include private
  CXX_FLAGS -UNDEBUG -Wall -Wextra -Werror
  LABELS gpu relational TIMEOUT 300)
