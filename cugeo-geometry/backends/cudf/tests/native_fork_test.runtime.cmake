# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_native_fork_test tests/native_fork_test.cpp
  INCLUDES include GENERATED_INCLUDES include LINK ${CMAKE_DL_LIBS}
  DEFINITIONS TEST_LIBRARY_PATH="$<TARGET_FILE:cugeo_geometry_cudf>" BUILD_DEPENDS cugeo_geometry_cudf)
