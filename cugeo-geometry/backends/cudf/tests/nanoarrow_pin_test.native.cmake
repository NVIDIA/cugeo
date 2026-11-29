# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_nanoarrow_pin_test tests/nanoarrow_pin_test.cpp INCLUDES src
  NANOARROW
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/dependencies/source-archives.lock")
