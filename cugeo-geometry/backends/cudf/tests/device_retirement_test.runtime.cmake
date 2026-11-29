# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Interposes the CUDA waits to fail on demand.
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_device_retirement_test tests/device_retirement_test.cpp
  RUNTIME INCLUDES include src GENERATED_INCLUDES include private
  LABELS gpu memory TIMEOUT 120 RUN_SERIAL)
