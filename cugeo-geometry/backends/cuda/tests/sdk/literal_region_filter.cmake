# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_literal_region_filter SOURCES tests/sdk/literal_region_filter.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda LABELS gpu sdk region-predicate RUN_SERIAL TIMEOUT 60)
