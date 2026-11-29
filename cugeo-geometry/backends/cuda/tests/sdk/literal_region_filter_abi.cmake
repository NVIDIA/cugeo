# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_literal_region_filter_c_abi TARGET cugeo_geometry_cuda_sdk_literal_region_filter_abi
  SOURCES tests/sdk/literal_region_filter_abi.c LANGUAGE C LINK cugeo::geometry_cuda LABELS host sdk abi)
