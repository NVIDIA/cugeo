# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_abi_contracts TARGET cugeo_geometry_cuda_sdk_abi SOURCES tests/sdk/abi_contracts.c
  LANGUAGE C INCLUDES ${CUDAToolkit_INCLUDE_DIRS} LINK cugeo::geometry_cuda LABELS host sdk)
