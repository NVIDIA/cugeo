# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  cugeo_geometry_cuda_add_test(NAME sdk_contract_digest SOURCES tests/sdk/contract_digest.c
    LANGUAGE C LINK cugeo::geometry_cuda LABELS gpu sdk RUN_SERIAL)
  cugeo_geometry_cuda_add_test(NAME sdk_contract_digest SANITIZERS memcheck LABELS gpu sdk)
else()
  cugeo_geometry_cuda_registration_skipped("tests/sdk/contract_digest.c needs POSIX mmap")
endif()
