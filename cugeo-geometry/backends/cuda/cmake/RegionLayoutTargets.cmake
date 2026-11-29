# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(BUILD_TESTING)
  cugeo_geometry_cuda_add_test(NAME geometry_region_layout TARGET cugeo_geometry_cuda_region_layout
    SOURCES tests/geometry/region_layout.cu LANGUAGE CUDA INCLUDES src include LINK CUDA::cudart
    LABELS gpu geometry TIMEOUT 60 RUN_SERIAL)
endif()
