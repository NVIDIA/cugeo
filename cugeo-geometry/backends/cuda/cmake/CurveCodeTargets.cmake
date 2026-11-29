# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(BUILD_TESTING)
  cugeo_geometry_cuda_add_test(NAME geometry_morton_code TARGET cugeo_geometry_cuda_morton_code
    SOURCES tests/geometry/morton_code.cu LANGUAGE CUDA INCLUDES src LINK CUDA::cudart
    LABELS gpu geometry TIMEOUT 60 RUN_SERIAL)
  cugeo_geometry_cuda_add_test(NAME geometry_hilbert_code TARGET cugeo_geometry_cuda_hilbert_code
    SOURCES tests/geometry/hilbert_code.cu LANGUAGE CUDA INCLUDES src LINK CUDA::cudart
    LABELS gpu geometry TIMEOUT 60 RUN_SERIAL)
  # The binary32 box sides of the order-key hash and the distance part boxes.
  cugeo_geometry_cuda_add_test(NAME geometry_serialized_box TARGET cugeo_geometry_cuda_serialized_box
    SOURCES tests/geometry/serialized_box.cu LANGUAGE CUDA INCLUDES src LINK CUDA::cudart
    LABELS gpu geometry TIMEOUT 60 RUN_SERIAL)
endif()
