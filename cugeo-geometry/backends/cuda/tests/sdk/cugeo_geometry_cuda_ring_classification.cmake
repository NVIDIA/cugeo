# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_ring_classification TARGET cugeo_geometry_cuda_ring_classification
  SOURCES tests/installed/ring_classification/client.cu LANGUAGE CUDA
  INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include"
  LINK CUDA::cudart LABELS gpu sdk RUN_SERIAL TIMEOUT 60)
cugeo_geometry_cuda_add_test(NAME sdk_ring_classification TARGET cugeo_geometry_cuda_ring_classification
  SANITIZERS memcheck initcheck LABELS gpu sdk RUN_SERIAL TIMEOUT 60)
