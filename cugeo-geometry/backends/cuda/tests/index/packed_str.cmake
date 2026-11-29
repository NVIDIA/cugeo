# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME packed_str_contracts
  SOURCES tests/index/packed_str.cu $<TARGET_OBJECTS:cugeo_geometry_cuda_packed_str_objects>
          $<TARGET_OBJECTS:cugeo_geometry_cuda_candidate_index_objects> $<TARGET_OBJECTS:cugeo_geometry_cuda_primitives_objects>
  LANGUAGE CUDA INCLUDES src SDK_OPTIONS LINK CUDA::cudart CUDA::cuda_driver
  LABELS gpu index ownership RUN_SERIAL TIMEOUT 180)
