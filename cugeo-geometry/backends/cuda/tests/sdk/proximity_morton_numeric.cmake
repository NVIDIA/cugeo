# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME proximity_morton_numeric SOURCES tests/device/proximity_morton_numeric.cu LANGUAGE CUDA
  LINK CUDA::cudart LABELS gpu device proximity numeric RUN_SERIAL TIMEOUT 60)
