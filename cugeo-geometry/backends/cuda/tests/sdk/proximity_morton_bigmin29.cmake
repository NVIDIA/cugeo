# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME proximity_morton_bigmin29 SOURCES tests/sdk/proximity_morton_bigmin29.cpp LANGUAGE CXX
  LABELS host sdk proximity index TIMEOUT 120)
