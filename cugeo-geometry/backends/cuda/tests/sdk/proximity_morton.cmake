# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME proximity_morton_contracts SOURCES tests/sdk/proximity_morton.cpp LANGUAGE CXX
  LABELS host sdk proximity index)
