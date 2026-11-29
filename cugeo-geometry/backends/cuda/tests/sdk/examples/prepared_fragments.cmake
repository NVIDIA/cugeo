# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_example_prepared_fragments TARGET cugeo_geometry_cuda_example_prepared_fragments
  SOURCES examples/prepared_fragments.cpp LANGUAGE CXX LINK cugeo::geometry_cuda
  LABELS gpu sdk RUN_SERIAL TIMEOUT 60)
