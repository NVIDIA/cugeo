# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_example_dwithin TARGET cugeo_geometry_cuda_example_dwithin SOURCES examples/dwithin.cpp
  LANGUAGE CXX LINK cugeo::geometry_cuda LABELS gpu sdk RUN_SERIAL TIMEOUT 60)
