# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_example_row_states_cpp TARGET cugeo_geometry_cuda_example_row_states_cpp
  SOURCES examples/row_states_cpp.cpp LANGUAGE CXX LINK cugeo::geometry_cuda CUDA::cuda_driver
  LABELS host sdk TIMEOUT 60)
