# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_example_row_states_c TARGET cugeo_geometry_cuda_example_row_states_c
  SOURCES examples/row_states_c.c LANGUAGE C LINK cugeo::geometry_cuda CUDA::cuda_driver
  LABELS host sdk TIMEOUT 60)
