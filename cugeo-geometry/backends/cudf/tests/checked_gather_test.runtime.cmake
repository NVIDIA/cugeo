# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_checked_gather_test tests/checked_gather_test.cpp
  src/checked_gather.cpp INCLUDES include src GENERATED_INCLUDES include private
  LINK cudf::cudf rmm::rmm CUDA::cuda_driver CUDA::cudart NATIVE)
