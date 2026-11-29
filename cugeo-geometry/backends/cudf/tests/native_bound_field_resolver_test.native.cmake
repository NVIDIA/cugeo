# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_native_bound_field_resolver_test
  tests/native_bound_field_resolver_test.cpp src/native_bound_field_resolver.cpp
  src/execution_binding.cpp OBJECTS record_core
  INCLUDES include src GENERATED_INCLUDES include private
  LINK cudf::cudf rmm::rmm cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart NATIVE)
