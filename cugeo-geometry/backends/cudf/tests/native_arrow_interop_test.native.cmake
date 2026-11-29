# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_native_arrow_interop_test
  tests/native_arrow_interop_test.cpp src/native_arrow_interop.cpp INCLUDES include src
  LINK cudf::cudf rmm::rmm CUDA::cudart NATIVE)
