# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The device validity pack of table import and the validity unpack of host
# result export: no out-of-bounds or misaligned device access.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_validity_kernels_test_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_validity_kernels_test>
  LABELS gpu sanitizer TIMEOUT 300
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
