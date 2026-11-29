# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The assembly of several batches into one column: validity bits placed
# across words, offsets shifted and bytes copied, GeoArrow exports copied.
# initcheck waits for a stream before each copy, so the case that holds a
# copy pending behind a gate runs under memcheck only.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_arrow_import_waits_test_initcheck
  COMMAND ${CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND} --tool initcheck --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_arrow_import_waits_sanitizer_test> --without-held-copies
  LABELS gpu sanitizer TIMEOUT 600
  ENVIRONMENT LIBCUDF_PINNED_POOL_SIZE=0 LIBCUDF_PINNED_POOL_MAX_SIZE=0 ${CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP})
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_arrow_import_waits_test_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full --error-exitcode 9 --report-api-errors no
          $<TARGET_FILE:cugeo_geometry_cudf_arrow_import_waits_sanitizer_test>
  LABELS gpu sanitizer TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
