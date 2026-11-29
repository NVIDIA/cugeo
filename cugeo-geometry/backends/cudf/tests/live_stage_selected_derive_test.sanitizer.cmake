# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# initcheck of the derivation over selected rows: every kernel on the
# path, the row flags and the SDK's centroid reads included. Host API
# checks stay off: libcudf's copy_bitmask copies a whole 64-byte mask
# allocation, whose padding past the last mask word no kernel writes.
# Turn them on once copy_bitmask copies only the mask words or libcudf
# writes the padding (cugeo_geometry_cudf_libcudf_defect_copy-bitmask fails then).
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_selected_derive_test_initcheck
  COMMAND ${CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND} --tool initcheck --error-exitcode 9
          --check-api-memory-access no
          $<TARGET_FILE:cugeo_geometry_cudf_live_stage_selected_derive_test>
  LABELS gpu sanitizer TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP})
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_selected_derive_test_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full
          --error-exitcode 9 $<TARGET_FILE:cugeo_geometry_cudf_live_stage_selected_derive_test>
  LABELS gpu sanitizer TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
