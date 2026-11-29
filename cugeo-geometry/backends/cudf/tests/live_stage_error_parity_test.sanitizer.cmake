# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

foreach(_section joins filters nan_radius_labels)
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_error_parity_test_${_section}_memcheck
    COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full
            --error-exitcode 9 $<TARGET_FILE:cugeo_geometry_cudf_live_stage_error_parity_test> ${_section}
    LABELS gpu sanitizer TIMEOUT 900 ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_error_parity_test_${_section}_initcheck
    COMMAND ${CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND} --tool initcheck --error-exitcode 9
            $<TARGET_FILE:cugeo_geometry_cudf_live_stage_error_parity_test> ${_section}
    LABELS gpu sanitizer TIMEOUT 900 ${CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP})
endforeach()
