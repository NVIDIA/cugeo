# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

foreach(_case IN LISTS CUGEO_GEOMETRY_CUDF_SOURCE_PUBLICATION_CASES)
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_source_publication_${_case}_memcheck
    COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full --error-exitcode 9
            $<TARGET_FILE:cugeo_geometry_cudf_live_source_publication_test> ${_case}
            "${CUGEO_GEOMETRY_CUDF_SOURCE_PUBLICATION_FIXTURES_${_case}}"
    LABELS gpu sanitizer TIMEOUT 600
    ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
endforeach()
