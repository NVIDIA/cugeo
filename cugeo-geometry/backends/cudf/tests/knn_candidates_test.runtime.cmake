# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_knn_candidates_test tests/knn_candidates_test.cpp RUNTIME
  INCLUDES include src tests GENERATED_INCLUDES include private
  CXX_FLAGS -UNDEBUG -Wall -Wextra -Werror
  LABELS gpu TIMEOUT 120)
# The sanitizer runs over every split, k and rank order run nightly; the
# merge tier runs their `sampled` form, which meets every k and both orders.
foreach(_cugeo_geometry_cudf_knn_candidates_form "" sampled)
  if(_cugeo_geometry_cudf_knn_candidates_form STREQUAL "")
    set(_suffix "")
    set(_tier tier:nightly)
  else()
    set(_suffix _${_cugeo_geometry_cudf_knn_candidates_form})
    set(_tier "")
  endif()
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_knn_candidates_test_default_stream${_suffix}_initcheck
    COMMAND ${CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND} --tool initcheck --error-exitcode 9
            $<TARGET_FILE:cugeo_geometry_cudf_knn_candidates_test> default-stream
            ${_cugeo_geometry_cudf_knn_candidates_form}
    LABELS gpu sanitizer ${_tier} TIMEOUT 600
    ENVIRONMENT LIBCUDF_PINNED_POOL_SIZE=0 LIBCUDF_PINNED_POOL_MAX_SIZE=0
    ${CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP})
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_knn_candidates_test${_suffix}_memcheck
    COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full
            --error-exitcode 9 $<TARGET_FILE:cugeo_geometry_cudf_knn_candidates_test>
            ${_cugeo_geometry_cudf_knn_candidates_form}
    LABELS gpu sanitizer ${_tier} TIMEOUT 600
    ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
endforeach()
