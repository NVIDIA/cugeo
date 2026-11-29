# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_libcudf_defect_reproducers
  tests/libcudf_defect_reproducers.cpp INCLUDES include src
  LINK cudf::cudf rmm::rmm CUDA::cudart CXX_FLAGS NO_TEST)
set(_libcudf_defects_expected_fixed)
# Every entry is registered whatever the sanitizer: the initcheck
# entries exit 77 when CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER is unset or older than
# 2026.3, and fail with the refusal under CUGEO_GEOMETRY_CUDA_SANITIZER_FLOOR.
foreach(_defect IN ITEMS arrow-slice-bounds copy-bitmask to-arrow-host-null-payload
                         concatenate-null-payload scalar-replace-null-payload parquet-page-count-scan parquet-page-descriptor
                         minmax-allocation-failure contiguous-split)
  set(_expect present)
  if(_defect IN_LIST CUGEO_GEOMETRY_CUDF_LIBCUDF_FIXED_DEFECTS)
    set(_expect fixed)
  endif()
  foreach(_entry IN LISTS CUGEO_GEOMETRY_CUDF_LIBCUDF_DEFECT_FIX_VERSIONS)
    if(_entry MATCHES "^${_defect}=([0-9.]+)$")
      set(_fix_version "${CMAKE_MATCH_1}")
      if(CUGEO_GEOMETRY_CUDF_RESOLVED_LIBCUDF_VERSION MATCHES "^[0-9]+\\.[0-9]+"
         AND NOT CUGEO_GEOMETRY_CUDF_RESOLVED_LIBCUDF_VERSION VERSION_LESS "${_fix_version}")
        set(_expect fixed)
      endif()
    endif()
  endforeach()
  if(_expect STREQUAL "fixed")
    list(APPEND _libcudf_defects_expected_fixed ${_defect})
  endif()
  set(_case ${_defect})
  set(_setup "")
  if(_defect MATCHES "^parquet-")
    set(_fixture "${CMAKE_CURRENT_BINARY_DIR}/libcudf_defects/${_defect}.parquet")
    set(_case parquet-read "${_fixture}")
    set(_setup --setup parquet-write "${_fixture}")
  endif()
  set(_labels gpu)
  set(_skip)
  set(_refusal)
  if(NOT _defect MATCHES "^(arrow-slice-bounds|minmax-allocation-failure)$")
    list(APPEND _labels sanitizer)
    set(_refusal ${CUGEO_GEOMETRY_CUDA_SANITIZER_REFUSAL})
    # parquet-page-count-scan also exits 77 where initcheck does not record
    # the page-offset scan's writes, and so cannot show the defect absent.
    set(_skip SKIP_RETURN_CODE 77)
  endif()
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_libcudf_defect_${_defect}
    COMMAND ${_refusal} "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudf_defect_check.py"
      --defect ${_defect} --expect ${_expect}
      "--sanitizer=${CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER}"
      "--sanitizer-runner=${CUGEO_GEOMETRY_CUDA_SANITIZER_RUNNER}" ${_setup}
      -- $<TARGET_FILE:cugeo_geometry_cudf_libcudf_defect_reproducers> ${_case}
    LABELS ${_labels} TIMEOUT 300 ${_skip})
endforeach()
message(STATUS "cugeo-geometry-cudf: libcudf ${CUGEO_GEOMETRY_CUDF_RESOLVED_LIBCUDF_VERSION}; "
  "libcudf defects expected fixed: ${_libcudf_defects_expected_fixed}")
# gather of a nullable column, whose validity valid_if_n_kernel builds, is
# clean under initcheck and memcheck.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_libcudf_gather_nullable_initcheck
  COMMAND ${CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND} --tool initcheck --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_libcudf_defect_reproducers> gather-nullable-bitmask
  LABELS gpu sanitizer TIMEOUT 300
  ${CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP})
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_libcudf_gather_nullable_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_libcudf_defect_reproducers> gather-nullable-bitmask
  LABELS gpu sanitizer TIMEOUT 300
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/libcudf_defects")
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_libcudf_scalar_replace_null_payload
  COMMAND $<TARGET_FILE:cugeo_geometry_cudf_libcudf_defect_reproducers> scalar-replace-null-payload
  LABELS gpu TIMEOUT 300)
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_libcudf_scalar_replace_null_payload_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_libcudf_defect_reproducers> scalar-replace-null-payload
  LABELS gpu sanitizer TIMEOUT 300
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_libcudf_scalar_replace_null_scalar
  COMMAND $<TARGET_FILE:cugeo_geometry_cudf_libcudf_defect_reproducers> scalar-replace-null-scalar
  LABELS gpu TIMEOUT 300)
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_libcudf_scalar_replace_null_scalar_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_libcudf_defect_reproducers> scalar-replace-null-scalar
  LABELS gpu sanitizer TIMEOUT 300
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
