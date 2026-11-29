# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Sliced CUDA coordinate windows with unwritten NULL payloads in all axes:
# the mirror must leave reads to the geometry importer, including on refusal.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_arrow_coordinate_borrow_initcheck
  COMMAND ${CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND} --tool initcheck --error-exitcode 9 --print-limit 0
          $<TARGET_FILE:cugeo_geometry_cudf_live_arrow_table_import_test> coordinate_borrow
  LABELS gpu sanitizer TIMEOUT 300 ${CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP})
# The Arrow registration normalizations, the EWKB SRID scan and the
# owned, borrowed and selected storage of registered tables: no
# uninitialized read (host API checks included) and no leak. libcudf's
# pinned pool stays allocated for the process, so its sizes are 0.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_arrow_table_import_geometry_maps_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full
          --error-exitcode 9 $<TARGET_FILE:cugeo_geometry_cudf_live_arrow_table_import_test> geometry_maps
  LABELS gpu sanitizer TIMEOUT 300
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_arrow_table_import_geometry_maps_initcheck
  COMMAND ${CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND} --tool initcheck --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_live_arrow_table_import_test> geometry_maps
  LABELS gpu sanitizer TIMEOUT 300
  ${CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP})
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_arrow_table_import_geometry_source_order_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full
          --error-exitcode 9 $<TARGET_FILE:cugeo_geometry_cudf_live_arrow_table_import_test> geometry_source_order
  LABELS gpu sanitizer TIMEOUT 300 ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_arrow_table_import_geometry_source_order_initcheck
  COMMAND ${CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND} --tool initcheck --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_live_arrow_table_import_test> geometry_source_order
  LABELS gpu sanitizer TIMEOUT 300 ${CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP})
# The default run's six parts, the column imports and the selections in
# three each, are an entry each under initcheck and memcheck.
foreach(_part columns_0 columns_1 columns_2 selections_0 selections_1 selections_2)
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_arrow_table_import_test_${_part}_initcheck
    COMMAND ${CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND} --tool initcheck --error-exitcode 9
            $<TARGET_FILE:cugeo_geometry_cudf_live_arrow_table_import_test> ${_part}
    LABELS gpu sanitizer TIMEOUT 600
    ENVIRONMENT LIBCUDF_PINNED_POOL_SIZE=0 LIBCUDF_PINNED_POOL_MAX_SIZE=0
    ${CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP})
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_arrow_table_import_test_${_part}_memcheck
    COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full
            --error-exitcode 9 $<TARGET_FILE:cugeo_geometry_cudf_live_arrow_table_import_test> ${_part}
    LABELS gpu sanitizer TIMEOUT 600
    ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
endforeach()
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_arrow_table_import_view_values_initcheck
  COMMAND ${CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND} --tool initcheck --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_live_arrow_table_import_test> view_values
  LABELS gpu sanitizer TIMEOUT 600
  ENVIRONMENT LIBCUDF_PINNED_POOL_SIZE=0 LIBCUDF_PINNED_POOL_MAX_SIZE=0 ${CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP})
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_arrow_table_import_view_values_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_live_arrow_table_import_test> view_values
  LABELS gpu sanitizer TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_arrow_table_import_view_values_racecheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool racecheck --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_live_arrow_table_import_test> view_values
  LABELS gpu sanitizer TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_arrow_table_import_view_values_synccheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool synccheck --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_live_arrow_table_import_test> view_values
  LABELS gpu sanitizer TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_arrow_table_import_selection_allocation_failure_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_live_arrow_table_import_test> selection_allocation_failure
  LABELS gpu sanitizer TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_arrow_table_import_zero_row_selection_initcheck
  COMMAND ${CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND} --tool initcheck --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_live_arrow_table_import_test> zero_row_selection
  LABELS gpu sanitizer TIMEOUT 600
  ENVIRONMENT LIBCUDF_PINNED_POOL_SIZE=0 LIBCUDF_PINNED_POOL_MAX_SIZE=0 ${CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP})
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_arrow_table_import_zero_row_selection_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_live_arrow_table_import_test> zero_row_selection
  LABELS gpu sanitizer TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
# The zero-row selection with the execution stream held at a gate: memcheck
# only, since initcheck waits for a stream before each copy.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_arrow_table_import_zero_row_selection_stream_order_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_live_arrow_table_import_test> zero_row_selection_stream_order
  LABELS gpu sanitizer TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_arrow_table_import_selection_publication_failures_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_live_arrow_table_import_test> selection_publication_failures
  LABELS gpu sanitizer TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
# Calls whose context pop fails after they built their outputs: each failed
# call releases what it built, so no device allocation leaks.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_arrow_table_import_registration_publication_failures_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_live_arrow_table_import_test> registration_publication_failures
  LABELS gpu sanitizer TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
