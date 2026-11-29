# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Enable Host API memory checks when cugeo_geometry_cudf_libcudf_defect_copy-bitmask
# reports absent: libcudf copies null-mask padding bools_to_mask does not write.
# Device initcheck covers EMPTY, NULL and constant operand flags and masks.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_join_empty_operands_initcheck
  COMMAND ${CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND} --tool initcheck --error-exitcode 9
          --check-api-memory-access no
          $<TARGET_FILE:cugeo_geometry_cudf_live_stage_join_test> empty_operand_sides
  LABELS gpu sanitizer TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP})
# Decisive conjuncts absorb errors on filtered rows and join pairs. The
# copy-bitmask control above governs Host API memory checks here too.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_join_qual_order_initcheck
  COMMAND ${CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND} --tool initcheck --error-exitcode 9
          --check-api-memory-access no
          $<TARGET_FILE:cugeo_geometry_cudf_live_stage_join_test> qual_order_leniency
  LABELS gpu sanitizer TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP})
# Topology SRID errors over EMPTY-only sides and constant ST_DWithin operands:
# device operand flags and frame columns are initialized. The copy-bitmask
# control above governs Host API memory checks.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_join_empty_srid_initcheck
  COMMAND ${CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND} --tool initcheck --error-exitcode 9
          --check-api-memory-access no
          $<TARGET_FILE:cugeo_geometry_cudf_live_stage_join_test> srid_empty_topology
          srid_constant_sides constant_operands
  LABELS gpu sanitizer TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP})
# The ST_DWithin join's value errors over EMPTY SRID sides and after the
# decisive residual conjuncts: the first non-NULL rows, the
# cross-product pages of pair positions, their keep masks and the first
# surviving pair read only what they wrote. The merge tier runs the ordered
# value errors' paged cases each at one page capacity, under initcheck in
# four entries of a quarter of the cases each, and the outer joins after
# them under memcheck only; the _ordered_ entries run the whole section
# nightly, under initcheck and memcheck. The copy-bitmask control above
# governs Host API memory checks for the merge entries.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_join_value_errors_initcheck
  COMMAND ${CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND} --tool initcheck --error-exitcode 9
          --check-api-memory-access no
          $<TARGET_FILE:cugeo_geometry_cudf_live_stage_join_test> srid_empty_sides search_row_bound
  LABELS gpu sanitizer TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP})
foreach(_part 0 1 2 3)
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_join_value_errors_paged_${_part}_initcheck
    COMMAND ${CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND} --tool initcheck --error-exitcode 9
            --check-api-memory-access no
            $<TARGET_FILE:cugeo_geometry_cudf_live_stage_join_test> ordered_value_errors_paged_sampled_${_part}
    LABELS gpu sanitizer TIMEOUT 600
    ${CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP})
endforeach()
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_join_ordered_value_errors_initcheck
  COMMAND ${CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND} --tool initcheck --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_live_stage_join_test> ordered_value_errors
  LABELS gpu sanitizer tier:nightly TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP})
# The ST_DWithin join search's fold and first-row pass over a BOOL8 column
# with a NULL row whose payload byte is never written: neither reads it.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_join_search_nulls_initcheck
  COMMAND ${CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND} --tool initcheck --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_live_stage_join_test> search_null_rows
  LABELS gpu sanitizer TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP})
# Full leak checking of absorbed residual errors, NULL search rows and EMPTY
# SRID sides. The paged value-error sweep runs in the nightly ordered entry;
# this merge representative exercises the same error-witness ownership.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_join_value_errors_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full
          --error-exitcode 9 $<TARGET_FILE:cugeo_geometry_cudf_live_stage_join_test>
          qual_order_leniency search_null_rows srid_empty_sides
  LABELS gpu sanitizer TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_join_value_errors_joins_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full
          --error-exitcode 9 $<TARGET_FILE:cugeo_geometry_cudf_live_stage_join_test>
          constant_operands
  LABELS gpu sanitizer TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
foreach(_part RANGE 23)
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_join_value_errors_joins_${_part}_memcheck
    COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full
            --error-exitcode 9 $<TARGET_FILE:cugeo_geometry_cudf_live_stage_join_test>
            ordered_value_errors_joins_${_part}
    LABELS gpu sanitizer TIMEOUT 600
    ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
endforeach()
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_join_ordered_value_errors_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full
          --error-exitcode 9 $<TARGET_FILE:cugeo_geometry_cudf_live_stage_join_test>
          ordered_value_errors
  LABELS gpu sanitizer tier:nightly TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
