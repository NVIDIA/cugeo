# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# memcheck with leak checking over result streams whose batches are held
# past the end, closed early, released open, failed in their second batch
# or read between other calls on the context, and whose schema is
# exported before the first batch, and over batches exported with
# decimal128 forced: the cancelled execution, every batch, the schema and
# each export's widened Decimal storage free their memory. The streams read
# between other calls on the context run as an entry of their own, and the
# ordered and exported batches as another.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_result_stream_test_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full
          --error-exitcode 9 $<TARGET_FILE:cugeo_geometry_cudf_live_result_stream_test>
          batch_handling stream_schema empty_result
  LABELS gpu sanitizer TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_result_stream_test_export_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full
          --error-exitcode 9 $<TARGET_FILE:cugeo_geometry_cudf_live_result_stream_test>
          sorted_sequence forced_decimal_width scalar_publication
  LABELS gpu sanitizer TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_result_stream_test_interleaved_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full
          --error-exitcode 9 $<TARGET_FILE:cugeo_geometry_cudf_live_result_stream_test>
          interleaved_calls
  LABELS gpu sanitizer TIMEOUT 600
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
# initcheck of the forced decimal128 export: the widening reads no
# uninitialized value, the payload under a NULL row included. Host API
# checks stay off: a stream batch's owned copy of a nullable column runs
# libcudf's copy_bitmask, which copies the whole 64-byte mask allocation,
# padding no kernel writes included. Turn them on once
# cugeo_geometry_cudf_libcudf_defect_copy-bitmask fails.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_result_stream_test_initcheck
  COMMAND ${CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND} --tool initcheck --error-exitcode 9
          --check-api-memory-access no
          $<TARGET_FILE:cugeo_geometry_cudf_live_result_stream_test> forced_decimal_width scalar_publication
  LABELS gpu sanitizer TIMEOUT 600
  ENVIRONMENT LIBCUDF_PINNED_POOL_SIZE=0 LIBCUDF_PINNED_POOL_MAX_SIZE=0
  ${CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP})
