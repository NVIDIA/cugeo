# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# memcheck with leak checking of the geometry CASE gather and positional
# publication, the sampled injected spatial-call failures included. Tier:
# every merge; the unsanitized _faults_every_call entry injects every call
# nightly.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_geometry_case_test_memcheck
  COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --leak-check full
          --error-exitcode 9 $<TARGET_FILE:cugeo_geometry_cudf_live_stage_geometry_case_test>
  LABELS gpu sanitizer TIMEOUT 900
  ENVIRONMENT CUGEO_GEOMETRY_CUDF_TEST_FAULT_CALLS=sampled
  ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
