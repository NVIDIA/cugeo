# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# memcheck of the streamed geometry breakers: the point metric scans and
# the libcudf scatters, gathers and merges over them, with and without the
# distance handover, one row per chunk included. Tier: every section but
# review_adversarial every merge, metric_top_k_geometry's results and its
# handover run's injected spatial-call failures (sampled) an entry each;
# review_adversarial nightly,
# for cost (on an RTX 6000 Ada about 31 s and 168 s of section time).
set(_breaker_memchecks
  memcheck "-review_adversarial|-metric_top_k_geometry"
  memcheck_metric_top_k metric_top_k_geometry_results
  memcheck_metric_top_k_faults metric_top_k_geometry_faults
  memcheck_adversarial review_adversarial)
while(_breaker_memchecks)
  list(POP_FRONT _breaker_memchecks _suffix _sections)
  string(REPLACE "|" ";" _sections "${_sections}")
  set(_name cugeo_geometry_cudf_live_stage_breaker_geometry_test_${_suffix})
  cugeo_geometry_cudf_add_test_command(${_name}
    COMMAND ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND} --tool memcheck --error-exitcode 9
            $<TARGET_FILE:cugeo_geometry_cudf_live_stage_breaker_geometry_test> ${_sections}
    LABELS gpu sanitizer TIMEOUT 1800 ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
endwhile()
set_property(TEST cugeo_geometry_cudf_live_stage_breaker_geometry_test_memcheck
  cugeo_geometry_cudf_live_stage_breaker_geometry_test_memcheck_metric_top_k
  cugeo_geometry_cudf_live_stage_breaker_geometry_test_memcheck_metric_top_k_faults
  APPEND PROPERTY ENVIRONMENT CUGEO_GEOMETRY_CUDF_TEST_FAULT_CALLS=sampled)
set_property(TEST cugeo_geometry_cudf_live_stage_breaker_geometry_test_memcheck_adversarial
  APPEND PROPERTY LABELS tier:nightly)
