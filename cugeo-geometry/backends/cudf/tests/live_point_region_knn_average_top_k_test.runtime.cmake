# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_point_region_knn_average_top_k_test
  tests/live_point_region_knn_average_top_k_test.cpp
  tests/live_point_region_knn_average_top_k_branch_test.cpp
  tests/live_point_region_knn_average_top_k_failure_test.cpp
  tests/live_point_region_knn_average_top_k_fake.cpp
  tests/live_point_region_knn_average_top_k_group_test.cpp
  tests/live_point_region_knn_average_top_k_real_test.cpp
  tests/live_point_region_knn_average_top_k_selected_test.cpp RUNTIME
  INCLUDES include src GENERATED_INCLUDES include private
  PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES CUDA_EXTENSIONS NO
  LABELS gpu q12 relational TIMEOUT 240 RUN_SERIAL)
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_point_region_knn_average_top_k_tolerance_test
  COMMAND cugeo_geometry_cudf_live_point_region_knn_average_top_k_test --tolerance
  LABELS gpu q12 relational TIMEOUT 240 RUN_SERIAL)
add_dependencies(cugeo_geometry_cudf_live_point_region_knn_average_top_k_test
  cugeo_geometry_cudf_cuda_launch_faults)
foreach(_caller query count select)
  foreach(_error oom invalid-value)
    cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_point_region_knn_average_top_k_seed_sizing_${_caller}_${_error}
      COMMAND cugeo_geometry_cudf_live_point_region_knn_average_top_k_test --seed-sizing-failures ${_caller} ${_error}
      ENVIRONMENT "LD_PRELOAD=$<TARGET_FILE:cugeo_geometry_cudf_cuda_launch_faults>"
      LABELS gpu q12 relational TIMEOUT 60 RUN_SERIAL)
  endforeach()
endforeach()
