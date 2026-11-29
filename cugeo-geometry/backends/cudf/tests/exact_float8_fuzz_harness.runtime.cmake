# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The exact Float8 SUM/AVG against an exact integer oracle: a file-driven
# harness graded by tests/exact_float8_fuzz.py (small here; the script's
# defaults plus --big-rows 6000000 are the full sweep).
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_exact_float8_fuzz_harness
  tests/exact_float8_fuzz_harness.cpp RUNTIME
  INCLUDES include src tests GENERATED_INCLUDES include private CXX_FLAGS NO_TEST)
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_exact_float8_fuzz
  COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/exact_float8_fuzz.py"
    $<TARGET_FILE:cugeo_geometry_cudf_exact_float8_fuzz_harness>
    "${CMAKE_CURRENT_BINARY_DIR}/exact_float8_fuzz"
    --rounds 2 --groups 500 --duplicates 100 --quick
  LABELS gpu TIMEOUT 600 RUN_SERIAL)
