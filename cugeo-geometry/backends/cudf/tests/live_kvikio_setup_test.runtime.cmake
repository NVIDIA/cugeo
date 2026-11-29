# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The process's KvikIO pool after the first Parquet source opens, one process
# per case: derived from the usable CPUs, KVIKIO_NTHREADS, or the host's.
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_live_kvikio_setup_test
  tests/live_kvikio_setup_test.cpp RUNTIME
  INCLUDES include src GENERATED_INCLUDES include private
  ARGS derived
    "${CMAKE_CURRENT_SOURCE_DIR}/../../crates/execution/tests/fixtures/spatialbench-q8-local-files/trip.parquet"
  LABELS gpu io TIMEOUT 120)
target_link_libraries(cugeo_geometry_cudf_live_kvikio_setup_test PRIVATE kvikio::kvikio)
foreach(_cugeo_geometry_cudf_kvikio_mode environment host)
  cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_kvikio_setup_${_cugeo_geometry_cudf_kvikio_mode}_test
    COMMAND $<TARGET_FILE:cugeo_geometry_cudf_live_kvikio_setup_test> ${_cugeo_geometry_cudf_kvikio_mode}
      "${CMAKE_CURRENT_SOURCE_DIR}/../../crates/execution/tests/fixtures/spatialbench-q8-local-files/trip.parquet"
    LABELS gpu io TIMEOUT 120)
endforeach()
