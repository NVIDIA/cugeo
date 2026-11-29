# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_add_test(NAME sdk_geometry_functions SOURCES tests/sdk/geometry_functions.cpp LANGUAGE CXX
  INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}" SOURCE_DIR LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart cugeo::geometry_cuda_test_support
  PROPERTIES ENABLE_EXPORTS ON LABELS gpu sdk RUN_SERIAL TIMEOUT 120)
# Negative controls of the ringless buffer fixture's reader: an infinite
# area and a number followed by other text are each refused by field.
foreach(control "infinite_area;inf" "trailing_garbage;29.75581289814516garbage")
  list(GET control 0 name)
  list(GET control 1 field)
  cugeo_geometry_cuda_add_test(NAME sdk_geometry_functions_rejects_${name} TARGET cugeo_geometry_cuda_sdk_geometry_functions
    ARGS --ringless-fixture "${CMAKE_CURRENT_SOURCE_DIR}/tests/sdk/ringless_fixture_${name}.tsv" --refuses ${field}
    LABELS gpu sdk TIMEOUT 60)
endforeach()
