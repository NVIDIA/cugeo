# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Interposes the CUDA waits to count them.
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_arrow_import_waits_test tests/arrow_import_waits_test.cpp
  RUNTIME INCLUDES include src GENERATED_INCLUDES include private
  DEFINITIONS ARROW_IMPORT_WAITS_DRIVER_SEAM=1
  LABELS gpu io TIMEOUT 120)
# The sanitizer variant runs a build without the driver seam: its dlsym
# refuses the RTLD_NEXT lookups of the sanitizer's injected library.
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_arrow_import_waits_sanitizer_test
  tests/arrow_import_waits_test.cpp RUNTIME
  INCLUDES include src GENERATED_INCLUDES include private
  DEFINITIONS ARROW_IMPORT_WAITS_DRIVER_SEAM=0 NO_TEST)
