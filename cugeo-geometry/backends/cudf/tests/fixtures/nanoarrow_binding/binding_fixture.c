// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A shared library for tests/nanoarrow_binding_check_cases.cmake. With
// FIXTURE_NEEDS it calls that undefined function; with FIXTURE_DEFINES_VENDORED
// it defines CugeoGeometryCudfArrowIpcDecoderInit, as libcugeo_geometry_cudf does.
#ifdef FIXTURE_NEEDS
int FIXTURE_NEEDS(void* argument);
int fixture_call(void) { return FIXTURE_NEEDS(0); }
#endif

#ifdef FIXTURE_DEFINES_VENDORED
int CugeoGeometryCudfArrowIpcDecoderInit(void* decoder) { return decoder != 0; }
#endif

int fixture_marker(void) { return 0; }
