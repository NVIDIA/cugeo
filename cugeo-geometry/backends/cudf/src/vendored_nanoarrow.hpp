// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The nanoarrow core and IPC declarations of cugeo_geometry_cudf_nanoarrow_ipc
// (cmake/SourceArchives.cmake). cugeo-geometry-cudf code includes nanoarrow only
// through this header.
//
// nanoarrow's C names expand to NANOARROW_NAMESPACE-prefixed symbols, and the
// static library defines them with the CugeoGeometryCudf prefix. A nanoarrow_config.h
// found in another include directory, such as a RAPIDS prefix's with namespace
// cudf, would bind these names to libcudf's exports or to nothing; the
// static_asserts stop that translation unit from compiling.
#pragma once

#include <nanoarrow/nanoarrow.h>
#include <nanoarrow/nanoarrow_ipc.h>

#include <string_view>

#define CUGEO_GEOMETRY_CUDF_NANOARROW_SYMBOL_TEXT_(name) #name
#define CUGEO_GEOMETRY_CUDF_NANOARROW_SYMBOL_TEXT(name) CUGEO_GEOMETRY_CUDF_NANOARROW_SYMBOL_TEXT_(name)

static_assert(std::string_view{CUGEO_GEOMETRY_CUDF_NANOARROW_SYMBOL_TEXT(ArrowSchemaInit)} ==
                std::string_view{"CugeoGeometryCudfArrowSchemaInit"},
              "nanoarrow.h does not use the CugeoGeometryCudf namespace of "
              "cugeo_geometry_cudf_nanoarrow_ipc's nanoarrow_config.h");
static_assert(std::string_view{CUGEO_GEOMETRY_CUDF_NANOARROW_SYMBOL_TEXT(ArrowIpcDecoderInit)} ==
                std::string_view{"CugeoGeometryCudfArrowIpcDecoderInit"},
              "nanoarrow_ipc.h does not use the CugeoGeometryCudf namespace of "
              "cugeo_geometry_cudf_nanoarrow_ipc's nanoarrow_config.h");

#undef CUGEO_GEOMETRY_CUDF_NANOARROW_SYMBOL_TEXT
#undef CUGEO_GEOMETRY_CUDF_NANOARROW_SYMBOL_TEXT_
