// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The loaded-SDK records of a native build's cugeo_geometry_cudf_get_build_identity: the
// qualification digest a context descriptor expects (CUDA_PROFILE) and the
// cugeo-geometry-cuda component digest a provider geometry sidecar names
// (CUDA_PROVIDER). Each aborts when the call fails or the record is absent.
#pragma once

#include "cugeo/geometry/cudf/api.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace cugeo::geometry::cudf::test {

inline cugeo_geometry_cudf_digest256 build_record_identity(cugeo_geometry_cudf_build_identity_info const& info,
                                             cugeo_geometry_cudf_build_component_kind kind) {
  for (std::uint32_t index = 0; index < info.component_count; ++index) {
    if (info.components[index].component_kind == kind) return info.components[index].identity;
  }
  std::fprintf(stderr, "build identity has no record of kind %u\n", static_cast<unsigned>(kind));
  std::abort();
}

inline cugeo_geometry_cudf_build_identity_info build_identity() {
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_build_identity_info);
  auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  if (cugeo_geometry_cudf_get_build_identity((const uint8_t*)CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST, 64, &info, &diagnostic) != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    std::fprintf(stderr, "cugeo_geometry_cudf_get_build_identity failed\n");
    std::abort();
  }
  return info;
}

inline cugeo_geometry_cudf_digest256 spatial_qualification_digest() {
  return build_record_identity(build_identity(), CUGEO_GEOMETRY_CUDF_BUILD_CUDA_PROFILE);
}

inline cugeo_geometry_cudf_digest256 spatial_provider_digest() {
  return build_record_identity(build_identity(), CUGEO_GEOMETRY_CUDF_BUILD_CUDA_PROVIDER);
}

}
