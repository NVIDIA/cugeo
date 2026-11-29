// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api_boundary.hpp"

#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cudf/memory_coordinator.hpp>

namespace cugeo::geometry::cudf::detail {

// `value` as the coordinator's snapshot, each field into its namesake.
[[nodiscard]] inline spatial_memory_info_snapshot memory_snapshot(
    cugeo_geometry_cuda_memory_info const& value) noexcept {
  return {.provider = value.provider,
          .device_ordinal = value.device_ordinal,
          .owned_device_bytes = value.owned_device_bytes,
          .owned_device_peak_bytes = value.owned_device_peak_bytes,
          .owned_device_limit = value.owned_device_limit,
          .host_reserved_bytes = value.host_reserved_bytes,
          .host_reserved_peak_bytes = value.host_reserved_peak_bytes,
          .host_limit = value.host_limit,
          .host_kept_bytes = value.host_kept_bytes,
          .global_residency_bytes = value.global_residency_bytes};
}

// The memory of `context`; all zero for a null context, which a context
// created without a spatial domain has. Throws StatusError
// (CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE) when the SDK cannot report it.
[[nodiscard]] inline spatial_memory_info_snapshot spatial_memory(cugeo_geometry_cuda_context* context) {
  if (context == nullptr) return {};
  cugeo_geometry_cuda_memory_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_memory_info);
  cugeo_geometry_cuda_diagnostic diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  if (cugeo_geometry_cuda_context_get_memory_info(context, &info, &diagnostic) != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "inspect spatial memory");
  }
  return memory_snapshot(info);
}

// The host bytes the context's work holds: its reserved host bytes less the
// control-mirror blocks it keeps for reuse, which they count. Kept blocks
// change with the context's mirror reuse, so a reconciliation across a stage
// compares these bytes. Requires host_kept_bytes <= host_reserved_bytes.
[[nodiscard]] inline std::uint64_t held_host_bytes(cugeo_geometry_cuda_memory_info const& value) noexcept {
  return value.host_reserved_bytes - value.host_kept_bytes;
}

}
