// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cugeo/geometry/cudf/api.h"

#include <cuda.h>

#include <cstddef>
#include <cstdint>

namespace cugeo::geometry::cudf::detail {

struct NativePointerInfo final {
  // Null for pool memory, which has `memory_pool` instead.
  CUcontext cuda_context{};
  std::int32_t device_ordinal{-1};
  CUmemorytype memory_type{};
  CUdeviceptr allocation_base{};
  std::uint64_t allocation_bytes{};
  CUmemoryPool memory_pool{};
};

// Private injection surface for CUDA pointer/producer admission. Provider
// inspection and ownership live behind a separate adapter-specific seam.
struct TableNativeOps final {
  cugeo_geometry_cudf_status (*pointer_info)(CUdeviceptr, NativePointerInfo*) noexcept;
  cugeo_geometry_cudf_status (*stream_context)(CUstream, CUcontext*) noexcept;
  cugeo_geometry_cudf_status (*event_create)(CUevent*, unsigned int) noexcept;
  cugeo_geometry_cudf_status (*event_record)(CUevent, CUstream) noexcept;
  cugeo_geometry_cudf_status (*stream_wait_event)(CUstream, CUevent, unsigned int) noexcept;
  cugeo_geometry_cudf_status (*event_destroy)(CUevent) noexcept;
};

[[nodiscard]] TableNativeOps const& real_table_native_ops() noexcept;

}
