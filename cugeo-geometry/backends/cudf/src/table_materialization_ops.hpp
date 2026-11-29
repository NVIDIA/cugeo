// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cugeo/geometry/cudf/api.h"

#include <cuda.h>
#include <cuda/stream_ref>
#include <rmm/resource_ref.hpp>

#include <cstddef>
#include <cstdint>

namespace cugeo::geometry::cudf::detail {

enum : std::uint32_t {
  kDeviceContentValid = 0,
  kDeviceContentInvalidBoolean = 1,
  kDeviceContentInvalidValidity = 2,
  kDeviceContentInvalidTextOffsets = 3,
  kDeviceContentInvalidTextNullRange = 4,
  kDeviceContentInvalidUtf8 = 5,
};

struct DeviceValidationStatus final {
  std::uint32_t content_error{};
  std::uint32_t reserved{};
  std::uint64_t null_count{};
};
static_assert(sizeof(DeviceValidationStatus) == 16);

struct DeviceContentRequest final {
  std::uint32_t logical_type{};
  std::uint32_t validity_encoding{};
  std::uint64_t row_count{};
  std::uint64_t validity_bit_offset{};
  std::uintptr_t values{};
  std::uintptr_t validity{};
  std::uintptr_t text_offsets{};
  std::uintptr_t text_chars{};
  std::uint64_t text_chars_bytes{};
  std::uint32_t text_offset_width{};
};

struct DeviceMaskPackRequest final {
  std::uint32_t validity_encoding{};
  std::uint32_t reserved{};
  std::uint64_t row_count{};
  std::uint64_t validity_bit_offset{};
  std::uintptr_t validity{};
  std::uintptr_t output{};
};

struct MaterializedBuffer final {
  void* owner{};
  void* data{};
  std::uint64_t size_bytes{};
  std::uint64_t capacity_bytes{};
};

struct TableMaterializationOps final {
  cugeo_geometry_cudf_status (*allocate)(std::uint64_t, std::size_t, ::cuda::stream_ref,
                           rmm::device_async_resource_ref,
                           MaterializedBuffer*) noexcept;
  void (*destroy)(MaterializedBuffer*, ::cuda::stream_ref) noexcept;
  cugeo_geometry_cudf_status (*copy_host_to_device)(void*, void const*, std::uint64_t,
                                      ::cuda::stream_ref) noexcept;
  cugeo_geometry_cudf_status (*copy_device_to_device)(void*, void const*, std::uint64_t,
                                        ::cuda::stream_ref) noexcept;
  cugeo_geometry_cudf_status (*memset_device)(void*, int, std::uint64_t,
                                ::cuda::stream_ref) noexcept;
  cugeo_geometry_cudf_status (*clear_validation_status)(CUdeviceptr, std::size_t,
                                          ::cuda::stream_ref) noexcept;
  cugeo_geometry_cudf_status (*launch_content_validation)(DeviceContentRequest const&,
                                            CUdeviceptr,
                                            ::cuda::stream_ref) noexcept;
  cugeo_geometry_cudf_status (*read_validation_status)(CUdeviceptr,
                                         DeviceValidationStatus*,
                                         ::cuda::stream_ref) noexcept;
  cugeo_geometry_cudf_status (*launch_mask_pack)(DeviceMaskPackRequest const&,
                                   ::cuda::stream_ref) noexcept;
  cugeo_geometry_cudf_status (*synchronize)(::cuda::stream_ref) noexcept;
};

[[nodiscard]] TableMaterializationOps const&
real_table_materialization_ops() noexcept;

}
