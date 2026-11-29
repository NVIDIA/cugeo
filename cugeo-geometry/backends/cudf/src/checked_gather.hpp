// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cugeo/geometry/cudf/api.h"

#include <cuda/stream_ref>
#include <rmm/resource_ref.hpp>

#include <cstddef>
#include <cstdint>

namespace cugeo::geometry::cudf::detail {

enum class GatherBoundsPolicy : std::uint32_t { dont_check = 1 };
enum class GatherNegativeIndexPolicy : std::uint32_t { not_allowed = 1 };

struct CheckedGatherRequest final {
  std::uint64_t source_rows{};
  std::uint64_t map_rows{};
  std::uint64_t result_rows{};
  std::uint64_t map_value_bytes{};
  std::uintptr_t map_values{};
  std::uint32_t map_index_type{};
  std::uint32_t map_nullable{};
  std::uint32_t source_side{};
  std::uint32_t map_side{};
  cugeo_geometry_cudf_identity source_domain{};
  cugeo_geometry_cudf_identity map_domain{};
  std::uint32_t missing_sentinel_present{};
  std::uint32_t reserved{};
  std::uint64_t missing_sentinel{};
};

struct CheckedGatherPreflight final {
  std::int32_t source_rows{};
  std::int32_t map_rows{};
  std::uint64_t input_bytes{};
  std::uint64_t narrowed_bytes{};
  std::uintptr_t map_values{};
};

[[nodiscard]] std::uint64_t checked_gather_extent(std::uint64_t count,
                                                  std::uint64_t width);
[[nodiscard]] CheckedGatherPreflight preflight_checked_gather(
    CheckedGatherRequest const& request);

inline constexpr std::uint32_t kDeviceGatherValid = 0;
inline constexpr std::uint32_t kDeviceGatherInvalidIndex = 1;

struct DeviceCheckedGatherRequest final {
  std::uint64_t source_rows{};
  std::uint64_t map_rows{};
  std::uintptr_t input{};
  std::uintptr_t output{};
};

struct GatherDeviceBuffer final {
  void* owner{};
  void* data{};
  std::uint64_t size_bytes{};
  std::uint64_t capacity_bytes{};
};

struct NativeRelationalOps final {
  cugeo_geometry_cudf_status (*projected_row_count)(void const*, std::uint64_t*) noexcept;
  cugeo_geometry_cudf_status (*allocate)(std::uint64_t, std::size_t, ::cuda::stream_ref,
                           rmm::device_async_resource_ref,
                           GatherDeviceBuffer*) noexcept;
  cugeo_geometry_cudf_status (*destroy_buffer)(GatherDeviceBuffer*, ::cuda::stream_ref) noexcept;
  cugeo_geometry_cudf_status (*clear_status)(void*, std::size_t,
                               ::cuda::stream_ref) noexcept;
  cugeo_geometry_cudf_status (*launch_validate_narrow)(DeviceCheckedGatherRequest const&,
                                         void*, ::cuda::stream_ref) noexcept;
  cugeo_geometry_cudf_status (*read_status)(void const*, std::uint32_t*,
                              ::cuda::stream_ref) noexcept;
  cugeo_geometry_cudf_status (*synchronize_status)(::cuda::stream_ref) noexcept;
  cugeo_geometry_cudf_status (*gather)(void const*, void const*, std::int32_t,
                         GatherBoundsPolicy, GatherNegativeIndexPolicy,
                         ::cuda::stream_ref, rmm::device_async_resource_ref,
                         void**) noexcept;
  cugeo_geometry_cudf_status (*destroy_gathered)(void*) noexcept;
  bool zero_initialize_allocations{};
};

struct CheckedGatherQuarantine;

// Keeps the exact query resource and retained primary context alive across all
// asynchronous work. A successful retain owns one reference; a failed retain
// owns none. Successful enter makes the primary context current until leave.
// Failed leave has unspecified current-context state, so live storage is sent
// directly to quarantine rather than touched again. The quarantine callback
// always takes ownership of the closure and may later call the retry function.
// Native destroy/release callbacks clear ownership only on success and retain it
// unchanged on failure, which makes one bounded retry safe.
struct CheckedGatherLifetimeOps final {
  cugeo_geometry_cudf_status (*retain_context)(void* context_state) noexcept;
  cugeo_geometry_cudf_status (*release_context)(void* context_state) noexcept;
  cugeo_geometry_cudf_status (*retain_resource)(void* resource_owner) noexcept;
  cugeo_geometry_cudf_status (*release_resource)(void* resource_owner) noexcept;
  cugeo_geometry_cudf_status (*enter_primary)(void* context_state) noexcept;
  cugeo_geometry_cudf_status (*leave_primary)(void* context_state) noexcept;
  void (*quarantine)(void* quarantine_state,
                     CheckedGatherQuarantine* closure) noexcept;
  void* resource_owner{};
  void* context_state{};
  void* quarantine_state{};
};

class CheckedGatherResult final {
 public:
  CheckedGatherResult() = default;
  CheckedGatherResult(CheckedGatherResult const&) = delete;
  CheckedGatherResult& operator=(CheckedGatherResult const&) = delete;
  CheckedGatherResult(CheckedGatherResult&& other) noexcept;
  CheckedGatherResult& operator=(CheckedGatherResult&& other) noexcept;
  ~CheckedGatherResult() noexcept;

  [[nodiscard]] void* owner() const noexcept;
  [[nodiscard]] explicit operator bool() const noexcept {
    return closure_ != nullptr;
  }

 private:
  friend CheckedGatherResult execute_checked_gather(
      CheckedGatherRequest const&, void const*, ::cuda::stream_ref,
      rmm::device_async_resource_ref, NativeRelationalOps const&,
      CheckedGatherLifetimeOps const&);
  explicit CheckedGatherResult(CheckedGatherQuarantine* closure) noexcept
      : closure_(closure) {}
  void reset() noexcept;

  CheckedGatherQuarantine* closure_{};
};

[[nodiscard]] CheckedGatherResult execute_checked_gather(
    CheckedGatherRequest const& request, void const* projected_table,
    ::cuda::stream_ref execution_stream,
    rmm::device_async_resource_ref query_resource,
    NativeRelationalOps const& ops,
    CheckedGatherLifetimeOps const& lifetime);

// Retries retirement of an explicitly quarantined closure. Success consumes
// the pointer; failure transfers it to the configured quarantine callback again.
[[nodiscard]] bool retry_quarantined_checked_gather(
    CheckedGatherQuarantine* closure) noexcept;

[[nodiscard]] NativeRelationalOps const& real_native_relational_ops() noexcept;

}
