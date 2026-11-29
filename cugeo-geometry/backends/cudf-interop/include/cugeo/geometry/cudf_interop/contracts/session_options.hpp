// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the caller's profile, limits and work sizing for one SDK context.
// Does not own: the context, its memory resource or the SDK's defaults.
#pragma once
#include <cugeo/geometry/cuda/api.h>
#include <cstdint>

namespace cugeo::geometry::cudf_interop {
// The semantic profile (CUGEO_GEOMETRY_CUDA_PROFILE_*) of the caller's plan. Constructed
// only explicitly and never by default, so no integer and no omitted field
// becomes a profile.
class semantic_profile final {
 public:
  explicit constexpr semantic_profile(uint32_t sdk_profile) noexcept : sdk_profile_(sdk_profile) {}
  [[nodiscard]] constexpr uint32_t sdk_profile() const noexcept { return sdk_profile_; }
  friend constexpr bool operator==(semantic_profile, semantic_profile) noexcept = default;
 private:
  uint32_t sdk_profile_;
};
// The planar geometry profile; backends/cuda/contracts/profile.json pins its
// reference versions.
inline constexpr semantic_profile postgis{CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS};

// The cugeo_geometry_cuda_context_options a caller chooses, each taken as given; the SDK
// validates them at context creation.
// - profile: required; CUGEO_GEOMETRY_CUDA_UNSUPPORTED for one the SDK does not execute.
// - device_bytes bounds the device bytes the context owns at once
//   (owned_device_bytes); host_bytes bounds host output (host_output_bytes);
//   page_rows is the output page capacity in rows (output_rows).
// - point_tile (Point rows per dense-reduction tile) and work_per_launch
//   (work items per kernel launch) size device work.
// Every limit and size is required; CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR for a zero one.
// Initialize with designated initializers: a positional initializer of
// limits alone, or one that omits .profile, does not compile.
struct session_options {
  semantic_profile profile;
  uint64_t device_bytes = 0;
  uint64_t host_bytes = 0;
  uint64_t page_rows = 0;
  uint64_t point_tile = 0;
  uint64_t work_per_launch = 0;
};
} // namespace cugeo::geometry::cudf_interop
