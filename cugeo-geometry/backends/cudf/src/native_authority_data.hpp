// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <span>

namespace cugeo::geometry::cudf::detail::generated {

// The cugeo-geometry-cuda SDK this build links, as configure read it from the SDK
// image (tools/generate_sdk_identity.py). Native builds only.
struct CudaSdkIdentity final {
  // The cugeo-geometry-cuda build component digest (BUILD_IDENTITY.md).
  std::array<std::uint8_t, 32> component_digest;
  // SHA-256 of the spatial qualification stream: component digest, provider,
  // profile, qualification, implementation, build contract and capabilities.
  std::array<std::uint8_t, 32> qualification_digest;
  // cugeo_geometry_cuda_build_info's implementation string, without its terminator.
  std::span<std::uint8_t const> implementation;
  // Each cugeo_geometry_cuda_capability's provider, profile, operation, left and right
  // geometry, result kind and qualification as little-endian uint32, in the
  // SDK's order.
  std::span<std::uint8_t const> capabilities_le;
  std::uint64_t capability_count;
};

// Defined in the build tree's generated native_authority_data.cpp, so the SDK
// authority values reach no other translation unit. Static storage.
CudaSdkIdentity const& cuda_sdk_identity() noexcept;

}
