// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_GEOMETRY_CUDF_SRC_IDENTITY_HPP
#define CUGEO_GEOMETRY_CUDF_SRC_IDENTITY_HPP

#include "sha256.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <string_view>

#include "cugeo/geometry/cudf/api.h"

namespace cugeo::geometry::cudf::detail {

// Components 1-10 are build inputs; complete_backend_digest covers exactly
// these. Native builds append the two derived loaded-SDK records
// (CUGEO_GEOMETRY_CUDF_BUILD_CUDA_PROVIDER, CUGEO_GEOMETRY_CUDF_BUILD_CUDA_PROFILE).
inline constexpr std::uint32_t kBuildInputComponentCount =
    CUGEO_GEOMETRY_CUDF_BUILD_SOURCE_CLOSURE;
static_assert(kBuildInputComponentCount + 2 == CUGEO_GEOMETRY_CUDF_MAX_BUILD_COMPONENTS);

struct IdentityProperty final {
  std::string_view key;
  // Lowercase hexadecimal encoding of the exact UTF-8 property value.
  std::string_view value_hex;
};

struct IdentityComponentMaterial final {
  std::uint32_t kind;
  std::string_view name;
  std::string_view version;
  std::span<const IdentityProperty> properties;
  std::string_view configured_digest_hex;
};

struct ConfiguredBuildIdentityMaterial final {
  std::span<const IdentityComponentMaterial> components;
  std::string_view configured_complete_digest_hex;
};

struct BuildIdentityView final {
  const cugeo_geometry_cudf_build_component* components;
  std::uint32_t component_count;
  const cugeo_geometry_cudf_digest256* complete_backend_digest;
  bool valid;
};

[[nodiscard]] bool decode_sha256_hex(std::string_view encoded,
                                     Sha256Digest& output) noexcept;
[[nodiscard]] std::array<char, 64> encode_sha256_hex(
    const Sha256Digest& digest) noexcept;
[[nodiscard]] bool compute_component_digest(
    const IdentityComponentMaterial& component,
    Sha256Digest& output) noexcept;
[[nodiscard]] bool compute_complete_identity_digest(
    std::span<const cugeo_geometry_cudf_build_component> components,
    Sha256Digest& output) noexcept;
[[nodiscard]] std::array<char, 64> build_component_schema(std::uint32_t kind) noexcept;
[[nodiscard]] bool validate_component_sequence(
    std::span<const IdentityComponentMaterial> components) noexcept;

// The generated material is checked once, then returned from static storage.
// This function does no dynamic allocation and never throws.
[[nodiscard]] BuildIdentityView build_identity_view() noexcept;

// Handle identities are unique and increasing within this process. Exhaustion
// terminates rather than returning zero or reusing an identity.
[[nodiscard]] cugeo_geometry_cudf_identity next_monotonic_identity() noexcept;
[[nodiscard]] cugeo_geometry_cudf_identity next_identity() noexcept;

}

#endif
