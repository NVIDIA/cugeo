// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "identity.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <span>
#include <string_view>

#include "cugeo/geometry/cudf/build_identity_data.hpp"
#if CUGEO_GEOMETRY_CUDF_HAS_SPATIAL_SDK_IDENTITY
#include "cugeo/geometry/cudf/native_authority.h"
#include "native_authority_data.hpp"
#endif

namespace cugeo::geometry::cudf::detail {
namespace {

struct BuildIdentityStorage final {
  std::array<cugeo_geometry_cudf_build_component, CUGEO_GEOMETRY_CUDF_MAX_BUILD_COMPONENTS> components{};
  std::uint32_t component_count{0};
  cugeo_geometry_cudf_digest256 complete_backend_digest{};
  bool valid{false};
};

#if CUGEO_GEOMETRY_CUDF_HAS_SPATIAL_SDK_IDENTITY
// The loaded-SDK handshake a caller needs to create a context and to import
// provider geometry. These are the same compiled constants that context
// creation and provider import compare against; context creation also checks
// the loaded SDK's ABI, provider, profile and capability snapshot.
constexpr std::string_view kSpatialProvider = CUGEO_GEOMETRY_CUDF_NATIVE_PROVIDER;
constexpr std::string_view kSpatialProfile = CUGEO_GEOMETRY_CUDF_NATIVE_PROFILE;

void set_sdk_record(cugeo_geometry_cudf_build_component& component, std::uint32_t kind,
                    std::string_view name, std::string_view version,
                    const std::array<std::uint8_t, 32>& identity) noexcept {
  component.struct_size = sizeof(cugeo_geometry_cudf_build_component);

  component.component_kind = kind;
  component.reserved0 = 0;
  component.name = {reinterpret_cast<const std::uint8_t*>(name.data()),
                    static_cast<std::uint64_t>(name.size())};
  component.version = {reinterpret_cast<const std::uint8_t*>(version.data()),
                       static_cast<std::uint64_t>(version.size())};
  std::memcpy(component.identity.bytes, identity.data(), identity.size());
}
#endif

[[nodiscard]] bool exact_digest(std::string_view expected_hex,
                                const Sha256Digest& actual) noexcept {
  Sha256Digest expected{};
  return decode_sha256_hex(expected_hex, expected) && expected == actual;
}

[[nodiscard]] BuildIdentityStorage make_build_identity() noexcept {
  BuildIdentityStorage storage{};
  const ConfiguredBuildIdentityMaterial material = generated::kBuildIdentity;
  if (!validate_component_sequence(material.components)) {
    return storage;
  }

  for (std::size_t index = 0; index < material.components.size(); ++index) {
    const auto& configured = material.components[index];
    Sha256Digest computed{};
    if (!compute_component_digest(configured, computed) ||
        !exact_digest(configured.configured_digest_hex, computed) ||
        configured.name.size() >
            static_cast<std::size_t>(std::numeric_limits<std::uint64_t>::max()) ||
        configured.version.size() >
            static_cast<std::size_t>(std::numeric_limits<std::uint64_t>::max())) {
      return BuildIdentityStorage{};
    }

    auto& component = storage.components[index];
    component.struct_size = sizeof(cugeo_geometry_cudf_build_component);

    component.component_kind = configured.kind;
    component.reserved0 = 0;
    component.name = {
        reinterpret_cast<const std::uint8_t*>(configured.name.data()),
        static_cast<std::uint64_t>(configured.name.size())};
    component.version = {
        reinterpret_cast<const std::uint8_t*>(configured.version.data()),
        static_cast<std::uint64_t>(configured.version.size())};
    std::memcpy(component.identity.bytes, computed.data(), computed.size());
  }

  Sha256Digest complete{};
  if (!compute_complete_identity_digest(
          std::span(storage.components.data(), kBuildInputComponentCount),
          complete) ||
      !exact_digest(material.configured_complete_digest_hex, complete)) {
    return BuildIdentityStorage{};
  }
  std::memcpy(storage.complete_backend_digest.bytes, complete.data(),
              complete.size());
  storage.component_count = kBuildInputComponentCount;
#if CUGEO_GEOMETRY_CUDF_HAS_SPATIAL_SDK_IDENTITY
  // The provider identity is the cugeo-geometry-cuda build component digest.
  const auto& spatial = storage.components[CUGEO_GEOMETRY_CUDF_BUILD_CUDA_SDK - 1];
  const auto& sdk = generated::cuda_sdk_identity();
  if (!std::equal(sdk.component_digest.begin(), sdk.component_digest.end(),
                  spatial.identity.bytes)) {
    return BuildIdentityStorage{};
  }
  set_sdk_record(storage.components[kBuildInputComponentCount],
                 CUGEO_GEOMETRY_CUDF_BUILD_CUDA_PROVIDER, "cuda-provider",
                 kSpatialProvider, sdk.component_digest);
  set_sdk_record(storage.components[kBuildInputComponentCount + 1],
                 CUGEO_GEOMETRY_CUDF_BUILD_CUDA_PROFILE, "cuda-profile",
                 kSpatialProfile, sdk.qualification_digest);
  storage.component_count = CUGEO_GEOMETRY_CUDF_MAX_BUILD_COMPONENTS;
#endif
  storage.valid = true;
  return storage;
}

}

BuildIdentityView build_identity_view() noexcept {
  static const BuildIdentityStorage storage = make_build_identity();
  return BuildIdentityView{storage.components.data(), storage.component_count,
                           &storage.complete_backend_digest, storage.valid};
}

}
