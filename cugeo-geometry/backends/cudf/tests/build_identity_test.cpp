// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "identity.hpp"
#include "cugeo/geometry/cudf/build_identity.h"
#if CUGEO_GEOMETRY_CUDF_HAS_SPATIAL_SDK_IDENTITY
#include "native_authority_data.hpp"
#include "cugeo/geometry/cudf/native_authority.h"
#endif

#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <span>
#include <string_view>

namespace {

std::uint8_t hex_nibble(char value) {
  if (value >= '0' && value <= '9') return static_cast<std::uint8_t>(value - '0');
  if (value >= 'a' && value <= 'f') return static_cast<std::uint8_t>(10 + value - 'a');
  assert(false);
  return 0;
}

}

int main() {
  constexpr std::array<std::string_view, CUGEO_GEOMETRY_CUDF_MAX_BUILD_COMPONENTS> names{
      "libcudf",       "rmm",          "cccl",          "cuda-runtime",
      "cuda-toolkit",  "cugeo-geometry-cuda", "compiler-abi",  "architecture",
      "patch-manifest", "source-closure", "cuda-provider",
      "cuda-profile"};
#if CUGEO_GEOMETRY_CUDF_HAS_SPATIAL_SDK_IDENTITY
  constexpr std::size_t expected_count = CUGEO_GEOMETRY_CUDF_MAX_BUILD_COMPONENTS;
#else
  constexpr std::size_t expected_count =
      cugeo::geometry::cudf::detail::kBuildInputComponentCount;
#endif
  const auto view = cugeo::geometry::cudf::detail::build_identity_view();
  assert(view.valid);
  assert(view.component_count == expected_count);
  assert(view.components != nullptr);
  assert(view.complete_backend_digest != nullptr);

  for (std::size_t index = 0; index < expected_count; ++index) {
    const auto& component = view.components[index];
    assert(component.struct_size == sizeof(cugeo_geometry_cudf_build_component));

    assert(component.component_kind == index + CUGEO_GEOMETRY_CUDF_BUILD_LIBCUDF);
    assert(component.reserved0 == 0);
    assert(component.name.data != nullptr);
    assert(component.name.size == names[index].size());
    assert(std::memcmp(component.name.data, names[index].data(),
                       names[index].size()) == 0);
    assert(component.version.data != nullptr);
    assert(component.version.size != 0);
    for (const std::uint64_t reserved : component.reserved) {
      assert(reserved == 0);
    }
  }

#if CUGEO_GEOMETRY_CUDF_HAS_SPATIAL_SDK_IDENTITY
  {
    // Provider record: the provider name the context descriptor names and
    // the cugeo-geometry-cuda component digest a provider geometry sidecar carries.
    const auto& provider = view.components[CUGEO_GEOMETRY_CUDF_BUILD_CUDA_PROVIDER - 1];
    const auto& profile = view.components[CUGEO_GEOMETRY_CUDF_BUILD_CUDA_PROFILE - 1];
    const auto& spatial = view.components[CUGEO_GEOMETRY_CUDF_BUILD_CUDA_SDK - 1];
    constexpr std::string_view provider_name = CUGEO_GEOMETRY_CUDF_NATIVE_PROVIDER;
    constexpr std::string_view profile_name = CUGEO_GEOMETRY_CUDF_NATIVE_PROFILE;
    assert(provider.version.size == provider_name.size());
    assert(std::memcmp(provider.version.data, provider_name.data(),
                       provider_name.size()) == 0);
    const auto& sdk = cugeo::geometry::cudf::detail::generated::cuda_sdk_identity();
    assert(std::memcmp(provider.identity.bytes, spatial.identity.bytes, 32) == 0);
    assert(std::memcmp(provider.identity.bytes, sdk.component_digest.data(), 32) == 0);
    assert(profile.version.size == profile_name.size());
    assert(std::memcmp(profile.version.data, profile_name.data(),
                       profile_name.size()) == 0);
    assert(std::memcmp(profile.identity.bytes, sdk.qualification_digest.data(), 32) == 0);
  }
#endif

  // complete_backend_digest covers the build-input components only; the
  // derived SDK records do not enter it.
  cugeo::geometry::cudf::detail::Sha256Digest recomputed{};
  assert(!cugeo::geometry::cudf::detail::compute_complete_identity_digest(
      std::span(view.components, CUGEO_GEOMETRY_CUDF_MAX_BUILD_COMPONENTS), recomputed));
  assert(cugeo::geometry::cudf::detail::compute_complete_identity_digest(
      std::span(view.components,
                cugeo::geometry::cudf::detail::kBuildInputComponentCount),
      recomputed));
  assert(std::memcmp(recomputed.data(), view.complete_backend_digest->bytes,
                     recomputed.size()) == 0);
  constexpr std::string_view public_digest = CUGEO_GEOMETRY_CUDF_BUILD_IDENTITY_SHA256;
  static_assert(public_digest.size() == 64);
  for (std::size_t index = 0; index < recomputed.size(); ++index) {
    auto expected = static_cast<std::uint8_t>((hex_nibble(public_digest[2 * index]) << 4) |
                                              hex_nibble(public_digest[2 * index + 1]));
    assert(view.complete_backend_digest->bytes[index] == expected);
  }
  return 0;
}
