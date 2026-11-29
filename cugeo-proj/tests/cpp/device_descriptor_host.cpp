// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/proj/proj.hpp>
#include <cugeo/proj/frame.hpp>
#include <cugeo/proj/helmert.hpp>
#include <cugeo/proj/device_utm_experimental.h>

#include <cassert>
#include <array>
#include <cstdint>
#include <string>
#include <type_traits>

int main() {
  using export_function = cugeo_proj_error_code (*)(
      const cugeo_proj_plan*, cugeo_proj_device_utm_descriptor*, cugeo_proj_error*);
  static_assert(std::is_same_v<
                decltype(&cugeo_proj_experimental_device_utm_export),
                export_function>);
  static_assert(std::is_copy_constructible_v<cugeo::proj::frame_plan>);
  static_assert(!std::is_copy_constructible_v<cugeo::proj::frame_workspace>);
  static_assert(!std::is_copy_constructible_v<cugeo::proj::frame_execution>);
  static_assert(std::is_copy_constructible_v<cugeo::proj::helmert_plan>);
  static_assert(!std::is_copy_constructible_v<cugeo::proj::helmert_execution>);
  static_assert(!std::is_copy_constructible_v<cugeo::proj::helmert_workspace>);
  static_assert(
      !std::is_copy_constructible_v<cugeo::proj::managed_helmert_execution>);

  const auto frame = cugeo::proj::frame_plan::create(
      cugeo::proj::frame_profile::qatar_grid_to_utm39n);
  const auto frame_copy = frame;
  assert(frame_copy.native_handle() == frame.native_handle());
  assert(!frame.explain().empty());
  const auto helmert = cugeo::proj::helmert_plan::from_profile(
      cugeo::proj::helmert_profile::qnd95_to_wgs84);
  assert(helmert.native_handle()->method_code != 0);
  assert(helmert.native_handle()->dimensions == 3);

  for (std::uint32_t zone = 1; zone <= 60; ++zone) {
    for (const bool south : std::array{false, true}) {
      const auto projected = (south ? 32700u : 32600u) + zone;
      for (const bool inverse : std::array{false, true}) {
        const auto plan = inverse ? cugeo::proj::plan::from_epsg(projected, 4326)
                                  : cugeo::proj::plan::from_epsg(4326, projected);
        cugeo_proj_device_utm_descriptor value{};
        value.abi_size = sizeof(value);
        value.api_version = CUGEO_PROJ_DEVICE_UTM_API_VERSION;
        cugeo_proj_error native_error{sizeof(native_error), 0, {}};
        assert(cugeo_proj_experimental_device_utm_export(
                   plan.native_handle(), &value, &native_error) == CUGEO_PROJ_SUCCESS);
        assert(value.zone == zone);
        assert(value.south == static_cast<std::uint32_t>(south));
        assert(value.direction ==
               (inverse ? CUGEO_PROJ_DEVICE_UTM_INVERSE
                        : CUGEO_PROJ_DEVICE_UTM_FORWARD));
      }
    }
  }

  const auto selected = cugeo::proj::plan::from_epsg(4326, 32760);
  cugeo_proj_device_utm_descriptor descriptor{};
  descriptor.abi_size = sizeof(descriptor);
  descriptor.api_version = CUGEO_PROJ_DEVICE_UTM_API_VERSION;
  cugeo_proj_error error{sizeof(error), 0, {}};
  for (const auto version : {3u, 5u}) {
    descriptor.api_version = version;
    assert(cugeo_proj_experimental_device_utm_export(
               selected.native_handle(), &descriptor, &error) == CUGEO_PROJ_UNSUPPORTED);
  }
  descriptor.api_version = CUGEO_PROJ_DEVICE_UTM_API_VERSION;
  descriptor.abi_size -= sizeof(double);
  assert(cugeo_proj_experimental_device_utm_export(
             selected.native_handle(), &descriptor, &error) == CUGEO_PROJ_UNSUPPORTED);
  descriptor.abi_size = sizeof(descriptor);
  assert(cugeo_proj_experimental_device_utm_export(
             selected.native_handle(), &descriptor, &error) == CUGEO_PROJ_SUCCESS);
  assert(descriptor.abi_size == sizeof(descriptor));
  assert(descriptor.api_version == CUGEO_PROJ_DEVICE_UTM_API_VERSION);
  assert(descriptor.direction == CUGEO_PROJ_DEVICE_UTM_FORWARD);
  assert(descriptor.zone == 60);
  assert(descriptor.south == 1);
  assert(descriptor.qn > 0.0);
  bool has_identity = false;
  for (const auto byte : descriptor.identity_sha256) {
    has_identity = has_identity || byte != 0;
  }
  assert(has_identity);

  const auto unsupported = cugeo::proj::plan::from_epsg(4326, 3857);
  assert(cugeo_proj_experimental_device_utm_export(
             unsupported.native_handle(), &descriptor, &error) ==
         CUGEO_PROJ_UNSUPPORTED);
  return 0;
}
