// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/proj/experimental/device/detail/utm_row.cuh>
#include <cugeo/proj/experimental/device/result.cuh>
#include <cugeo/proj/experimental/device/version.cuh>
#include <cugeo/proj/transform.hpp>

#include <cstdint>
#include <type_traits>

namespace cugeo::proj::experimental::device_v1 {

inline constexpr unsigned utm_api_version = CUGEO_PROJ_DEVICE_UTM_API_VERSION;

template <direction Direction>
class utm_plan final {
 public:
  [[nodiscard]] static utm_plan from(plan_ref selected) {
    cugeo_proj_device_utm_descriptor descriptor{};
    descriptor.abi_size = sizeof(descriptor);
    descriptor.api_version = utm_api_version;
    auto native_error = cugeo::proj::detail::native_error();
    cugeo::proj::detail::throw_error(cugeo_proj_experimental_device_utm_export(
                                     selected.native_handle(), &descriptor,
                                     &native_error),
                                 native_error);
    if (descriptor.abi_size != sizeof(descriptor) || descriptor.api_version != utm_api_version ||
        !detail::supported_arithmetic(descriptor.arithmetic_profile)) {
      throw error(error_code::unsupported, "unsupported device UTM arithmetic descriptor");
    }
    if (descriptor.direction != static_cast<std::uint32_t>(Direction)) {
      throw error(error_code::invalid_argument,
                  "selected plan direction does not match the device plan type");
    }
    return utm_plan(descriptor);
  }

  [[nodiscard]] __host__ __device__ const cugeo_proj_device_utm_descriptor&
  descriptor() const noexcept {
    return descriptor_;
  }

 private:
  explicit utm_plan(cugeo_proj_device_utm_descriptor descriptor) noexcept
      : descriptor_(descriptor) {}
  cugeo_proj_device_utm_descriptor descriptor_;
};

template <direction Direction>
__device__ __forceinline__ result2d transform(
    const utm_plan<Direction>& plan, coordinate2d input,
    bool input_valid = true) noexcept {
  result2d result{{NAN, NAN}, row_status::null_input, 0, {0, 0, 0, 0, 0, 0}};
  if (!input_valid) return result;
  result.output_valid = 1;
  const detail::descriptor_parameters parameters{plan.descriptor()};
  result.status = static_cast<row_status>(detail::transform_row(
      input.x, input.y, parameters, static_cast<unsigned>(Direction),
      &result.coordinate.x, &result.coordinate.y));
  if (result.status != row_status::ok) {
    result.coordinate.x = NAN;
    result.coordinate.y = NAN;
  }
  return result;
}

static_assert(std::is_trivially_copyable_v<utm_plan<direction::forward>>);
static_assert(std::is_trivially_copyable_v<utm_plan<direction::inverse>>);
static_assert(sizeof(utm_plan<direction::forward>) ==
              sizeof(cugeo_proj_device_utm_descriptor));

}  // namespace cugeo::proj::experimental::device_v1
