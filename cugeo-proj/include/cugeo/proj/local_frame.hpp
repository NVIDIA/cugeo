// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/proj/error.hpp>
#include <cugeo/proj/local_frame.h>

#include <array>
#include <stdexcept>

namespace cugeo::proj {

using wgs84_enu_anchor = cugeo_proj_wgs84_enu_anchor;

/// Detached WGS84 frame. Row order, units and admission follow local_frame.h.
/// Invalid anchor/coordinate values throw std::invalid_argument; nonfinite
/// arithmetic throws std::overflow_error. ABI errors throw cugeo::proj::error.
class wgs84_enu_frame final {
 public:
  [[nodiscard]] static wgs84_enu_frame prepare(wgs84_enu_anchor anchor) {
    wgs84_enu_frame result;
    auto error = detail::native_error();
    std::uint8_t status{};
    detail::throw_error(cugeo_proj_wgs84_enu_frame_prepare(
                            &anchor, &result.value_, &status, &error), error);
    check_status(status);
    return result;
  }

  [[nodiscard]] const cugeo_proj_wgs84_enu_frame& native() const noexcept { return value_; }

  [[nodiscard]] std::array<double, 3> to_local(const std::array<double, 3>& ecef) const {
    return map(ecef, cugeo_proj_wgs84_enu_to_local);
  }
  [[nodiscard]] std::array<double, 3> to_ecef(const std::array<double, 3>& enu) const {
    return map(enu, cugeo_proj_wgs84_enu_to_ecef);
  }

 private:
  wgs84_enu_frame() { value_.abi_size = sizeof(value_); }

  static void check_status(std::uint8_t status) {
    if (status == CUGEO_PROJ_ROW_INVALID_INPUT) {
      throw std::invalid_argument("WGS84 ENU requires canonical finite anchors and finite coordinates");
    }
    if (status == CUGEO_PROJ_ROW_NUMERICAL_FAILURE) {
      throw std::overflow_error("WGS84 ENU arithmetic is not representable as FP64");
    }
    if (status != CUGEO_PROJ_ROW_OK) {
      throw error(error_code::internal_error, "unexpected WGS84 ENU status");
    }
  }

  using mapper = cugeo_proj_error_code (*)(const cugeo_proj_wgs84_enu_frame*,
                                         const double*, double*, std::uint8_t*,
                                         cugeo_proj_error*);
  std::array<double, 3> map(const std::array<double, 3>& input, mapper function) const {
    auto error = detail::native_error();
    std::array<double, 3> result{};
    std::uint8_t status{};
    detail::throw_error(function(&value_, input.data(), result.data(), &status, &error), error);
    check_status(status);
    return result;
  }

  cugeo_proj_wgs84_enu_frame value_{};
};
}  // namespace cugeo::proj
