// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/proj/proj.h>

#include <cstdint>
#include <type_traits>

namespace cugeo::proj::experimental::device_v1 {

enum class direction : std::uint32_t { forward = 1, inverse = 2 };

enum class row_status : std::uint8_t {
  ok = CUGEO_PROJ_ROW_OK,
  null_input = CUGEO_PROJ_ROW_NULL_INPUT,
  invalid_input = CUGEO_PROJ_ROW_INVALID_INPUT,
  out_of_domain = CUGEO_PROJ_ROW_OUT_OF_DOMAIN,
  numerical_failure = CUGEO_PROJ_ROW_NUMERICAL_FAILURE,
};

struct coordinate2d final {
  double x;
  double y;
};

struct result2d final {
  coordinate2d coordinate;
  row_status status;
  std::uint8_t output_valid;
  std::uint8_t reserved[6];
};

static_assert(static_cast<std::uint8_t>(row_status::ok) == CUGEO_PROJ_ROW_OK);
static_assert(static_cast<std::uint8_t>(row_status::null_input) ==
              CUGEO_PROJ_ROW_NULL_INPUT);
static_assert(static_cast<std::uint8_t>(row_status::invalid_input) ==
              CUGEO_PROJ_ROW_INVALID_INPUT);
static_assert(static_cast<std::uint8_t>(row_status::out_of_domain) ==
              CUGEO_PROJ_ROW_OUT_OF_DOMAIN);
static_assert(static_cast<std::uint8_t>(row_status::numerical_failure) ==
              CUGEO_PROJ_ROW_NUMERICAL_FAILURE);
static_assert(std::is_trivially_copyable_v<coordinate2d>);
static_assert(std::is_trivially_copyable_v<result2d>);
static_assert(sizeof(result2d) == 24);
static_assert(alignof(result2d) == alignof(double));
static_assert(offsetof(result2d, coordinate) == 0);
static_assert(offsetof(result2d, status) == 16);
static_assert(offsetof(result2d, output_valid) == 17);

}  // namespace cugeo::proj::experimental::device_v1
